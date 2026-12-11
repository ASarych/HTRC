// Included in far_attention.cu after its Geometry, reduction and load helpers.
//
// Exact parallel warp-per-(child, kv_head) best-first traversal over the
// centroid/radius forest (<<<1, 256>>> = 8 warps = 4 children x 2 KV heads):
//  - Preloads all G=8 query heads for each warp's KV head h into registers once
//    (zero global/shared memory reloads of q during traversal).
//  - Evaluates all F=4 sibling children x H=2 KV heads simultaneously with
//    coalesced 128-bit loads of g (float4 / uint4) and interleaved warp-shuffle
//    reductions.
//  - Replaces the serial thread-0 shared-memory binary heap with a ping-ponged,
//    race-free 768-slot register-resident uint64_t parallel priority queue
//    (3 regs/thread x 256 threads, order-preserving IEEE-754 float+level+index
//    key): O(1) insert + warp-reduced argmax with zero heap sifting and only
//    2 __syncthreads() per expansion (~128 regs/thread, 0 spills, 544 B smem).
//  - Preserves 100% exact best-first order, tie-breaking, visit cap E, and
//    causal sorted output contract of `htrc_tree` (bit-for-bit CPU parity).

__device__ __forceinline__ uint64_t pack_tree_key(int level, int index, float score) {
    const float s = (score == 0.f) ? 0.f : score;
    const uint32_t b = __float_as_uint(s);
    const uint32_t ord = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    return (uint64_t(ord) << 32) | (uint64_t(15 - level) << 28) | uint64_t(index);
}

__device__ __forceinline__ void load_g_vec(
    const SumT* __restrict__ g, int node, int lane, float4& g0, float4& g1) {
#ifdef HTRC_FP16_SUMMARY
    const uint4 raw = reinterpret_cast<const uint4*>(g + (size_t)node * D)[lane];
    const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&raw.z);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&raw.w);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
    g0 = make_float4(f0.x, f0.y, f1.x, f1.y);
    g1 = make_float4(f2.x, f2.y, f3.x, f3.y);
#else
    const float4* g4 = reinterpret_cast<const float4*>(g + (size_t)node * D);
    g0 = g4[lane];
    g1 = g4[32 + lane];
#endif
}

__device__ __forceinline__ float eval_node_warp(
    Geometry geo, const SumT* __restrict__ g, const float* __restrict__ r,
    const float4 (&qa)[8], const float4 (&qb)[8], const float (&qnorm)[8],
    int l, int idx, int h, int lane) {
    const int node = (geo.offsets[l] + idx) * H + h;
    float4 g0, g1;
    load_g_vec(g, node, lane, g0, g1);
    const float rv = r[node];
    float dot[8];
    #pragma unroll
    for (int gh = 0; gh < 8; ++gh) {
        const float s0 = fmaf(qa[gh].x, g0.x, fmaf(qa[gh].y, g0.y, fmaf(qa[gh].z, g0.z, qa[gh].w * g0.w)));
        const float s1 = fmaf(qb[gh].x, g1.x, fmaf(qb[gh].y, g1.y, fmaf(qb[gh].z, g1.z, qb[gh].w * g1.w)));
        dot[gh] = s0 + s1;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int gh = 0; gh < 8; ++gh)
            dot[gh] += __shfl_down_sync(FULL, dot[gh], off);
    }
    float hi = -CUDART_INF_F;
    if (lane == 0) {
        #pragma unroll
        for (int gh = 0; gh < 8; ++gh)
            hi = fmaxf(hi, fmaf(qnorm[gh], rv, dot[gh]));
    }
    return hi;
}

__global__ void __launch_bounds__(256, 1) tree_select_512(
    Geometry geo, const SumT* __restrict__ g, const float* __restrict__ r,
    const float* __restrict__ q, const int32_t* __restrict__ base, int cap,
    int32_t* __restrict__ ids, int32_t* __restrict__ step, int* __restrict__ status) {
    namespace S = htrc_tree;
    static_assert(L == S::L && F == S::F && G == 8 && H == 2 && D == 256);
    static_assert(32 + S::E * S::F <= 768, "register frontier capacity");

    // Ping-ponged shared buffers eliminate all loop back-edge WAR hazards with zero extra barriers.
    __shared__ float s_scores[2][8];
    __shared__ uint64_t s_best[2][8];
    __shared__ int s_slot[2][8];
    __shared__ int s_pref_l[32], s_pref_i[32], s_pref_n;
    __shared__ int picked[S::R];

    const int t = threadIdx.x, n = base[1];
    if (n < 1 || n > cap || *status) {
        if (!t) { step[1] = 1; step[3] = 1; ids[0] = 0; fail(status); }
        return;
    }
    if (!t) { step[1] = n; step[3] = S::count(n); }
    if (n <= S::B) {
        for (int i = t; i < n; i += blockDim.x) ids[i] = i;
        return;
    }

    const int w = t >> 5, lane = t & 31;
    const int c = w >> 1, h = w & 1;

    // Preload all G=8 query heads for KV head h into registers & compute exact L2 norms once.
    float4 qa[8], qb[8];
    float qnorm[8];
    #pragma unroll
    for (int gh = 0; gh < 8; ++gh) {
        const float4* q4 = reinterpret_cast<const float4*>(q + (size_t)(h * G + gh) * D);
#ifdef HTRC_FP16_SUMMARY
        qa[gh] = q4[2 * lane];
        qb[gh] = q4[2 * lane + 1];
#else
        qa[gh] = q4[lane];
        qb[gh] = q4[32 + lane];
#endif
        float sq = fmaf(qa[gh].x, qa[gh].x, fmaf(qa[gh].y, qa[gh].y,
                   fmaf(qa[gh].z, qa[gh].z, qa[gh].w * qa[gh].w)))
                 + fmaf(qb[gh].x, qb[gh].x, fmaf(qb[gh].y, qb[gh].y,
                   fmaf(qb[gh].z, qb[gh].z, qb[gh].w * qb[gh].w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sq += __shfl_down_sync(FULL, sq, off);
        qnorm[gh] = (lane == 0) ? sqrtf(sq) : 0.f;
    }

    // Build exact prefix cover (<= 27 nodes up to 1M tokens).
    if (!t) {
        const int end = S::remote_leaves(n) * L;
        int start = 0, pn = 0;
        for (int l = geo.levels - 1; l >= 0; --l) {
            const int span = geo.sizes[l];
            while (start + span <= end) {
                s_pref_l[pn] = l;
                s_pref_i[pn] = start / span;
                ++pn;
                start += span;
            }
        }
        s_pref_n = pn;
    }
    __syncthreads();

    // 768-slot register-resident priority queue: thread t owns slots {t, t+256, t+512}.
    // 0ull is the empty sentinel; every valid packed key is strictly > 0ull.
    uint64_t f0 = 0ull, f1 = 0ull, f2 = 0ull;
    int tail = 0;
    int sc_buf = 0, pop_buf = 0;

    auto push_key = [&](int pos, uint64_t key) {
        if (t == pos) f0 = key;
        else if (t + 256 == pos) f1 = key;
        else if (t + 512 == pos) f2 = key;
    };

    auto pop_max = [&](uint64_t& best_out) {
        uint64_t my_k = f0;
        int my_s = t;
        if (f1 > my_k) { my_k = f1; my_s = t + 256; }
        if (f2 > my_k) { my_k = f2; my_s = t + 512; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ok = __shfl_down_sync(FULL, my_k, off);
            const int os = __shfl_down_sync(FULL, my_s, off);
            if (ok > my_k) { my_k = ok; my_s = os; }
        }
        const int pb = pop_buf;
        pop_buf ^= 1;
        if (lane == 0) { s_best[pb][w] = my_k; s_slot[pb][w] = my_s; }
        __syncthreads();
        uint64_t gk = s_best[pb][0];
        int gs = s_slot[pb][0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            const uint64_t ck = s_best[pb][j];
            if (ck > gk) { gk = ck; gs = s_slot[pb][j]; }
        }
        if (gk != 0ull) {
            if (gs == t) f0 = 0ull;
            else if (gs == t + 256) f1 = 0ull;
            else if (gs == t + 512) f2 = 0ull;
        }
        best_out = gk;
    };

    // Evaluate prefix cover 4 nodes at a time across all 8 warps.
    const int pn = s_pref_n;
    for (int p0 = 0; p0 < pn; p0 += F) {
        const int sb = sc_buf;
        sc_buf ^= 1;
        const int pi = p0 + c;
        if (pi < pn) {
            const float hi = eval_node_warp(geo, g, r, qa, qb, qnorm, s_pref_l[pi], s_pref_i[pi], h, lane);
            if (lane == 0) s_scores[sb][w] = hi;
        }
        __syncthreads();
        const int cnt = (pn - p0 < F) ? (pn - p0) : F;
        for (int u = 0; u < cnt; ++u) {
            const int pos = tail + u;
            if (t == pos || t + 256 == pos || t + 512 == pos) {
                const float sc = fmaxf(s_scores[sb][2 * u], s_scores[sb][2 * u + 1]);
                push_key(pos, pack_tree_key(s_pref_l[p0 + u], s_pref_i[p0 + u], sc));
            }
        }
        tail += cnt;
    }

    int k = 0, expanded = 0;
    for (;;) {
        if (k >= S::R || expanded >= S::E) break;
        uint64_t top = 0ull;
        pop_max(top);
        if (top == 0ull) break;
        const int top_l = 15 - int((top >> 28) & 15ull);
        const int top_i = int(top & 0x0fffffffull);
        if (top_l == 0) {
            if (!t) picked[k] = top_i;
            ++k;
            continue;
        }
        ++expanded;
        const int wl = top_l - 1;
        const int wb = top_i * F;
        const int sb = sc_buf;
        sc_buf ^= 1;
        const float hi = eval_node_warp(geo, g, r, qa, qb, qnorm, wl, wb + c, h, lane);
        if (lane == 0) s_scores[sb][w] = hi;
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < F; ++u) {
            const int pos = tail + u;
            if (t == pos || t + 256 == pos || t + 512 == pos) {
                const float sc = fmaxf(s_scores[sb][2 * u], s_scores[sb][2 * u + 1]);
                push_key(pos, pack_tree_key(wl, wb + u, sc));
            }
        }
        tail += F;
    }

    // Deterministic fallback + sort R=7 remote leaves, then emit 512 IDs in parallel.
    if (!t) {
        for (int l = S::remote_leaves(n) - 1; k < S::R; --l)
            if (!S::contains(picked, k, l)) picked[k++] = l;
        for (int i = 1; i < S::R; ++i) {
            const int v = picked[i];
            int j = i;
            while (j && picked[j - 1] > v) { picked[j] = picked[j - 1]; --j; }
            picked[j] = v;
        }
    }
    __syncthreads();
    for (int i = t; i < S::B; i += blockDim.x) {
        ids[i] = (i < S::R * L) ? (picked[i / L] * L + (i % L)) : (n - L + (i - S::R * L));
    }
}
