// End-to-end RTX 5070 Ti parity, CUDA Graph capture, and PCIe UVA streaming
// benchmark for htrc_kv (f16, i8, q4, k8v4).
#include "kv_leaf_stream_cuda.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace htrc_kv {
namespace {

void ck(cudaError_t e, const char* where = "") {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", where, cudaGetErrorString(e));
        std::exit(2);
    }
}

const char* fmt_name(Format f) {
    switch (f) {
        case Format::f16: return "f16";
        case Format::i8: return "i8";
        case Format::q4: return "q4";
        case Format::k8v4: return "k8v4";
    }
    return "?";
}

// Host-side dequant helper matching Strata kv_q8 / kv_q4 exact formulas for FP64 oracle.
double host_decode_elem(const KvPlanes& h_cpu, Format fmt, int lp, int h, int pt, int d, bool is_v) {
    const size_t row = (((size_t)lp * kv_heads + h) * page_cells + pt);
    if (fmt == Format::f16) {
        const __half* p = is_v ? h_cpu.v_f16 : h_cpu.k_f16;
        return double(__half2float(p[row * head_dim + d]));
    }
    if (fmt == Format::i8 || (fmt == Format::k8v4 && !is_v)) {
        const int8_t* c = is_v ? h_cpu.v_i8 : h_cpu.k_i8;
        const __half* s = is_v ? h_cpu.v_scale : h_cpu.k_scale;
        return double(c[row * head_dim + d]) * double(__half2float(s[row * (head_dim / Q8_GROUP) + q8_scale_index(d)]));
    }
    const uint8_t* q = is_v ? h_cpu.v_q4 : h_cpu.k_q4;
    const uint8_t* bp = q + row * Q4_ROW_BYTES + (d / 32) * Q4_BLOCK_BYTES;
    uint16_t raw_d = 0;
    std::memcpy(&raw_d, bp, sizeof(uint16_t));
    const double sc = double(__half2float(__ushort_as_half(raw_d)));
    const uint8_t b = bp[2 + (d & 15)];
    return sc * double(q4_code(b, d));
}

struct PoolAlloc {
    KvPlanes cpu{};   // host pointer (or nullptr for VRAM-only)
    KvPlanes dev{};   // device pointer (or UVA device alias for mapped host)
    bool mapped_host = false;
    Format fmt = Format::f16;
    int pages = 0;

    void alloc(Format f, int n_pages, bool host_mapped) {
        fmt = f; pages = n_pages; mapped_host = host_mapped;
        constexpr size_t rows_per_page = kv_heads * page_cells;
        const size_t rows = (size_t)n_pages * rows_per_page;
        auto make_buf = [&](auto*& cpu_p, auto*& dev_p, size_t elems) {
            using T = std::remove_reference_t<decltype(*dev_p)>;
            const size_t bytes = elems * sizeof(T);
            if (host_mapped) {
                ck(cudaHostAlloc(reinterpret_cast<void**>(&cpu_p), bytes, cudaHostAllocMapped), "cudaHostAlloc");
                ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev_p), cpu_p, 0), "cudaHostGetDevicePointer");
            } else {
                cpu_p = nullptr;
                ck(cudaMalloc(reinterpret_cast<void**>(&dev_p), bytes), "cudaMalloc");
            }
        };
        if (f == Format::f16) {
            make_buf(cpu.k_f16, dev.k_f16, rows * head_dim);
            make_buf(cpu.v_f16, dev.v_f16, rows * head_dim);
        } else if (f == Format::i8) {
            make_buf(cpu.k_i8, dev.k_i8, rows * head_dim);
            make_buf(cpu.v_i8, dev.v_i8, rows * head_dim);
            make_buf(cpu.k_scale, dev.k_scale, rows * (head_dim / Q8_GROUP));
            make_buf(cpu.v_scale, dev.v_scale, rows * (head_dim / Q8_GROUP));
        } else if (f == Format::q4) {
            make_buf(cpu.k_q4, dev.k_q4, rows * Q4_ROW_BYTES);
            make_buf(cpu.v_q4, dev.v_q4, rows * Q4_ROW_BYTES);
        } else {
            make_buf(cpu.k_i8, dev.k_i8, rows * head_dim);
            make_buf(cpu.k_scale, dev.k_scale, rows * (head_dim / Q8_GROUP));
            make_buf(cpu.v_q4, dev.v_q4, rows * Q4_ROW_BYTES);
        }
    }

    void free_all() {
        auto rel = [&](auto*& cp, auto*& dp) {
            if (mapped_host) { if (cp) cudaFreeHost(cp); }
            else { if (dp) cudaFree(dp); }
            cp = nullptr; dp = nullptr;
        };
        rel(cpu.k_f16, dev.k_f16); rel(cpu.v_f16, dev.v_f16);
        rel(cpu.k_i8, dev.k_i8);   rel(cpu.v_i8, dev.v_i8);
        rel(cpu.k_scale, dev.k_scale); rel(cpu.v_scale, dev.v_scale);
        rel(cpu.k_q4, dev.k_q4);   rel(cpu.v_q4, dev.v_q4);
    }
    ~PoolAlloc() { free_all(); }
};

void fill_host_kv(const PoolAlloc& host_pool, int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sdist(0.005f, 0.03f);
    const size_t rows = (size_t)host_pool.pages * kv_heads * page_cells;
    const Format f = host_pool.fmt;

    // Fast deterministic fill for large 128K host pools using a 4096-row pattern tile
    // varied per page so every page has distinct content.
    constexpr size_t TILE_ROWS = 512;
    if (f == Format::f16) {
        std::vector<__half> kt(TILE_ROWS * head_dim), vt(TILE_ROWS * head_dim);
        for (size_t i = 0; i < kt.size(); ++i) {
            kt[i] = __float2half_rn(fdist(rng));
            vt[i] = __float2half_rn(fdist(rng));
        }
        for (size_t r = 0; r < rows; ++r) {
            const size_t src = ((r * 131 + 7) % TILE_ROWS) * head_dim;
            std::memcpy(host_pool.cpu.k_f16 + r * head_dim, kt.data() + src, head_dim * sizeof(__half));
            std::memcpy(host_pool.cpu.v_f16 + r * head_dim, vt.data() + src, head_dim * sizeof(__half));
            // Unique fingerprint in element 0 so wrong page mapping is immediately caught
            host_pool.cpu.k_f16[r * head_dim] = __float2half_rn(0.001f * float(int(r % 997) - 498));
        }
    }
    if (f == Format::i8 || f == Format::k8v4) {
        std::vector<int8_t> ct(TILE_ROWS * head_dim);
        std::vector<__half> st(TILE_ROWS * (head_dim / Q8_GROUP));
        for (size_t i = 0; i < ct.size(); ++i) ct[i] = int8_t(int(rng() % 251) - 125);
        for (size_t i = 0; i < st.size(); ++i) st[i] = __float2half_rn(sdist(rng));
        for (size_t r = 0; r < rows; ++r) {
            const size_t tr = (r * 131 + 7) % TILE_ROWS;
            std::memcpy(host_pool.cpu.k_i8 + r * head_dim, ct.data() + tr * head_dim, head_dim);
            std::memcpy(host_pool.cpu.k_scale + r * 4, st.data() + tr * 4, 4 * sizeof(__half));
            host_pool.cpu.k_i8[r * head_dim] = int8_t(int(r % 241) - 120);
            if (f == Format::i8) {
                const size_t tr2 = (r * 73 + 19) % TILE_ROWS;
                std::memcpy(host_pool.cpu.v_i8 + r * head_dim, ct.data() + tr2 * head_dim, head_dim);
                std::memcpy(host_pool.cpu.v_scale + r * 4, st.data() + tr2 * 4, 4 * sizeof(__half));
            }
        }
    }
    if (f == Format::q4 || f == Format::k8v4) {
        std::vector<uint8_t> qt(TILE_ROWS * Q4_ROW_BYTES);
        for (size_t r = 0; r < TILE_ROWS; ++r) {
            for (int b = 0; b < head_dim / 32; ++b) {
                uint8_t* bp = qt.data() + r * Q4_ROW_BYTES + b * Q4_BLOCK_BYTES;
                const uint16_t sc = __half_as_ushort(__float2half_rn(sdist(rng)));
                std::memcpy(bp, &sc, 2);
                for (int k = 0; k < 16; ++k) bp[2 + k] = uint8_t(rng() & 255u);
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            const size_t trv = (r * 97 + 11) % TILE_ROWS;
            std::memcpy(host_pool.cpu.v_q4 + r * Q4_ROW_BYTES, qt.data() + trv * Q4_ROW_BYTES, Q4_ROW_BYTES);
            host_pool.cpu.v_q4[r * Q4_ROW_BYTES + 2] = uint8_t((r * 17) & 255u);
            if (f == Format::q4) {
                const size_t trk = (r * 131 + 7) % TILE_ROWS;
                std::memcpy(host_pool.cpu.k_q4 + r * Q4_ROW_BYTES, qt.data() + trk * Q4_ROW_BYTES, Q4_ROW_BYTES);
                host_pool.cpu.k_q4[r * Q4_ROW_BYTES + 2] = uint8_t((r * 29) & 255u);
            }
        }
    }
}

// =============================================================================
// Test 1: Bit-exact GPU planner parity vs CPU reference `htrc_kv::plan`
// =============================================================================
void test_gpu_planner_parity() {
    std::mt19937 rng(2026);
    int checked = 0;
    const std::vector<int> ns_list = {1, 63, 64, 65, 511, 512, 513, 32768, 262144, 1048576};
    for (int n : ns_list) {
        const int np = page_count(n), nl = leaf_count(n);
        for (int cap : {16, 128, 4096}) {
            const int nslots = std::max(1, std::min(np, cap));
            std::vector<unsigned> masks(nl, 0u);
            std::vector<int32_t> table(np, -1);
            for (int i = 0, s = 0; i < np; ++i)
                if ((rng() & 7) == 0 && s < nslots) table[i] = s++;
            // Open a mix of leaves (both under and over nslots!)
            for (int l = 0; l < nl; ++l)
                if ((rng() % std::max(1, nl / 24)) == 0) masks[l] = 0xffffu;
            if (nl > 0) masks[nl - 1] = 0x1u;

            std::vector<int32_t> cpu_ids(cap + 2, -777), gpu_ids_h(cap + 2, -777);
            std::vector<uint8_t> cpu_hot(nl, 99), gpu_hot_h(nl, 99);
            const Plan cpu_p = plan(n, nslots, cap, masks.data(), table.data(), cpu_ids.data(), cpu_hot.data());
            assert(cpu_p.valid);

            unsigned* d_masks = nullptr;
            int32_t *d_table = nullptr, *d_ids = nullptr, *d_opened = nullptr, *d_open_cnt = nullptr;
            uint8_t* d_hot = nullptr;
            Plan* d_plan = nullptr;
            ck(cudaMalloc(&d_masks, nl * sizeof(unsigned)));
            ck(cudaMalloc(&d_table, np * sizeof(int32_t)));
            ck(cudaMalloc(&d_ids, (cap + 2) * sizeof(int32_t)));
            ck(cudaMalloc(&d_hot, nl * sizeof(uint8_t)));
            ck(cudaMalloc(&d_plan, sizeof(Plan)));
            ck(cudaMalloc(&d_opened, nl * sizeof(int32_t)));
            ck(cudaMalloc(&d_open_cnt, sizeof(int32_t)));

            ck(cudaMemcpy(d_masks, masks.data(), nl * sizeof(unsigned), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(d_table, table.data(), np * sizeof(int32_t), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(d_ids, gpu_ids_h.data(), (cap + 2) * sizeof(int32_t), cudaMemcpyHostToDevice));
            ck(cudaMemset(d_hot, 99, nl));

            ck(launch_kv_leaf_plan(nullptr, n, nslots, cap, d_masks, d_table, d_ids, d_hot, d_plan, d_opened, d_open_cnt, nullptr));
            ck(cudaDeviceSynchronize());

            Plan gpu_p{};
            int open_cnt = -1;
            ck(cudaMemcpy(&gpu_p, d_plan, sizeof(Plan), cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(&open_cnt, d_open_cnt, sizeof(int), cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(gpu_ids_h.data(), d_ids, (cap + 2) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(gpu_hot_h.data(), d_hot, nl * sizeof(uint8_t), cudaMemcpyDeviceToHost));

            assert(gpu_p.valid == cpu_p.valid);
            assert(gpu_p.pages == cpu_p.pages);
            assert(gpu_p.width == cpu_p.width);
            assert(gpu_p.hot_leaves == cpu_p.hot_leaves);
            assert(gpu_p.cold_leaves == cpu_p.cold_leaves);
            assert(open_cnt == cpu_p.hot_leaves + cpu_p.cold_leaves);
            assert(gpu_ids_h == cpu_ids);
            assert(gpu_hot_h == cpu_hot);

            cudaFree(d_masks); cudaFree(d_table); cudaFree(d_ids); cudaFree(d_hot);
            cudaFree(d_plan); cudaFree(d_opened); cudaFree(d_open_cnt);
            ++checked;
        }
    }
    std::printf("PASS GPU planner bit-exact parity vs CPU reference (%d cases including n=1M)\n", checked);
}

// FP64 oracle check for exact_leaf_stream_split partial outputs
void verify_fp64_oracle(
    const PoolAlloc& host_pool, int tokens, const std::vector<unsigned>& masks,
    const std::vector<int>& opened, const std::vector<unsigned long long>& bitmap,
    const std::vector<float>& q, float lam,
    const std::vector<float>& pm, const std::vector<float>& pv, const char* tag) {
    const int n_open = (int)opened.size();
    const int split = (n_open <= 512) ? 4 : 1;
    const int n_tasks = n_open * split;
    const int stride = leaf_cells / split;
    double max_lse = 0.0, max_out = 0.0, err2 = 0.0, ref2 = 0.0;
    int checked_rows = 0;

    // Check first, middle, and last tasks exhaustively across all 16 Q heads
    std::vector<int> sample = {0, n_tasks / 2, n_tasks - 1};
    if (n_tasks > 3) sample.push_back(n_tasks / 4);
    std::sort(sample.begin(), sample.end());
    sample.erase(std::unique(sample.begin(), sample.end()), sample.end());

    for (int task : sample) {
        const int leaf = opened[task / split];
        const int begin = leaf * leaf_cells + (task % split) * stride;
        const int end = std::min(tokens, begin + stride);
        for (int qh = 0; qh < Q_HEADS; ++qh) {
            const int h = qh / G_RATIO;
            double logits[leaf_cells];
            double peak = -std::numeric_limits<double>::infinity();
            for (int t = begin; t < end; ++t) {
                const bool hit = ((bitmap[leaf] >> (t - leaf * leaf_cells)) & 1ull) != 0;
                double x = -std::numeric_limits<double>::infinity();
                if ((masks[leaf] & (1u << qh)) && (hit || lam > 0.f)) {
                    x = 0.0;
                    const int lp = t / page_cells, pt = t % page_cells;
                    for (int d = 0; d < head_dim; ++d)
                        x += double(q[qh * head_dim + d]) * 0.0625 * host_decode_elem(host_pool.cpu, host_pool.fmt, lp, h, pt, d, false);
                    if (!hit) x += std::log(double(lam));
                }
                logits[t - begin] = x;
                peak = std::max(peak, x);
            }
            double acc[head_dim] = {};
            double den = 0.0;
            if (std::isfinite(peak)) {
                for (int t = begin; t < end; ++t) {
                    const double w = std::exp(logits[t - begin] - peak);
                    den += w;
                    const int lp = t / page_cells, pt = t % page_cells;
                    for (int d = 0; d < head_dim; ++d)
                        acc[d] += w * host_decode_elem(host_pool.cpu, host_pool.fmt, lp, h, pt, d, true);
                }
            }
            const float ref_lm = (den > 0.0) ? float(peak + std::log(den)) : -std::numeric_limits<float>::infinity();
            const size_t row = (size_t)task * Q_HEADS + qh;
            const float got_lm = pm[row];
            if (!std::isfinite(ref_lm)) {
                if (!(!std::isfinite(got_lm) && got_lm < 0.f)) {
                    std::fprintf(stderr, "MISMATCH tag=%s fmt=%s task=%d leaf=%d qh=%d begin=%d end=%d peak=%g den=%g ref_lm=%g got_lm=%g\n",
                                 tag, fmt_name(host_pool.fmt), task, leaf, qh, begin, end, peak, den, ref_lm, got_lm);
                    std::exit(4);
                }
                continue;
            }
            ++checked_rows;
            max_lse = std::max(max_lse, std::abs(double(got_lm) - double(ref_lm)));
            for (int d = 0; d < head_dim; ++d) {
                const double rv = acc[d] / den;
                const double gv = double(pv[row * head_dim + d]);
                const double e = gv - rv;
                max_out = std::max(max_out, std::abs(e));
                err2 += e * e;
                ref2 += rv * rv;
            }
        }
    }
    const double rel_l2 = std::sqrt(err2 / std::max(1e-30, ref2));
    if (!(max_lse <= 1e-4 && rel_l2 <= 1e-4 && max_out <= 2e-4 && checked_rows > 0)) {
        std::fprintf(stderr, "FAIL FP64 oracle %s (%s): rows=%d max_lse=%.3e rel_l2=%.3e max_out=%.3e\n",
                     tag, fmt_name(host_pool.fmt), checked_rows, max_lse, rel_l2, max_out);
        std::exit(3);
    }
}

void run_format_suite(Format fmt) {
    // 128K context in pinned UVA host memory (32,768 pages, 2,048 leaves)
    // vs 4,096 resident VRAM slots (16K resident cells -> 8x VRAM compression!).
    constexpr int TOKENS = 131072;
    constexpr int NPAGES = TOKENS / page_cells;   // 32,768
    constexpr int NLEAVES = TOKENS / leaf_cells;  // 2,048
    constexpr int NSLOTS = 4096;                  // 16K resident cells
    constexpr int MAX_OPEN = 128;

    PoolAlloc host_pool, slot_pool;
    host_pool.alloc(fmt, NPAGES, true);
    slot_pool.alloc(fmt, NSLOTS, false);
    fill_host_kv(host_pool, 100 + int(fmt) * 31);

    KvResidencyMap map{};
    map.n_pages = NPAGES;
    map.n_slots = NSLOTS;
    ck(cudaMalloc(&map.page_table, NPAGES * sizeof(int32_t)));
    ck(cudaMalloc(&map.slot_block, NSLOTS * sizeof(int32_t)));
    ck(cudaMalloc(&map.slot_stamp, NSLOTS * sizeof(int32_t)));
    ck(cudaMalloc(&map.slot_ref, NSLOTS * sizeof(int32_t)));
    ck(cudaMalloc(&map.ctl, KV_CTL_INTS * sizeof(int32_t)));
    ck(cudaMalloc(&map.miss_block, NSLOTS * sizeof(int32_t)));
    ck(cudaMalloc(&map.miss_slot, NSLOTS * sizeof(int32_t)));

    // Shared work buffers
    unsigned *d_masks = nullptr;
    int32_t *d_ids = nullptr, *d_opened = nullptr, *d_open_cnt = nullptr, *d_step = nullptr;
    uint8_t *d_hot = nullptr;
    Plan *d_plan = nullptr;
    unsigned long long *d_bitmap = nullptr;
    float *d_q = nullptr, *d_pm = nullptr, *d_pv = nullptr;
    int *d_status = nullptr;

    ck(cudaMalloc(&d_masks, NLEAVES * sizeof(unsigned)));
    ck(cudaMalloc(&d_ids, NSLOTS * sizeof(int32_t)));
    ck(cudaMalloc(&d_opened, NLEAVES * sizeof(int32_t)));
    ck(cudaMalloc(&d_open_cnt, sizeof(int32_t)));
    ck(cudaMalloc(&d_step, 4 * sizeof(int32_t)));
    ck(cudaMalloc(&d_hot, NLEAVES * sizeof(uint8_t)));
    ck(cudaMalloc(&d_plan, sizeof(Plan)));
    ck(cudaMalloc(&d_bitmap, NLEAVES * sizeof(unsigned long long)));
    ck(cudaMalloc(&d_q, Q_HEADS * head_dim * sizeof(float)));
    ck(cudaMalloc(&d_pm, MAX_OPEN * 4 * Q_HEADS * sizeof(float)));
    ck(cudaMalloc(&d_pv, (size_t)MAX_OPEN * 4 * Q_HEADS * head_dim * sizeof(float)));
    ck(cudaMalloc(&d_status, sizeof(int)));

    std::mt19937 rng(777 + int(fmt));
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);
    std::vector<float> q_h(Q_HEADS * head_dim);
    for (auto& x : q_h) x = qdist(rng);
    ck(cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    int32_t step_h[4] = {0, TOKENS, 0, 0};
    ck(cudaMemcpy(d_step, step_h, sizeof(step_h), cudaMemcpyHostToDevice));
    std::vector<unsigned long long> bitmap_h(NLEAVES, ~0ull);
    ck(cudaMemcpy(d_bitmap, bitmap_h.data(), NLEAVES * sizeof(unsigned long long), cudaMemcpyHostToDevice));

    cudaStream_t stream{};
    ck(cudaStreamCreate(&stream));

    auto run_step = [&](const std::vector<int>& leaves, int nslots_override, float lam,
                        bool check_oracle, const char* tag,
                        Plan* plan_out = nullptr, int32_t* ctl_out = nullptr) {
        std::vector<unsigned> masks_h(NLEAVES, 0u);
        for (int l : leaves) masks_h[l] = 0xffffu;
        ck(cudaMemcpyAsync(d_masks, masks_h.data(), NLEAVES * sizeof(unsigned), cudaMemcpyHostToDevice, stream));
        ck(cudaMemsetAsync(d_status, 0, sizeof(int), stream));

        KvResidencyMap m_use = map;
        m_use.n_slots = nslots_override;
        ck(launch_kv_leaf_plan(d_step, TOKENS, nslots_override, nslots_override, d_masks,
                               m_use.page_table, d_ids, d_hot, d_plan, d_opened, d_open_cnt, stream));
        ck(launch_kv_leaf_resolve_and_copy(m_use, slot_pool.dev, host_pool.dev, fmt, d_ids, d_plan, stream));
        const int grid_x = std::min(std::max((int)leaves.size() * 4, 64), 256);
        ck(launch_exact_leaf_stream(fmt, slot_pool.dev, host_pool.dev, m_use.page_table,
                                    NPAGES, nslots_override, d_masks, d_opened, d_open_cnt,
                                    d_q, lam, d_pm, d_pv, d_status, d_step, d_bitmap, grid_x, stream));
        ck(cudaStreamSynchronize(stream));

        int st = 0;
        ck(cudaMemcpy(&st, d_status, sizeof(int), cudaMemcpyHostToDevice == cudaMemcpyHostToDevice ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToHost));
        assert(st == 0);
        Plan p{};
        int32_t ctl_h[KV_CTL_INTS]{};
        ck(cudaMemcpy(&p, d_plan, sizeof(Plan), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(ctl_h, map.ctl, sizeof(ctl_h), cudaMemcpyDeviceToHost));
        if (plan_out) *plan_out = p;
        if (ctl_out) std::memcpy(ctl_out, ctl_h, sizeof(ctl_h));

        if (check_oracle) {
            std::vector<int> sorted_l = leaves;
            std::sort(sorted_l.begin(), sorted_l.end());
            const int n_tasks = (int)sorted_l.size() * ((sorted_l.size() <= 512) ? 4 : 1);
            std::vector<float> pm_h(n_tasks * Q_HEADS), pv_h((size_t)n_tasks * Q_HEADS * head_dim);
            ck(cudaMemcpy(pm_h.data(), d_pm, pm_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(pv_h.data(), d_pv, pv_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
            verify_fp64_oracle(host_pool, TOKENS, masks_h, sorted_l, bitmap_h, q_h, lam, pm_h, pv_h, tag);
        }
    };

    // --- Scenario A: 100% cold miss (8 leaves = 128 pages) ---
    kv_leaf_reset_kernel<<<128, 256, 0, stream>>>(map);
    std::vector<int> leaves8 = {3, 47, 211, 512, 888, 1200, 1777, 2047};
    Plan pA{}; int32_t ctlA[KV_CTL_INTS]{};
    run_step(leaves8, NSLOTS, 0.05f, true, "A_cold8", &pA, ctlA);
    assert(pA.valid && pA.pages == 128 && pA.width == 128 && pA.hot_leaves == 0 && pA.cold_leaves == 8);
    assert(ctlA[2] == 128);

    // --- Scenario B: 0% cold miss (same 8 leaves now 100% resident in VRAM) ---
    Plan pB{}; int32_t ctlB[KV_CTL_INTS]{};
    run_step(leaves8, NSLOTS, 0.05f, true, "B_hot8", &pB, ctlB);
    assert(pB.valid && pB.pages == 128 && pB.width == 128 && pB.hot_leaves == 8 && pB.cold_leaves == 0);
    assert(ctlB[2] == 0);

    // --- Scenario C: CLOCK eviction stress (fill 4096 slots, then stream 64 brand-new cold leaves) ---
    for (int base = 0; base < 256; base += 64) {
        std::vector<int> batch64;
        for (int i = 0; i < 64; ++i) batch64.push_back(base + i);
        run_step(batch64, NSLOTS, 0.0f, false, "fill");
    }
    std::vector<int> cold64;
    for (int i = 0; i < 64; ++i) cold64.push_back(1000 + i * 11);
    Plan pC{}; int32_t ctlC[KV_CTL_INTS]{};
    run_step(cold64, NSLOTS, 0.05f, true, "C_evict64", &pC, ctlC);
    assert(pC.valid && pC.pages == 1024 && pC.width == 1024 && ctlC[2] == 1024);

    // Verify page_table <-> slot_block bijection invariant after CLOCK eviction!
    std::vector<int32_t> pt_h(NPAGES), sb_h(NSLOTS);
    ck(cudaMemcpy(pt_h.data(), map.page_table, NPAGES * sizeof(int32_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(sb_h.data(), map.slot_block, NSLOTS * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int resident_cnt = 0;
    for (int b = 0; b < NPAGES; ++b) {
        if (pt_h[b] >= 0) {
            assert(pt_h[b] < NSLOTS && sb_h[pt_h[b]] == b);
            ++resident_cnt;
        } else {
            assert(pt_h[b] == -1);
        }
    }
    int slot_cnt = 0;
    for (int s = 0; s < NSLOTS; ++s) if (sb_h[s] >= 0) { assert(pt_h[sb_h[s]] == s); ++slot_cnt; }
    assert(resident_cnt == slot_cnt && resident_cnt == NSLOTS);

    // --- Scenario D: Overflow zero-eviction guard + direct UVA host fallback ---
    // Use tiny 128-slot pool (8 leaves), pre-warm 8 leaves, then request 16 leaves (256 pages > 128 slots)!
    kv_leaf_reset_kernel<<<128, 256, 0, stream>>>(map);
    run_step(leaves8, 128, 0.0f, false, "prewarm8");
    std::vector<int32_t> pt_before(NPAGES);
    ck(cudaMemcpy(pt_before.data(), map.page_table, NPAGES * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<int> leaves16 = leaves8;
    for (int extra : {10, 99, 300, 600, 950, 1400, 1800, 2000}) leaves16.push_back(extra);
    Plan pD{}; int32_t ctlD[KV_CTL_INTS]{};
    run_step(leaves16, 128, 0.05f, true, "D_overflow_uva_fallback", &pD, ctlD);
    std::vector<int32_t> pt_after(NPAGES);
    ck(cudaMemcpy(pt_after.data(), map.page_table, NPAGES * sizeof(int32_t), cudaMemcpyDeviceToHost));
    assert(pD.valid && pD.pages == 256 && pD.width == 0 && pD.hot_leaves == 8 && pD.cold_leaves == 8);
    assert(ctlD[2] == 0 && ctlD[3] >= 1);       // ZERO pages copied, overflow recorded
    assert(pt_before == pt_after);              // ZERO evictions — page_table bit-identical!

    // --- Scenario E: CUDA Graph Capture verification ---
    kv_leaf_reset_kernel<<<128, 256, 0, stream>>>(map);
    std::vector<unsigned> masks_g(NLEAVES, 0u);
    for (int l : leaves8) masks_g[l] = 0xffffu;
    ck(cudaMemcpyAsync(d_masks, masks_g.data(), NLEAVES * sizeof(unsigned), cudaMemcpyHostToDevice, stream));
    ck(cudaMemsetAsync(d_status, 0, sizeof(int), stream));
    ck(cudaStreamSynchronize(stream));

    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "beginCapture");
    ck(launch_kv_leaf_plan(d_step, TOKENS, NSLOTS, NSLOTS, d_masks, map.page_table, d_ids, d_hot, d_plan, d_opened, d_open_cnt, stream));
    ck(launch_kv_leaf_resolve_and_copy(map, slot_pool.dev, host_pool.dev, fmt, d_ids, d_plan, stream));
    ck(launch_exact_leaf_stream(fmt, slot_pool.dev, host_pool.dev, map.page_table, NPAGES, NSLOTS,
                                d_masks, d_opened, d_open_cnt, d_q, 0.05f, d_pm, d_pv, d_status, d_step, d_bitmap, 64, stream));
    ck(cudaStreamEndCapture(stream, &graph), "endCapture");
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
    // Replay 1 (100% cold -> streams 128 pages), Replay 2 (100% hot -> 0 misses)
    ck(cudaGraphLaunch(exec, stream));
    ck(cudaStreamSynchronize(stream));
    int32_t ctlG1[KV_CTL_INTS]{}, ctlG2[KV_CTL_INTS]{};
    ck(cudaMemcpy(ctlG1, map.ctl, sizeof(ctlG1), cudaMemcpyDeviceToHost));
    ck(cudaGraphLaunch(exec, stream));
    ck(cudaStreamSynchronize(stream));
    ck(cudaMemcpy(ctlG2, map.ctl, sizeof(ctlG2), cudaMemcpyDeviceToHost));
    assert(ctlG1[2] == 128 && ctlG2[2] == 0);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);

    // --- Benchmarks (RTX 5070 Ti timing breakdown) ---
    cudaEvent_t e0{}, e1{}, e2{}, e3{}, e4{};
    for (auto* e : {&e0, &e1, &e2, &e3, &e4}) ck(cudaEventCreate(e));

    auto bench_regime = [&](const char* label, int n_open, int cold_leaves, bool force_uva_overflow) {
        std::vector<int> chosen;
        for (int i = 0; i < n_open; ++i) chosen.push_back((i * 19 + 5) % NLEAVES);
        std::vector<unsigned> masks_h(NLEAVES, 0u);
        for (int l : chosen) masks_h[l] = 0xffffu;
        ck(cudaMemcpy(d_masks, masks_h.data(), NLEAVES * sizeof(unsigned), cudaMemcpyHostToDevice));
        ck(cudaMemset(d_status, 0, sizeof(int)));

        // Pre-warm the (n_open - cold_leaves) hot leaves in VRAM!
        const int nslots_use = force_uva_overflow ? std::max(16, (n_open - cold_leaves) * 16) : NSLOTS;
        KvResidencyMap m_use = map;
        m_use.n_slots = nslots_use;

        std::vector<double> t_plan, t_res, t_copy, t_attn, t_tot;
        const int reps = 15;
        for (int r = -3; r < reps; ++r) {
            // Reset & seed exact hot/cold state outside timed interval
            kv_leaf_reset_kernel<<<128, 256, 0, stream>>>(map);
            if (n_open - cold_leaves > 0) {
                std::vector<unsigned> warm_m(NLEAVES, 0u);
                for (int i = 0; i < n_open - cold_leaves; ++i) warm_m[chosen[i]] = 0xffffu;
                ck(cudaMemcpyAsync(d_masks, warm_m.data(), NLEAVES * sizeof(unsigned), cudaMemcpyHostToDevice, stream));
                ck(launch_kv_leaf_plan(d_step, TOKENS, nslots_use, nslots_use, d_masks, m_use.page_table, d_ids, d_hot, d_plan, d_opened, d_open_cnt, stream));
                ck(launch_kv_leaf_resolve_and_copy(m_use, slot_pool.dev, host_pool.dev, fmt, d_ids, d_plan, stream));
                ck(cudaMemcpyAsync(d_masks, masks_h.data(), NLEAVES * sizeof(unsigned), cudaMemcpyHostToDevice, stream));
            }
            ck(cudaStreamSynchronize(stream));

            const int grid_x = std::min(std::max(n_open * 4, 64), 256);
            ck(cudaEventRecord(e0, stream));
            ck(launch_kv_leaf_plan(d_step, TOKENS, nslots_use, nslots_use, d_masks, m_use.page_table, d_ids, d_hot, d_plan, d_opened, d_open_cnt, stream));
            ck(cudaEventRecord(e1, stream));
            kv_leaf_resolve_kernel<<<1, detail::RT, 0, stream>>>(m_use, d_ids, d_plan);
            ck(cudaEventRecord(e2, stream));
            kv_leaf_copy_kernel<<<96, 128, 0, stream>>>(m_use, make_copy_runs(slot_pool.dev, host_pool.dev, fmt));
            ck(cudaEventRecord(e3, stream));
            ck(launch_exact_leaf_stream(fmt, slot_pool.dev, host_pool.dev, m_use.page_table, NPAGES, nslots_use,
                                        d_masks, d_opened, d_open_cnt, d_q, 0.05f, d_pm, d_pv, d_status, d_step, d_bitmap, grid_x, stream));
            ck(cudaEventRecord(e4, stream));
            ck(cudaEventSynchronize(e4));

            if (r >= 0) {
                float a = 0, b = 0, c = 0, d = 0, tot = 0;
                ck(cudaEventElapsedTime(&a, e0, e1));
                ck(cudaEventElapsedTime(&b, e1, e2));
                ck(cudaEventElapsedTime(&c, e2, e3));
                ck(cudaEventElapsedTime(&d, e3, e4));
                ck(cudaEventElapsedTime(&tot, e0, e4));
                t_plan.push_back(a * 1000.0);
                t_res.push_back(b * 1000.0);
                t_copy.push_back(c * 1000.0);
                t_attn.push_back(d * 1000.0);
                t_tot.push_back(tot * 1000.0);
            }
        }
        auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        const double mp = med(t_plan), mr = med(t_res), mc = med(t_copy), ma = med(t_attn), mt = med(t_tot);
        const double pcie_bytes = force_uva_overflow ? 0.0 : double(cold_leaves) * 16.0 * double(bytes_per_page(fmt));
        const double gbps = (pcie_bytes > 0.0 && mc > 0.0) ? (pcie_bytes / (mc * 1e3)) : 0.0;
        std::printf("FMT=%-4s %-22s open=%2d cold=%2d | plan=%6.2fus res=%6.2fus copy=%7.2fus (%5.1f GB/s) attn=%7.2fus | total=%7.2fus\n",
                    fmt_name(fmt), label, n_open, cold_leaves, mp, mr, mc, gbps, ma, mt);
    };

    std::printf("--- Format %s (%d B/page, 128K host UVA -> 16K VRAM pool): ALL PARITY & GRAPH GATES PASS ---\n",
                fmt_name(fmt), bytes_per_page(fmt));
    bench_regime("8L_0pct_cold(VRAM)", 8, 0, false);
    bench_regime("8L_25pct_cold(2L)", 8, 2, false);
    bench_regime("8L_100pct_cold(8L)", 8, 8, false);
    bench_regime("32L_25pct_cold(8L)", 32, 8, false);
    bench_regime("32L_100pct_cold(32L)", 32, 32, false);
    bench_regime("64L_100pct_cold(64L)", 64, 64, false);
    bench_regime("16L_overflow_directUVA", 16, 8, true);

    for (auto* e : {&e0, &e1, &e2, &e3, &e4}) cudaEventDestroy(*e);
    cudaStreamDestroy(stream);
    cudaFree(map.page_table); cudaFree(map.slot_block); cudaFree(map.slot_stamp);
    cudaFree(map.slot_ref); cudaFree(map.ctl); cudaFree(map.miss_block); cudaFree(map.miss_slot);
    cudaFree(d_masks); cudaFree(d_ids); cudaFree(d_opened); cudaFree(d_open_cnt);
    cudaFree(d_step); cudaFree(d_hot); cudaFree(d_plan); cudaFree(d_bitmap);
    cudaFree(d_q); cudaFree(d_pm); cudaFree(d_pv); cudaFree(d_status);
}

}  // namespace
}  // namespace htrc_kv

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop{};
    htrc_kv::ck(cudaGetDeviceProperties(&prop, 0), "getProps");
    std::printf("GPU %s cc=%d.%d SM=%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    htrc_kv::test_gpu_planner_parity();
    for (htrc_kv::Format f : {htrc_kv::Format::f16, htrc_kv::Format::i8, htrc_kv::Format::q4, htrc_kv::Format::k8v4})
        htrc_kv::run_format_suite(f);
    std::puts("PASS: all GPU planner, CLOCK eviction, zero-eviction overflow UVA fallback, CUDA Graph, and FP64 oracle gates");
    return 0;
}
