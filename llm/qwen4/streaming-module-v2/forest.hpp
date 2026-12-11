// Experimental L64 V2 derivative of archived resident V1; V1 sources unchanged.
// First-order tilted HTRC attention, CUDA research API (Qwen4 16Q/2KV/D256).
// All pointers are device pointers; caller owns their lifetime and native page
// residency. No CUDA graph capture, no runtime replacement, no implicit KV copy.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include "stream_pages_v2.hpp"

namespace htrc_attn {
constexpr int D=256,H=2,Q=16,G=8,L=64,F=4,MAX_LEVELS=16;

struct Pages {
    // Strata FP16 layout [physical page][KV head][page cell][D].
    const __half* k=nullptr;
    const __half* v=nullptr;
    const int32_t* table=nullptr;  // logical page -> physical page, -1 not resident
    int page_size=4,logical_pages=0,physical_pages=0;
};

// Persistent summaries do not own the raw K/V cache. Each append supplies only
// newly closed complete leaves (including the previously incomplete leaf if it
// now closes). Source is token-major [leaf_count*64,2,256] cache-precision FP16.
// Call truncate before replacing a speculative suffix. Never change anchors
// during a trajectory. One owner/device/stream; no concurrent calls.
class Forest {
public:
    Forest()=default;
    ~Forest();
    Forest(const Forest&)=delete;
    Forest& operator=(const Forest&)=delete;
    cudaError_t init(int capacity,int batch_leaves,size_t max_bytes,
                     const float* scaled_anchors,cudaStream_t stream);
    cudaError_t append(const __half* k,const __half* v,int first_leaf,int leaf_count);
    cudaError_t truncate(int accepted_tokens);
    // Native q is unscaled [16,256]. IDs are sorted, unique, causal token IDs.
    // lam=0 exactly native sparse attention. lam>0 applies a weight to the
    // unselected complement; accepted nodes represent only disjoint far tokens.
    // rho is a heuristic, not a certified approximation error bound.
    cudaError_t plan(const float* q,const int32_t* selected,int nselected,
                     int tokens,float lam,float rho,bool force_exact=false);
    // Device bitmask per logical 64-cell leaf; bit j means query head j needs
    // exact KV. Caller can copy this plan to schedule native page residency.
    const unsigned* exact_masks() const { return masks_; }
    int planned_leaves() const { return planned_?(tokens_+L-1)/L:0; }
    // Read at most batch_leaves from caller's native page pools; ranges MUST
    // cover the planned logical leaves once, in order. No read of an absent
    // page if the plan needs no cell there; missing required pages fail closed.
    cudaError_t exact(const Pages& p,int first_leaf,int leaf_count);
    // Synchronizes this research stream, checks device status and coverage;
    // output is valid only on success. Before a new plan call finish or cancel.
    cudaError_t finish(float* output);
    cudaError_t cancel();
    // Graph-safe evaluation of a prepared FP16 history. step[1] is the
    // causal token count and step[3] the selected-ID count, both device-side.
    // Allocate batch for every leaf before capture. No host waits or copies.
    // One owner, no concurrent replays, and no growth of completed summaries
    // inside this graph. Nonzero device status leaves output unpublished.
    cudaError_t enqueue_graph(const Pages&,const float* q,const int32_t* ids,
                              const int32_t* step,float lambda,float rho,bool force,
                              float* output,int* device_status,int* live_position=nullptr);
    // live_position is an owned device int, zero before the first replay.
    // Consecutive one-token steps only. Reuse requires a fresh KV trajectory
    // and a reset of live_position on the same stream before any replay.
    // V2: plan emits a device demand descriptor; evaluate reads the same
    // authoritative tiers after the engine's optional demand resolver.
    cudaError_t plan_stream(const htrc_stream_v2::Pages&,const float*,const int32_t*,
                           const int32_t*,float,float,bool,int*,int*,htrc_stream_v2::Demand&);
    cudaError_t evaluate_stream(float*);
    size_t state_bytes() const { return bytes_; }
    int closed_leaves() const { return closed_; }
private:
    void release();
    cudaError_t clear_status();
    cudaError_t checked();
    cudaError_t outside_graph() const;
    cudaStream_t stream_=nullptr;
    float *a_=nullptr,*g_=nullptr,*u_=nullptr,*z_=nullptr,*r_=nullptr;
    float *mass_=nullptr,*value_=nullptr,*pm_=nullptr,*pv_=nullptr;
    unsigned* masks_=nullptr;
    int* status_=nullptr;
    int offsets_[MAX_LEVELS]={},sizes_[MAX_LEVELS]={};
    int capacity_=0,batch_=0,levels_=0,total_=0,closed_=0;
    int tokens_=0,cursor_=0,ns_=0;
    const float* query_=nullptr;
    const int32_t* ids_=nullptr;
    float lam_=0;
    size_t bytes_=0;
    bool ready_=false,planned_=false;
    // Host recording state only; captured graph replays do not mutate it.
    bool stream_pending_=false;
    htrc_stream_v2::Pages stream_pages_{};
    const float* stream_q_=nullptr;
    const int32_t *stream_ids_=nullptr,*stream_step_=nullptr;
    int *stream_status_=nullptr,*stream_live_=nullptr;
    float stream_lambda_=0;
};
} // namespace htrc_attn
