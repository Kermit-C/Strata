// include/strata/kernels/resink_evict.hpp - Runtime state for opt-in ReSink seam regeneration
// and QSA 4-token block eviction sentinels.
//
// Default path invariant: unless opted in at process startup (`STRATA_RESINK_EVICT=1`, `STRATA_EVICT_MODE!=0`,
// or `STRATA_RESINK!=0`), `resink_pos0_at()` is -1 and `qsa_sentinels_active()` is permanently false
// (single relaxed atomic/static bool read, zero GPU kernel launches, 100% bit-identical to stock Strata,
// and captured decode CUDA graphs never diverge from live sentinel state).
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

// Stored in `idx_pooled[block * idx_dim + 0]` (normal RMSNorm+RoPE entries lie in [-10, +10]).
// Magnitude 30000 stays strictly finite inside IEEE-754 FP16 (max 65504) so FP16 Tensor-Core QSA scorers
// never produce +-Inf or Inf*0 = NaN before the sentinel epilogue runs.
inline constexpr float kQsaPooledEvictedSentinel = -30000.0f;
inline constexpr float kQsaPooledSinkSentinel    =  30000.0f;
inline constexpr float kQsaPooledSentinelThr     =  20000.0f;
inline constexpr float kQsaEvictedScore          = -1.0e30f;
inline constexpr float kQsaSinkBonusScore        =  1.0e8f;

inline bool resink_evict_startup_enabled() {
    static const bool enabled = [] {
        auto nonzero = [](const char* name) {
            const char* e = std::getenv(name);
            return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
        };
        return nonzero("STRATA_RESINK_EVICT") || nonzero("STRATA_EVICT_MODE") || nonzero("STRATA_RESINK");
    }();
    return enabled;
}

inline bool qsa_sentinels_active() {
    return resink_evict_startup_enabled();
}

inline std::atomic<int64_t>& resink_pos0_slot() {
    static std::atomic<int64_t> pos{-1};
    return pos;
}

inline int64_t resink_pos0_at() {
    return resink_pos0_slot().load(std::memory_order_acquire);
}

inline void set_resink_pos0_at(int64_t pos) {
    resink_pos0_slot().store(pos, std::memory_order_release);
}

struct ResinkPos0Scope {
    explicit ResinkPos0Scope(int64_t pos) { set_resink_pos0_at(pos); }
    ~ResinkPos0Scope() { set_resink_pos0_at(-1); }
    ResinkPos0Scope(const ResinkPos0Scope&) = delete;
    ResinkPos0Scope& operator=(const ResinkPos0Scope&) = delete;
};

}  // namespace strata::kernels
