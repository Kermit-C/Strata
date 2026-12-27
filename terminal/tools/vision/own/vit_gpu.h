// tools/vision/own/vit_gpu.h - the Qwen vision tower on one GPU, CUDA and HIP from one source (own-stack phase 3).
//
// The same maths as VitRef (vit_ref.h), the same geometry (vit_geometry.h): weights stay on the device as BF16 or F16 (as the file stores
// them; F32 matrices become BF16, Q8_0 becomes F16), the activations are float32, each matrix product is a cuBLAS / hipBLAS GemmEx with a
// 16-bit input cast from the float32 activations and float32 accumulation (what ggml's CUDA backend does for the same weights), and the
// attention is a tiled online-softmax kernel in float32 (head size 72 does not fit the vendor flash kernels, and a materialised score
// matrix would cost 1 GB at 4,096 tokens).  Built only with STRATA_VIT_CUDA or STRATA_VIT_HIP; without either the functions say so.
#pragma once

#include "gguf_lite.h"
#include "image_prep.h"
#include "vit_geometry.h"

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace strata_vit {

// Feature flag helper:
//   1. Explicit env var `name` always wins (0 -> off, non-zero -> on).
//   2. Explicit STRATA_VISION_FAST wins (0 -> off, non-zero -> `fast_default`).
//   3. STRATA_AUTO_OPT=0 or STRATA_DEFAULTS=026 disables auto defaults (returns false).
//   4. Otherwise returns `auto_default` (caller sets per-SM CUDA default, false on other backends).
inline bool vit_env_flag(const char* name, bool fast_default, bool auto_default = false) {
    if (name) {
        const char* val = std::getenv(name);
        if (val && val[0] != '\0') return std::atoi(val) != 0;
    }
    const char* fast = std::getenv("STRATA_VISION_FAST");
    if (fast && fast[0] != '\0') return std::atoi(fast) != 0 ? fast_default : false;
    if (const char* ao = std::getenv("STRATA_AUTO_OPT"); ao && ao[0] != '\0' && (ao[0] == '0' || ao[0] == 'f' || ao[0] == 'F' || ao[0] == 'n' || ao[0] == 'N'))
        return false;
    if (const char* d026 = std::getenv("STRATA_DEFAULTS"); d026 && d026[0] == '0' && d026[1] == '2' && d026[2] == '6' && d026[3] == '\0')
        return false;
    return auto_default;
}

struct VitGpuImpl;

struct BatchU8Item {
    const ImageU8* src = nullptr;
    int min_tokens = 0;
    int max_tokens = 0;
    VitResizeMode mode = VitResizeMode::Pad;
};

struct BatchOutItem {
    std::vector<float> rows;
    int nx = 0;
    int ny = 0;
};

// This tower is the picture reader on every GPU (own-stack step 6, 0.2.16): the rules that kept llama.cpp's mtmd reader on Pascal 6.1 / 6.2 (GTX 10, P40) and on
// Windows HIP cards other than gfx1151 are gone with mtmd itself (owner 11-11: our own code the default where its accuracy gates pass, even where it is slower).
// AMD gfx1151 (Strix Halo, Radeon 8060S; owner 11-11: "For Strix - use our reader, even if its a bit slower ... Our priority is to
// get off ggml and llama.cpp").  The ROCm package's rocBLAS has tuned gfx1151 kernels for 16-bit results only (BF16 / F16 -> F32 is fallback-only), so on
// gfx1151 the tower asks for F16 results with float32 accumulation (vit_gpu.cu, VitGpu::load): 0.54-0.91 of mtmd-HIP's time on Strix, rule 1 and 2 pass on
// 18 pictures with both models (RESULTS-OWN-3V.md PART F2/F3; with float32 results it was 1.7 to 3.1).  The fused attention (STRATA_VIT_FA, k_attn_fa_gfx11) is on by
// default there as well (PART F8); STRATA_VIT_FA=0 turns it off.
// `gfx` is the device's arch name (hipDeviceProp_t::gcnArchName, possibly with feature suffixes such as ":xnack-").
inline bool vit_gpu_is_gfx1151(const std::string& gfx) { return gfx.rfind("gfx1151", 0) == 0 && (gfx.size() == 7 || gfx[7] == ':'); }
// The largest attention head size the GPU attention kernels handle (the Qwen3.8 and Qwen3.6 towers have 72).  A reader file with a larger one is a start error
// of the GPU reader (the server then starts the CPU reader, which has no such limit).
constexpr int kVitGpuMaxHeadDim = 96;
// Starting the GPU context on a GPU that shares the system RAM (DGX Spark GB10, cudaDevAttrIntegrated): a new CUDA context needs physically contiguous memory
// (blocks of 2 MiB and up); when the kernel has almost none free, cudaSetDevice fails with "out of memory" although tens of GiB are free, and the same call 1 to 5 s
// later succeeds (the kernel compacts memory in between; RESULTS-SPARK.md, 11-11: a probe context failed at 5 of 6 starts, every retry within 5 s succeeded).
// So VitGpu::load tries again, up to kVitCtxRetries times, kVitCtxWaitMs apart, and only for that error, on an integrated GPU, in a Linux CUDA build (an AMD APU under
// HIP and a Mac report "integrated" too; they are not this case).  After the last retry it fails as before and the reader falls back as before.  Pure function so the test needs no GPU.
// 12 (gate 11-11: 4 counted starts needed 5, 5, 5 and 6 retries = 5.4 to 6.8 s, about 1.1 to 1.2 s per retry, the 1 s pause plus the failed attempt; 8 left 2 retries of margin).  Worst case, when the
// context never comes: 12 retries, about 13 to 14.5 s of waiting, then the reader fails as before.
constexpr int kVitCtxRetries = 12;
constexpr int kVitCtxWaitMs = 1000;
inline bool vit_gpu_retry_context(bool linux_cuda_build, bool integrated_gpu, bool out_of_memory, int retries_done) {
    return linux_cuda_build && integrated_gpu && out_of_memory && retries_done >= 0 && retries_done < kVitCtxRetries;
}

class VitGpu {
public:
    VitGpu();
    ~VitGpu();
    VitGpu(const VitGpu&) = delete;
    VitGpu& operator=(const VitGpu&) = delete;

    // True when this build has a GPU backend and a device to run it on; `why` says what is missing.
    static bool available(std::string& why);

    // The first device's architecture name: HIP its gcnArchName ("gfx1201:sramecc-:xnack-"), CUDA "sm_<major><minor>", "" on SYCL and Metal or when it cannot
    // be read.  strata-vision-hip checks it against the architectures it was built for before any kernel runs.
    static std::string arch_name();

    // Uploads the weights to `device` and sizes the work buffers for pictures of up to `max_patches` patches (grown by encode when a picture
    // needs more).  `g` must be supported().
    bool load(const Gguf& gg, const VitGeometry& g, int device, int max_patches, std::string& err);

    // Same contract as VitRef::encode.
    bool encode(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err);

    // Encodes directly from raw RGB8 (GPU-side Pillow-exact bicubic resize + normalize + 2x2 patchify when gpu_prep_enabled(),
    // falling back to CPU resize/normalize + encode otherwise).
    bool encode_u8(const ImageU8& src, int min_tokens, int max_tokens, VitResizeMode mode,
                   std::vector<float>& rows, int& nx, int& ny, std::string& err);

    // True when GPU-side preprocessing (STRATA_VIT_GPU_PREP / STRATA_VISION_FAST) is active on this backend.
    bool gpu_prep_enabled() const;

    // True when true varlen multi-image batching (STRATA_VIT_BATCH / STRATA_VISION_FAST) is active on this backend.
    bool batch_enabled() const;

    // Encodes multiple raw RGB8 images, packing them into varlen micro-batches when batch_enabled() is true
    // (or falling back to single-image encode_u8 per item otherwise).
    bool encode_u8_batch(const std::vector<BatchU8Item>& items, std::vector<BatchOutItem>& outs, std::string& err);

    // Bytes of device memory held now (weights + work buffers).
    size_t device_bytes() const;

private:
    std::unique_ptr<VitGpuImpl> impl_;
};

}  // namespace strata_vit
