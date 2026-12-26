// tools/vision/own/test_image_prep.cpp - own_prep_check: our picture preparation against mtmd's, bit for bit.
//
//   strata-vision-own-prep-check <mmproj.gguf> <oracle dir> <min_tokens> <max_tokens> <image> [<image> ...]
// The oracle files come from strata-vision-prep-oracle (oracle_prep.cpp) run with the same limits.  For every image: our decode, smart_resize,
// bicubic resize with padding and normalisation must reproduce mtmd's float buffer exactly (same size, every value equal).
// Without images it only runs the self-checks of smart_resize.
#include "image_prep.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata_vit;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static std::string base_name(const std::string& p) {
    const size_t s = p.find_last_of("/\\");
    return s == std::string::npos ? p : p.substr(s + 1);
}

static void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

static VitGeometry make_qwen_test_geo() {
    VitGeometry g;
    g.patch = 16;
    g.merge = 2;
    g.min_tokens = 8;
    g.max_tokens = 4096;
    for (int c = 0; c < 3; ++c) {
        g.mean[c] = 0.5f;
        g.stdv[c] = 0.5f;
    }
    return g;
}

static ImageU8 solid_image(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    ImageU8 img;
    img.w = w;
    img.h = h;
    img.rgb.resize((size_t) w * h * 3);
    for (size_t i = 0; i < (size_t) w * h; ++i) {
        img.rgb[i * 3 + 0] = r;
        img.rgb[i * 3 + 1] = g;
        img.rgb[i * 3 + 2] = b;
    }
    return img;
}

int main(int argc, char** argv) {
    // --- smart_resize self-checks (the 32-aligned sides and the pixel bounds) ---
    {
        const int align = 32, mn = 8 * 1024, mx = 4096 * 1024;
        for (int w : {1, 2, 31, 33, 64, 100, 640, 800, 1000, 1024, 3000, 4000, 8000, 20000})
            for (int h : {1, 3, 32, 45, 90, 400, 450, 517, 1024, 3000, 8000}) {
                const Size2 s = smart_resize(w, h, align, mn, mx);
                CHECK(s.w >= align && s.h >= align && s.w % align == 0 && s.h % align == 0);
                CHECK((long long) s.w * s.h <= (long long) mx + 2LL * align * (s.w + s.h));   // the floor of each side can only shrink it
                if ((long long) w * h * 4 >= mn && (long long) w * h <= mx / 2) CHECK((long long) s.w * s.h >= mn / 2);
            }
        CHECK(smart_resize(640, 400, 32, 8192, 4194304) == (Size2{640, 416}));
        CHECK(smart_resize(1024, 1024, 32, 8192, 4194304) == (Size2{1024, 1024}));
        CHECK(smart_resize(64, 48, 32, 8192, 4194304).w * smart_resize(64, 48, 32, 8192, 4194304).h >= 8192);
        CHECK(smart_resize(0, 5, 32, 8192, 4194304) == (Size2{0, 0}));
    }
    // --- STRATA_VIT_RESIZE self-checks (default pad vs opt-in stretch/bicubic/direct) ---
    {
        const char* prev_env = std::getenv("STRATA_VIT_RESIZE");
        const std::string saved_env = prev_env ? prev_env : "";
        const bool had_env = prev_env != nullptr;

        const VitGeometry g = make_qwen_test_geo();
        std::string err, warn;

        // Unset / empty / "pad" -> Pad, no warning
        set_env_var("STRATA_VIT_RESIZE", nullptr);
        CHECK(vit_resize_mode(&warn) == VitResizeMode::Pad && warn.empty());
        set_env_var("STRATA_VIT_RESIZE", "  ");
        CHECK(vit_resize_mode(&warn) == VitResizeMode::Pad && warn.empty());
        set_env_var("STRATA_VIT_RESIZE", "PAD");
        CHECK(vit_resize_mode(&warn) == VitResizeMode::Pad && warn.empty());

        // "stretch" / "bicubic" / "direct" (case-insensitive, trimmed) -> Stretch, no warning
        for (const char* v : {"stretch", "STRETCH", " bicubic ", "Direct"}) {
            set_env_var("STRATA_VIT_RESIZE", v);
            warn.clear();
            CHECK(vit_resize_mode(&warn) == VitResizeMode::Stretch && warn.empty());
        }

        // Unknown value -> fallback to Pad + diagnostic warning
        set_env_var("STRATA_VIT_RESIZE", "nearest");
        warn.clear();
        CHECK(vit_resize_mode(&warn) == VitResizeMode::Pad && !warn.empty());

        // Non-32-aligned 1280x720 -> 1280x736 and 1000x504 -> 992x512:
        // Pad produces black top/bottom bars; Stretch fills the entire canvas with no black bars.
        for (const Size2 dim : {Size2{1280, 720}, Size2{1000, 504}}) {
            const ImageU8 white = solid_image(dim.w, dim.h, 255, 255, 255);
            ImageU8 r_pad, r_stretch;
            PreparedImage p_pad, p_stretch;

            set_env_var("STRATA_VIT_RESIZE", nullptr);
            CHECK(prepare_image(white, g, 0, 1024, p_pad, err, &r_pad));
            set_env_var("STRATA_VIT_RESIZE", "stretch");
            CHECK(prepare_image(white, g, 0, 1024, p_stretch, err, &r_stretch));

            CHECK(p_pad.w == p_stretch.w && p_pad.h == p_stretch.h);
            CHECK(r_pad.rgb[0] == 0 && r_pad.rgb[1] == 0 && r_pad.rgb[2] == 0);
            const size_t last = ((size_t) r_pad.w * r_pad.h - 1) * 3;
            CHECK(r_pad.rgb[last] == 0 && r_pad.rgb[last + 1] == 0 && r_pad.rgb[last + 2] == 0);
            CHECK(r_stretch.rgb[0] == 255 && r_stretch.rgb[1] == 255 && r_stretch.rgb[2] == 255);
            CHECK(r_stretch.rgb[last] == 255 && r_stretch.rgb[last + 1] == 255 && r_stretch.rgb[last + 2] == 255);
        }

        // Already 32-aligned 1248x800 within max_tokens=1024: byte-identical in both modes
        {
            ImageU8 grad;
            grad.w = 1248;
            grad.h = 800;
            grad.rgb.resize((size_t) grad.w * grad.h * 3);
            for (size_t i = 0; i < grad.rgb.size(); ++i) grad.rgb[i] = (uint8_t) ((i * 37) & 0xFF);
            ImageU8 r_pad, r_stretch;
            PreparedImage p_pad, p_stretch;
            set_env_var("STRATA_VIT_RESIZE", nullptr);
            CHECK(prepare_image(grad, g, 0, 1024, p_pad, err, &r_pad));
            set_env_var("STRATA_VIT_RESIZE", "stretch");
            CHECK(prepare_image(grad, g, 0, 1024, p_stretch, err, &r_stretch));
            CHECK(p_pad.w == 1248 && p_pad.h == 800);
            CHECK(r_pad.rgb == r_stretch.rgb);
            CHECK(p_pad.chw == p_stretch.chw);
        }

        if (had_env) set_env_var("STRATA_VIT_RESIZE", saved_env.c_str());
        else set_env_var("STRATA_VIT_RESIZE", nullptr);
    }
    if (argc < 6) {
        std::printf(g_fail ? "own_prep_check: %d FAILED\n" : "own_prep_check: self-checks ok\n", g_fail);
        return g_fail ? 1 : 0;
    }

    const std::string mmproj = argv[1], dir = argv[2];
    const int min_t = std::atoi(argv[3]), max_t = std::atoi(argv[4]);
    Gguf gg;
    std::string err;
    VitGeometry geo;
    if (!gg.open(mmproj, err) || !vit_geometry_from_gguf(gg, geo, err)) { std::printf("FAIL %s: %s\n", mmproj.c_str(), err.c_str()); return 1; }

    int same = 0, total = 0;
    for (int a = 5; a < argc; ++a) {
        const std::string img = argv[a];
        ++total;
        ImageU8 src, resized;
        PreparedImage prep;
        if (!image_load_file(img, src, err) || !prepare_image(src, geo, min_t, max_t, prep, err, &resized)) {
            std::printf("FAIL %s: %s\n", img.c_str(), err.c_str());
            ++g_fail;
            continue;
        }
        const std::string path = dir + "/" + base_name(img) + "." + std::to_string(min_t) + "." + std::to_string(max_t) + ".prep";
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { std::printf("FAIL %s: no oracle file %s\n", img.c_str(), path.c_str()); ++g_fail; continue; }
        int32_t hdr[2] = {0, 0};
        if (std::fread(hdr, sizeof hdr, 1, f) != 1) { std::printf("FAIL %s: oracle header\n", img.c_str()); ++g_fail; std::fclose(f); continue; }
        std::vector<float> ref((size_t) hdr[0] * hdr[1] * 3);
        const bool got = std::fread(ref.data(), sizeof(float), ref.size(), f) == ref.size();
        std::fclose(f);
        if (!got) { std::printf("FAIL %s: oracle data short\n", img.c_str()); ++g_fail; continue; }
        if (hdr[0] != prep.w || hdr[1] != prep.h) {
            std::printf("FAIL %s: %dx%d -> ours %dx%d, mtmd %dx%d\n", img.c_str(), src.w, src.h, prep.w, prep.h, hdr[0], hdr[1]);
            ++g_fail;
            continue;
        }
        const size_t n = (size_t) prep.w * prep.h;
        size_t differ = 0;
        double maxd = 0;
        for (size_t i = 0; i < n; ++i)
            for (int c = 0; c < 3; ++c) {
                const float x = prep.chw[c * n + i], y = ref[i * 3 + c];
                if (std::memcmp(&x, &y, 4) != 0) { ++differ; maxd = std::fmax(maxd, std::fabs((double) x - y)); }
            }
        std::printf("%-28s %5dx%-5d -> %4dx%-4d (%d x %d tokens)  %s", base_name(img).c_str(), src.w, src.h, prep.w, prep.h, prep.w / geo.align(),
                    prep.h / geo.align(), differ ? "DIFFERS" : "identical");
        if (differ) std::printf(": %zu of %zu values, max |diff| %g", differ, n * 3, maxd);
        std::printf("\n");
        if (differ) ++g_fail; else ++same;
    }
    std::printf("own_prep_check: %d of %d pictures identical to mtmd (min_tokens %d, max_tokens %d)%s\n", same, total, min_t, max_t, g_fail ? ", FAILED" : "");
    return g_fail ? 1 : 0;
}
