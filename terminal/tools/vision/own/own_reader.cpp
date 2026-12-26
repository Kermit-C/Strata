// tools/vision/own/own_reader.cpp - see own_reader.h
#include "own_reader.h"

#include "cpu_caps.h"
#include "vit_cpu.h"
#include "vit_ref.h"
#ifdef STRATA_VIT_GPU
#include "vit_gpu.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <thread>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata_vit {

namespace {

// "ENC <image> <out>": the image path ends at the last space before the output path (a path of the image may hold spaces)
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

bool parse_pos_int(const std::string& s, int& out) {
    if (s.empty()) return false;
    int64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
        if (v > std::numeric_limits<int>::max()) return false;
    }
    if (v <= 0) return false;
    out = (int) v;
    return true;
}

// "ENCRGB <raw_rgb_path> <w> <h> <out>": raw_rgb_path may hold spaces; w, h and out do not.
bool parse_encrgb(const std::string& line, std::string& img, int& w, int& h, std::string& out) {
    if (line.rfind("ENCRGB ", 0) != 0) return false;
    const std::string rest = line.substr(7);
    const size_t sp3 = rest.rfind(' ');
    if (sp3 == std::string::npos || sp3 == 0) return false;
    const size_t sp2 = rest.rfind(' ', sp3 - 1);
    if (sp2 == std::string::npos || sp2 == 0) return false;
    const size_t sp1 = rest.rfind(' ', sp2 - 1);
    if (sp1 == std::string::npos || sp1 == 0) return false;
    img = rest.substr(0, sp1);
    const std::string ws = rest.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string hs = rest.substr(sp2 + 1, sp3 - sp2 - 1);
    out = rest.substr(sp3 + 1);
    return !img.empty() && !out.empty() && parse_pos_int(ws, w) && parse_pos_int(hs, h);
}

bool parse_encbatch(const std::string& line, int& count) {
    if (line.rfind("ENCBATCH ", 0) != 0) return false;
    const std::string rest = line.substr(9);
    if (!parse_pos_int(rest, count)) return false;
    return count >= 1 && count <= 256;
}

struct BatchCmd {
    bool is_raw = false;
    std::string img;
    std::string out;
    int w = 0;
    int h = 0;
};

bool parse_batch_img(const std::string& line, BatchCmd& cmd) {
    if (line.rfind("IMG ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    cmd.is_raw = false;
    cmd.img = rest.substr(0, sp);
    cmd.out = rest.substr(sp + 1);
    cmd.w = cmd.h = 0;
    return !cmd.img.empty() && !cmd.out.empty();
}

bool parse_batch_rgb(const std::string& line, BatchCmd& cmd) {
    if (line.rfind("RGB ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp3 = rest.rfind(' ');
    if (sp3 == std::string::npos || sp3 == 0) return false;
    const size_t sp2 = rest.rfind(' ', sp3 - 1);
    if (sp2 == std::string::npos || sp2 == 0) return false;
    const size_t sp1 = rest.rfind(' ', sp2 - 1);
    if (sp1 == std::string::npos || sp1 == 0) return false;
    cmd.is_raw = true;
    cmd.img = rest.substr(0, sp1);
    const std::string ws = rest.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string hs = rest.substr(sp2 + 1, sp3 - sp2 - 1);
    cmd.out = rest.substr(sp3 + 1);
    return !cmd.img.empty() && !cmd.out.empty() && parse_pos_int(ws, cmd.w) && parse_pos_int(hs, cmd.h);
}

bool read_raw_rgb(const std::string& path, int w, int h, ImageU8& out, std::string& err) {
    if (w <= 0 || h <= 0) {
        err = "invalid raw rgb dimensions";
        return false;
    }
    const uint64_t pixels = (uint64_t) w * (uint64_t) h;
    if (pixels / (uint64_t) h != (uint64_t) w || pixels > (uint64_t) std::numeric_limits<size_t>::max() / 3ULL) {
        err = "raw rgb dimensions overflow";
        return false;
    }
    const size_t need = (size_t) (pixels * 3ULL);
    const bool is_shm = path.rfind("shm://", 0) == 0;
#ifndef _WIN32
    int fd = -1;
    if (is_shm) {
        std::string name = path.substr(6);
        if (name.empty()) {
            err = "empty shm name";
            return false;
        }
        if (name[0] != '/') name = "/" + name;
        fd = ::shm_open(name.c_str(), O_RDONLY, 0);
        if (fd < 0) {
            err = "cannot open " + path + " (" + std::strerror(errno) + ")";
            return false;
        }
    } else {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open " + path + " (" + std::strerror(errno) + ")";
            return false;
        }
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = "cannot stat " + path + " (" + std::strerror(errno) + ")";
        ::close(fd);
        return false;
    }
    if (st.st_size < 0 || (uint64_t) st.st_size != (uint64_t) need) {
        err = "raw rgb size mismatch for " + path + " (got " + std::to_string((long long) st.st_size) +
              ", expected " + std::to_string((unsigned long long) need) + ")";
        ::close(fd);
        return false;
    }
    void* p = ::mmap(nullptr, need, PROT_READ, MAP_SHARED, fd, 0);
    if (p != MAP_FAILED) {
        ::close(fd);
        out.w = w;
        out.h = h;
        out.rgb.resize(need);
        std::memcpy(out.rgb.data(), p, need);
        ::munmap(p, need);
        return true;
    }
    out.w = w;
    out.h = h;
    out.rgb.resize(need);
    size_t got = 0;
    while (got < need) {
        const ssize_t r = ::read(fd, out.rgb.data() + got, need - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            err = "read failed for " + path + " (" + std::strerror(errno) + ")";
            ::close(fd);
            return false;
        }
        if (r == 0) break;
        got += (size_t) r;
    }
    ::close(fd);
    if (got != need) {
        err = "short read for " + path;
        return false;
    }
    return true;
#else
    if (is_shm) {
        err = "shm:// is not supported on Windows";
        return false;
    }
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.resize(need);
    const size_t got = std::fread(out.rgb.data(), 1, need, f);
    const int extra = std::fgetc(f);
    std::fclose(f);
    if (got != need || extra != EOF) {
        err = "raw rgb size mismatch for " + path;
        return false;
    }
    return true;
#endif
}

bool write_sve_file(const std::string& out, const int32_t hdr[5], const std::vector<float>& rows, int n, int out_dim, std::string& err) {
    if (n < 0 || out_dim < 0 || rows.size() < (size_t) n * (size_t) out_dim) {
        err = "short write to " + out;
        return false;
    }
    const bool is_shm = out.rfind("shm://", 0) == 0;
    if (is_shm) {
#ifndef _WIN32
        std::string name = out.substr(6);
        if (name.empty()) {
            err = "cannot write " + out;
            return false;
        }
        if (name[0] != '/') name = "/" + name;
        const size_t body_bytes = sizeof(float) * (size_t) out_dim * (size_t) n;
        const size_t total_bytes = sizeof(int32_t) * 5 + body_bytes;
        int fd = ::shm_open(name.c_str(), O_CREAT | O_RDWR, 0600);
        if (fd < 0) {
            err = "cannot write " + out + " (" + std::strerror(errno) + ")";
            return false;
        }
        if (::ftruncate(fd, (off_t) total_bytes) != 0) {
            err = "short write to " + out + " (" + std::strerror(errno) + ")";
            ::close(fd);
            return false;
        }
        void* p = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            err = "cannot write " + out + " (" + std::strerror(errno) + ")";
            return false;
        }
        std::memcpy(p, hdr, sizeof(int32_t) * 5);
        if (body_bytes > 0) std::memcpy(static_cast<char*>(p) + sizeof(int32_t) * 5, rows.data(), body_bytes);
        ::munmap(p, total_bytes);
        return true;
#else
        err = "cannot write " + out + " (shm:// is not supported on Windows)";
        return false;
#endif
    }
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) {
        err = "cannot write " + out;
        return false;
    }
    const bool ok = std::fwrite(hdr, sizeof(int32_t) * 5, 1, f) == 1 &&
                    std::fwrite(rows.data(), sizeof(float) * (size_t) out_dim, (size_t) n, f) == (size_t) n;
    std::fclose(f);
    if (!ok) {
        err = "short write to " + out;
        return false;
    }
    return true;
}

}  // namespace

bool own_reader_inject_failure(const char* point) {
    const char* v = std::getenv("STRATA_VIT_TEST_FAIL");
    return v && point && std::string(v) == point;
}

int own_reader_run(const OwnReaderOptions& o) {
    using clock = std::chrono::steady_clock;
    const auto load_t0 = clock::now();
    // every return before READY goes through here: an "ERR ..." line (the server then starts the CPU reader where this was the GPU one)
    auto fail = [](const std::string& msg, int code) {
        std::printf("ERR %s\n", msg.c_str());
        std::fflush(stdout);
        return code;
    };
    const std::string injected = " (injected for a test: STRATA_VIT_TEST_FAIL)";
#ifndef STRATA_VIT_GPU
    if (o.gpu) return fail("this build has no GPU backend for the own tower", 3);
#endif
    Gguf gg;
    VitGeometry geo;
    std::string err;
    if (!gg.open(o.mmproj, err) || !vit_geometry_from_gguf(gg, geo, err) || !vit_geometry_supported(geo, err))
        return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
    int threads = o.threads;
    std::unique_ptr<VitRef> cpu;
    std::unique_ptr<VitCpu> fast;
#ifdef STRATA_VIT_GPU
    std::unique_ptr<VitGpu> gpu;
    if (o.gpu) {
        std::string why;
        if (geo.head_dim > kVitGpuMaxHeadDim)
            return fail("this picture reader file has attention heads of size " + std::to_string(geo.head_dim) + "; the GPU picture reader handles up to " +
                            std::to_string(kVitGpuMaxHeadDim) + " (the CPU picture reader reads it)", 1);
        if (own_reader_inject_failure("gpu")) return fail("this picture reader found no GPU" + injected, 3);
        if (!VitGpu::available(why)) return fail("this picture reader found no GPU (" + why + ")", 3);
        gpu.reset(new VitGpu());
        // buffers for the warm-up picture below (2048 x 2048: 4,096 tokens at most, fewer under a lower limit): claimed now, before READY.  A larger limit
        // (the app allows up to 16,384 image tokens) grows them when such a picture comes: slower for that picture, never an error.
        const int tokens = std::min(o.max_tokens > 0 ? o.max_tokens : geo.max_tokens, 4096);
        if (!gpu->load(gg, geo, 0, tokens * 4, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        if (own_reader_inject_failure("load")) return fail("cannot load the vision encoder " + o.mmproj + injected, 1);   // after the load: its memory is freed on return
    }
#endif
    if (!o.gpu) {
        // the CPU path of the own tower is the fast tower (VitCpu); STRATA_VIT_CPU=ref selects the float32 reference (VitRef: the oracle, for tests)
        const char* sel = std::getenv("STRATA_VIT_CPU");
        if (!(sel && std::string(sel) == "ref")) {
            fast.reset(new VitCpu());
            if (!fast->load(gg, geo, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        } else {
            cpu.reset(new VitRef());
            if (!cpu->load(gg, geo, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        }
        if (own_reader_inject_failure("load")) return fail("cannot load the vision encoder " + o.mmproj + injected, 1);
        if (threads <= 0) threads = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    }
    std::string resize_warn;
    const VitResizeMode resize_mode = vit_resize_mode(&resize_warn);
    if (!resize_warn.empty())
        std::fprintf(stderr, "strata-vision: warning: %s\n", resize_warn.c_str());
    std::fprintf(stderr, "strata-vision: own tower (%s, %d layers, width %d) loaded in %.1f s, %s%s\n", geo.projector.c_str(), geo.layers, geo.width,
                 std::chrono::duration<double>(clock::now() - load_t0).count(),
                 o.gpu ? "on the GPU" : ("on the CPU, " + std::to_string(threads) + " threads").c_str(),
                 resize_mode == VitResizeMode::Stretch ? ", resize=stretch" : "");
    auto encode = [&](const PreparedImage& prep, std::vector<float>& rows, int& nx, int& ny, std::string& e) {
#ifdef STRATA_VIT_GPU
        if (gpu) return gpu->encode(prep, rows, nx, ny, e);
#endif
        if (fast) return fast->encode(prep, threads, rows, nx, ny, e);
        return cpu->encode(prep, threads, rows, nx, ny, e);
    };
#ifdef STRATA_VIT_GPU
    if (gpu) {   // warm up at the largest picture before READY: the work buffers are taken now, not at the first real picture
        const auto w0 = clock::now();
        ImageU8 gray;
        gray.w = gray.h = 2048;
        gray.rgb.assign((size_t) 2048 * 2048 * 3, 128);
        PreparedImage wp;
        std::vector<float> rows;
        int nx = 0, ny = 0;
        err.clear();
        if (own_reader_inject_failure("warmup")) err = "out of GPU memory" + injected;
        const bool warmed = err.empty() && (gpu->gpu_prep_enabled()
                                                ? gpu->encode_u8(gray, o.min_tokens, o.max_tokens, resize_mode, rows, nx, ny, err)
                                                : (prepare_image(gray, geo, o.min_tokens, o.max_tokens, wp, err) && encode(wp, rows, nx, ny, err)));
        if (warmed)
            std::fprintf(stderr, "strata-vision: warmed up at %d image tokens in %.1f s, %.0f MiB of GPU memory\n", nx * ny,
                         std::chrono::duration<double>(clock::now() - w0).count(), (double) gpu->device_bytes() / 1048576.0);
        else
            return fail("the vision encoder failed its warm-up (" + err + ")", 1);
    }
#endif
    std::printf("READY %d own encrgb=1 encbatch=1\n", geo.out_dim);   // the third word names the reader; words[3+] advertise capabilities
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (line.rfind("ENCBATCH", 0) == 0 && (line.size() == 8 || line[8] == ' ')) {
            int count = 0;
            if (!parse_encbatch(line, count)) {
                std::printf("ERR expected: ENCBATCH <count>\n");
                std::fflush(stdout);
                continue;
            }
            const auto t0 = clock::now();
            std::vector<BatchCmd> cmds((size_t) count);
            std::string batch_err;
            bool eof_mid_batch = false;
            for (int i = 0; i < count; ++i) {
                std::string sub;
                if (!std::getline(std::cin, sub)) {
                    eof_mid_batch = true;
                    break;
                }
                while (!sub.empty() && (sub.back() == '\r' || sub.back() == '\n')) sub.pop_back();
                if (!parse_batch_rgb(sub, cmds[(size_t) i]) && !parse_batch_img(sub, cmds[(size_t) i])) {
                    if (batch_err.empty()) batch_err = "expected: RGB <raw_rgb> <w> <h> <out> or IMG <image> <out>";
                }
            }
            if (eof_mid_batch) break;
            if (!batch_err.empty()) {
                std::printf("ERR %s\n", batch_err.c_str());
                std::fflush(stdout);
                continue;
            }
            std::vector<ImageU8> srcs((size_t) count);
            std::vector<std::string> load_errs((size_t) count);
            auto load_one = [&](int idx) {
                const BatchCmd& c = cmds[(size_t) idx];
                std::string e;
                if (c.is_raw) {
                    if (!read_raw_rgb(c.img, c.w, c.h, srcs[(size_t) idx], e))
                        load_errs[(size_t) idx] = "cannot read the image " + c.img + " (" + e + ")";
                } else {
                    if (!image_load_file(c.img, srcs[(size_t) idx], e))
                        load_errs[(size_t) idx] = "cannot read the image " + c.img;
                }
            };
            if (count >= 2) {
                const int n_workers = std::min(count, 8);
                std::atomic<int> next_idx{0};
                std::vector<std::thread> workers;
                workers.reserve((size_t) n_workers);
                for (int t = 0; t < n_workers; ++t) {
                    workers.emplace_back([&]() {
                        while (true) {
                            const int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= count) break;
                            load_one(idx);
                        }
                    });
                }
                for (auto& th : workers) th.join();
            } else {
                load_one(0);
            }
            for (int i = 0; i < count; ++i) {
                if (!load_errs[(size_t) i].empty()) {
                    batch_err = load_errs[(size_t) i];
                    break;
                }
            }
            for (int i = 0; i < count && batch_err.empty(); ++i) {
                const Size2 t = prepared_size(srcs[(size_t) i].w, srcs[(size_t) i].h, geo, o.min_tokens, o.max_tokens);
                if (t.w <= 0 || t.h <= 0) {
                    batch_err = "the image could not be preprocessed (the picture has no usable size)";
                    break;
                }
                const int n_expect = (t.w / geo.align()) * (t.h / geo.align());
                if (o.max_tokens > 0 && n_expect > o.max_tokens + o.max_tokens / 8) {
                    batch_err = "the picture became " + std::to_string(n_expect) + " image tokens, over the limit of " +
                                std::to_string(o.max_tokens) + " (vision.max_tokens); send a smaller picture or raise the limit";
                    break;
                }
            }
            if (!batch_err.empty()) {
                std::printf("ERR %s\n", batch_err.c_str());
                std::fflush(stdout);
                continue;
            }
            if (std::getenv("STRATA_VIT_PROF"))
                std::fprintf(stderr, "vit-prof: batch(%d) read + decode %.2f ms\n", count,
                             std::chrono::duration<double, std::milli>(clock::now() - t0).count());

            std::vector<std::vector<float>> all_rows((size_t) count);
            std::vector<int> all_nx((size_t) count, 0), all_ny((size_t) count, 0);
            bool used_gpu_batch = false;
#ifdef STRATA_VIT_GPU
            if (gpu && gpu->batch_enabled() && count >= 2) {
                used_gpu_batch = true;
                std::vector<BatchU8Item> items((size_t) count);
                for (int i = 0; i < count; ++i) {
                    items[(size_t) i].src = &srcs[(size_t) i];
                    items[(size_t) i].min_tokens = o.min_tokens;
                    items[(size_t) i].max_tokens = o.max_tokens;
                    items[(size_t) i].mode = resize_mode;
                }
                std::vector<BatchOutItem> outs;
                if (!gpu->encode_u8_batch(items, outs, err)) {
                    batch_err = "the vision encoder failed (" + err + ")";
                } else if ((int) outs.size() != count) {
                    batch_err = "the vision encoder failed (batch output count mismatch)";
                } else {
                    for (int i = 0; i < count; ++i) {
                        all_rows[(size_t) i] = std::move(outs[(size_t) i].rows);
                        all_nx[(size_t) i] = outs[(size_t) i].nx;
                        all_ny[(size_t) i] = outs[(size_t) i].ny;
                    }
                }
            }
#endif
            if (!used_gpu_batch && batch_err.empty()) {
                bool use_gpu_prep = false;
#ifdef STRATA_VIT_GPU
                use_gpu_prep = (gpu && gpu->gpu_prep_enabled());
#endif
                for (int i = 0; i < count && batch_err.empty(); ++i) {
                    if (use_gpu_prep) {
#ifdef STRATA_VIT_GPU
                        if (!gpu->encode_u8(srcs[(size_t) i], o.min_tokens, o.max_tokens, resize_mode,
                                            all_rows[(size_t) i], all_nx[(size_t) i], all_ny[(size_t) i], err)) {
                            batch_err = "the vision encoder failed (" + err + ")";
                        }
#endif
                    } else {
                        PreparedImage prep;
                        if (!prepare_image(srcs[(size_t) i], geo, o.min_tokens, o.max_tokens, prep, err)) {
                            batch_err = "the image could not be preprocessed (" + err + ")";
                        } else if (!encode(prep, all_rows[(size_t) i], all_nx[(size_t) i], all_ny[(size_t) i], err)) {
                            batch_err = "the vision encoder failed (" + err + ")";
                        }
                    }
                }
            }
            if (!batch_err.empty()) {
                std::printf("ERR %s\n", batch_err.c_str());
                std::fflush(stdout);
                continue;
            }
            std::vector<std::string> write_errs((size_t) count);
            auto write_one = [&](int idx) {
                const int n = all_nx[(size_t) idx] * all_ny[(size_t) idx];
                const int32_t hdr[5] = {0x31455653, n, all_nx[(size_t) idx], all_ny[(size_t) idx], geo.out_dim};
                write_sve_file(cmds[(size_t) idx].out, hdr, all_rows[(size_t) idx], n, geo.out_dim, write_errs[(size_t) idx]);
            };
            if (count >= 2) {
                const int n_workers = std::min(count, 8);
                std::atomic<int> next_w{0};
                std::vector<std::thread> workers;
                workers.reserve((size_t) n_workers);
                for (int t = 0; t < n_workers; ++t) {
                    workers.emplace_back([&]() {
                        while (true) {
                            const int idx = next_w.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= count) break;
                            write_one(idx);
                        }
                    });
                }
                for (auto& th : workers) th.join();
            } else {
                write_one(0);
            }
            for (int i = 0; i < count; ++i) {
                if (!write_errs[(size_t) i].empty()) {
                    batch_err = write_errs[(size_t) i];
                    break;
                }
            }
            if (!batch_err.empty()) {
                std::printf("ERR %s\n", batch_err.c_str());
                std::fflush(stdout);
                continue;
            }
            const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
            std::printf("OKBATCH %d\n", count);
            for (int i = 0; i < count; ++i) {
                const int n = all_nx[(size_t) i] * all_ny[(size_t) i];
                std::printf("OK %d %d %d %.0f\n", n, all_nx[(size_t) i], all_ny[(size_t) i], ms);
            }
            std::fflush(stdout);
            continue;
        }
        std::string img, out;
        int raw_w = 0, raw_h = 0;
        const bool is_raw = parse_encrgb(line, img, raw_w, raw_h, out);
        if (!is_raw && !parse_enc(line, img, out)) {
            std::printf("ERR expected: ENC <image> <output> or ENCRGB <raw_rgb> <w> <h> <output>\n");
            std::fflush(stdout);
            continue;
        }
        const auto t0 = clock::now();
        ImageU8 src;
        if (is_raw) {
            if (!read_raw_rgb(img, raw_w, raw_h, src, err)) {
                std::printf("ERR cannot read the image %s (%s)\n", img.c_str(), err.c_str());
                std::fflush(stdout);
                continue;
            }
        } else {
            if (!image_load_file(img, src, err)) {
                std::printf("ERR cannot read the image %s\n", img.c_str());
                std::fflush(stdout);
                continue;
            }
        }
        std::vector<float> rows;
        int nx = 0, ny = 0;
        bool use_gpu_prep = false;
#ifdef STRATA_VIT_GPU
        use_gpu_prep = (gpu && gpu->gpu_prep_enabled());
#endif
        if (use_gpu_prep) {
#ifdef STRATA_VIT_GPU
            const Size2 t = prepared_size(src.w, src.h, geo, o.min_tokens, o.max_tokens);
            if (t.w <= 0 || t.h <= 0) {
                std::printf("ERR the image could not be preprocessed (the picture has no usable size)\n");
                std::fflush(stdout);
                continue;
            }
            const int n_expect = (t.w / geo.align()) * (t.h / geo.align());
            // never silently produce many times the budget (I7, #3690): over the limit (a rounding margin of an eighth) the picture is refused
            if (o.max_tokens > 0 && n_expect > o.max_tokens + o.max_tokens / 8) {
                std::printf("ERR the picture became %d image tokens, over the limit of %d (vision.max_tokens); send a smaller picture or raise the limit\n", n_expect,
                            o.max_tokens);
                std::fflush(stdout);
                continue;
            }
            if (std::getenv("STRATA_VIT_PROF"))
                std::fprintf(stderr, "vit-prof: read + decode %.2f ms\n", std::chrono::duration<double, std::milli>(clock::now() - t0).count());
            if (!gpu->encode_u8(src, o.min_tokens, o.max_tokens, resize_mode, rows, nx, ny, err)) {
                std::printf("ERR the vision encoder failed (%s)\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
#endif
        } else {
            PreparedImage prep;
            if (!prepare_image(src, geo, o.min_tokens, o.max_tokens, prep, err)) {
                std::printf("ERR the image could not be preprocessed (%s)\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            const int n_expect = (prep.w / geo.align()) * (prep.h / geo.align());
            // never silently produce many times the budget (I7, #3690): over the limit (a rounding margin of an eighth) the picture is refused
            if (o.max_tokens > 0 && n_expect > o.max_tokens + o.max_tokens / 8) {
                std::printf("ERR the picture became %d image tokens, over the limit of %d (vision.max_tokens); send a smaller picture or raise the limit\n", n_expect,
                            o.max_tokens);
                std::fflush(stdout);
                continue;
            }
            if (std::getenv("STRATA_VIT_PROF"))
                std::fprintf(stderr, "vit-prof: read + decode + prepare %.2f ms\n", std::chrono::duration<double, std::milli>(clock::now() - t0).count());
            if (!encode(prep, rows, nx, ny, err)) {
                std::printf("ERR the vision encoder failed (%s)\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
        }
        const int n = nx * ny;
        const int32_t hdr[5] = {0x31455653, n, nx, ny, geo.out_dim};
        if (!write_sve_file(out, hdr, rows, n, geo.out_dim, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace strata_vit
