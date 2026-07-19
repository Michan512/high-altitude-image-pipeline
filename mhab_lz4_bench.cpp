// MHAB LZ4 Benchmark — CM5 acceptance test for the compression stage
// Derived from mhab_inflight_code.cpp (same byte-shuffle + header format).
//
// What it does, per frame:
//   byte-shuffle -> LZ4 compress -> [optional: write to disk with fsync + atomic rename]
//   -> LZ4 decompress -> un-shuffle -> pixel-exact verify against the original
//
// Two phases, matching the FDR numbers:
//   Phase 1: BURST      27 fps for 0.52 s  (14 frames, 37.0 ms budget/frame)
//   Phase 2: SUSTAINED  1.6 fps for N seconds (default 60)
//   Phase 3: MISSION    real duty cycle: 7 bursts/min (98 frames/min) for N min;
//                       pass = every 14-frame burst fully drained before the next
//
// Build (CM5 / any Linux):
//   sudo apt install liblz4-dev libopencv-dev
//   g++ -O2 -std=c++17 mhab_lz4_bench.cpp -o mhab_lz4_bench -llz4 `pkg-config --cflags --libs opencv4`
//
// Run:
//   ./mhab_lz4_bench [image_dir] [--write] [--sustained-secs N] [--mission-mins N] [--loops N]
//     image_dir         directory of 16-bit (or 8-bit) images (default: test_images)
//     --write           also write each compressed frame to disk with fsync + atomic rename
//                       (measures the real write path, not just CPU)
//     --sustained-secs  duration of the sustained phase (default 60)
//     --mission-mins    duration of the mission duty-cycle phase (default 2, 0 = skip)
//     --loops           repeat the burst+sustained cycle N times (default 1)
//
// Output: summary table on stdout + per-frame CSV in bench_results.csv

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>
#include <thread>
#include <filesystem>
#include <algorithm>
#include <numeric>
#include <cstring>
#include <cstdint>

#include <fcntl.h>
#include <unistd.h>

#include <lz4.h>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

// ---- Same header as the flight code ----
#pragma pack(push, 1)
struct FileHeader {
    uint32_t magic; uint32_t width; uint32_t height; uint32_t bpp;
    uint32_t raw_bytes; uint32_t cmp_bytes; uint64_t ts_ns;
};
#pragma pack(pop)

// ---- Same byte shuffle as the flight code ----
static std::vector<uint8_t> byte_shuffle(const cv::Mat& img) {
    size_t n = img.total();
    std::vector<uint8_t> out(n * 2);
    const uint16_t* in = reinterpret_cast<const uint16_t*>(img.data);
    uint8_t* hi = out.data();
    uint8_t* lo = out.data() + n;
    for (size_t i = 0; i < n; ++i) {
        hi[i] = (in[i] >> 8) & 0xFF;
        lo[i] =  in[i]       & 0xFF;
    }
    return out;
}

// Inverse shuffle — needed to verify the round trip is truly lossless.
static std::vector<uint8_t> byte_unshuffle(const uint8_t* data, size_t bytes) {
    size_t n = bytes / 2;
    std::vector<uint8_t> out(bytes);
    uint16_t* px = reinterpret_cast<uint16_t*>(out.data());
    const uint8_t* hi = data;
    const uint8_t* lo = data + n;
    for (size_t i = 0; i < n; ++i)
        px[i] = (uint16_t(hi[i]) << 8) | lo[i];
    return out;
}

struct FrameResult {
    int id;
    std::string src;
    int raw_bytes, cmp_bytes;
    double shuffle_ms, compress_ms, write_ms, decompress_ms, verify_ms, total_ms;
    bool verified;
    bool deadline_met;
};

struct Loaded {
    std::string name;
    cv::Mat img;
    std::vector<uint8_t> shuffled;   // pre-shuffled reference for verify
};

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t i = std::min(v.size() - 1, (size_t)(p / 100.0 * v.size()));
    return v[i];
}

// Full per-frame cycle. Returns result.
static FrameResult process_frame(const Loaded& L, int id, bool do_write,
                                 const std::string& out_dir, double budget_ms) {
    FrameResult r{};
    r.id = id; r.src = L.name;
    auto t0 = clk::now();

    // 1. shuffle (16-bit) or flat copy (8-bit) — same branch as flight code
    std::vector<uint8_t> raw;
    auto ts = clk::now();
    if (L.img.depth() == CV_16U) raw = byte_shuffle(L.img);
    else {
        raw.resize(L.img.total() * L.img.elemSize());
        std::memcpy(raw.data(), L.img.data, raw.size());
    }
    r.shuffle_ms = std::chrono::duration<double, std::milli>(clk::now() - ts).count();
    r.raw_bytes = (int)raw.size();

    // 2. compress
    ts = clk::now();
    int bound = LZ4_compressBound((int)raw.size());
    std::vector<char> cmp(bound);
    int cmp_size = LZ4_compress_default((const char*)raw.data(), cmp.data(),
                                        (int)raw.size(), bound);
    r.compress_ms = std::chrono::duration<double, std::milli>(clk::now() - ts).count();
    r.cmp_bytes = cmp_size;
    if (cmp_size <= 0) { r.verified = false; return r; }

    // 3. optional real write path: header + payload, fsync, atomic rename
    if (do_write) {
        ts = clk::now();
        FileHeader hdr = {0x004C5A34, (uint32_t)L.img.cols, (uint32_t)L.img.rows,
                          (uint32_t)(L.img.elemSize() * 8), (uint32_t)raw.size(),
                          (uint32_t)cmp_size,
                          (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::system_clock::now().time_since_epoch()).count()};
        std::string tmp = out_dir + "/frame_" + std::to_string(id) + ".lz4.tmp";
        std::string fin = out_dir + "/frame_" + std::to_string(id) + ".lz4";
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) {
            ssize_t w1 = ::write(fd, &hdr, sizeof(hdr));
            ssize_t w2 = ::write(fd, cmp.data(), cmp_size);
            ::fsync(fd);                     // NOTE: flight demo code currently skips this
            ::close(fd);
            if (w1 == (ssize_t)sizeof(hdr) && w2 == cmp_size) {
                std::error_code ec;
                fs::rename(tmp, fin, ec);
            } else {
                std::cerr << "[write] short write on frame " << id << "\n";
            }
        }
        r.write_ms = std::chrono::duration<double, std::milli>(clk::now() - ts).count();
    }

    // 4. decompress
    ts = clk::now();
    std::vector<uint8_t> dec(raw.size());
    int dec_size = LZ4_decompress_safe(cmp.data(), (char*)dec.data(),
                                       cmp_size, (int)raw.size());
    r.decompress_ms = std::chrono::duration<double, std::milli>(clk::now() - ts).count();

    // 5. verify: byte-exact against pre-compression buffer, then pixel-exact vs image
    ts = clk::now();
    bool ok = (dec_size == (int)raw.size()) &&
              (std::memcmp(dec.data(), raw.data(), raw.size()) == 0);
    if (ok && L.img.depth() == CV_16U) {
        auto pixels = byte_unshuffle(dec.data(), dec.size());
        ok = std::memcmp(pixels.data(), L.img.data, pixels.size()) == 0;
    }
    r.verify_ms = std::chrono::duration<double, std::milli>(clk::now() - ts).count();
    r.verified = ok;

    r.total_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    r.deadline_met = r.total_ms <= budget_ms;
    return r;
}

static void summarize_by_source(const std::vector<FrameResult>& rs) {
    // Group by source filename (e.g. nightshot_iso_100 vs nightshot_iso_1600) so
    // noise-dependent compression ratio doesn't get blurred into one average.
    std::vector<std::string> names;
    for (auto& r : rs)
        if (std::find(names.begin(), names.end(), r.src) == names.end())
            names.push_back(r.src);
    if (names.size() <= 1) return;  // nothing to break down

    printf("\n  -- per-source-image ratio (combined burst+sustained) --\n");
    for (auto& name : names) {
        long raw = 0, cmp = 0; int n = 0;
        double comp_ms = 0;
        for (auto& r : rs) {
            if (r.src != name) continue;
            raw += r.raw_bytes; cmp += r.cmp_bytes; comp_ms += r.compress_ms; n++;
        }
        if (n == 0) continue;
        printf("    %-28s ratio %.3f:1  (%.1f%% of raw)   avg compress %.2f ms   n=%d\n",
               name.c_str(), (double)raw / cmp, 100.0 * cmp / raw, comp_ms / n, n);
    }
}

static void summarize(const std::string& label, const std::vector<FrameResult>& rs,
                      double budget_ms) {
    if (rs.empty()) { std::cout << label << ": no frames\n"; return; }
    std::vector<double> comp, dec, tot, wr;
    long raw = 0, cmp = 0; int fails = 0, misses = 0;
    for (auto& r : rs) {
        comp.push_back(r.compress_ms); dec.push_back(r.decompress_ms);
        tot.push_back(r.total_ms); wr.push_back(r.write_ms);
        raw += r.raw_bytes; cmp += r.cmp_bytes;
        if (!r.verified) fails++;
        if (!r.deadline_met) misses++;
    }
    auto avg = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / v.size(); };

    std::cout << "\n==== " << label << " (" << rs.size() << " frames, budget "
              << budget_ms << " ms/frame) ====\n";
    printf("  compress   avg %7.2f ms   p99 %7.2f ms   max %7.2f ms\n",
           avg(comp), pct(comp, 99), *std::max_element(comp.begin(), comp.end()));
    printf("  decompress avg %7.2f ms   p99 %7.2f ms\n", avg(dec), pct(dec, 99));
    if (avg(wr) > 0)
        printf("  disk write avg %7.2f ms   p99 %7.2f ms   (incl. fsync)\n",
               avg(wr), pct(wr, 99));
    printf("  full cycle avg %7.2f ms   p99 %7.2f ms   max %7.2f ms\n",
           avg(tot), pct(tot, 99), *std::max_element(tot.begin(), tot.end()));
    printf("  ratio      %.3f : 1   (%.1f%% of raw)\n",
           (double)raw / cmp, 100.0 * cmp / raw);
    printf("  raw %.2f MB -> compressed %.2f MB\n", raw / 1e6, cmp / 1e6);
    printf("  lossless verification: %s (%d/%zu failed)\n",
           fails == 0 ? "PASS" : "FAIL", fails, rs.size());
    printf("  deadline (%g ms):       %s (%d/%zu missed)\n",
           budget_ms, misses == 0 ? "PASS" : "FAIL", misses, rs.size());
}

int main(int argc, char** argv) {
    std::string img_dir = "test_images";
    bool do_write = false;
    double sustained_secs = 60.0;
    double mission_mins = 2.0;   // 0 disables the mission-pattern phase
    int loops = 1;
    const int n_per_burst = 14;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--write") do_write = true;
        else if (a == "--sustained-secs" && i + 1 < argc) sustained_secs = std::stod(argv[++i]);
        else if (a == "--mission-mins" && i + 1 < argc) mission_mins = std::stod(argv[++i]);
        else if (a == "--loops" && i + 1 < argc) loops = std::stoi(argv[++i]);
        else img_dir = a;
    }

    // ---- Load every image into RAM up front (simulates frames arriving from
    //      the camera SDK; keeps disk-read latency out of the compression numbers) ----
    std::vector<Loaded> frames;
    const std::vector<std::string> exts = {".pgm", ".png", ".tif", ".tiff", ".pnm", ".bmp"};
    for (const auto& e : fs::directory_iterator(img_dir)) {
        if (!e.is_regular_file()) continue;
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (std::find(exts.begin(), exts.end(), ext) == exts.end()) continue;  // skip readme.txt, Zone.Identifier junk
        cv::Mat img = cv::imread(e.path().string(), cv::IMREAD_UNCHANGED);
        if (img.empty()) {
            std::cerr << "[skip] cv::imread failed: " << e.path() << "\n";
            continue;
        }
        frames.push_back({e.path().filename().string(), img, {}});
    }
    if (frames.empty()) {
        std::cerr << "No readable images in '" << img_dir << "'. "
                  << "Expected 16-bit PNG/TIFF (RAW16). Aborting.\n";
        return 1;
    }
    std::cout << "[Load] " << frames.size() << " images from " << img_dir << "\n";
    for (auto& f : frames)
        std::cout << "        " << f.name << "  " << f.img.cols << "x" << f.img.rows
                  << "  " << f.img.elemSize() * 8 << " bpp  ("
                  << f.img.total() * f.img.elemSize() / 1e6 << " MB raw)\n";

    std::string out_dir = "bench_archive";
    if (do_write) {
        fs::remove_all(out_dir);
        fs::create_directories(out_dir);
        std::cout << "[Mode] disk-write path ENABLED (fsync + atomic rename)\n";
    } else {
        std::cout << "[Mode] CPU-only (pass --write to include the SSD write path)\n";
    }

    // FDR v2 targets (Apollo 428M MAX / IMX428, 3216x2208)
    const double BURST_FPS = 27.0, BURST_SECS = 0.52;   // 14 frames per burst
    const double SUST_FPS = 1.6;
    const double BURSTS_PER_MIN = 7.0;                  // -> 98 frames/min = 1.63 fps avg
    const double burst_budget = 1000.0 / BURST_FPS;     // 37.0 ms
    const double sust_budget  = 1000.0 / SUST_FPS;      // 625 ms
    const double burst_period_s = 60.0 / BURSTS_PER_MIN; // 8.57 s between burst starts

    std::ofstream csv("bench_results.csv");
    csv << "phase,frame,src,raw_bytes,cmp_bytes,ratio,shuffle_ms,compress_ms,"
           "write_ms,decompress_ms,verify_ms,total_ms,verified,deadline_met\n";
    auto log = [&](const std::string& phase, const FrameResult& r) {
        csv << phase << ',' << r.id << ',' << r.src << ',' << r.raw_bytes << ','
            << r.cmp_bytes << ',' << (double)r.raw_bytes / std::max(1, r.cmp_bytes) << ','
            << r.shuffle_ms << ',' << r.compress_ms << ',' << r.write_ms << ','
            << r.decompress_ms << ',' << r.verify_ms << ',' << r.total_ms << ','
            << r.verified << ',' << r.deadline_met << '\n';
    };

    std::vector<FrameResult> burst_all, sust_all, mission_all;
    std::vector<double> burst_drain_s;   // wall time to fully process each 14-frame burst
    int gid = 0;

    for (int loop = 0; loop < loops; ++loop) {
        // ---- Phase 1: single burst, 27 fps for 0.52 s (14 frames) ----
        std::cout << "\n[Burst] " << BURST_FPS << " fps for " << BURST_SECS << " s...\n";
        int n_burst = (int)std::round(BURST_FPS * BURST_SECS);   // 14
        auto period = std::chrono::microseconds((long)(1e6 / BURST_FPS));
        auto next = clk::now();
        for (int i = 0; i < n_burst; ++i) {
            const Loaded& L = frames[i % frames.size()];
            auto r = process_frame(L, ++gid, do_write, out_dir, burst_budget);
            burst_all.push_back(r); log("burst", r);
            next += period;
            std::this_thread::sleep_until(next);   // paces like the real pipeline
        }

        // ---- Phase 2: sustained 1.6 fps ----
        std::cout << "[Sustained] " << SUST_FPS << " fps for " << sustained_secs << " s...\n";
        int n_sust = (int)(SUST_FPS * sustained_secs);
        period = std::chrono::microseconds((long)(1e6 / SUST_FPS));
        next = clk::now();
        for (int i = 0; i < n_sust; ++i) {
            const Loaded& L = frames[i % frames.size()];
            auto r = process_frame(L, ++gid, do_write, out_dir, sust_budget);
            sust_all.push_back(r); log("sustained", r);
            next += period;
            std::this_thread::sleep_until(next);
        }
    }

    // ---- Phase 3: MISSION PATTERN — the real duty cycle from the FDR ----
    // 7 bursts/min: a 14-frame burst starts every 8.57 s. The pass/fail that
    // actually matters is whether each burst is fully processed (compress +
    // RS-equivalent budget + write + verify) before the NEXT burst begins.
    // Frames inside the burst are processed back-to-back, like the writer
    // thread draining the ring buffer — per-frame deadlines don't apply here.
    if (mission_mins > 0) {
        std::cout << "[Mission] " << BURSTS_PER_MIN << " bursts/min ("
                  << n_per_burst << " frames each) for " << mission_mins << " min...\n";
        int total_bursts = (int)(mission_mins * BURSTS_PER_MIN);
        auto t_start = clk::now();
        for (int b = 0; b < total_bursts; ++b) {
            auto burst_start = t_start + std::chrono::microseconds(
                (long)(b * burst_period_s * 1e6));
            std::this_thread::sleep_until(burst_start);
            auto d0 = clk::now();
            for (int i = 0; i < n_per_burst; ++i) {
                const Loaded& L = frames[(b * n_per_burst + i) % frames.size()];
                auto r = process_frame(L, ++gid, do_write, out_dir, burst_period_s * 1000.0);
                mission_all.push_back(r); log("mission", r);
            }
            double drain = std::chrono::duration<double>(clk::now() - d0).count();
            burst_drain_s.push_back(drain);
        }
    }

    summarize("BURST 27 fps (14 frames)", burst_all, burst_budget);
    summarize("SUSTAINED 1.6 fps", sust_all, sust_budget);

    if (!mission_all.empty()) {
        summarize("MISSION PATTERN (7 bursts/min)", mission_all, burst_period_s * 1000.0);
        double worst_drain = *std::max_element(burst_drain_s.begin(), burst_drain_s.end());
        double avg_drain = std::accumulate(burst_drain_s.begin(), burst_drain_s.end(), 0.0)
                           / burst_drain_s.size();
        printf("  burst drain time: avg %.2f s   worst %.2f s   (must be < %.2f s)\n",
               avg_drain, worst_drain, burst_period_s);
        printf("  burst sustainability:   %s\n",
               worst_drain < burst_period_s ? "PASS — every burst drained before the next"
                                            : "FAIL — bursts back up; ring buffer would grow");
    }

    std::vector<FrameResult> all_frames = burst_all;
    all_frames.insert(all_frames.end(), sust_all.begin(), sust_all.end());
    all_frames.insert(all_frames.end(), mission_all.begin(), mission_all.end());
    summarize_by_source(all_frames);

    // ---- Storage projection from measured ratio ----
    // FDR v2 duty cycle: 7 bursts/min x 14 frames = 98 frames/min
    // -> 98 * 60 * 30 = 176,400 frames over a 30 h flight (matches slide's ~176k)
    long raw = 0, cmp = 0;
    for (auto& r : all_frames) { raw += r.raw_bytes; cmp += r.cmp_bytes; }
    double avg_cmp_mb = (cmp / 1e6) / all_frames.size();
    double frames_30h = BURSTS_PER_MIN * 14.0 * 60.0 * 30.0;   // 176,400
    double flight_gb = avg_cmp_mb * frames_30h / 1000.0;
    double with_rs = flight_gb * 255.0 / 223.0;          // RS(255,223) overhead
    printf("\n==== 30 h FLIGHT PROJECTION (98 frames/min duty cycle) ====\n");
    printf("  [blended average across all test images]\n");
    printf("  avg compressed frame: %.2f MB\n", avg_cmp_mb);
    printf("  measured ratio:       %.3f : 1   (FDR assumes 1.25 : 1)\n",
           (double)raw / cmp);
    printf("  total frames:         %.0f\n", frames_30h);
    printf("  compressed volume:    %.1f GB\n", flight_gb);
    printf("  + RS(255,223) x255/223: %.1f GB   (vs 2000 GB SSD -> %.1f%% used)%s\n",
           with_rs, 100.0 * with_rs / 2000.0,
           (with_rs > 2000.0) ? "   <-- EXCEEDS CAPACITY" : "");

    // Reference: the slide's own assumption, computed honestly
    double slide_gb = 11.4 * frames_30h / 1000.0;
    printf("\n  [FDR slide assumption: 11.4 MB/frame @ 1.25x]\n");
    printf("  compressed volume:    %.1f GB\n", slide_gb);
    printf("  + RS(255,223):        %.1f GB   (vs 2000 GB SSD -> %.1f%% used)%s\n",
           slide_gb * 255.0 / 223.0, 100.0 * slide_gb * 255.0 / 223.0 / 2000.0,
           (slide_gb * 255.0 / 223.0 > 2000.0) ? "   <-- EXCEEDS CAPACITY" : "");

    // Worst-case: whichever single source image compressed the least well.
    // More honest for margin planning than the blended average above, since
    // flight conditions (higher gain / more noise) tend to skew toward this end.
    std::vector<std::string> srcs;
    for (auto& r : all_frames)
        if (std::find(srcs.begin(), srcs.end(), r.src) == srcs.end()) srcs.push_back(r.src);
    if (srcs.size() > 1) {
        std::string worst_name; double worst_ratio = 1e18;
        for (auto& name : srcs) {
            long r_ = 0, c_ = 0;
            for (auto& r : all_frames) if (r.src == name) { r_ += r.raw_bytes; c_ += r.cmp_bytes; }
            double ratio = (double)r_ / c_;
            if (ratio < worst_ratio) { worst_ratio = ratio; worst_name = name; }
        }
        long wr = 0, wc = 0, wn = 0;
        for (auto& r : all_frames) if (r.src == worst_name) { wr += r.raw_bytes; wc += r.cmp_bytes; wn++; }
        double worst_cmp_mb = (wc / 1e6) / wn;
        double worst_gb = worst_cmp_mb * frames_30h / 1000.0;
        double worst_with_rs = worst_gb * 255.0 / 223.0;
        printf("\n  [worst-case: least-compressible source = %s, ratio %.3f:1]\n",
               worst_name.c_str(), worst_ratio);
        printf("  compressed volume:    %.1f GB\n", worst_gb);
        printf("  + RS(255,223) ~14%%:   %.1f GB   (vs 2000 GB SSD -> %.1f%% used)%s\n",
               worst_with_rs, 100.0 * worst_with_rs / 2000.0,
               (worst_with_rs > 2000.0) ? "   <-- EXCEEDS CAPACITY" : "");
    }

    std::cout << "\nPer-frame data written to bench_results.csv\n";
    bool ok = std::all_of(all_frames.begin(), all_frames.end(),
                          [](auto& r){ return r.verified; });
    return ok ? 0 : 2;
}
