// ============================================================================
// mhab_inflight.cpp — MHAB in-flight image archiver (Raspberry Pi CM5)
//
// Captures 16-bit solar telescope frames (replayed from disk here in place of
// the camera SDK), computes per-chunk CRCs immediately after capture, encodes
// each frame with mhab_frame.h (predict + bit-shuffle + LZ4 + RS(255,223)),
// writes atomically to the archive (with optional fallback directory), and
// logs frame metadata to SQLite (WAL).
//
// Build:
//   g++ -O3 -std=c++17 mhab_inflight.cpp -o mhab_inflight -lsqlite3 -llz4 -lpthread $(pkg-config --cflags --libs opencv4)
//
// Usage:
//   mhab_inflight [--source DIR=gray16bit_linear] [--archive DIR=mhab_archive]
//                 [--fallback DIR] [--pattern mission|steady]
//                 [--burst-frames N=11] [--burst-fps X=27] [--burst-interval SECS=6]
//                 [--slow-below PCT=20] [--stop-below PCT=2] [--max-temp C=80]
//                 [--ring N=24] [--frames N]
// ============================================================================

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#include <sqlite3.h>
#include <opencv2/opencv.hpp>

#include "mhab_frame.h"

#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1u << 0)
#endif

namespace fs = std::filesystem;
using SteadyClock = std::chrono::steady_clock;
using SystemClock = std::chrono::system_clock;

static volatile std::sig_atomic_t g_stop = 0;

static void signal_handler(int) {
    g_stop = 1;
}

namespace {

struct Config {
    std::string source_dir   = "gray16bit_linear";
    std::string archive_dir  = "mhab_archive";
    std::string fallback_dir;
    std::string pattern      = "mission";
    int         burst_frames   = 11;
    double      burst_fps      = 27.0;
    double      burst_interval = 6.0;
    double      slow_below     = 20.0;
    double      stop_below     = 2.0;
    double      max_temp       = 80.0;
    size_t      ring_capacity  = 24;
    uint64_t    max_frames     = 0;
};

struct CapturedFrame {
    uint32_t              id = 0;
    uint64_t              burst = 0;
    uint64_t              ts_ns = 0;
    SteadyClock::time_point capture_steady{};
    uint32_t              width = 0;
    uint32_t              height = 0;
    std::vector<uint16_t> pixels;
    std::vector<uint32_t> raw_crcs;
};

struct DbRow {
    uint32_t    frame_id = 0;
    uint64_t    ts_ns = 0;
    std::string utc;
    uint32_t    width = 0;
    uint32_t    height = 0;
    uint64_t    raw_bytes = 0;
    uint64_t    compressed_bytes = 0;
    uint64_t    file_bytes = 0;
    std::string file;
};

struct RunStats {
    std::atomic<uint64_t> captured{0};
    std::atomic<uint64_t> written{0};
    std::atomic<uint64_t> dropped{0};
    std::atomic<uint64_t> failed{0};

    // Updated only by the writer thread; read in main after join.
    double   enc_ms_sum   = 0.0;
    double   enc_ms_max   = 0.0;
    double   write_ms_sum = 0.0;
    double   write_ms_max = 0.0;
    int64_t  lat_ms_max   = 0;
    uint64_t total_raw    = 0;
    uint64_t total_cmp    = 0;
    uint64_t total_file   = 0;
};

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t capacity = 0) : capacity_(capacity) {}

    // Never blocks. When full (capacity > 0), drops the oldest item and returns false.
    bool push(T item) {
        bool dropped = false;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (closed_) return false;
            if (capacity_ > 0 && q_.size() >= capacity_) {
                q_.pop_front();
                dropped = true;
            }
            q_.push_back(std::move(item));
            if (q_.size() > high_water_) high_water_ = q_.size();
        }
        cv_.notify_one();
        return !dropped;
    }

    bool pop(T& out) {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this] { return !q_.empty() || closed_; });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

    bool pop_all(std::deque<T>& out) {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this] { return !q_.empty() || closed_; });
        if (q_.empty()) return false;
        out.clear();
        out.swap(q_);
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    size_t high_water() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return high_water_;
    }

    size_t capacity() const { return capacity_; }

private:
    size_t                  capacity_;
    mutable std::mutex      mtx_;
    std::condition_variable cv_;
    std::deque<T>           q_;
    bool                    closed_ = false;
    size_t                  high_water_ = 0;
};

static uint64_t now_system_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            SystemClock::now().time_since_epoch()).count());
}

static int64_t now_steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        SteadyClock::now().time_since_epoch()).count();
}

static std::string format_utc_iso(uint64_t ts_ns) {
    const std::time_t secs = static_cast<std::time_t>(ts_ns / 1000000000ULL);
    const unsigned ms = static_cast<unsigned>((ts_ns / 1000000ULL) % 1000ULL);
    std::tm tm{};
    gmtime_r(&secs, &tm);
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03uZ",
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec, ms);
    return buf;
}

static std::string frame_filename(uint32_t id) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "frame_%08u.mhab", id);
    return buf;
}

static void write_all_ignore(int fd, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        const ssize_t n = ::write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return;
        }
        p += n;
        len -= static_cast<size_t>(n);
    }
}

// Entries are written and fsynced by a thread of their own: a stalled disk is
// exactly when faults get logged, and it must not hold up the capture thread.
class FaultLog {
public:
    FaultLog(std::string archive_dir, std::string fallback_dir)
        : archive_dir_(std::move(archive_dir)), fallback_dir_(std::move(fallback_dir)),
          thread_([this] { run(); }) {}

    ~FaultLog() {
        lines_.close();
        thread_.join();
    }

    void append(const std::string& component, const std::string& message) {
        std::cerr << "[Fault] " + component + ": " + message + "\n";
        std::string safe = message;
        for (char& c : safe) {
            if (c == '\n' || c == '\r') c = ' ';
            else if (c == '"') c = '\'';
        }
        lines_.push(format_utc_iso(now_system_ns()) + "," + component + ",\"" + safe + "\"\n");
    }

private:
    void run() {
        std::string line;
        while (lines_.pop(line)) {
            append_to_dir(archive_dir_, line);
            if (!fallback_dir_.empty()) append_to_dir(fallback_dir_, line);
        }
    }

    static void append_to_dir(const std::string& dir, const std::string& line) {
        if (dir.empty()) return;
        const std::string path = dir + "/fault_log.csv";
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) return;
        write_all_ignore(fd, line.data(), line.size());
        (void)::fsync(fd);
        (void)::close(fd);
    }

    std::string archive_dir_;
    std::string fallback_dir_;
    BoundedQueue<std::string> lines_;
    std::thread thread_;   // last member: starts once the others exist
};

static void sd_notify_send(const char* msg) {
    const char* sock_path = std::getenv("NOTIFY_SOCKET");
    if (!sock_path || sock_path[0] == '\0' || !msg) return;

    const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return;

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    const size_t raw_len = std::strlen(sock_path);
    socklen_t addr_len = 0;

    if (sock_path[0] == '@') {
        if (raw_len > sizeof(addr.sun_path)) {
            ::close(fd);
            return;
        }
        addr.sun_path[0] = '\0';
        std::memcpy(addr.sun_path + 1, sock_path + 1, raw_len - 1);
        addr_len = static_cast<socklen_t>(offsetof(struct sockaddr_un, sun_path) + raw_len);
    } else {
        if (raw_len >= sizeof(addr.sun_path)) {
            ::close(fd);
            return;
        }
        std::memcpy(addr.sun_path, sock_path, raw_len + 1);
        addr_len = static_cast<socklen_t>(offsetof(struct sockaddr_un, sun_path) + raw_len + 1);
    }

    (void)::sendto(fd, msg, std::strlen(msg), MSG_NOSIGNAL,
                   reinterpret_cast<const struct sockaddr*>(&addr), addr_len);
    ::close(fd);
}

static void print_usage() {
    std::cerr <<
        "usage: mhab_inflight [options]\n"
        "  --source DIR          source directory of 16-bit grayscale images (default: gray16bit_linear)\n"
        "  --archive DIR         primary archive directory (default: mhab_archive)\n"
        "  --fallback DIR        optional fallback directory (e.g. SD card)\n"
        "  --pattern MODE        mission|steady (default: mission)\n"
        "  --burst-frames N      frames per burst in mission mode (default: 11)\n"
        "  --burst-fps X         frame rate within a burst (default: 27)\n"
        "  --burst-interval S    seconds between burst starts (default: 6)\n"
        "  --slow-below PCT      double interval when free disk < PCT (default: 20)\n"
        "  --stop-below PCT      pause imaging when free disk <= PCT (default: 2)\n"
        "  --max-temp C          double interval when CPU temp > C (default: 80)\n"
        "  --ring N              bounded frame ring capacity (default: 24)\n"
        "  --frames N            stop after N captured frames (default: 0 = until signal)\n";
}

static bool parse_uint64(const std::string& s, uint64_t& out) {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

static bool parse_double(const std::string& s, double& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || !end || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

static bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](std::string& val) -> bool {
            if (i + 1 >= argc) return false;
            val = argv[++i];
            return true;
        };
        std::string v;
        if (a == "--source") {
            if (!need_val(cfg.source_dir) || cfg.source_dir.empty()) return false;
        } else if (a == "--archive") {
            if (!need_val(cfg.archive_dir) || cfg.archive_dir.empty()) return false;
        } else if (a == "--fallback") {
            if (!need_val(cfg.fallback_dir) || cfg.fallback_dir.empty()) return false;
        } else if (a == "--pattern") {
            if (!need_val(cfg.pattern)) return false;
            if (cfg.pattern != "mission" && cfg.pattern != "steady") return false;
        } else if (a == "--burst-frames") {
            uint64_t n = 0;
            if (!need_val(v) || !parse_uint64(v, n) || n == 0 || n > 100000) return false;
            cfg.burst_frames = static_cast<int>(n);
        } else if (a == "--burst-fps") {
            if (!need_val(v) || !parse_double(v, cfg.burst_fps) || cfg.burst_fps <= 0.0) return false;
        } else if (a == "--burst-interval") {
            if (!need_val(v) || !parse_double(v, cfg.burst_interval) || cfg.burst_interval <= 0.0) return false;
        } else if (a == "--slow-below") {
            if (!need_val(v) || !parse_double(v, cfg.slow_below) || cfg.slow_below < 0.0 || cfg.slow_below > 100.0) return false;
        } else if (a == "--stop-below") {
            if (!need_val(v) || !parse_double(v, cfg.stop_below) || cfg.stop_below < 0.0 || cfg.stop_below > 100.0) return false;
        } else if (a == "--max-temp") {
            if (!need_val(v) || !parse_double(v, cfg.max_temp)) return false;
        } else if (a == "--ring") {
            uint64_t n = 0;
            if (!need_val(v) || !parse_uint64(v, n) || n == 0) return false;
            cfg.ring_capacity = static_cast<size_t>(n);
        } else if (a == "--frames") {
            if (!need_val(v) || !parse_uint64(v, cfg.max_frames)) return false;
        } else {
            return false;
        }
    }
    return true;
}

// Extracts numeric frame ID from "frame_<digits>" followed by .mhab, .mhab.tmp, or .partial.mhab.
static bool parse_frame_filename(const std::string& name, uint64_t& id, bool& is_tmp) {
    constexpr const char* kPrefix = "frame_";
    constexpr size_t kPrefixLen = 6;
    if (name.compare(0, kPrefixLen, kPrefix) != 0) return false;

    size_t pos = kPrefixLen;
    while (pos < name.size() && std::isdigit(static_cast<unsigned char>(name[pos]))) ++pos;
    if (pos == kPrefixLen) return false;

    const std::string rest = name.substr(pos);
    if (rest == ".mhab" || rest == ".partial.mhab") {
        is_tmp = false;
    } else if (rest == ".mhab.tmp") {
        is_tmp = true;
    } else {
        return false;
    }

    return parse_uint64(name.substr(kPrefixLen, pos - kPrefixLen), id);
}

static bool scan_archive_dir(const std::string& dir, uint64_t& max_id, uint64_t& count) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec || !fs::is_directory(dir, ec)) return false;
    if (::access(dir.c_str(), R_OK | W_OK | X_OK) != 0) return false;

    std::vector<fs::path> entries;
    fs::directory_iterator it(dir, ec);
    if (ec) return false;
    for (const auto& e : it) {
        std::error_code rec;
        if (e.is_regular_file(rec)) entries.push_back(e.path());
    }

    for (const auto& p : entries) {
        const std::string fname = p.filename().string();
        uint64_t id = 0;
        bool is_tmp = false;
        if (!parse_frame_filename(fname, id, is_tmp)) continue;
        if (id > max_id) max_id = id;

        if (is_tmp) {
            std::error_code sec;
            const auto sz = fs::file_size(p, sec);
            if (!sec && sz == 0) {
                fs::remove(p, sec);
            } else {
                const std::string base = fname.substr(0, fname.size() - std::strlen(".mhab.tmp"));
                const fs::path dst = p.parent_path() / (base + ".partial.mhab");
                fs::rename(p, dst, sec);
                if (!sec) ++count;
            }
        } else {
            ++count;
        }
    }
    return true;
}

static bool prepare_archives(const Config& cfg, uint32_t& next_id_out) {
    uint64_t max_id = 0;
    uint64_t existing = 0;

    const bool primary_ok = scan_archive_dir(cfg.archive_dir, max_id, existing);
    bool fallback_ok = true;
    if (!cfg.fallback_dir.empty()) {
        fallback_ok = scan_archive_dir(cfg.fallback_dir, max_id, existing);
    }

    if (!primary_ok) {
        if (cfg.fallback_dir.empty() || !fallback_ok) {
            std::cerr << "[Main] cannot create/read/write archive directory "
                      << cfg.archive_dir << "\n";
            return false;
        }
        std::cerr << "[Main] archive directory " << cfg.archive_dir
                  << " unusable; continuing with fallback " << cfg.fallback_dir << "\n";
        max_id = std::max<uint64_t>(max_id, 50000000ULL);
    }

    const uint64_t next_id = max_id + 1;
    if (next_id > UINT32_MAX) {
        std::cerr << "[Main] next frame ID exceeds uint32_t range\n";
        return false;
    }
    next_id_out = static_cast<uint32_t>(next_id);
    std::cout << "[Main] archive has " << existing << " frames; next id "
              << next_id_out << "\n";
    return true;
}

static std::vector<cv::Mat> load_source_images(const std::string& dir) {
    std::vector<fs::path> paths;
    std::error_code ec;
    if (fs::is_directory(dir, ec)) {
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            if (e.is_regular_file(ec)) paths.push_back(e.path());
        }
    }
    std::sort(paths.begin(), paths.end());

    std::vector<cv::Mat> images;
    for (const auto& p : paths) {
        cv::Mat img = cv::imread(p.string(), cv::IMREAD_UNCHANGED);
        if (img.empty() || img.type() != CV_16UC1 ||
            !mhab::frame_size_supported(static_cast<uint32_t>(img.cols),
                                        static_cast<uint32_t>(img.rows))) {
            std::cerr << "[Capture] skipping " << p.filename().string()
                      << ": not single-channel 16-bit\n";
            continue;
        }
        if (!img.isContinuous()) img = img.clone();
        images.push_back(std::move(img));
    }
    return images;
}

// Pure pacing policy: 0 pauses imaging; otherwise multiplies the burst interval.
static int interval_factor(double free_pct, double cpu_temp_c, const Config& cfg) {
    if (free_pct <= cfg.stop_below) return 0;
    int factor = 1;
    if (free_pct < cfg.slow_below) factor *= 2;
    if (free_pct < cfg.slow_below / 2.0) factor *= 2;
    if (cpu_temp_c > cfg.max_temp) factor *= 2;
    return factor;
}

static double disk_free_pct(const std::string& dir) {
    struct statvfs st{};
    if (::statvfs(dir.c_str(), &st) != 0 || st.f_blocks == 0) return 100.0;
    return 100.0 * static_cast<double>(st.f_bavail) / static_cast<double>(st.f_blocks);
}

static double read_cpu_temp_c() {
    std::ifstream in("/sys/class/thermal/thermal_zone0/temp");
    if (!in) return 0.0;
    long milli = 0;
    if (!(in >> milli)) return 0.0;
    return static_cast<double>(milli) / 1000.0;
}

static bool sleep_until_or_stop(SteadyClock::time_point deadline,
                                std::atomic<int64_t>& heartbeat_ns) {
    constexpr auto kSlice = std::chrono::milliseconds(50);
    while (!g_stop) {
        heartbeat_ns.store(now_steady_ns(), std::memory_order_relaxed);
        const auto now = SteadyClock::now();
        if (now >= deadline) return true;
        const auto remaining = deadline - now;
        std::this_thread::sleep_for(remaining < kSlice ? remaining : kSlice);
    }
    return false;
}

// Stand-in for the Player One camera SDK grab call. Replace this function to
// pull pixels from the camera; everything downstream stays the same.
static void grab_frame_pixels(const std::vector<cv::Mat>& images, uint64_t index,
                              std::vector<uint16_t>& pixels, uint32_t& w, uint32_t& h) {
    const cv::Mat& img = images[index % images.size()];
    w = static_cast<uint32_t>(img.cols);
    h = static_cast<uint32_t>(img.rows);
    const size_t n = static_cast<size_t>(w) * h;
    pixels.resize(n);
    std::memcpy(pixels.data(), img.ptr<uint16_t>(0), n * sizeof(uint16_t));
}

// Writes data to dir/name.tmp, fsyncs, places it without overwriting, and fsyncs dir.
// Returns empty string on success, or an error description on failure.
static std::string write_file_atomic(const std::string& dir, const std::string& name,
                                     const std::vector<uint8_t>& data) {
    const std::string tmp = dir + "/" + name + ".tmp";
    const std::string fin = dir + "/" + name;

    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return std::string("open: ") + std::strerror(errno);

    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            const int err = errno;
            ::close(fd);
            ::unlink(tmp.c_str());
            return std::string("write: ") + std::strerror(err);
        }
        off += static_cast<size_t>(n);
    }

    if (::fsync(fd) != 0) {
        const int err = errno;
        ::close(fd);
        ::unlink(tmp.c_str());
        return std::string("fsync: ") + std::strerror(err);
    }
    if (::close(fd) != 0) {
        const int err = errno;
        ::unlink(tmp.c_str());
        return std::string("close: ") + std::strerror(err);
    }

    bool placed = false;
    int r = -1;
#ifdef SYS_renameat2
    r = static_cast<int>(::syscall(SYS_renameat2, AT_FDCWD, tmp.c_str(),
                                   AT_FDCWD, fin.c_str(), RENAME_NOREPLACE));
#else
    errno = ENOSYS;
#endif
    if (r == 0) {
        placed = true;
    } else if (errno == EINVAL || errno == ENOSYS) {
        if (::link(tmp.c_str(), fin.c_str()) == 0) {
            ::unlink(tmp.c_str());
            placed = true;
        } else if (errno == EPERM) {
            if (::access(fin.c_str(), F_OK) == 0) {
                errno = EEXIST;
            } else if (::rename(tmp.c_str(), fin.c_str()) == 0) {
                placed = true;
            }
        }
    }
    if (!placed) {
        const int err = errno;
        ::unlink(tmp.c_str());
        return std::string("rename: ") + std::strerror(err);
    }

    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return std::string("open dir: ") + std::strerror(errno);
    const int fs_rc = ::fsync(dfd);
    const int fs_err = errno;
    ::close(dfd);
    if (fs_rc != 0) return std::string("dir fsync: ") + std::strerror(fs_err);

    return {};
}

static bool db_check(sqlite3* db, int rc, int ok_rc, const char* what,
                     bool& fault_logged, FaultLog& fault_log) {
    if (rc == ok_rc) return true;
    const std::string msg = std::string(what) + ": "
                          + (db ? sqlite3_errmsg(db) : sqlite3_errstr(rc));
    std::cerr << "[DB Error] " << msg << "\n";
    if (!fault_logged) {
        fault_logged = true;
        fault_log.append("DB", msg);
    }
    return false;
}

static void db_thread_fn(const Config& cfg, BoundedQueue<DbRow>& db_q,
                         FaultLog& fault_log, std::atomic<bool>& done) {
    const std::string db_path = cfg.archive_dir + "/mission_data.db";
    sqlite3* db = nullptr;
    sqlite3_stmt* stmt = nullptr;
    bool fault_logged = false;

    const int open_rc = sqlite3_open(db_path.c_str(), &db);
    if (!db_check(db, open_rc, SQLITE_OK, "open", fault_logged, fault_log)) {
        if (db) {
            sqlite3_close(db);
            db = nullptr;
        }
    } else {
        db_check(db, sqlite3_exec(db, "PRAGMA journal_mode=WAL;", nullptr, nullptr, nullptr),
                 SQLITE_OK, "PRAGMA journal_mode=WAL", fault_logged, fault_log);
        db_check(db, sqlite3_exec(db, "PRAGMA synchronous=NORMAL;", nullptr, nullptr, nullptr),
                 SQLITE_OK, "PRAGMA synchronous=NORMAL", fault_logged, fault_log);
        db_check(db, sqlite3_busy_timeout(db, 5000),
                 SQLITE_OK, "busy_timeout", fault_logged, fault_log);

        const char* schema =
            "CREATE TABLE IF NOT EXISTS frames_v3 ("
            "  frame_id INTEGER PRIMARY KEY,"
            "  ts_ns INTEGER NOT NULL,"
            "  utc TEXT NOT NULL,"
            "  width INTEGER NOT NULL,"
            "  height INTEGER NOT NULL,"
            "  raw_bytes INTEGER NOT NULL,"
            "  compressed_bytes INTEGER NOT NULL,"
            "  file_bytes INTEGER NOT NULL,"
            "  file TEXT NOT NULL"
            ");";
        const bool schema_ok = db_check(db, sqlite3_exec(db, schema, nullptr, nullptr, nullptr),
                                        SQLITE_OK, "CREATE TABLE", fault_logged, fault_log);
        if (schema_ok) {
            const char* ins =
                "INSERT INTO frames_v3 "
                "(frame_id, ts_ns, utc, width, height, raw_bytes, compressed_bytes, file_bytes, file) "
                "VALUES (?,?,?,?,?,?,?,?,?);";
            if (!db_check(db, sqlite3_prepare_v2(db, ins, -1, &stmt, nullptr),
                          SQLITE_OK, "prepare", fault_logged, fault_log)) {
                if (stmt) {
                    sqlite3_finalize(stmt);
                    stmt = nullptr;
                }
            }
        }
    }

    std::deque<DbRow> batch;
    while (db_q.pop_all(batch)) {
        if (!db || !stmt) {
            batch.clear();
            continue;
        }
        const bool begun = db_check(db, sqlite3_exec(db, "BEGIN;", nullptr, nullptr, nullptr),
                                    SQLITE_OK, "BEGIN", fault_logged, fault_log);
        for (const auto& r : batch) {
            db_check(db, sqlite3_reset(stmt), SQLITE_OK, "reset", fault_logged, fault_log);
            db_check(db, sqlite3_clear_bindings(stmt), SQLITE_OK, "clear_bindings", fault_logged, fault_log);
            db_check(db, sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(r.frame_id)),
                     SQLITE_OK, "bind frame_id", fault_logged, fault_log);
            db_check(db, sqlite3_bind_int64(stmt, 2, static_cast<sqlite3_int64>(r.ts_ns)),
                     SQLITE_OK, "bind ts_ns", fault_logged, fault_log);
            db_check(db, sqlite3_bind_text(stmt, 3, r.utc.c_str(), -1, SQLITE_TRANSIENT),
                     SQLITE_OK, "bind utc", fault_logged, fault_log);
            db_check(db, sqlite3_bind_int64(stmt, 4, static_cast<sqlite3_int64>(r.width)),
                     SQLITE_OK, "bind width", fault_logged, fault_log);
            db_check(db, sqlite3_bind_int64(stmt, 5, static_cast<sqlite3_int64>(r.height)),
                     SQLITE_OK, "bind height", fault_logged, fault_log);
            db_check(db, sqlite3_bind_int64(stmt, 6, static_cast<sqlite3_int64>(r.raw_bytes)),
                     SQLITE_OK, "bind raw_bytes", fault_logged, fault_log);
            db_check(db, sqlite3_bind_int64(stmt, 7, static_cast<sqlite3_int64>(r.compressed_bytes)),
                     SQLITE_OK, "bind compressed_bytes", fault_logged, fault_log);
            db_check(db, sqlite3_bind_int64(stmt, 8, static_cast<sqlite3_int64>(r.file_bytes)),
                     SQLITE_OK, "bind file_bytes", fault_logged, fault_log);
            db_check(db, sqlite3_bind_text(stmt, 9, r.file.c_str(), -1, SQLITE_TRANSIENT),
                     SQLITE_OK, "bind file", fault_logged, fault_log);
            db_check(db, sqlite3_step(stmt), SQLITE_DONE, "step", fault_logged, fault_log);
        }
        if (begun) {
            db_check(db, sqlite3_exec(db, "COMMIT;", nullptr, nullptr, nullptr),
                     SQLITE_OK, "COMMIT", fault_logged, fault_log);
        }
        batch.clear();
    }

    if (stmt) sqlite3_finalize(stmt);
    if (db) sqlite3_close(db);
    done.store(true, std::memory_order_release);
}

static void capture_thread_fn(const Config& cfg, const std::vector<cv::Mat>& images,
                              uint32_t next_id, BoundedQueue<CapturedFrame>& frame_q,
                              FaultLog& fault_log, RunStats& stats,
                              std::atomic<int64_t>& heartbeat_ns,
                              std::atomic<bool>& done) {
    const bool is_steady = (cfg.pattern == "steady");
    const int burst_len = is_steady ? 1 : cfg.burst_frames;
    const auto base_interval = is_steady
        ? std::chrono::duration<double>(0.667)
        : std::chrono::duration<double>(cfg.burst_interval);
    const auto frame_step = is_steady
        ? base_interval
        : std::chrono::duration<double>(1.0 / cfg.burst_fps);

    auto burst_start = SteadyClock::now();
    uint64_t captured = 0;
    uint64_t burst_num = 0;
    int prev_factor = 1;

    while (!g_stop && (cfg.max_frames == 0 || captured < cfg.max_frames)) {
        if (!sleep_until_or_stop(burst_start, heartbeat_ns)) break;

        const double free_pct = disk_free_pct(cfg.archive_dir);
        const double temp_c = read_cpu_temp_c();
        const int factor = interval_factor(free_pct, temp_c, cfg);
        if (factor != prev_factor) {
            std::ostringstream oss;
            oss << "pacing factor " << prev_factor << " -> " << factor
                << " (free=" << std::fixed << std::setprecision(1) << free_pct
                << "%, temp=" << temp_c << " C)";
            fault_log.append("Capture", oss.str());
            prev_factor = factor;
        }
        if (factor == 0) {
            burst_start += std::chrono::duration_cast<SteadyClock::duration>(base_interval);
            continue;
        }

        ++burst_num;
        bool drop_logged_in_burst = false;
        for (int k = 0; k < burst_len && !g_stop; ++k) {
            if (cfg.max_frames > 0 && captured >= cfg.max_frames) break;
            if (k > 0) {
                const auto deadline = burst_start +
                    std::chrono::duration_cast<SteadyClock::duration>(frame_step * k);
                if (!sleep_until_or_stop(deadline, heartbeat_ns)) break;
            }
            heartbeat_ns.store(now_steady_ns(), std::memory_order_relaxed);

            CapturedFrame f;
            f.id = next_id++;
            f.burst = burst_num;
            f.capture_steady = SteadyClock::now();
            f.ts_ns = now_system_ns();
            grab_frame_pixels(images, captured, f.pixels, f.width, f.height);
            // Compute raw CRCs immediately so RAM corruption while queued is detectable.
            f.raw_crcs = mhab::chunk_crcs(f.pixels.data(), f.width, f.height);

            ++captured;
            stats.captured.fetch_add(1, std::memory_order_relaxed);
            if (!frame_q.push(std::move(f))) {
                stats.dropped.fetch_add(1, std::memory_order_relaxed);
                if (!drop_logged_in_burst) {
                    drop_logged_in_burst = true;
                    fault_log.append("Capture",
                                     "ring buffer full, dropped frame in burst " + std::to_string(burst_num));
                }
            }
        }
        burst_start += std::chrono::duration_cast<SteadyClock::duration>(base_interval * factor);
    }

    done.store(true, std::memory_order_release);
}

static void writer_thread_fn(const Config& cfg, BoundedQueue<CapturedFrame>& frame_q,
                             BoundedQueue<DbRow>& db_q, FaultLog& fault_log,
                             RunStats& stats, std::atomic<int64_t>& busy_since_ns,
                             std::atomic<bool>& done) {
    // Lower priority so sun-tracking software wins CPU on the CM5.
    (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(::syscall(SYS_gettid)), 10);

    mhab::FrameEncoder encoder;
    bool primary_ok = true;
    uint64_t last_primary_probe_burst = 0;
    uint64_t last_fallback_burst = 0;

    CapturedFrame f;
    while (frame_q.pop(f)) {
        struct BusyGuard {
            std::atomic<int64_t>& ts;
            explicit BusyGuard(std::atomic<int64_t>& t) : ts(t) {
                ts.store(now_steady_ns(), std::memory_order_relaxed);
            }
            ~BusyGuard() { ts.store(0, std::memory_order_relaxed); }
        } guard(busy_since_ns);

        try {
            mhab::FrameInfo info;
            info.frame_id = f.id;
            info.ts_ns = f.ts_ns;
            info.width = f.width;
            info.height = f.height;

            const auto t_enc0 = SteadyClock::now();
            const std::vector<uint8_t>& file_bytes =
                encoder.encode(f.pixels.data(), info, f.raw_crcs);
            const auto t_enc1 = SteadyClock::now();

            const std::string fname = frame_filename(f.id);
            std::string stored_file;
            std::string last_err;
            bool stored = false;

            const auto t_wr0 = SteadyClock::now();
            if (primary_ok) {
                for (int attempt = 0; attempt < 2 && !stored; ++attempt) {
                    last_err = write_file_atomic(cfg.archive_dir, fname, file_bytes);
                    if (last_err.empty()) {
                        stored = true;
                        stored_file = fname;
                    }
                }
                if (!stored) {
                    primary_ok = false;
                    last_primary_probe_burst = f.burst;
                    fault_log.append("Writer", "archive storage failed: " + last_err);
                }
            } else if (f.burst != last_primary_probe_burst) {
                last_primary_probe_burst = f.burst;
                last_err = write_file_atomic(cfg.archive_dir, fname, file_bytes);
                if (last_err.empty()) {
                    primary_ok = true;
                    stored = true;
                    stored_file = fname;
                    fault_log.append("Writer", "archive storage recovered");
                }
            } else {
                last_err = "archive storage unavailable";
            }

            if (!stored && !cfg.fallback_dir.empty() && f.burst != last_fallback_burst) {
                // The fallback may be the system disk, so never fill it completely.
                const std::string fb_err =
                    disk_free_pct(cfg.fallback_dir) <= cfg.stop_below
                        ? std::string("nearly full")
                        : write_file_atomic(cfg.fallback_dir, fname, file_bytes);
                if (fb_err.empty()) {
                    last_fallback_burst = f.burst;
                    stored = true;
                    stored_file = cfg.fallback_dir + "/" + fname;
                } else {
                    last_err = "fallback " + fb_err + " (primary: " + last_err + ")";
                }
            }
            const auto t_wr1 = SteadyClock::now();

            if (!stored) {
                stats.failed.fetch_add(1, std::memory_order_relaxed);
                std::cerr << "[Writer] frame " << f.id << " failed: " << last_err << "\n";
                continue;
            }

            const double enc_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
            const double wr_ms  = std::chrono::duration<double, std::milli>(t_wr1 - t_wr0).count();
            const int64_t lat_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                t_wr1 - f.capture_steady).count();

            stats.written.fetch_add(1, std::memory_order_relaxed);
            stats.enc_ms_sum += enc_ms;
            if (enc_ms > stats.enc_ms_max) stats.enc_ms_max = enc_ms;
            stats.write_ms_sum += wr_ms;
            if (wr_ms > stats.write_ms_max) stats.write_ms_max = wr_ms;
            if (lat_ms > stats.lat_ms_max) stats.lat_ms_max = lat_ms;
            stats.total_raw  += static_cast<uint64_t>(f.pixels.size()) * 2ULL;
            stats.total_cmp  += static_cast<uint64_t>(encoder.payload_bytes());
            stats.total_file += static_cast<uint64_t>(file_bytes.size());

            DbRow row;
            row.frame_id = f.id;
            row.ts_ns = f.ts_ns;
            row.utc = format_utc_iso(f.ts_ns);
            row.width = f.width;
            row.height = f.height;
            row.raw_bytes = static_cast<uint64_t>(f.pixels.size()) * 2ULL;
            row.compressed_bytes = static_cast<uint64_t>(encoder.payload_bytes());
            row.file_bytes = static_cast<uint64_t>(file_bytes.size());
            row.file = std::move(stored_file);
            db_q.push(std::move(row));
        } catch (const std::exception& e) {
            stats.failed.fetch_add(1, std::memory_order_relaxed);
            std::cerr << "[Writer] frame " << f.id << " failed: " << e.what() << "\n";
        }
    }

    done.store(true, std::memory_order_release);
}

} // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        print_usage();
        return 1;
    }

    struct sigaction sa{};
    sa.sa_handler = signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);

    struct sigaction sa_ign{};
    sa_ign.sa_handler = SIG_IGN;
    sigemptyset(&sa_ign.sa_mask);
    sa_ign.sa_flags = 0;
    ::sigaction(SIGPIPE, &sa_ign, nullptr);
    ::sigaction(SIGHUP, &sa_ign, nullptr);

    uint32_t next_id = 1;
    if (!prepare_archives(cfg, next_id)) return 1;

    const std::vector<cv::Mat> images = load_source_images(cfg.source_dir);
    if (images.empty()) {
        std::cerr << "[Capture] no usable 16-bit images in " << cfg.source_dir << "\n";
        return 1;
    }

    FaultLog fault_log(cfg.archive_dir, cfg.fallback_dir);
    fault_log.append("Main", "started, next id " + std::to_string(next_id));

    BoundedQueue<CapturedFrame> frame_q(cfg.ring_capacity);
    BoundedQueue<DbRow> db_q(0);
    RunStats stats;

    std::atomic<int64_t> capture_hb_ns{now_steady_ns()};
    std::atomic<int64_t> writer_busy_since_ns{0};
    std::atomic<bool> capture_done{false};
    std::atomic<bool> writer_done{false};
    std::atomic<bool> db_done{false};

    std::thread t_db(db_thread_fn, std::cref(cfg), std::ref(db_q),
                     std::ref(fault_log), std::ref(db_done));
    std::thread t_wri(writer_thread_fn, std::cref(cfg), std::ref(frame_q), std::ref(db_q),
                      std::ref(fault_log), std::ref(stats), std::ref(writer_busy_since_ns),
                      std::ref(writer_done));
    std::thread t_cap(capture_thread_fn, std::cref(cfg), std::cref(images), next_id,
                      std::ref(frame_q), std::ref(fault_log), std::ref(stats),
                      std::ref(capture_hb_ns), std::ref(capture_done));

    sd_notify_send("READY=1");

    bool stopping_notified = false;
    bool frame_q_closed = false;
    bool db_q_closed = false;
    std::string last_stall;   // empty = healthy
    constexpr int64_t kCaptureStaleNs = 5LL * 1000000000LL;
    constexpr int64_t kWriterStaleNs  = 10LL * 1000000000LL;

    while (true) {
        if (g_stop && !stopping_notified) {
            stopping_notified = true;
            sd_notify_send("STOPPING=1");
        }

        if (!frame_q_closed && capture_done.load(std::memory_order_acquire)) {
            if (!stopping_notified) {
                stopping_notified = true;
                sd_notify_send("STOPPING=1");
            }
            t_cap.join();
            frame_q.close();
            frame_q_closed = true;
        }
        if (frame_q_closed && !db_q_closed && writer_done.load(std::memory_order_acquire)) {
            t_wri.join();
            db_q.close();
            db_q_closed = true;
        }
        if (db_q_closed && db_done.load(std::memory_order_acquire)) {
            t_db.join();
            break;
        }

        const int64_t now = now_steady_ns();
        const int64_t busy = writer_busy_since_ns.load(std::memory_order_relaxed);
        std::string stall;
        if (!capture_done.load(std::memory_order_acquire) &&
            now - capture_hb_ns.load(std::memory_order_relaxed) > kCaptureStaleNs) {
            stall = "capture thread unresponsive (>5 s)";
        } else if (busy > 0 && now - busy > kWriterStaleNs) {
            stall = "writer thread stalled (>10 s)";
        }
        // Resume the pings if the stall clears before systemd acts: a slow disk
        // that recovered is no reason to restart and lose the queued frames.
        if (stall.empty() != last_stall.empty()) {
            fault_log.append("Watchdog", stall.empty() ? "recovered: " + last_stall
                                                       : stall + "; watchdog pings paused");
        }
        last_stall = stall;
        if (stall.empty()) sd_notify_send("WATCHDOG=1");

        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }

    if (!stopping_notified) sd_notify_send("STOPPING=1");
    fault_log.append("Main", "clean stop");

    const uint64_t captured = stats.captured.load(std::memory_order_relaxed);
    const uint64_t written  = stats.written.load(std::memory_order_relaxed);
    const uint64_t dropped  = stats.dropped.load(std::memory_order_relaxed);
    const uint64_t failed   = stats.failed.load(std::memory_order_relaxed);

    std::cout << "[Main] frames captured=" << captured
              << " written=" << written
              << " dropped=" << dropped
              << " failed=" << failed << "\n";

    if (written > 0) {
        const double enc_avg = stats.enc_ms_sum / static_cast<double>(written);
        const double wr_avg  = stats.write_ms_sum / static_cast<double>(written);
        char line[256];
        std::snprintf(line, sizeof(line),
                      "[Main] encode ms avg=%.1f max=%.1f, write ms avg=%.1f max=%.1f, latency ms max=%lld\n",
                      enc_avg, stats.enc_ms_max, wr_avg, stats.write_ms_max,
                      static_cast<long long>(stats.lat_ms_max));
        std::cout << line;

        std::cout << "[Main] ring high water=" << frame_q.high_water()
                  << "/" << frame_q.capacity() << "\n";

        const double ratio = stats.total_cmp > 0
            ? static_cast<double>(stats.total_raw) / static_cast<double>(stats.total_cmp)
            : 0.0;
        const double file_raw = stats.total_raw > 0
            ? static_cast<double>(stats.total_file) / static_cast<double>(stats.total_raw)
            : 0.0;
        const double avg_file = static_cast<double>(stats.total_file) / static_cast<double>(written);
        const double interval_s = (cfg.pattern == "steady") ? 0.667 : cfg.burst_interval;
        const double frames_per_burst = (cfg.pattern == "steady") ? 1.0 : static_cast<double>(cfg.burst_frames);
        const uint64_t flight_frames = static_cast<uint64_t>(
            std::llround((14.0 * 3600.0 / interval_s) * frames_per_burst));
        const double flight_gb = (avg_file * static_cast<double>(flight_frames)) / 1e9;
        std::snprintf(line, sizeof(line),
                      "[Main] compression %.3f:1, file/raw=%.3f, 14 h flight (%llu frames) = %.1f GB\n",
                      ratio, file_raw, static_cast<unsigned long long>(flight_frames), flight_gb);
        std::cout << line;
    }

    return failed == 0 ? 0 : 2;
}
