// ============================================================================
// mhab_postflight.cpp — MHAB post-flight decoder (ground Linux PC)
//
// Decodes .mhab frame archives in parallel using mhab_frame.h, reads around
// bad sectors with pread(), optionally injects byte errors per codeword for
// RS verification, exports PGM or FITS images, and writes manifest.csv.
//
// Build:
//   g++ -O3 -std=c++17 mhab_postflight.cpp -o mhab_postflight -isystem ezpwd/c++ -llz4 -lpthread
//
// Usage:
//   mhab_postflight <archive_dir> [--out DIR=exported] [--format pgm|fits]
//                   [--threads N=hardware concurrency] [--no-export] [--inject N]
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#define MHAB_WITH_DECODER
#include "mhab_frame.h"

namespace fs = std::filesystem;

namespace {

struct Config {
    std::string archive_dir;
    std::string out_dir   = "exported";
    std::string format    = "pgm";
    int         threads   = 0;
    bool        do_export = true;
    int         inject    = 0;
};

struct Report {
    std::string   file;
    uint32_t      frame_id = 0;
    std::string   utc;
    uint32_t      width = 0;
    uint32_t      height = 0;
    std::string   status = "unreadable";
    std::string   error;
    std::string   lost_ranges;
    std::string   repaired_ranges;
    std::string   suspect_ranges;
    size_t        chunks_lost = 0;
    size_t        chunks_suspect = 0;
    size_t        chunks_repaired = 0;
    size_t        silent_errors = 0;
    bool          readable = false;
    bool          export_failed = false;
    uint64_t      file_bytes = 0;
    mhab::RsStats rs;
};

static void print_usage() {
    std::cerr <<
        "usage: mhab_postflight <archive_dir> [--out DIR] [--format pgm|fits] "
        "[--threads N] [--no-export] [--inject N]\n";
}

static bool parse_int(const std::string& s, int& out) {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < 0 || v > 1000000) return false;
    out = static_cast<int>(v);
    return true;
}

static bool parse_args(int argc, char** argv, Config& cfg) {
    if (argc < 2) return false;
    cfg.archive_dir = argv[1];
    if (cfg.archive_dir.empty() || cfg.archive_dir[0] == '-') return false;

    const unsigned hw = std::thread::hardware_concurrency();
    cfg.threads = static_cast<int>(hw > 0 ? hw : 1u);

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) {
            cfg.out_dir = argv[++i];
            if (cfg.out_dir.empty()) return false;
        } else if (a == "--format" && i + 1 < argc) {
            cfg.format = argv[++i];
            if (cfg.format != "pgm" && cfg.format != "fits") return false;
        } else if (a == "--threads" && i + 1 < argc) {
            if (!parse_int(argv[++i], cfg.threads) || cfg.threads <= 0) return false;
        } else if (a == "--no-export") {
            cfg.do_export = false;
        } else if (a == "--inject" && i + 1 < argc) {
            if (!parse_int(argv[++i], cfg.inject) || cfg.inject > mhab::RS_N) return false;
        } else {
            return false;
        }
    }
    return true;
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

static bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static bool read_all_pread(int fd, uint8_t* dst, size_t len, uint64_t offset, int& err_out) {
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, dst + done, len - done,
                                  static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            err_out = errno;
            return false;
        }
        if (n == 0) {
            err_out = EIO;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

// Reads file in 1 MiB pieces via pread. On EIO, falls back to 4096-byte sectors
// so unreadable sectors are zero-filled and marked rather than aborting the read.
static bool read_with_bad_sectors(const fs::path& path, std::vector<uint8_t>& data,
                                  std::vector<uint8_t>& bad_sectors, std::string& error) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        error = std::string("open: ") + std::strerror(errno);
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        const int err = errno;
        ::close(fd);
        error = std::string("fstat: ") + std::strerror(err);
        return false;
    }

    const size_t total = static_cast<size_t>(st.st_size);
    data.assign(total, 0);
    bad_sectors.assign((total + mhab::SECTOR - 1) / mhab::SECTOR, 0);

    constexpr size_t kPiece = 1u << 20;
    for (size_t off = 0; off < total; off += kPiece) {
        const size_t n = std::min(kPiece, total - off);
        int err = 0;
        if (read_all_pread(fd, data.data() + off, n, off, err)) continue;
        if (err != EIO) {
            ::close(fd);
            error = std::string("pread: ") + std::strerror(err);
            return false;
        }
        for (size_t soff = off; soff < off + n; soff += mhab::SECTOR) {
            const size_t sn = std::min(mhab::SECTOR, off + n - soff);
            int serr = 0;
            if (!read_all_pread(fd, data.data() + soff, sn, soff, serr)) {
                std::memset(data.data() + soff, 0, sn);
                bad_sectors[soff / mhab::SECTOR] = 1;
            }
        }
    }

    ::close(fd);
    return true;
}

static void corrupt_stripe(uint8_t* base, size_t S, int n, std::mt19937& rng) {
    std::array<int, mhab::RS_N> idx{};
    for (size_t i = 0; i < S; ++i) {
        for (int j = 0; j < mhab::RS_N; ++j) idx[j] = j;
        for (int k = 0; k < n; ++k) {
            std::uniform_int_distribution<int> dist(k, mhab::RS_N - 1);
            std::swap(idx[k], idx[dist(rng)]);
            const uint8_t flip = static_cast<uint8_t>(1u + (rng() % 255u));
            base[static_cast<size_t>(idx[k]) * S + i] ^= flip;
        }
    }
}

static void inject_errors(std::vector<uint8_t>& file, const mhab::FrameHeader& hdr, int n) {
    if (n <= 0) return;
    std::mt19937 rng(hdr.frame_id);

    if (file.size() >= mhab::META_CODED) {
        corrupt_stripe(file.data(), mhab::META_SHARD, n, rng);
    }
    if (file.size() >= 2 * mhab::META_DISK_BYTES) {
        corrupt_stripe(file.data() + file.size() - mhab::META_DISK_BYTES,
                       mhab::META_SHARD, n, rng);
    }

    const mhab::StripeLayout L = mhab::layout_for(hdr.payload_bytes);
    for (size_t s = 0; s < L.n_stripes; ++s) {
        const size_t base = mhab::META_DISK_BYTES + s * L.stripe_bytes();
        if (base + L.stripe_bytes() <= file.size()) {
            corrupt_stripe(file.data() + base, L.shard_bytes, n, rng);
        }
    }
}

static std::string row_ranges_for(const mhab::DecodedFrame& dec, mhab::ChunkState state) {
    std::ostringstream oss;
    bool in_range = false;
    uint32_t start = 0;
    uint32_t end = 0;
    auto flush = [&]() {
        if (!in_range) return;
        if (oss.tellp() > 0) oss << ';';
        oss << start << '-' << end;
        in_range = false;
    };

    for (size_t c = 0; c < dec.chunks.size(); ++c) {
        if (dec.chunks[c] != state) {
            flush();
            continue;
        }
        const uint32_t r0 = dec.first_row(c);
        const uint32_t r1 = dec.last_row(c);
        if (!in_range) {
            start = r0;
            end = r1;
            in_range = true;
        } else if (r0 == end + 1) {
            end = r1;
        } else {
            flush();
            start = r0;
            end = r1;
            in_range = true;
        }
    }
    flush();
    return oss.str();
}

static size_t count_lost_rows(const mhab::DecodedFrame& dec) {
    size_t lost = 0;
    for (size_t c = 0; c < dec.chunks.size(); ++c) {
        if (dec.chunks[c] == mhab::ChunkState::lost) {
            lost += static_cast<size_t>(dec.last_row(c) - dec.first_row(c) + 1);
        }
    }
    return lost;
}

static bool write_pgm16(const std::string& path, const std::vector<uint16_t>& px,
                        uint32_t w, uint32_t h) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P5\n" << w << " " << h << "\n65535\n";
    std::vector<uint8_t> be(px.size() * 2);
    for (size_t i = 0; i < px.size(); ++i) {
        be[2 * i]     = static_cast<uint8_t>(px[i] >> 8);
        be[2 * i + 1] = static_cast<uint8_t>(px[i] & 0xFFu);
    }
    f.write(reinterpret_cast<const char*>(be.data()), static_cast<std::streamsize>(be.size()));
    f.flush();
    return f.good();
}

static void append_fits_card(std::string& header, const std::string& card) {
    std::string c = card;
    if (c.size() > 80) c.resize(80);
    else c.append(80 - c.size(), ' ');
    header.append(c);
}

static std::string fits_card_int(const char* key, long long value) {
    char buf[81];
    std::snprintf(buf, sizeof(buf), "%-8s= %20lld", key, value);
    return buf;
}

static std::string fits_card_bool(const char* key, bool value) {
    char buf[81];
    std::snprintf(buf, sizeof(buf), "%-8s= %20c", key, value ? 'T' : 'F');
    return buf;
}

static std::string fits_card_str(const char* key, const std::string& value) {
    char buf[81];
    std::snprintf(buf, sizeof(buf), "%-8s= '%s'", key, value.c_str());
    return buf;
}

static bool write_fits16(const std::string& path, const mhab::DecodedFrame& dec,
                         const std::string& utc) {
    std::string header;
    header.reserve(2880);
    append_fits_card(header, fits_card_bool("SIMPLE", true));
    append_fits_card(header, fits_card_int("BITPIX", 16));
    append_fits_card(header, fits_card_int("NAXIS", 2));
    append_fits_card(header, fits_card_int("NAXIS1", dec.header.width));
    append_fits_card(header, fits_card_int("NAXIS2", dec.header.height));
    append_fits_card(header, fits_card_int("BSCALE", 1));
    append_fits_card(header, fits_card_int("BZERO", 32768));
    append_fits_card(header, fits_card_str("DATE-OBS", utc));
    append_fits_card(header, fits_card_int("FRAMEID", dec.header.frame_id));
    append_fits_card(header, fits_card_str("TS_NS", std::to_string(dec.header.ts_ns)));
    append_fits_card(header, fits_card_int("LOSTROWS", static_cast<long long>(count_lost_rows(dec))));
    append_fits_card(header, fits_card_str("ROWORDER", "TOP-DOWN"));
    append_fits_card(header, "END");

    const size_t hpad = (2880 - (header.size() % 2880)) % 2880;
    header.append(hpad, ' ');

    std::vector<uint8_t> be(dec.pixels.size() * 2);
    for (size_t i = 0; i < dec.pixels.size(); ++i) {
        const uint16_t s = static_cast<uint16_t>(dec.pixels[i] ^ 0x8000u);
        be[2 * i]     = static_cast<uint8_t>(s >> 8);
        be[2 * i + 1] = static_cast<uint8_t>(s & 0xFFu);
    }

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(reinterpret_cast<const char*>(be.data()), static_cast<std::streamsize>(be.size()));
    const size_t dpad = (2880 - (be.size() % 2880)) % 2880;
    if (dpad > 0) {
        std::vector<char> zeros(dpad, 0);
        f.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
    f.flush();
    return f.good();
}

static Report process_file(const fs::path& path, const Config& cfg) {
    Report r;
    r.file = path.filename().string();

    std::vector<uint8_t> raw_file;
    std::vector<uint8_t> bad_sectors;
    if (!read_with_bad_sectors(path, raw_file, bad_sectors, r.error)) {
        return r;
    }
    r.file_bytes = static_cast<uint64_t>(raw_file.size());

    mhab::DecodedFrame clean;
    if (cfg.inject > 0) {
        std::vector<uint8_t> clean_copy = raw_file;
        clean = mhab::decode_frame(clean_copy, bad_sectors);
        if (!clean.readable) {
            r.error = clean.error;
            return r;
        }
        inject_errors(raw_file, clean.header, cfg.inject);
    }

    mhab::DecodedFrame dec = mhab::decode_frame(raw_file, bad_sectors);
    r.rs = dec.rs;
    if (!dec.readable) {
        r.error = dec.error;
        return r;
    }

    r.readable = true;
    r.frame_id = dec.header.frame_id;
    r.utc = format_utc_iso(dec.header.ts_ns);
    r.width = dec.header.width;
    r.height = dec.header.height;
    r.chunks_lost = dec.count(mhab::ChunkState::lost);
    r.chunks_suspect = dec.count(mhab::ChunkState::suspect);
    r.chunks_repaired = dec.count(mhab::ChunkState::bit_repaired);
    r.lost_ranges = row_ranges_for(dec, mhab::ChunkState::lost);
    r.repaired_ranges = row_ranges_for(dec, mhab::ChunkState::bit_repaired);
    r.suspect_ranges = row_ranges_for(dec, mhab::ChunkState::suspect);

    if (r.chunks_lost > 0) r.status = "partial";
    else if (r.chunks_suspect > 0) r.status = "suspect";
    else if (r.chunks_repaired > 0) r.status = "repaired_ram";
    else r.status = "exact";

    if (cfg.inject > 0) {
        for (size_t c = 0; c < dec.chunks.size(); ++c) {
            if (dec.chunks[c] != mhab::ChunkState::ok &&
                dec.chunks[c] != mhab::ChunkState::bit_repaired) {
                continue;
            }
            if (c >= clean.chunks.size()) {
                ++r.silent_errors;
                continue;
            }
            const size_t y0 = dec.first_row(c);
            const size_t y1 = dec.last_row(c);
            const size_t w = dec.header.width;
            bool match = (clean.header.width == dec.header.width &&
                          clean.header.height == dec.header.height);
            if (match) {
                const size_t first = y0 * w;
                const size_t count = (y1 - y0 + 1) * w;
                match = std::memcmp(dec.pixels.data() + first,
                                    clean.pixels.data() + first,
                                    count * sizeof(uint16_t)) == 0;
            }
            if (!match) ++r.silent_errors;
        }
    }

    if (cfg.do_export && r.chunks_lost < dec.chunks.size()) {
        char base[64];
        std::snprintf(base, sizeof(base), "frame_%08u%s.%s",
                      r.frame_id,
                      ends_with(r.file, ".partial.mhab") ? "_partial" : "",
                      cfg.format.c_str());
        const std::string out_path = cfg.out_dir + "/" + base;
        const bool ok = (cfg.format == "fits")
            ? write_fits16(out_path, dec, r.utc)
            : write_pgm16(out_path, dec.pixels, r.width, r.height);
        if (!ok) {
            r.export_failed = true;
            std::cerr << "  [" << r.file << "] export failed: " << out_path << "\n";
        }
    }

    return r;
}

} // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        print_usage();
        return 1;
    }

    std::vector<fs::path> files;
    std::error_code ec;
    if (fs::is_directory(cfg.archive_dir, ec)) {
        for (const auto& e : fs::directory_iterator(cfg.archive_dir, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".mhab") {
                files.push_back(e.path());
            }
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        std::cerr << "no .mhab files in " << cfg.archive_dir << "\n";
        return 1;
    }

    if (cfg.do_export) {
        fs::create_directories(cfg.out_dir, ec);
        if (ec) {
            std::cerr << "cannot create output directory " << cfg.out_dir << ": "
                      << ec.message() << "\n";
            return 1;
        }
    }

    std::vector<Report> reports(files.size());
    std::atomic<size_t> next_idx{0};
    const size_t n_workers = std::min<size_t>(static_cast<size_t>(cfg.threads), files.size());

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
        workers.emplace_back([&]() {
            while (true) {
                const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= files.size()) break;
                try {
                    reports[idx] = process_file(files[idx], cfg);
                } catch (const std::exception& e) {
                    reports[idx].file = files[idx].filename().string();
                    reports[idx].status = "unreadable";
                    reports[idx].error = e.what();
                }
            }
        });
    }
    for (auto& t : workers) t.join();
    const double secs = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();

    mhab::RsStats total_rs;
    size_t exact_frames = 0;
    size_t unreadable = 0;
    size_t lost_chunks = 0;
    size_t suspect_chunks = 0;
    size_t ram_repaired = 0;
    size_t silent_errors = 0;
    size_t export_errors = 0;
    uint64_t total_bytes = 0;

    for (const auto& r : reports) {
        total_rs.add(r.rs);
        total_bytes += r.file_bytes;
        lost_chunks += r.chunks_lost;
        suspect_chunks += r.chunks_suspect;
        ram_repaired += r.chunks_repaired;
        silent_errors += r.silent_errors;
        if (r.export_failed) ++export_errors;
        if (!r.readable) ++unreadable;
        else if (r.chunks_lost == 0 && r.chunks_suspect == 0) ++exact_frames;

        if (r.status == "unreadable") {
            std::cout << "  [" << r.file << "] unreadable: " << r.error << "\n";
        } else if (r.status != "exact") {
            if (!r.lost_ranges.empty()) {
                std::cout << "  [" << r.file << "] lost rows " << r.lost_ranges << "\n";
            }
            if (!r.repaired_ranges.empty()) {
                std::cout << "  [" << r.file << "] RAM bit flip repaired in rows "
                          << r.repaired_ranges << "\n";
            }
            if (!r.suspect_ranges.empty()) {
                std::cout << "  [" << r.file << "] suspect rows " << r.suspect_ranges
                          << " (RAM corruption before encoding)\n";
            }
        }
    }

    if (cfg.do_export) {
        std::ofstream manifest(cfg.out_dir + "/manifest.csv");
        if (!manifest) {
            std::cerr << "failed to write manifest.csv\n";
            ++export_errors;
        } else {
            manifest << "file,frame_id,utc,width,height,status,lost_rows,repaired_rows,"
                        "suspect_rows,codewords_corrected,codewords_failed\n";
            for (const auto& r : reports) {
                manifest << r.file << ','
                         << r.frame_id << ','
                         << r.utc << ','
                         << r.width << ','
                         << r.height << ','
                         << r.status << ','
                         << r.lost_ranges << ','
                         << r.repaired_ranges << ','
                         << r.suspect_ranges << ','
                         << r.rs.corrected << ','
                         << r.rs.failed << '\n';
            }
            manifest.flush();
            if (!manifest.good()) ++export_errors;
        }
    }

    const double mb_per_s = secs > 0.0 ? (static_cast<double>(total_bytes) / 1e6) / secs : 0.0;
    std::cout << std::flush;
    std::printf(
        "\n==== DECODE SUMMARY ====\n"
        "  frames:              %zu\n"
        "  exact:               %zu   (bit-identical to capture, RAM repairs included)\n"
        "  unreadable:          %zu\n"
        "  chunks lost:         %zu\n"
        "  chunks suspect:      %zu   (RAM corruption before encoding)\n"
        "  RAM bits repaired:   %zu\n"
        "  codewords:           %zu\n"
        "    clean:             %zu\n"
        "    corrected by RS:   %zu  (%zu bytes repaired)\n"
        "    unrecoverable:     %zu\n"
        "  throughput:          %.1f MB/s over %.1f s\n",
        files.size(), exact_frames, unreadable, lost_chunks, suspect_chunks,
        ram_repaired, total_rs.codewords, total_rs.clean,
        total_rs.corrected, total_rs.bytes_corrected, total_rs.failed,
        mb_per_s, secs);

    if (cfg.inject > 0) {
        const bool pass = (cfg.inject <= mhab::RS_T)
            ? (exact_frames == files.size() && total_rs.failed == 0 && silent_errors == 0)
            : (silent_errors == 0 && exact_frames == 0);
        std::printf("  silent errors:       %zu\n", silent_errors);
        std::printf("  DS-07 (%d errors/codeword, t=%d): %s\n",
                    cfg.inject, mhab::RS_T, pass ? "PASS" : "FAIL");
        return pass ? 0 : 2;
    }

    return (exact_frames == files.size() && export_errors == 0) ? 0 : 2;
}
