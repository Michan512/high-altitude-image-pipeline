// ============================================================================
// mhab_ramsim.cpp — MHAB flight program with deterministic RAM fault injection
//
// NOT FOR FLIGHT. For test bench validation only.
//
// Why the hook works: writer_thread_fn() calls FrameEncoder::encode() after
// the capture CRC has been computed and after the frame has waited in the ring
// buffer. Replacing FrameEncoder with RamFaultEncoder injects faults right
// where real RAM corruption (or encoded-buffer corruption) would occur, while
// leaving mhab_inflight.cpp completely unmodified.
//
// Build (same flags as mhab_inflight):
//   g++ -O3 -std=c++17 mhab_ramsim.cpp -o mhab_ramsim -lsqlite3 -llz4 -lpthread $(pkg-config --cflags --libs opencv4)
// ============================================================================

#include "mhab_frame.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace mhab {

namespace ramsim {

class RamLog {
public:
    RamLog() {
        const char* path = std::getenv("MHAB_RAM_LOG");
        if (!path || path[0] == '\0') {
            std::cerr << "[ramsim] ERROR: MHAB_RAM_LOG is not set\n" << std::flush;
            std::_Exit(1);
        }
        out_.open(path, std::ios::out | std::ios::trunc);
        if (!out_) {
            std::cerr << "[ramsim] ERROR: cannot open MHAB_RAM_LOG for writing: "
                      << path << "\n" << std::flush;
            std::_Exit(1);
        }
        out_ << "file,frame_id,scenario,chunks,bits_flipped\n" << std::flush;
    }

    void write(uint32_t frame_id, const char* scenario,
               const std::string& chunks, size_t bits_flipped) {
        char fname[32];
        std::snprintf(fname, sizeof(fname), "frame_%08u.mhab", frame_id);
        out_ << fname << ',' << frame_id << ',' << scenario << ','
             << chunks << ',' << bits_flipped << '\n' << std::flush;
    }

private:
    std::ofstream out_;
};

// Opened before main() so a missing or unwritable log path fails immediately
// rather than throwing from encode() in the writer thread.
static RamLog g_ram_log;

inline void chunk_byte_range(size_t c, uint32_t w, uint32_t h,
                             size_t& byte_off, size_t& byte_len) {
    const uint32_t rows = rows_per_chunk(w);
    const uint32_t y0 = uint32_t(c) * rows;
    const size_t r = std::min(rows, h - y0);
    byte_off = size_t(y0) * w * 2;
    byte_len = r * w * 2;
}

} // namespace ramsim

class RamFaultEncoder : public FrameEncoder {
public:
    const std::vector<uint8_t>& encode(const uint16_t* px,
                                       const FrameInfo& info,
                                       const std::vector<uint32_t>& raw_crcs) {
        const uint32_t scenario = (info.frame_id - 1u) % 6u;
        const size_t n_chunks = raw_crcs.size();
        std::mt19937 rng(info.frame_id);

        if (scenario == 5) {
            const std::vector<uint8_t>& clean = FrameEncoder::encode(px, info, raw_crcs);
            damaged_ = clean;
            size_t flipped = 0;
            if (damaged_.size() >= sizeof(FrameHeader)) {
                FrameHeader hdr{};
                std::memcpy(&hdr, damaged_.data(), sizeof(hdr));
                const size_t S = hdr.shard_bytes;
                const size_t n_stripes = hdr.n_stripes;
                const size_t total_cw = n_stripes * S;
                const size_t target = std::min<size_t>(32, total_cw);
                std::set<std::pair<size_t, size_t>> used;
                std::uniform_int_distribution<size_t> stripe_dist(0, n_stripes - 1);
                std::uniform_int_distribution<size_t> col_dist(0, S - 1);
                std::uniform_int_distribution<size_t> shard_dist(0, RS_N - 1);
                std::uniform_int_distribution<int> bit_dist(0, 7);
                while (used.size() < target) {
                    const size_t s = stripe_dist(rng);
                    const size_t col = col_dist(rng);
                    if (!used.emplace(s, col).second) continue;
                    const size_t shard = shard_dist(rng);
                    const size_t off = META_DISK_BYTES + s * RS_N * S + shard * S + col;
                    if (off < damaged_.size()) {
                        damaged_[off] ^= uint8_t(1u << bit_dist(rng));
                        ++flipped;
                    }
                }
            }
            ramsim::g_ram_log.write(info.frame_id, "encoded_buffer", "", flipped);
            return damaged_;
        }

        // In mhab_inflight.cpp, px points into a mutable CapturedFrame::pixels vector.
        uint8_t* raw = reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(px));
        const char* name = "none";
        std::string chunks_str;
        size_t bits_flipped = 0;

        if (n_chunks > 0) {
            std::uniform_int_distribution<size_t> chunk_dist(0, n_chunks - 1);
            switch (scenario) {
            case 0:
                name = "none";
                break;
            case 1: {
                name = "one_bit";
                const size_t c = chunk_dist(rng);
                size_t off = 0, len = 0;
                ramsim::chunk_byte_range(c, info.width, info.height, off, len);
                std::uniform_int_distribution<size_t> bit_pos(0, len * 8 - 1);
                const size_t b = bit_pos(rng);
                raw[off + b / 8] ^= uint8_t(1u << (b % 8));
                chunks_str = std::to_string(c);
                bits_flipped = 1;
                break;
            }
            case 2: {
                name = "one_bit_every_chunk";
                for (size_t c = 0; c < n_chunks; ++c) {
                    size_t off = 0, len = 0;
                    ramsim::chunk_byte_range(c, info.width, info.height, off, len);
                    std::uniform_int_distribution<size_t> bit_pos(0, len * 8 - 1);
                    const size_t b = bit_pos(rng);
                    raw[off + b / 8] ^= uint8_t(1u << (b % 8));
                    if (!chunks_str.empty()) chunks_str += ';';
                    chunks_str += std::to_string(c);
                    ++bits_flipped;
                }
                break;
            }
            case 3: {
                name = "two_bits";
                const size_t c = chunk_dist(rng);
                size_t off = 0, len = 0;
                ramsim::chunk_byte_range(c, info.width, info.height, off, len);
                std::uniform_int_distribution<size_t> bit_pos(0, len * 8 - 1);
                const size_t b0 = bit_pos(rng);
                size_t b1 = bit_pos(rng);
                while (len * 8 > 1 && b1 == b0) b1 = bit_pos(rng);
                raw[off + b0 / 8] ^= uint8_t(1u << (b0 % 8));
                raw[off + b1 / 8] ^= uint8_t(1u << (b1 % 8));
                chunks_str = std::to_string(c);
                bits_flipped = 2;
                break;
            }
            case 4: {
                name = "burst_64B";
                const size_t c = chunk_dist(rng);
                size_t off = 0, len = 0;
                ramsim::chunk_byte_range(c, info.width, info.height, off, len);
                const size_t burst = std::min<size_t>(64, len);
                std::uniform_int_distribution<size_t> start_dist(0, len - burst);
                std::uniform_int_distribution<int> byte_dist(1, 255);
                const size_t s = start_dist(rng);
                for (size_t i = 0; i < burst; ++i) {
                    const uint8_t m = uint8_t(byte_dist(rng));
                    raw[off + s + i] ^= m;
                    bits_flipped += size_t(__builtin_popcount(m));
                }
                chunks_str = std::to_string(c);
                break;
            }
            default:
                break;
            }
        }

        ramsim::g_ram_log.write(info.frame_id, name, chunks_str, bits_flipped);
        return FrameEncoder::encode(px, info, raw_crcs);
    }

private:
    std::vector<uint8_t> damaged_;
};

} // namespace mhab

#define FrameEncoder RamFaultEncoder
#include "mhab_inflight.cpp"
