// ============================================================================
// mhab_frame.h — one frame <-> the bytes of one .mhab file. No I/O, no threads.
//
//   encode:  pixels -> predict -> bit-shuffle -> LZ4 -> Reed-Solomon
//   decode:  the reverse, plus damage assessment per chunk
//
// WHY PREDICT + BIT-SHUFFLE. LZ4 only finds repeats, and sensor noise does not
// repeat, so it gains little on raw pixels. Subtracting the mean of the left and
// upper neighbours leaves small numbers, and storing bit 0 of every residual,
// then bit 1, ... gathers their mostly-zero high bits into long runs. The low
// zero bits that a 12-bit ADC leaves in 16-bit pixels are shifted out first.
// This step roughly doubles the ratio. zstd after it would save another 5-9 %
// but doubles the compressor's CPU time, so LZ4 stays.
//
// Only the ground side needs decode: define MHAB_WITH_DECODER before including.
// ============================================================================
#ifndef MHAB_FRAME_H
#define MHAB_FRAME_H

#include "mhab_rs_format.h"
#include "mhab_rs_codec.h"

#include <lz4.h>
#include <string>
#include <vector>

namespace mhab {
namespace detail {

inline uint16_t zigzag(uint16_t d)   { return uint16_t((d << 1) ^ uint16_t(int16_t(d) >> 15)); }
inline uint16_t unzigzag(uint16_t z) { return uint16_t((z >> 1) ^ uint16_t(-(z & 1))); }

inline void predict(const uint16_t* px, size_t w, size_t rows, int shift, uint16_t* out) {
    for (size_t y = 0; y < rows; ++y) {
        const uint16_t* c = px + y * w;
        const uint16_t* u = c - w;               // only read when y > 0
        uint16_t* o = out + y * w;
        o[0] = zigzag(uint16_t((c[0] >> shift) - (y ? u[0] >> shift : 0)));
        if (y == 0)
            for (size_t x = 1; x < w; ++x)
                o[x] = zigzag(uint16_t((c[x] >> shift) - (c[x-1] >> shift)));
        else
            for (size_t x = 1; x < w; ++x)
                o[x] = zigzag(uint16_t((c[x] >> shift)
                              - (((c[x-1] >> shift) + (u[x] >> shift)) >> 1)));
    }
}

inline void unpredict(const uint16_t* res, size_t w, size_t rows, int shift, uint16_t* px) {
    for (size_t y = 0; y < rows; ++y) {
        const uint16_t* r = res + y * w;
        uint16_t* c = px + y * w;
        const uint16_t* u = c - w;
        uint16_t left = uint16_t(unzigzag(r[0]) + (y ? u[0] >> shift : 0));
        c[0] = uint16_t(left << shift);
        for (size_t x = 1; x < w; ++x) {
            uint16_t pred = y ? uint16_t((uint32_t(left) + (u[x] >> shift)) >> 1) : left;
            left = uint16_t(unzigzag(r[x]) + pred);
            c[x] = uint16_t(left << shift);
        }
    }
}

// Transposes an 8x8 bit matrix held in a uint64_t. It is its own inverse.
inline uint64_t transpose8(uint64_t x) {
    uint64_t t;
    t = (x ^ (x >> 7))  & 0x00AA00AA00AA00AAull; x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCull; x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ull; x ^= t ^ (t << 28);
    return x;
}

inline size_t bitshuffled_bytes(size_t n) { return (n + 7) / 8 * 16; }

// 16 planes of ceil(n/8) bytes each, bit 0 first. A short last group is padded with zeros.
inline void bitshuffle(const uint16_t* in, size_t n, uint8_t* out) {
    const size_t plane = (n + 7) / 8;
    for (size_t g = 0; g < plane; ++g) {
        uint64_t lo = 0, hi = 0;
        const size_t m = std::min<size_t>(8, n - g * 8);
        for (size_t k = 0; k < m; ++k) {
            lo |= uint64_t(in[g*8 + k] & 0xFF) << (8 * k);
            hi |= uint64_t(in[g*8 + k] >> 8)   << (8 * k);
        }
        lo = transpose8(lo);
        hi = transpose8(hi);
        for (int b = 0; b < 8; ++b) {
            out[size_t(b)     * plane + g] = uint8_t(lo >> (8 * b));
            out[size_t(b + 8) * plane + g] = uint8_t(hi >> (8 * b));
        }
    }
}

inline void bitunshuffle(const uint8_t* in, size_t n, uint16_t* out) {
    const size_t plane = (n + 7) / 8;
    for (size_t g = 0; g < plane; ++g) {
        uint64_t lo = 0, hi = 0;
        for (int b = 0; b < 8; ++b) {
            lo |= uint64_t(in[size_t(b)     * plane + g]) << (8 * b);
            hi |= uint64_t(in[size_t(b + 8) * plane + g]) << (8 * b);
        }
        lo = transpose8(lo);
        hi = transpose8(hi);
        const size_t m = std::min<size_t>(8, n - g * 8);
        for (size_t k = 0; k < m; ++k)
            out[g*8 + k] = uint16_t(((lo >> (8 * k)) & 0xFF) | (((hi >> (8 * k)) & 0xFF) << 8));
    }
}

} // namespace detail

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------
struct FrameInfo {
    uint32_t frame_id = 0;
    uint64_t ts_ns    = 0;
    uint32_t width    = 0;
    uint32_t height   = 0;
};

inline size_t chunk_count(uint32_t w, uint32_t h) {
    const uint32_t rows = rows_per_chunk(w);
    return (size_t(h) + rows - 1) / rows;
}

inline bool frame_size_supported(uint32_t w, uint32_t h) {
    return w > 0 && h > 0 && w <= 65536 && chunk_count(w, h) <= MAX_CHUNKS;
}

// CRC of each chunk's raw pixels. Call this as soon as the frame arrives: it
// can only detect RAM corruption that happens after it runs.
inline std::vector<uint32_t> chunk_crcs(const uint16_t* px, uint32_t w, uint32_t h) {
    const uint32_t rows = rows_per_chunk(w);
    std::vector<uint32_t> out;
    for (uint32_t y = 0; y < h; y += rows)
        out.push_back(crc32(px + size_t(y) * w, size_t(std::min(rows, h - y)) * w * 2));
    return out;
}

class FrameEncoder {
public:
    // Returns the complete file contents, valid until the next call. The frame
    // size must satisfy frame_size_supported(). raw_crcs comes from chunk_crcs().
    const std::vector<uint8_t>& encode(const uint16_t* px, const FrameInfo& info,
                                       const std::vector<uint32_t>& raw_crcs) {
        const size_t w = info.width;
        const uint32_t rows = rows_per_chunk(info.width);

        FrameHeader h{};
        h.magic      = MAGIC;
        h.version    = FORMAT_VERSION;
        h.n_chunks   = uint16_t(raw_crcs.size());
        h.frame_id   = info.frame_id;
        h.ts_ns      = info.ts_ns;
        h.width      = info.width;
        h.height     = info.height;
        h.chunk_rows = rows;

        std::vector<ChunkDesc> desc(h.n_chunks);
        residual_.resize(size_t(rows) * w);
        planes_.resize(detail::bitshuffled_bytes(residual_.size()));
        const size_t bound = size_t(LZ4_compressBound(int(planes_.size())));

        payload_.resize(h.n_chunks * bound);
        size_t used = 0;
        for (size_t c = 0; c < desc.size(); ++c) {
            const uint32_t y = uint32_t(c) * rows;
            const size_t   r = std::min(rows, info.height - y), n = r * w;
            const uint16_t* p = px + size_t(y) * w;

            uint16_t any = 0;
            for (size_t i = 0; i < n; ++i) any |= p[i];
            const int shift = any ? __builtin_ctz(any) : 0;

            detail::predict(p, w, r, shift, residual_.data());
            detail::bitshuffle(residual_.data(), n, planes_.data());
            // Cannot fail: the destination always has room for the worst case.
            const size_t cmp = size_t(LZ4_compress_default(
                reinterpret_cast<const char*>(planes_.data()),
                reinterpret_cast<char*>(payload_.data() + used),
                int(detail::bitshuffled_bytes(n)), int(bound)));
            desc[c] = {uint32_t(cmp), crc32(payload_.data() + used, cmp),
                       raw_crcs[c], uint32_t(shift)};
            used += cmp;
        }

        const StripeLayout L = layout_for(used);
        h.payload_bytes = uint32_t(used);
        h.shard_bytes   = uint32_t(L.shard_bytes);
        h.n_stripes     = uint32_t(L.n_stripes);
        payload_bytes_  = used;

        // Lay the payload out stripe by stripe and append each stripe's parity.
        file_.assign(L.file_bytes(), 0);
        for (size_t s = 0; s < L.n_stripes; ++s) {
            uint8_t* stripe = file_.data() + META_DISK_BYTES + s * L.stripe_bytes();
            const size_t from = s * L.data_bytes();
            if (from < used)
                std::memcpy(stripe, payload_.data() + from, std::min(L.data_bytes(), used - from));
            rs_encode_stripe(stripe, L.shard_bytes, stripe + L.data_bytes());
        }

        uint8_t* meta = file_.data();
        std::memcpy(meta, &h, sizeof(h));
        std::memcpy(meta + sizeof(h), desc.data(), desc.size() * sizeof(ChunkDesc));
        h.crc32_meta = crc32(meta, META_CAPACITY);
        std::memcpy(meta, &h, sizeof(h));
        rs_encode_stripe(meta, META_SHARD, meta + META_CAPACITY);
        std::memcpy(file_.data() + file_.size() - META_DISK_BYTES, meta, META_DISK_BYTES);
        return file_;
    }

    size_t payload_bytes() const { return payload_bytes_; }   // of the last frame

private:
    std::vector<uint16_t> residual_;
    std::vector<uint8_t>  planes_, payload_, file_;
    size_t payload_bytes_ = 0;
};

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------
#ifdef MHAB_WITH_DECODER

enum class ChunkState : uint8_t {
    ok,            // bit-exact: matches the CRC taken at capture
    bit_repaired,  // one bit flipped in RAM before encoding; located by CRC and repaired
    suspect,       // decoded, but RAM corruption before encoding could not be repaired
    lost           // beyond repair on disk; these rows are zero
};

struct DecodedFrame {
    bool        readable = false;    // false: neither metadata copy survived
    std::string error;               // why, when !readable
    FrameHeader header{};
    std::vector<uint16_t>   pixels;  // width * height
    std::vector<ChunkState> chunks;
    RsStats     rs;

    size_t count(ChunkState s) const {
        return size_t(std::count(chunks.begin(), chunks.end(), s));
    }
    bool exact() const {
        return readable && count(ChunkState::ok) + count(ChunkState::bit_repaired) == chunks.size();
    }
    // Rows [first, last] covered by chunk c.
    uint32_t first_row(size_t c) const { return uint32_t(c) * header.chunk_rows; }
    uint32_t last_row(size_t c)  const {
        return std::min(header.height, first_row(c) + header.chunk_rows) - 1;
    }
};

namespace detail {

inline bool header_is_sane(const FrameHeader& h) {
    if (!frame_size_supported(h.width, h.height)) return false;
    if (h.chunk_rows != rows_per_chunk(h.width) || h.n_chunks != chunk_count(h.width, h.height))
        return false;
    const StripeLayout L = layout_for(h.payload_bytes);
    return h.shard_bytes == L.shard_bytes && h.n_stripes == L.n_stripes;
}

// Tries one metadata copy. On success fills `meta` with the repaired bytes.
inline bool read_metadata(const uint8_t* copy, std::vector<uint8_t>& meta,
                          RsStats& rs, std::string& error) {
    meta.assign(copy, copy + META_CODED);
    const RsStats st = rs_decode_stripe(meta.data(), META_SHARD, [](size_t) { return false; });
    FrameHeader h;
    std::memcpy(&h, meta.data(), sizeof(h));
    const uint32_t want = h.crc32_meta;
    FrameHeader zeroed = h;
    zeroed.crc32_meta = 0;
    std::memcpy(meta.data(), &zeroed, sizeof(zeroed));
    const bool crc_ok = crc32(meta.data(), META_CAPACITY) == want;
    std::memcpy(meta.data(), &h, sizeof(h));

    if (h.magic != MAGIC || !crc_ok) { error = "metadata unrecoverable"; return false; }
    if (h.version != FORMAT_VERSION) {
        error = "format v" + std::to_string(h.version) + ", this decoder reads v"
              + std::to_string(FORMAT_VERSION);
        return false;
    }
    if (!header_is_sane(h)) { error = "inconsistent header"; return false; }
    rs.add(st);
    return true;
}

inline bool all_bytes_are(const uint8_t* p, size_t n, uint8_t v) {
    return p[0] == v && std::memcmp(p, p + 1, n - 1) == 0;
}

} // namespace detail

// `file` is the .mhab contents and is repaired in place. bad_sectors[i] != 0
// marks 4 KiB sector i as unreadable; it may be shorter than the file.
inline DecodedFrame decode_frame(std::vector<uint8_t>& file, std::vector<uint8_t> bad_sectors = {}) {
    DecodedFrame out;
    std::vector<uint8_t> meta;
    out.error = "file shorter than its metadata";
    if (file.size() < META_DISK_BYTES) return out;
    if (!detail::read_metadata(file.data(), meta, out.rs, out.error) &&
        !detail::read_metadata(file.data() + file.size() - META_DISK_BYTES, meta, out.rs, out.error))
        return out;
    out.readable = true;
    out.error.clear();
    std::memcpy(&out.header, meta.data(), sizeof(FrameHeader));
    const FrameHeader& h = out.header;
    std::vector<ChunkDesc> desc(h.n_chunks);
    std::memcpy(desc.data(), meta.data() + sizeof(h), desc.size() * sizeof(ChunkDesc));

    // ---- which sectors are known to be bad ----
    const StripeLayout L = layout_for(h.payload_bytes);
    const size_t had = file.size();
    file.resize(L.file_bytes(), 0);
    bad_sectors.resize((file.size() + SECTOR - 1) / SECTOR, 0);
    for (size_t s = 0; s < bad_sectors.size(); ++s) {
        const uint8_t* p = file.data() + s * SECTOR;
        const size_t n = std::min(SECTOR, file.size() - s * SECTOR);
        if (s * SECTOR + n > had || detail::all_bytes_are(p, n, 0x00) || detail::all_bytes_are(p, n, 0xFF))
            bad_sectors[s] = 1;
    }

    // ---- Reed-Solomon, writing the payload out contiguously ----
    std::vector<uint8_t> payload(L.n_stripes * L.data_bytes());
    for (size_t s = 0; s < L.n_stripes; ++s) {
        const size_t base = META_DISK_BYTES + s * L.stripe_bytes();
        const size_t pay0 = s * L.data_bytes();
        // Padding after the payload is zero by definition, so it is never in doubt.
        const size_t pad = h.payload_bytes > pay0
                         ? std::min(L.data_bytes(), h.payload_bytes - pay0) : 0;
        std::memset(file.data() + base + pad, 0, L.data_bytes() - pad);
        out.rs.add(rs_decode_stripe(file.data() + base, L.shard_bytes, [&](size_t off) {
            return bad_sectors[(base + off) / SECTOR] && !(off >= pad && off < L.data_bytes());
        }));
        std::memcpy(payload.data() + pay0, file.data() + base, L.data_bytes());
    }

    // ---- decompress and judge each chunk ----
    const size_t w = h.width;
    out.pixels.assign(w * h.height, 0);
    out.chunks.assign(h.n_chunks, ChunkState::lost);
    std::vector<uint8_t>  planes(detail::bitshuffled_bytes(size_t(h.chunk_rows) * w));
    std::vector<uint16_t> residual(size_t(h.chunk_rows) * w);
    size_t off = 0;
    for (size_t c = 0; c < desc.size(); off += desc[c].cmp_bytes, ++c) {
        const ChunkDesc& d = desc[c];
        if (off + d.cmp_bytes > h.payload_bytes || d.shift > 15) break;   // table is nonsense
        const size_t rows = out.last_row(c) - out.first_row(c) + 1, n = rows * w;
        uint16_t* px = out.pixels.data() + size_t(out.first_row(c)) * w;
        uint8_t*  cmp = payload.data() + off;

        bool fixed_compressed = false;
        const uint32_t crc_cmp = crc32(cmp, d.cmp_bytes);
        if (crc_cmp != d.crc32_cmp) {
            const int64_t bit = crc32_find_single_bit(d.crc32_cmp, crc_cmp, d.cmp_bytes);
            if (bit < 0) continue;
            cmp[bit / 8] ^= uint8_t(1u << (bit % 8));
            fixed_compressed = true;
        }
        const size_t want = detail::bitshuffled_bytes(n);
        if (LZ4_decompress_safe(reinterpret_cast<const char*>(cmp),
                                reinterpret_cast<char*>(planes.data()),
                                int(d.cmp_bytes), int(want)) != int(want)) continue;
        detail::bitunshuffle(planes.data(), n, residual.data());
        detail::unpredict(residual.data(), w, rows, int(d.shift), px);

        const uint32_t crc_raw = crc32(px, n * 2);
        if (crc_raw == d.crc32_raw) {
            out.chunks[c] = fixed_compressed ? ChunkState::bit_repaired : ChunkState::ok;
            continue;
        }
        if (fixed_compressed) {              // the "single bit" was a coincidence
            std::fill(px, px + n, uint16_t(0));
            continue;
        }
        const int64_t bit = crc32_find_single_bit(d.crc32_raw, crc_raw, n * 2);
        if (bit >= 0) px[bit / 16] ^= uint16_t(1u << (bit % 16));
        out.chunks[c] = bit >= 0 ? ChunkState::bit_repaired : ChunkState::suspect;
    }
    return out;
}

#endif // MHAB_WITH_DECODER
} // namespace mhab
#endif // MHAB_FRAME_H
