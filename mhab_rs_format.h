// ============================================================================
// mhab_rs_format.h — MHAB frame container format, version 3
//
// SINGLE SOURCE OF TRUTH for the on-disk layout. The encoder (flight) and the
// decoder (ground) both include this file; never copy these constants. If you
// change anything that affects the bytes on disk, bump FORMAT_VERSION.
//
// FILE LAYOUT (one file per frame, "frame_00000001.mhab")
//
//   [ metadata copy A : 4096 B ]
//   [ stripe 0        : 223*S B of payload, then 32*S B of parity ]
//   [ stripe 1 ... stripe n_stripes-1 ]
//   [ metadata copy B : 4096 B, identical to A ]
//
//   payload  = the compressed chunks back to back, zero-padded to fill the
//              last stripe. S = shard_bytes, stored in the header.
//   metadata = FrameHeader + ChunkDesc[n_chunks], protected as one small stripe
//              with S = 16 (4080 B) and zero-padded to 4096 B.
//
// STRIPES. A stripe is 255 "shards" of S bytes. Codeword i is byte i of every
// shard, so neighbouring bytes on disk always belong to different codewords.
// That gives burst protection with no interleave pass and no copying: the
// payload is written as is and the parity follows it. S is at least 4096 for a
// real frame, so one lost 4 KiB sector costs each codeword at most 1 byte.
//
//   RS(255,223) repairs, per codeword: 16 bad bytes at unknown positions, or
//   32 at known positions (sectors the SSD refused to read, a truncated file,
//   or sectors that read back as all 0x00 / all 0xFF).
//
//   Beyond that limit the damage is spread too: one unrepairable codeword has
//   its bad bytes all over its stripe (about 1 MiB of file), so it can cost
//   every chunk stored there. Other stripes are not affected.
//
// CHUNKS. Each chunk is a band of whole rows (about 1 MiB of pixels),
// compressed on its own. If one is unrecoverable the frame loses that band of
// rows and nothing else.
//
// WHAT IS PROTECTED WHERE
//   on the SSD                 Reed-Solomon repairs it.
//   in RAM, capture -> encode  Reed-Solomon cannot help: the damage is encoded
//                              as if it were data. crc32_raw is taken at
//                              capture, so the damage is detected, and a single
//                              flipped bit per chunk is located from the CRC
//                              and repaired after the flight
//                              (see crc32_find_single_bit).
// ============================================================================
#ifndef MHAB_RS_FORMAT_H
#define MHAB_RS_FORMAT_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "format is little-endian");

namespace mhab {

static constexpr uint32_t MAGIC          = 0x4D484142;  // 'MHAB'
static constexpr uint16_t FORMAT_VERSION = 3;

static constexpr int RS_N      = 255;            // codeword bytes = shards per stripe
static constexpr int RS_K      = 223;            // data bytes per codeword
static constexpr int RS_PARITY = RS_N - RS_K;    // 32
static constexpr int RS_T      = RS_PARITY / 2;  // 16 repairable errors, unknown position

static constexpr size_t SECTOR           = 4096;
static constexpr size_t SHARD_ALIGN      = 16;       // SIMD vector width
static constexpr size_t CHUNK_RAW_TARGET = 1u << 20;

static constexpr size_t META_SHARD      = 16;
static constexpr size_t META_CAPACITY   = RS_K * META_SHARD;  // 3568 B of header + table
static constexpr size_t META_CODED      = RS_N * META_SHARD;  // 4080
static constexpr size_t META_DISK_BYTES = SECTOR;

#pragma pack(push, 1)
struct FrameHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t n_chunks;
    uint32_t crc32_meta;     // CRC32 of the META_CAPACITY bytes with this field zero
    uint32_t frame_id;
    uint64_t ts_ns;          // capture time, ns since the Unix epoch, UTC
    uint32_t width;
    uint32_t height;         // pixels are always 16-bit, one channel
    uint32_t chunk_rows;     // rows per chunk; the last chunk may have fewer
    uint32_t payload_bytes;  // compressed bytes, before padding
    uint32_t shard_bytes;    // S
    uint32_t n_stripes;
    uint32_t reserved[4];    // zero
};

struct ChunkDesc {
    uint32_t cmp_bytes;
    uint32_t crc32_cmp;      // of the compressed bytes
    uint32_t crc32_raw;      // of the raw pixels, taken at capture
    uint32_t shift;          // low zero bits removed from every pixel (12-bit ADC: 4)
};
#pragma pack(pop)

static_assert(sizeof(FrameHeader) == 64, "FrameHeader layout drifted");
static_assert(sizeof(ChunkDesc)   == 16, "ChunkDesc layout drifted");

static constexpr size_t MAX_CHUNKS = (META_CAPACITY - sizeof(FrameHeader)) / sizeof(ChunkDesc);

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------
inline uint32_t rows_per_chunk(uint32_t width) {
    return std::max<uint32_t>(1, uint32_t(CHUNK_RAW_TARGET / (size_t(width) * 2)));
}

struct StripeLayout {
    size_t shard_bytes;
    size_t n_stripes;
    size_t data_bytes()   const { return RS_K * shard_bytes; }
    size_t stripe_bytes() const { return RS_N * shard_bytes; }
    size_t file_bytes()   const { return 2 * META_DISK_BYTES + n_stripes * stripe_bytes(); }
};

// As many stripes as possible while keeping S >= one sector. All stripes share
// one S, so the padding stays below 223*16 bytes per stripe.
inline StripeLayout layout_for(size_t payload_bytes) {
    size_t n = std::max<size_t>(1, payload_bytes / (RS_K * SECTOR));
    size_t s = (payload_bytes + n * RS_K - 1) / (n * RS_K);
    s = std::max(SHARD_ALIGN, (s + SHARD_ALIGN - 1) / SHARD_ALIGN * SHARD_ALIGN);
    return {s, n};
}

// ---------------------------------------------------------------------------
// CRC32 (IEEE 802.3, same as zlib), 8 bytes per step
// ---------------------------------------------------------------------------
namespace detail {
constexpr std::array<std::array<uint32_t, 256>, 8> make_crc_tables() {
    std::array<std::array<uint32_t, 256>, 8> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        t[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i)
        for (int s = 1; s < 8; ++s) t[s][i] = (t[s-1][i] >> 8) ^ t[0][t[s-1][i] & 0xFF];
    return t;
}
inline constexpr auto CRC = make_crc_tables();
} // namespace detail

inline uint32_t crc32(const void* data, size_t len) {
    const auto& T = detail::CRC;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = 0xFFFFFFFFu;
    for (; len >= 8; len -= 8, p += 8) {
        uint32_t a, b;
        std::memcpy(&a, p, 4);
        std::memcpy(&b, p + 4, 4);
        a ^= c;
        c = T[7][a & 0xFF] ^ T[6][(a >> 8) & 0xFF] ^ T[5][(a >> 16) & 0xFF] ^ T[4][a >> 24]
          ^ T[3][b & 0xFF] ^ T[2][(b >> 8) & 0xFF] ^ T[1][(b >> 16) & 0xFF] ^ T[0][b >> 24];
    }
    for (; len; --len) c = T[0][(c ^ *p++) & 0xFF] ^ (c >> 8);
    return ~c;
}

// ---------------------------------------------------------------------------
// If one flipped bit explains why a `len`-byte buffer has CRC `actual` instead
// of `expected`, return that bit's index (byte*8 + bit), else -1.
//
// The XOR of the two CRCs depends only on which bits flipped, not on the data.
// Running the CRC register backwards from it reaches a lone bit exactly when
// that bit is the error. For a 1 MiB chunk, damage of more than one bit is
// mistaken for a single flip with probability 2^23 / 2^32 = 0.2 %.
// ---------------------------------------------------------------------------
inline int64_t crc32_find_single_bit(uint32_t expected, uint32_t actual, size_t len) {
    const auto& T = detail::CRC[0];
    uint8_t by_top[256];
    for (int i = 0; i < 256; ++i) by_top[T[i] >> 24] = uint8_t(i);
    uint32_t x = expected ^ actual;
    if (x == 0) return -1;
    for (size_t i = len; i-- > 0;) {
        uint8_t idx = by_top[x >> 24];
        x = ((x ^ T[idx]) << 8) | idx;
        if (x < 256 && (x & (x - 1)) == 0) return int64_t(i) * 8 + __builtin_ctz(x);
    }
    return -1;
}

} // namespace mhab
#endif // MHAB_RS_FORMAT_H
