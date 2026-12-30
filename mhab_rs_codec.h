// ============================================================================
// mhab_rs_codec.h — RS(255,223) over stripes (see mhab_rs_format.h)
//
// Encoding runs 16 codewords at once with byte-shuffle instructions (NEON on
// the CM5, SSSE3 on a PC), which is what makes it cheap enough for one thread.
// The code is the plain RS(255,223) of ezpwd-reed-solomon: field polynomial
// 0x11D, generator roots a^1..a^32. The decoder uses ezpwd for the actual
// repair, so the encoder is checked against an independent implementation.
//
// Only the ground side needs ezpwd: define MHAB_WITH_DECODER before including.
// ============================================================================
#ifndef MHAB_RS_CODEC_H
#define MHAB_RS_CODEC_H

#include "mhab_rs_format.h"

#if defined(__ARM_NEON)
  #include <arm_neon.h>
#elif defined(__x86_64__)
  #include <immintrin.h>
#endif

namespace mhab {
namespace detail {

constexpr uint8_t gf_mul(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (; b; b >>= 1) {
        if (b & 1) r ^= a;
        a = uint8_t((a << 1) ^ ((a & 0x80) ? 0x1D : 0));
    }
    return r;
}

// For parity row r: products of its generator coefficient with every low
// nibble (lo) and every high nibble (hi). GF multiply = lo[b & 15] ^ hi[b >> 4].
struct alignas(16) MulTables { uint8_t lo[RS_PARITY][16]; uint8_t hi[RS_PARITY][16]; };

constexpr MulTables make_mul_tables() {
    uint8_t g[RS_PARITY + 1] = {1};     // g[i] = coefficient of x^i
    uint8_t root = 1;
    for (int i = 0; i < RS_PARITY; ++i) {
        root = gf_mul(root, 2);
        for (int j = i + 1; j > 0; --j) g[j] = uint8_t(g[j-1] ^ gf_mul(g[j], root));
        g[0] = gf_mul(g[0], root);
    }
    MulTables t{};
    for (int r = 0; r < RS_PARITY; ++r)
        for (int v = 0; v < 16; ++v) {
            t.lo[r][v] = gf_mul(g[RS_PARITY - 1 - r], uint8_t(v));
            t.hi[r][v] = gf_mul(g[RS_PARITY - 1 - r], uint8_t(v << 4));
        }
    return t;
}
inline constexpr MulTables MUL = make_mul_tables();

static constexpr size_t RS_BLOCK = 256;   // columns per pass; 32 x 256 B stays in L1

// dst = src ^ coefficient[r] * fb, over n columns (n is a multiple of 16).
#if defined(__ARM_NEON)
inline void mul_add(uint8_t* dst, const uint8_t* src, const uint8_t* fb, int r, size_t n) {
    const uint8x16_t lo = vld1q_u8(MUL.lo[r]), hi = vld1q_u8(MUL.hi[r]), m = vdupq_n_u8(15);
    for (size_t i = 0; i < n; i += 16) {
        uint8x16_t f = vld1q_u8(fb + i);
        uint8x16_t p = veorq_u8(vqtbl1q_u8(lo, vandq_u8(f, m)), vqtbl1q_u8(hi, vshrq_n_u8(f, 4)));
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(src + i), p));
    }
}
#elif defined(__x86_64__)
__attribute__((target("ssse3")))
inline void mul_add(uint8_t* dst, const uint8_t* src, const uint8_t* fb, int r, size_t n) {
    const __m128i lo = _mm_load_si128((const __m128i*)MUL.lo[r]);
    const __m128i hi = _mm_load_si128((const __m128i*)MUL.hi[r]);
    const __m128i m  = _mm_set1_epi8(15);
    for (size_t i = 0; i < n; i += 16) {
        __m128i f = _mm_loadu_si128((const __m128i*)(fb + i));
        __m128i p = _mm_xor_si128(_mm_shuffle_epi8(lo, _mm_and_si128(f, m)),
                                  _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(f, 4), m)));
        _mm_storeu_si128((__m128i*)(dst + i),
                         _mm_xor_si128(_mm_loadu_si128((const __m128i*)(src + i)), p));
    }
}
#else
inline void mul_add(uint8_t* dst, const uint8_t* src, const uint8_t* fb, int r, size_t n) {
    for (size_t i = 0; i < n; ++i)
        dst[i] = uint8_t(src[i] ^ MUL.lo[r][fb[i] & 15] ^ MUL.hi[r][fb[i] >> 4]);
}
#endif

} // namespace detail

// ---------------------------------------------------------------------------
// data: RS_K shards of S bytes. parity: receives RS_PARITY shards of S bytes.
// S must be a multiple of SHARD_ALIGN. The two must not overlap.
// ---------------------------------------------------------------------------
inline void rs_encode_stripe(const uint8_t* data, size_t S, uint8_t* parity) {
    using namespace detail;
    alignas(16) uint8_t state[RS_PARITY][RS_BLOCK];
    alignas(16) uint8_t fb[RS_BLOCK];
    static constexpr uint8_t zero[RS_BLOCK] = {};

    for (size_t col = 0; col < S; col += RS_BLOCK) {
        const size_t n = std::min(RS_BLOCK, S - col);
        std::memset(state, 0, sizeof(state));
        int head = 0;                       // state[head] is the next remainder byte
        for (int j = 0; j < RS_K; ++j) {
            const uint8_t* d = data + size_t(j) * S + col;
            for (size_t i = 0; i < n; ++i) fb[i] = d[i] ^ state[head][i];
            for (int r = 0; r < RS_PARITY - 1; ++r) {
                uint8_t* s = state[(head + 1 + r) % RS_PARITY];
                mul_add(s, s, fb, r, n);
            }
            mul_add(state[head], zero, fb, RS_PARITY - 1, n);
            head = (head + 1) % RS_PARITY;
        }
        for (int r = 0; r < RS_PARITY; ++r)
            std::memcpy(parity + size_t(r) * S + col, state[(head + r) % RS_PARITY], n);
    }
}

} // namespace mhab

#ifdef MHAB_WITH_DECODER
#include <ezpwd/rs>
#include <vector>

namespace mhab {

struct RsStats {
    size_t codewords       = 0;
    size_t clean           = 0;
    size_t corrected       = 0;
    size_t failed          = 0;
    size_t bytes_corrected = 0;

    void add(const RsStats& o) {
        codewords += o.codewords; clean += o.clean; corrected += o.corrected;
        failed += o.failed; bytes_corrected += o.bytes_corrected;
    }
};

// ---------------------------------------------------------------------------
// Repairs `stripe` (RS_N shards of S bytes) in place. Re-encodes and compares
// first, so undamaged codewords cost no more than encoding.
//
// suspect(offset) says whether the byte at that offset in the stripe is known
// to be unreliable. A codeword with too much damage is left as it was read:
// some of its bytes may still be good, and the chunk CRCs decide what is usable.
// ---------------------------------------------------------------------------
template <class SuspectFn>
RsStats rs_decode_stripe(uint8_t* stripe, size_t S, SuspectFn suspect) {
    RsStats st;
    st.codewords = S;

    std::vector<uint8_t> parity(RS_PARITY * S), dirty(S, 0);
    rs_encode_stripe(stripe, S, parity.data());
    for (int r = 0; r < RS_PARITY; ++r) {
        const uint8_t* got  = stripe + (RS_K + size_t(r)) * S;
        const uint8_t* want = parity.data() + size_t(r) * S;
        for (size_t i = 0; i < S; ++i) dirty[i] |= got[i] ^ want[i];
    }

    // static: ezpwd fills shared tables in its constructor without a lock, so it
    // must be constructed exactly once. decode() is const and thread-safe.
    static const ezpwd::RS<RS_N, RS_K> rs;
    std::vector<uint8_t> cw(RS_N), fixed;
    std::vector<int> erasures;
    for (size_t i = 0; i < S; ++i) {
        if (!dirty[i]) { st.clean++; continue; }
        erasures.clear();
        for (int j = 0; j < RS_N; ++j) {
            const size_t off = size_t(j) * S + i;
            cw[j] = stripe[off];
            if (suspect(off)) erasures.push_back(j);
        }
        // Use the known positions first. If that fails (too many suspects, or
        // they were wrong), fall back to locating the errors blind.
        int n = -1;
        if (!erasures.empty() && erasures.size() <= size_t(RS_PARITY)) {
            fixed = cw;
            n = rs.decode(fixed, erasures);
        }
        if (n < 0) {
            fixed = cw;
            n = rs.decode(fixed);
        }
        if (n < 0) { st.failed++; continue; }
        st.corrected++;
        for (int j = 0; j < RS_N; ++j)
            if (fixed[j] != cw[j]) {
                st.bytes_corrected++;
                stripe[size_t(j) * S + i] = fixed[j];
            }
    }
    return st;
}

} // namespace mhab
#endif // MHAB_WITH_DECODER
#endif // MHAB_RS_CODEC_H
