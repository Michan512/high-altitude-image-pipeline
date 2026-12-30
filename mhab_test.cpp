// ============================================================================
// mhab_test.cpp — unit and fault-injection tests for the v3 MHAB container
//
// Build:
//   g++ -O2 -std=c++17 mhab_test.cpp -o mhab_test -isystem ezpwd/c++ -llz4
// ============================================================================
#define MHAB_WITH_DECODER
#include "mhab_frame.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace mhab;

static int g_checks   = 0;
static int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
        }                                                                        \
    } while (0)

static void run_test(const char* name, void (*fn)()) {
    const int before = g_failures;
    std::printf("[TEST] %s\n", name);
    fn();
    std::printf("  %s\n", g_failures == before ? "ok" : "FAILED");
}

// ----------------------------------------------------------------------------
// Shared helpers
// ----------------------------------------------------------------------------

// 12-bit solar-like frame (bright disk on dark sky + Gaussian noise),
// left-shifted by 4 bits to mimic a 12-bit ADC packed into 16-bit pixels.
static std::vector<uint16_t> make_frame(uint32_t w, uint32_t h, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, 12.0);
    std::vector<uint16_t> px(size_t(w) * h);
    const double cx = w * 0.5;
    const double cy = h * 0.5;
    const double r  = std::min(w, h) * 0.38;
    for (uint32_t y = 0; y < h; ++y) {
        const double dy = y - cy;
        for (uint32_t x = 0; x < w; ++x) {
            const double dx = x - cx;
            const double d  = std::sqrt(dx * dx + dy * dy);
            double v = 80.0;
            if (d < r) {
                const double mu = std::sqrt(std::max(0.0, 1.0 - (d / r) * (d / r)));
                v = 1200.0 + 2400.0 * std::pow(mu, 0.6);
            }
            v += noise(rng);
            const int iv = std::max(0, std::min(4095, int(std::lround(v))));
            px[size_t(y) * w + x] = uint16_t(iv << 4);
        }
    }
    return px;
}

static bool no_silent_errors(const DecodedFrame& d, const std::vector<uint16_t>& original) {
    if (!d.readable) return false;
    const size_t w = d.header.width;
    const size_t h = d.header.height;
    if (d.pixels.size() != w * h || original.size() != w * h) return false;
    if (d.chunks.size() != chunk_count(d.header.width, d.header.height)) return false;
    for (size_t c = 0; c < d.chunks.size(); ++c) {
        const size_t y0 = d.first_row(c);
        const size_t y1 = d.last_row(c);
        const size_t n  = (y1 - y0 + 1) * w;
        const uint16_t* got = d.pixels.data() + y0 * w;
        const uint16_t* ref = original.data() + y0 * w;
        if (d.chunks[c] == ChunkState::ok || d.chunks[c] == ChunkState::bit_repaired) {
            if (std::memcmp(got, ref, n * sizeof(uint16_t)) != 0) return false;
        } else if (d.chunks[c] == ChunkState::lost) {
            for (size_t i = 0; i < n; ++i)
                if (got[i] != 0) return false;
        }
    }
    return true;
}

static std::vector<uint8_t> encode_one(FrameEncoder& enc, const std::vector<uint16_t>& px,
                                       uint32_t w, uint32_t h, uint32_t id = 1) {
    FrameInfo info{id, 1700000000000000000ull + id, w, h};
    auto crcs = chunk_crcs(px.data(), w, h);
    return enc.encode(px.data(), info, crcs);
}

static std::vector<int> pick_distinct(std::mt19937& rng, int n_total, int k) {
    std::vector<int> idx(n_total);
    for (int i = 0; i < n_total; ++i) idx[i] = i;
    for (int i = 0; i < k; ++i) {
        std::uniform_int_distribution<int> dist(i, n_total - 1);
        std::swap(idx[i], idx[dist(rng)]);
    }
    idx.resize(k);
    return idx;
}

static void corrupt_codeword(uint8_t* stripe, size_t S, size_t col, int n_errs, std::mt19937& rng) {
    std::uniform_int_distribution<int> delta(1, 255);
    for (int j : pick_distinct(rng, RS_N, n_errs))
        stripe[size_t(j) * S + col] ^= uint8_t(delta(rng));
}

static void fill_random(uint8_t* dst, size_t n, std::mt19937& rng) {
    for (size_t i = 0; i < n; ++i) dst[i] = uint8_t(rng() & 0xFFu);
}

// ----------------------------------------------------------------------------
// Shared fixtures created once in main()
// ----------------------------------------------------------------------------
static constexpr uint32_t SMALL_W = 1608, SMALL_H = 1104;
static constexpr uint32_t FULL_W  = 3216, FULL_H  = 2208;

static std::vector<uint16_t> g_solar_small;
static std::vector<uint16_t> g_solar_full;
static std::vector<uint8_t>  g_enc_small;
static std::vector<uint8_t>  g_enc_full;

// ----------------------------------------------------------------------------
// Tests
// ----------------------------------------------------------------------------

static void test_crc32() {
    static const char* msg = "123456789";
    CHECK(crc32(msg, 9) == 0xCBF43926u);

    std::mt19937 rng(101);
    const size_t lengths[] = {1, 7, 1000, 1u << 20};
    for (size_t len : lengths) {
        std::vector<uint8_t> buf(len);
        fill_random(buf.data(), len, rng);
        const uint32_t base = crc32(buf.data(), len);
        CHECK(crc32_find_single_bit(base, base, len) == -1);

        std::vector<size_t> bits;
        bits.push_back(0);
        if (len * 8 > 1) bits.push_back(len * 8 - 1);
        const int extra = (len >= (1u << 20)) ? 4 : 8;
        std::uniform_int_distribution<size_t> pick(0, len * 8 - 1);
        for (int i = 0; i < extra; ++i) bits.push_back(pick(rng));

        for (size_t bit : bits) {
            buf[bit / 8] ^= uint8_t(1u << (bit % 8));
            const uint32_t bad = crc32(buf.data(), len);
            buf[bit / 8] ^= uint8_t(1u << (bit % 8));
            CHECK(crc32_find_single_bit(base, bad, len) == int64_t(bit));
        }
    }
}

static void test_rs_encode_matches_ezpwd() {
    std::mt19937 rng(202);
    ezpwd::RS<RS_N, RS_K> rs;
    const size_t sizes[] = {16, 256, 272, 4112};
    std::vector<uint8_t> cw;
    for (size_t S : sizes) {
        std::vector<uint8_t> data(RS_K * S);
        std::vector<uint8_t> parity(RS_PARITY * S);
        fill_random(data.data(), data.size(), rng);
        rs_encode_stripe(data.data(), S, parity.data());

        bool all_match = true;
        for (size_t col = 0; col < S; ++col) {
            cw.resize(RS_K);
            for (int j = 0; j < RS_K; ++j) cw[j] = data[size_t(j) * S + col];
            rs.encode(cw);
            for (int r = 0; r < RS_PARITY; ++r) {
                if (parity[size_t(r) * S + col] != cw[RS_K + r]) {
                    all_match = false;
                    break;
                }
            }
            if (!all_match) break;
        }
        CHECK(all_match);
    }
}

static void check_round_trip(FrameEncoder& enc, const std::vector<uint16_t>& px,
                             uint32_t w, uint32_t h) {
    auto buf = encode_one(enc, px, w, h);
    DecodedFrame d = decode_frame(buf);
    CHECK(d.exact());
    CHECK(d.pixels == px);
    CHECK(no_silent_errors(d, px));
}

static void test_round_trips() {
    FrameEncoder enc;
    std::mt19937 rng(303);

    // Solar frame + compression ratio check
    CHECK(g_enc_small.size() < size_t(0.75 * double(g_solar_small.size() * 2)));
    {
        std::vector<uint8_t> buf = g_enc_small;
        DecodedFrame d = decode_frame(buf);
        CHECK(d.exact());
        CHECK(d.pixels == g_solar_small);
        CHECK(no_silent_errors(d, g_solar_small));
    }

    // Full 16-bit random noise
    {
        const uint32_t w = 512, h = 512;
        std::vector<uint16_t> px(size_t(w) * h);
        for (auto& v : px) v = uint16_t(rng() & 0xFFFFu);
        check_round_trip(enc, px, w, h);
    }

    // All zero / all 65535
    check_round_trip(enc, std::vector<uint16_t>(512u * 512u, 0), 512, 512);
    check_round_trip(enc, std::vector<uint16_t>(512u * 512u, 65535), 512, 512);

    // Edge sizes
    check_round_trip(enc, std::vector<uint16_t>{12345}, 1, 1);
    {
        const uint32_t h = 257;
        std::vector<uint16_t> px(h);
        for (uint32_t i = 0; i < h; ++i) px[i] = uint16_t(rng() & 0xFFFFu);
        check_round_trip(enc, px, 1, h);
    }
    {
        const uint32_t w = 257;
        std::vector<uint16_t> px(w);
        for (uint32_t i = 0; i < w; ++i) px[i] = uint16_t(rng() & 0xFFFFu);
        check_round_trip(enc, px, w, 1);
    }
    // Odd size: 1001*37 = 37037 pixels (not a multiple of 8)
    {
        const uint32_t w = 1001, h = 37;
        std::vector<uint16_t> px(size_t(w) * h);
        for (auto& v : px) v = uint16_t(rng() & 0xFFFFu);
        check_round_trip(enc, px, w, h);
    }
    // 12-bit image without shift (values 0..4095)
    {
        std::vector<uint16_t> px = g_solar_small;
        for (auto& v : px) v >>= 4;
        check_round_trip(enc, px, SMALL_W, SMALL_H);
    }
}

static void test_rs_t_errors_every_codeword() {
    std::mt19937 rng(404);
    std::vector<uint8_t> buf = g_enc_small;
    FrameHeader h;
    std::memcpy(&h, buf.data(), sizeof(h));

    for (size_t col = 0; col < META_SHARD; ++col) {
        corrupt_codeword(buf.data(), META_SHARD, col, RS_T, rng);
        corrupt_codeword(buf.data() + buf.size() - META_DISK_BYTES, META_SHARD, col, RS_T, rng);
    }
    const size_t S = h.shard_bytes;
    const size_t stripe_bytes = size_t(RS_N) * S;
    for (uint32_t s = 0; s < h.n_stripes; ++s) {
        uint8_t* stripe = buf.data() + META_DISK_BYTES + size_t(s) * stripe_bytes;
        for (size_t col = 0; col < S; ++col)
            corrupt_codeword(stripe, S, col, RS_T, rng);
    }

    DecodedFrame d = decode_frame(buf);
    CHECK(d.exact());
    CHECK(d.rs.failed == 0);
    CHECK(no_silent_errors(d, g_solar_small));
}

static void test_rs_t_plus_1_single_codeword() {
    std::mt19937 rng(505);
    std::vector<uint8_t> buf = g_enc_small;
    FrameHeader h;
    std::memcpy(&h, buf.data(), sizeof(h));
    std::vector<ChunkDesc> desc(h.n_chunks);
    std::memcpy(desc.data(), buf.data() + sizeof(h), desc.size() * sizeof(ChunkDesc));

    const size_t c_mid = (h.n_chunks > 1) ? 1 : 0;
    size_t start = 0;
    for (size_t c = 0; c < c_mid; ++c) start += desc[c].cmp_bytes;
    const size_t mid_byte = start + desc[c_mid].cmp_bytes / 2;

    const size_t S = h.shard_bytes;
    const size_t data_bytes = size_t(RS_K) * S;
    const size_t s_mid  = mid_byte / data_bytes;
    const size_t within = mid_byte % data_bytes;
    const int    j_mid  = int(within / S);
    const size_t col    = within % S;

    // Ensure one error hits the middle byte of the chunk so RS failure loses it.
    uint8_t* stripe = buf.data() + META_DISK_BYTES + s_mid * size_t(RS_N) * S;
    std::vector<int> idx;
    idx.reserve(RS_N - 1);
    for (int j = 0; j < RS_N; ++j)
        if (j != j_mid) idx.push_back(j);
    std::shuffle(idx.begin(), idx.end(), rng);
    std::uniform_int_distribution<int> delta(1, 255);
    stripe[size_t(j_mid) * S + col] ^= uint8_t(delta(rng));
    for (int k = 0; k < RS_T; ++k)
        stripe[size_t(idx[k]) * S + col] ^= uint8_t(delta(rng));

    DecodedFrame d = decode_frame(buf);
    CHECK(d.readable);
    CHECK(d.rs.failed == 1);
    CHECK(no_silent_errors(d, g_solar_small));
}

static void test_single_sector_loss() {
    std::mt19937 rng(606);
    const size_t n_sectors = (g_enc_full.size() + SECTOR - 1) / SECTOR;
    const size_t count = std::min<size_t>(25, n_sectors);
    for (size_t k = 0; k < count; ++k) {
        const size_t sec = (count == 1) ? 0 : (k * (n_sectors - 1)) / (count - 1);
        const size_t off = sec * SECTOR;
        const size_t len = std::min(SECTOR, g_enc_full.size() - off);
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<uint8_t> buf = g_enc_full;
            if (mode == 0) std::memset(buf.data() + off, 0x00, len);
            else if (mode == 1) std::memset(buf.data() + off, 0xFF, len);
            else fill_random(buf.data() + off, len, rng);

            DecodedFrame d = decode_frame(buf);
            CHECK(d.exact());
            CHECK(no_silent_errors(d, g_solar_full));
        }
    }
}

static void test_contiguous_bursts() {
    std::mt19937 rng(707);
    FrameHeader h;
    std::memcpy(&h, g_enc_full.data(), sizeof(h));
    const size_t S = h.shard_bytes;
    const size_t stripe_bytes = size_t(RS_N) * S;
    CHECK(S >= SECTOR);

    // 31*S bytes zeroed inside stripe 0 with sector-aligned start (<= 32 shards).
    {
        std::vector<uint8_t> buf = g_enc_full;
        const size_t base = META_DISK_BYTES;
        size_t start = base + 5 * S;
        start = ((start + SECTOR - 1) / SECTOR) * SECTOR;
        CHECK(start + 31 * S <= base + stripe_bytes);
        std::memset(buf.data() + start, 0, 31 * S);

        DecodedFrame d = decode_frame(buf);
        CHECK(d.exact());
        CHECK(no_silent_errors(d, g_solar_full));
    }

    // 15*S bytes of random garbage inside stripe 0 (<= RS_T = 16 unknown errors).
    {
        std::vector<uint8_t> buf = g_enc_full;
        const size_t start = META_DISK_BYTES + 10 * S;
        CHECK(start + 15 * S <= META_DISK_BYTES + stripe_bytes);
        fill_random(buf.data() + start, 15 * S, rng);

        DecodedFrame d = decode_frame(buf);
        CHECK(d.exact());
        CHECK(no_silent_errors(d, g_solar_full));
    }
}

static void test_bad_sectors_argument() {
    std::mt19937 rng(808);
    FrameHeader h;
    std::memcpy(&h, g_enc_full.data(), sizeof(h));
    const size_t S = h.shard_bytes;
    std::vector<uint8_t> buf = g_enc_full;
    const size_t n_sectors = (buf.size() + SECTOR - 1) / SECTOR;
    std::vector<uint8_t> bad(n_sectors, 0);

    // Place 20 bad sectors starting inside stripe 0 (S >= 4096 so <= 20 erasures per cw).
    const size_t start_sec = (META_DISK_BYTES + 2 * S + SECTOR - 1) / SECTOR;
    CHECK((start_sec + 20) * SECTOR <= META_DISK_BYTES + size_t(RS_N) * S);
    for (size_t i = 0; i < 20; ++i) {
        const size_t sec = start_sec + i;
        bad[sec] = 1;
        fill_random(buf.data() + sec * SECTOR, SECTOR, rng);
    }

    DecodedFrame d = decode_frame(buf, bad);
    CHECK(d.exact());
    CHECK(no_silent_errors(d, g_solar_full));
}

static void test_truncation() {
    for (size_t cut : {size_t(1), size_t(5000), size_t(100000)}) {
        CHECK(g_enc_small.size() > cut);
        std::vector<uint8_t> buf(g_enc_small.begin(), g_enc_small.end() - cut);
        DecodedFrame d = decode_frame(buf);
        CHECK(d.exact());
        CHECK(no_silent_errors(d, g_solar_small));
    }

    for (size_t keep : {size_t(0), size_t(10), size_t(4096), g_enc_small.size() / 2}) {
        std::vector<uint8_t> buf(g_enc_small.begin(), g_enc_small.begin() + keep);
        DecodedFrame d = decode_frame(buf);
        if (d.readable) CHECK(no_silent_errors(d, g_solar_small));
    }
}

static void test_metadata_copies() {
    std::mt19937 rng(909);
    // First copy destroyed -> copy B recovers frame exactly.
    {
        std::vector<uint8_t> buf = g_enc_small;
        fill_random(buf.data(), META_DISK_BYTES, rng);
        DecodedFrame d = decode_frame(buf);
        CHECK(d.exact());
        CHECK(no_silent_errors(d, g_solar_small));
    }
    // Both copies destroyed -> unreadable with error message.
    {
        std::vector<uint8_t> buf = g_enc_small;
        fill_random(buf.data(), META_DISK_BYTES, rng);
        fill_random(buf.data() + buf.size() - META_DISK_BYTES, META_DISK_BYTES, rng);
        DecodedFrame d = decode_frame(buf);
        CHECK(!d.readable);
        CHECK(!d.error.empty());
    }
}

static void test_full_stripe_destroyed() {
    std::mt19937 rng(1010);
    FrameHeader h;
    std::memcpy(&h, g_enc_full.data(), sizeof(h));
    CHECK(h.n_stripes >= 2);
    std::vector<uint8_t> buf = g_enc_full;
    const size_t stripe_bytes = size_t(RS_N) * h.shard_bytes;
    fill_random(buf.data() + META_DISK_BYTES, stripe_bytes, rng);

    DecodedFrame d = decode_frame(buf);
    CHECK(d.readable);
    CHECK(!d.exact());
    CHECK(d.count(ChunkState::lost) >= 1);
    CHECK(d.count(ChunkState::ok) >= 1);
    CHECK(no_silent_errors(d, g_solar_full));
}

static void test_ram_bit_flips() {
    FrameEncoder enc;
    const uint32_t w = SMALL_W, h = SMALL_H;
    const uint32_t rows = rows_per_chunk(w);
    const size_t n_chunks = chunk_count(w, h);
    CHECK(n_chunks >= 2);

    const auto crcs = chunk_crcs(g_solar_small.data(), w, h);
    FrameInfo info{1, 1700000000000000000ull, w, h};
    std::mt19937 rng(1111);

    auto flip_bit_in_chunk = [&](std::vector<uint16_t>& px, size_t c, size_t bit_idx) {
        const size_t y0 = c * rows;
        const size_t r  = std::min(rows, h - uint32_t(y0));
        const size_t n_px = r * w;
        const size_t bit = bit_idx % (n_px * 16);
        px[y0 * w + bit / 16] ^= uint16_t(1u << (bit % 16));
    };

    // 1 bit in 1 chunk
    {
        std::vector<uint16_t> px = g_solar_small;
        flip_bit_in_chunk(px, 0, rng());
        std::vector<uint8_t> buf = enc.encode(px.data(), info, crcs);
        DecodedFrame d = decode_frame(buf);
        CHECK(d.exact());
        CHECK(d.chunks[0] == ChunkState::bit_repaired);
        CHECK(d.pixels == g_solar_small);
    }

    // 1 bit in each of 2 different chunks
    {
        std::vector<uint16_t> px = g_solar_small;
        flip_bit_in_chunk(px, 0, rng());
        flip_bit_in_chunk(px, 1, rng());
        std::vector<uint8_t> buf = enc.encode(px.data(), info, crcs);
        DecodedFrame d = decode_frame(buf);
        CHECK(d.exact());
        CHECK(d.chunks[0] == ChunkState::bit_repaired);
        CHECK(d.chunks[1] == ChunkState::bit_repaired);
        CHECK(d.pixels == g_solar_small);
    }

    // 2 bits in 1 chunk -> suspect, others ok
    {
        std::vector<uint16_t> px = g_solar_small;
        const size_t r = std::min(rows, h);
        const size_t n_bits = r * size_t(w) * 16;
        const size_t b0 = 12345 % n_bits;
        const size_t b1 = (b0 + 98765) % n_bits;
        flip_bit_in_chunk(px, 0, b0);
        flip_bit_in_chunk(px, 0, b1);
        std::vector<uint8_t> buf = enc.encode(px.data(), info, crcs);
        DecodedFrame d = decode_frame(buf);
        CHECK(d.readable);
        CHECK(d.chunks[0] == ChunkState::suspect);
        for (size_t c = 1; c < n_chunks; ++c)
            CHECK(d.chunks[c] == ChunkState::ok);
    }
}

static void test_fuzz() {
    FrameEncoder enc;
    const uint32_t w = 300, h = 200;
    const auto orig = make_frame(w, h, 2026);
    const auto clean = encode_one(enc, orig, w, h);
    std::mt19937 rng(1212);

    for (int iter = 0; iter < 200; ++iter) {
        std::vector<uint8_t> buf = clean;

        if ((rng() & 1u) && !buf.empty()) {
            const int n_err = int(rng() % 80);
            std::uniform_int_distribution<size_t> pos(0, buf.size() - 1);
            for (int i = 0; i < n_err; ++i)
                buf[pos(rng)] ^= uint8_t(1u + (rng() % 255));
        }
        if ((rng() % 3u) == 0 && !buf.empty()) {
            const size_t a = rng() % buf.size();
            const size_t len = std::min(buf.size() - a, size_t(rng() % 8192));
            std::memset(buf.data() + a, 0, len);
        }
        if ((rng() % 4u) == 0 && !buf.empty()) {
            buf.resize(rng() % buf.size());
        }
        if ((rng() % 5u) == 0) {
            const size_t extra = rng() % 4096;
            const size_t old = buf.size();
            buf.resize(old + extra);
            fill_random(buf.data() + old, extra, rng);
        }

        DecodedFrame d = decode_frame(buf);
        if (d.readable) CHECK(no_silent_errors(d, orig));
    }
}

int main() {
    FrameEncoder enc;
    g_solar_small = make_frame(SMALL_W, SMALL_H, 42);
    g_solar_full  = make_frame(FULL_W,  FULL_H,  43);
    g_enc_small   = encode_one(enc, g_solar_small, SMALL_W, SMALL_H, 1);
    g_enc_full    = encode_one(enc, g_solar_full,  FULL_W,  FULL_H,  2);

    run_test("crc32 and crc32_find_single_bit", test_crc32);
    run_test("rs_encode_stripe matches ezpwd", test_rs_encode_matches_ezpwd);
    run_test("round trips and compression ratio", test_round_trips);
    run_test("RS_T errors in every codeword", test_rs_t_errors_every_codeword);
    run_test("RS_T+1 errors in one payload codeword", test_rs_t_plus_1_single_codeword);
    run_test("single sector loss (zeros, 0xFF, random)", test_single_sector_loss);
    run_test("contiguous bursts (31*S zero, 15*S random)", test_contiguous_bursts);
    run_test("bad_sectors argument (20 random sectors)", test_bad_sectors_argument);
    run_test("truncation", test_truncation);
    run_test("metadata copies", test_metadata_copies);
    run_test("full stripe destroyed", test_full_stripe_destroyed);
    run_test("RAM bit flips", test_ram_bit_flips);
    run_test("fuzz (200 iterations)", test_fuzz);

    std::printf("\nRESULT: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
