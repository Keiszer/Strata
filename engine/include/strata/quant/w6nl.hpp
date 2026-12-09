// include/strata/quant/w6nl.hpp - the w6nl codebook expert format (internal type 150) and its rotated-E4M3
// activation format (internal pseudo-type 151), shared by the quant layer, the CPU expert pool and the layout
// loader.  The GPU half lives in iq_kernels.cu and mirrors the formulas here operation for operation.
//
// BYTE CONTRACT (frozen for the pilot; the fitter writes exactly this, the engine reads exactly this):
//
//   One projection row W[N, K] (K a multiple of 128 for the rotation, of 64 for the scales):
//     [packed u6 codes, 6K/8 bytes, LSB-first: code k occupies bits 6k..6k+5 of the byte stream]
//     [E4M3 scale bytes, K/64 bytes: byte k/64 is the group-of-64 scale, an E4M3 (S.EEEE.MMM) value]
//   Rows are sequential (row-major).  A blob is [gate rows | up rows | down rows] as for every native format.
//
//   Weight value in the ROTATED domain:  TABLE[code] * E4M3(scale_byte) * 2^-13, where code bit 5 is the sign
//   bit and bits 0..4 the magnitude index (the stored 64-entry table already carries both signs).  The 1/128
//   FWHT residual is folded into the stored scales by the fitter (q = round_E4M3(s * 2^6)); the engine applies
//   NO extra factor.
//
//   TABLE is NOT compiled in: the pack carries w6nl_ladder.bin (64 little-endian f32, codes 0..63) beside
//   native_experts.txt, read by expert_layout_load into w6nl_set_ladder().  A w6nl row with no ladder loaded is
//   refused (native_fmt / dequant_row), never decoded against a built-in table.
//
//   Activations for a w6nl dot are NOT Q8_0/Q8_1: they are FWHT128-rotated (unnormalized Sylvester butterflies,
//   widths 1,2,4,...,64 per 128-block, no sign vector - Strata's Hadamard facility scales by 1/sqrt(block) and
//   is therefore a different convention, see w6nl_fwht128 below), then E4M3-quantized per 128-block:
//   scale = amax/448 (one float), code = round-to-nearest-even E4M3(x/scale) clamped to +-448 (NaN -> 0).
//   Activation block layout (144 bytes = 4 q8_1 blocks, so every existing activation buffer/scratch sized for
//   q8_1 fits unchanged):  [128 E4M3 code bytes][float scale][12 pad bytes, zero].
//
//   Accumulation: the CPU reference sums sequentially over k in one float accumulator.  The GPU generic kernel
//   splits the row over a warp (row_dot + warp_sum), so its order differs from the CPU's - deterministically for
//   a given launch shape, but not sequentially over k.  The same situation as every other native format (the
//   parity harness compares at 3e-2 relative L1, not bitwise, across CPU/GPU); CPU-vs-CPU is sequential/bitwise.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "strata/quant/types.hpp"

namespace strata::quant {

/// Internal type ids (not ggml ids; trellis holds 144-149, so the w6nl family starts at 150).
inline constexpr int kW6nlType = 150;    ///< codebook weights, 64 values per E4M3 scale group
inline constexpr int kW6aType = 151;     ///< rotated-E4M3 activations, 128 values per block (a pseudo-type: only the pool reads it)
inline constexpr int kW6Group = 64;      ///< values per weight E4M3 scale
inline constexpr int kW6ActBlock = 128;  ///< values per activation block (the FWHT128 width)
inline constexpr size_t kW6ActBlockBytes = 144;  ///< 128 codes + float scale + 12 pad; == 4 * sizeof(block_q8_1)
inline constexpr float kW6Scale2 = 0x1p-13f;     ///< the fixed second level both sides agree on

/// One rotated-E4M3 activation block (144 bytes; see the contract above).
struct W6ActBlock {
    uint8_t q[kW6ActBlock];
    float scale = 0.f;
    uint8_t pad[12] = {};
};
static_assert(sizeof(W6ActBlock) == kW6ActBlockBytes, "the w6 activation block must match 4 q8_1 blocks");

/// Bytes of one w6nl weight row of n values (n a multiple of 64), or 0 when it is not.
inline size_t w6nl_row_bytes(int64_t n) noexcept {
    return n < 0 || n % kW6Group != 0 ? 0 : (size_t) (n * 6 / 8) + (size_t) (n / kW6Group);
}

// ---- the pack ladder (one per process, set by expert_layout_load from w6nl_ladder.bin) ----
// Inline globals: the quant layer, the CPU pool and the layout loader must agree on the instance in every
// build flavour (own-quant and ggml-pool), and the engine is statically linked into one binary, so this is safe.
inline float g_w6nl_ladder[64] = {};
inline bool g_w6nl_ladder_ready = false;

/// Copies a 64-entry ladder (codes 0..63); nullptr clears it (a pack without w6nl_ladder.bin, or no pack).
inline void w6nl_set_ladder(const float* ladder64) noexcept {
    if (ladder64 == nullptr) {
        g_w6nl_ladder_ready = false;
        return;
    }
    for (int i = 0; i < 64; ++i) g_w6nl_ladder[i] = ladder64[i];
    g_w6nl_ladder_ready = true;
}
inline bool w6nl_ladder_ready() noexcept { return g_w6nl_ladder_ready; }
/// The loaded ladder, or nullptr when none is loaded (w6nl rows must then be refused, not decoded).
inline const float* w6nl_ladder() noexcept { return g_w6nl_ladder_ready ? g_w6nl_ladder : nullptr; }

// ---- E4M3 (S.EEEE.MMM, bias 7); the GPU encoder/decoder in iq_kernels.cu mirror these ----

/// Full E4M3 decode (the quant layer's ue4m3 table is the halved form for NVFP4 scales).  The NaN encoding
/// (exponent 15, mantissa 7) decodes to 0: the encoder never emits it, and a stray byte must not poison a dot.
inline float e4m3_decode_full(uint8_t b) noexcept {
    const uint8_t x = b & 0x7Fu;
    if (x == 0x7Fu) return 0.0f;
    const int exp = (x >> 3) & 0xF, man = x & 0x7;
    const float v = exp == 0 ? std::ldexp((float) man, -9) : std::ldexp(1.0f + (float) man * 0x1p-3f, exp - 7);
    return (b & 0x80u) ? -v : v;
}

/// Round-to-nearest-even E4M3 encode of v (already divided by the block scale), clamped to +-448 (the largest
/// finite E4M3); NaN and +-0 -> 0.  Ties go to the even mantissa (nearbyintf under the default rounding mode),
/// on CPU and GPU alike, so the two quantizers agree byte for byte.
inline uint8_t e4m3_encode(float v) noexcept {
    if (!(v == v) || v == 0.0f) return 0;   // NaN, +0, -0
    const uint8_t sign = v < 0.0f ? (uint8_t) 0x80u : (uint8_t) 0;
    const float a = v < 0.0f ? -v : v;
    if (a >= 448.0f) return (uint8_t) (sign | 0x7Eu);   // S.1111.110
    int e = 0;
    const float sig = std::frexp(a, &e);   // a = sig * 2^e, sig in [0.5, 1): a = (2*sig) * 2^(e-1)
    int biased = (e - 1) + 7;
    if (biased >= 1) {
        int mi = (int) std::nearbyintf((2.0f * sig - 1.0f) * 8.0f);   // [0, 8)
        if (mi == 8) {
            mi = 0;
            ++biased;
        }
        if (biased > 15) return (uint8_t) (sign | 0x7Eu);   // rounded past 448 (a < 448 here): clamp
        if (biased == 15 && mi > 6) mi = 6;                 // mantissa 7 at exponent 15 is the NaN pattern: 448 is mi 6
        return (uint8_t) (sign | (uint8_t) (biased << 3) | (uint8_t) mi);
    }
    int code = (int) std::nearbyintf(a * 512.0f);   // subnormal step 2^-9; 8 == the smallest normal encoding
    if (code < 0) code = 0;
    if (code > 8) code = 8;
    return (uint8_t) (sign | (uint8_t) code);
}

// ---- FWHT128 rotation ----

/// In place, per 128-block: the unnormalized Sylvester FWHT (butterfly widths 1,2,4,...,64, natural order), no
/// sign vector.  This is Radiance's convention and NOT Strata's hadamard_rotate (same butterfly order, but that
/// scales by 1/sqrt(block) - a per-block constant the w6 contract does not carry, so it cannot be reused here).
/// n must be a multiple of 128.
inline void w6nl_fwht128(float* x, int64_t n) noexcept {
    for (int64_t base = 0; base < n; base += kW6ActBlock) {
        float* v = x + base;
        for (int len = 1; len < kW6ActBlock; len <<= 1)
            for (int i = 0; i < kW6ActBlock; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const float a = v[j], c = v[j + len];
                    v[j] = a + c;
                    v[j + len] = a - c;
                }
    }
}

// ---- weight row decode ----

/// Code k of a row's packed region (LSB-first; a 6-bit field touches at most two bytes).
inline int w6nl_code(const uint8_t* codes, int64_t k) noexcept {
    const int64_t bit = k * 6;
    const int64_t by = bit >> 3;
    const int sh = (int) (bit & 7);
    return (int) (((uint32_t) codes[by] >> sh) | ((uint32_t) codes[by + 1] << (8 - sh))) & 0x3F;
}

/// The rotated-domain weight at k of a row of n values: TABLE[code] * E4M3(scale[k/64]) * 2^-13.
inline float w6nl_weight(const uint8_t* row, int64_t k, int64_t n, const float* ladder) noexcept {
    const uint8_t* scales = row + (n * 6) / 8;
    return ladder[w6nl_code(row, k)] * e4m3_decode_full(scales[k >> 6]) * kW6Scale2;
}

// ---- activation quantize (already-rotated floats -> W6ActBlocks) ----

/// One 128-block: amax/scale + E4M3 codes.  Mirrored by the GPU quantizer in iq_kernels.cu.
inline void w6a_quantize_block(const float* x, W6ActBlock& b) noexcept {
    float amax = 0.0f;
    for (int j = 0; j < kW6ActBlock; ++j) {
        const float a = x[j] < 0.0f ? -x[j] : x[j];
        if (a > amax) amax = a;   // NaN comparisons are false: a NaN element encodes 0 below, amax stays finite
    }
    const float scale = amax / 448.0f;
    b.scale = scale;
    for (int j = 0; j < 12; ++j) b.pad[j] = 0;
    for (int j = 0; j < kW6ActBlock; ++j) b.q[j] = scale > 0.0f ? e4m3_encode(x[j] / scale) : (uint8_t) 0;
}

/// n floats (n a multiple of 128) -> n/128 W6ActBlocks at y (no rotation: the caller's rotated copy).
inline void quantize_w6a_e4m3(const float* x, void* y, int64_t n) noexcept {
    W6ActBlock* blocks = (W6ActBlock*) y;
    for (int64_t i = 0; i < n / kW6ActBlock; ++i) w6a_quantize_block(x + i * kW6ActBlock, blocks[i]);
}

/// The sequential CPU reference dot (the production CPU rows and dot_generic both run this expression; see the
/// header note on accumulation).  `ladder` must be the loaded pack ladder.
inline float w6nl_dot_row(const uint8_t* row, const void* act, int n, const float* ladder) noexcept {
    const W6ActBlock* blocks = (const W6ActBlock*) act;
    const uint8_t* scales = row + (n * 6) / 8;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        const W6ActBlock& blk = blocks[k >> 7];
        const float aval = e4m3_decode_full(blk.q[k & 127]) * blk.scale;
        const float wv = ladder[w6nl_code(row, k)] * e4m3_decode_full(scales[k >> 6]) * kW6Scale2;
        sum += wv * aval;
    }
    return sum;
}

/// Non-inlined entry points in w6nl.cpp (the Generic-contract registrations and whole-row convenience).
void quantize_w6a_e4m3_ref(const float* x, void* y, int64_t n);
/// Rotates a copy of x (FWHT128) and E4M3-quantizes it: the w6 activation step the pool runs.
void quantize_w6nl_act_ref(const float* x, void* y, int64_t n);

}  // namespace strata::quant
