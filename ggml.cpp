#include <cstdint>
#include <cstring>
#include <cstdlib>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// Number of output channels computed per dot-product pass.
// NEON: 8 channels per pass — loads xv_lo/xv_hi once, feeds 8 accumulators;
//       safe on Apple Silicon which has 32 NEON registers (16 for accumulators,
//       2 for input, 2 temp = 20 total).
// AVX2: 4 channels (16 YMM registers, 4 acc + 1 input + 2 temp = 7 total).
#if defined(__AVX2__)
#  define OC_TILE 4
#elif defined(__ARM_NEON)
#  define OC_TILE 8
#else
#  define OC_TILE 1
#endif

// ----------------------------------------------------------------------------
// Weight packing
// ----------------------------------------------------------------------------

void ggml_bitnet_pack_ternary_conv(
    const float* w, uint8_t* pos_w, uint8_t* neg_w,
    int OC, int IC, int KH, int KW)
{
    const int patch   = IC * KH * KW;
    const int w_bytes = (patch + 7) / 8;
    memset(pos_w, 0, (size_t)OC * w_bytes);
    memset(neg_w, 0, (size_t)OC * w_bytes);
    for (int oc = 0; oc < OC; oc++) {
        const float* wr = w + (size_t)oc * patch;
        uint8_t*     pw = pos_w + (size_t)oc * w_bytes;
        uint8_t*     nw = neg_w + (size_t)oc * w_bytes;
        for (int k = 0; k < patch; k++) {
            if      (wr[k] >  0.5f) pw[k >> 3] |= (uint8_t)(1u << (k & 7));
            else if (wr[k] < -0.5f) nw[k >> 3] |= (uint8_t)(1u << (k & 7));
        }
    }
}

// ----------------------------------------------------------------------------
// Patch collection: gather IC×KH×KW floats from NCHW input into a flat buffer.
// Interior fast-path uses a scalar copy loop (no memcpy call overhead).
// ----------------------------------------------------------------------------

// Copy KW floats from src to dst without calling memcpy (avoids call overhead
// for the hundreds of tiny copies that occur with large IC).
static inline void copy_kw(float* __restrict__ dst,
                            const float* __restrict__ src, int KW)
{
    for (int i = 0; i < KW; i++) dst[i] = src[i];
}

static inline void collect_patch_fast(
    float* __restrict__ dst,
    const float* x, int n, int IC, int H_in, int W_in,
    int h_start, int w_start, int KH, int KW)
{
    const int    ic_stride = H_in * W_in;
    const float* src       = x + ((size_t)n * IC * H_in + h_start) * W_in + w_start;
    for (int ic = 0; ic < IC; ic++, src += ic_stride) {
        const float* row = src;
        for (int kh = 0; kh < KH; kh++, dst += KW, row += W_in)
            copy_kw(dst, row, KW);
    }
}

static inline void collect_patch_padded(
    float* __restrict__ dst,
    const float* x, int n, int IC, int H_in, int W_in,
    int h_start, int w_start, int KH, int KW, int patch)
{
    memset(dst, 0, (size_t)patch * sizeof(float));
    const int kh_lo = (h_start < 0)            ? -h_start       : 0;
    const int kh_hi = (h_start + KH > H_in)    ? H_in - h_start : KH;
    const int kw_lo = (w_start < 0)            ? -w_start       : 0;
    const int kw_hi = (w_start + KW > W_in)    ? W_in - w_start : KW;
    const int cw    = kw_hi - kw_lo;
    for (int ic = 0; ic < IC; ic++) {
        for (int kh = kh_lo; kh < kh_hi; kh++) {
            const float* src = x + ((size_t)(n * IC + ic) * H_in + h_start + kh) * W_in
                               + w_start + kw_lo;
            float*       d   = dst + (ic * KH + kh) * KW + kw_lo;
            copy_kw(d, src, cw);
        }
    }
}

// ----------------------------------------------------------------------------
// AVX2 helpers
// ----------------------------------------------------------------------------

#if defined(__AVX2__)

static inline float hsum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

static inline __m256 fma_byte_avx2(
    __m256 acc, __m256 xv, uint8_t pb, uint8_t nb,
    __m256i shifts, __m256i one)
{
    __m256i p  = _mm256_and_si256(
                     _mm256_srlv_epi32(_mm256_set1_epi32(pb), shifts), one);
    __m256i n_ = _mm256_and_si256(
                     _mm256_srlv_epi32(_mm256_set1_epi32(nb), shifts), one);
    return _mm256_fmadd_ps(xv, _mm256_cvtepi32_ps(_mm256_sub_epi32(p, n_)), acc);
}

static float dot_1oc_avx2(const float* patch, const uint8_t* pw,
                           const uint8_t* nw, int patch_size)
{
    const __m256i shifts = _mm256_set_epi32(7,6,5,4,3,2,1,0);
    const __m256i one    = _mm256_set1_epi32(1);
    __m256 s = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= patch_size; k += 8)
        s = fma_byte_avx2(s, _mm256_loadu_ps(patch + k),
                          pw[k>>3], nw[k>>3], shifts, one);
    float acc = hsum_avx2(s);
    for (; k < patch_size; k++) {
        int bi = k & 7, by = k >> 3;
        int p = (pw[by] >> bi) & 1, n = (nw[by] >> bi) & 1;
        if (p | n) acc += patch[k] * (float)(p - n);
    }
    return acc;
}

// 4-OC tiled: loads each 8-float chunk once, feeds 4 independent FMA chains.
static void dot_4oc_avx2(
    const float*   patch, int patch_size,
    const uint8_t* pw0, const uint8_t* nw0,
    const uint8_t* pw1, const uint8_t* nw1,
    const uint8_t* pw2, const uint8_t* nw2,
    const uint8_t* pw3, const uint8_t* nw3,
    float          sums[4])
{
    const __m256i shifts = _mm256_set_epi32(7,6,5,4,3,2,1,0);
    const __m256i one    = _mm256_set1_epi32(1);
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();

    int k = 0;
    for (; k + 8 <= patch_size; k += 8) {
        __m256 xv = _mm256_loadu_ps(patch + k);
        int bi    = k >> 3;
        s0 = fma_byte_avx2(s0, xv, pw0[bi], nw0[bi], shifts, one);
        s1 = fma_byte_avx2(s1, xv, pw1[bi], nw1[bi], shifts, one);
        s2 = fma_byte_avx2(s2, xv, pw2[bi], nw2[bi], shifts, one);
        s3 = fma_byte_avx2(s3, xv, pw3[bi], nw3[bi], shifts, one);
    }

    sums[0] = hsum_avx2(s0);
    sums[1] = hsum_avx2(s1);
    sums[2] = hsum_avx2(s2);
    sums[3] = hsum_avx2(s3);

    for (; k < patch_size; k++) {
        float xv = patch[k];
        int bi = k & 7, by = k >> 3;
        auto acc1 = [&](float& s, const uint8_t* pw, const uint8_t* nw) {
            int p = (pw[by] >> bi) & 1, n = (nw[by] >> bi) & 1;
            if (p | n) s += xv * (float)(p - n);
        };
        acc1(sums[0], pw0, nw0);
        acc1(sums[1], pw1, nw1);
        acc1(sums[2], pw2, nw2);
        acc1(sums[3], pw3, nw3);
    }
}

#endif // __AVX2__

// ----------------------------------------------------------------------------
// ARM NEON helpers
// ----------------------------------------------------------------------------

#if defined(__ARM_NEON)

// 256-entry LUT: index = (pos_nibble << 4) | neg_nibble, value = float32x4_t
// of ternary weights {-1,0,+1} for the 4 corresponding bits.
// Size: 256 × 16 bytes = 4 KB → fits in L1 cache.
// One-time init via static constructor; replaces the ACCUM8 bit-expansion
// chain (broadcast→shift→and→sub→cvt, ~14 insns) with 1 load + 1 FMA.
struct TernaryLut {
    alignas(16) float32x4_t entries[256];
    TernaryLut() {
        for (int pi = 0; pi < 16; pi++) {
            for (int ni = 0; ni < 16; ni++) {
                float e[4];
                for (int bit = 0; bit < 4; bit++) {
                    const int p = (pi >> bit) & 1, n = (ni >> bit) & 1;
                    e[bit] = (float)(p - n);
                }
                entries[(pi << 4) | ni] = vld1q_f32(e);
            }
        }
    }
};
static const TernaryLut ternary_lut;

static inline float hsum_neon(float32x4_t lo, float32x4_t hi) {
    return vaddvq_f32(vaddq_f32(lo, hi));
}

static float dot_1oc_neon(const float* patch, const uint8_t* pw,
                           const uint8_t* nw, int patch_size)
{
    const float32x4_t* lut = ternary_lut.entries;
    float32x4_t s_lo = vdupq_n_f32(0.f), s_hi = vdupq_n_f32(0.f);
    int k = 0;
    for (; k + 8 <= patch_size; k += 8) {
        const uint8_t pb = pw[k>>3], nb = nw[k>>3];
        s_lo = vmlaq_f32(s_lo, vld1q_f32(patch+k),   lut[((pb & 0xF) << 4) | (nb & 0xF)]);
        s_hi = vmlaq_f32(s_hi, vld1q_f32(patch+k+4), lut[((pb >> 4)  << 4) | (nb >> 4)]);
    }
    float acc = hsum_neon(s_lo, s_hi);
    for (; k < patch_size; k++) {
        int bi = k & 7, by = k >> 3;
        int p = (pw[by]>>bi)&1, n = (nw[by]>>bi)&1;
        if (p | n) acc += patch[k] * (float)(p - n);
    }
    return acc;
}

// 4-OC tiled dot product, fully inlined bit expansion.
// Constants declared local so the compiler keeps them in NEON registers
// across the loop (avoids repeated loads from the data segment).
static void dot_4oc_neon(
    const float*   patch, int patch_size,
    const uint8_t* pw0, const uint8_t* nw0,
    const uint8_t* pw1, const uint8_t* nw1,
    const uint8_t* pw2, const uint8_t* nw2,
    const uint8_t* pw3, const uint8_t* nw3,
    float          sums[4])
{
    // Shift vectors: local const so compiler hoists into NEON registers.
    const int32x4_t sh_lo = {0, -1, -2, -3};
    const int32x4_t sh_hi = {-4, -5, -6, -7};
    const uint32x4_t one  = {1u, 1u, 1u, 1u};

    float32x4_t s0_lo = vdupq_n_f32(0.f), s0_hi = vdupq_n_f32(0.f);
    float32x4_t s1_lo = vdupq_n_f32(0.f), s1_hi = vdupq_n_f32(0.f);
    float32x4_t s2_lo = vdupq_n_f32(0.f), s2_hi = vdupq_n_f32(0.f);
    float32x4_t s3_lo = vdupq_n_f32(0.f), s3_hi = vdupq_n_f32(0.f);

    int k = 0;
    for (; k + 8 <= patch_size; k += 8) {
        const float32x4_t xv_lo = vld1q_f32(patch + k);
        const float32x4_t xv_hi = vld1q_f32(patch + k + 4);
        const int bi = k >> 3;

        // Expand one byte of pos/neg bits to {-1,0,+1} float weights
        // and accumulate.  Reuse pv/nv/w_lo/w_hi temporaries for each OC.
        // (Sequential OC0 → OC3 allows the compiler to reuse registers.)

        // OC0
        { uint32x4_t pv = vdupq_n_u32(pw0[bi]), nv = vdupq_n_u32(nw0[bi]);
          s0_lo = vmlaq_f32(s0_lo, xv_lo, vcvtq_f32_s32(vsubq_s32(
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(pv,sh_lo),one)),
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(nv,sh_lo),one)))));
          s0_hi = vmlaq_f32(s0_hi, xv_hi, vcvtq_f32_s32(vsubq_s32(
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(pv,sh_hi),one)),
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(nv,sh_hi),one))))); }
        // OC1
        { uint32x4_t pv = vdupq_n_u32(pw1[bi]), nv = vdupq_n_u32(nw1[bi]);
          s1_lo = vmlaq_f32(s1_lo, xv_lo, vcvtq_f32_s32(vsubq_s32(
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(pv,sh_lo),one)),
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(nv,sh_lo),one)))));
          s1_hi = vmlaq_f32(s1_hi, xv_hi, vcvtq_f32_s32(vsubq_s32(
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(pv,sh_hi),one)),
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(nv,sh_hi),one))))); }
        // OC2
        { uint32x4_t pv = vdupq_n_u32(pw2[bi]), nv = vdupq_n_u32(nw2[bi]);
          s2_lo = vmlaq_f32(s2_lo, xv_lo, vcvtq_f32_s32(vsubq_s32(
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(pv,sh_lo),one)),
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(nv,sh_lo),one)))));
          s2_hi = vmlaq_f32(s2_hi, xv_hi, vcvtq_f32_s32(vsubq_s32(
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(pv,sh_hi),one)),
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(nv,sh_hi),one))))); }
        // OC3
        { uint32x4_t pv = vdupq_n_u32(pw3[bi]), nv = vdupq_n_u32(nw3[bi]);
          s3_lo = vmlaq_f32(s3_lo, xv_lo, vcvtq_f32_s32(vsubq_s32(
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(pv,sh_lo),one)),
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(nv,sh_lo),one)))));
          s3_hi = vmlaq_f32(s3_hi, xv_hi, vcvtq_f32_s32(vsubq_s32(
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(pv,sh_hi),one)),
                    vreinterpretq_s32_u32(vandq_u32(vshlq_u32(nv,sh_hi),one))))); }
    }

    sums[0] = hsum_neon(s0_lo, s0_hi);
    sums[1] = hsum_neon(s1_lo, s1_hi);
    sums[2] = hsum_neon(s2_lo, s2_hi);
    sums[3] = hsum_neon(s3_lo, s3_hi);

    for (; k < patch_size; k++) {
        float xv = patch[k];
        int bi = k & 7, by = k >> 3;
        auto acc1 = [&](float& s, const uint8_t* pw, const uint8_t* nw) {
            int p = (pw[by]>>bi)&1, n = (nw[by]>>bi)&1;
            if (p | n) s += xv * (float)(p - n);
        };
        acc1(sums[0], pw0, nw0);
        acc1(sums[1], pw1, nw1);
        acc1(sums[2], pw2, nw2);
        acc1(sums[3], pw3, nw3);
    }
}

// 8-OC tiled: loads each 8-float input chunk once, feeds 8 independent FMA
// chains.  Requires 16 float32x4_t accumulators; fine on Apple Silicon (32
// NEON registers) and other ARMv8.2+ cores.
static void dot_8oc_neon(
    const float*   patch, int patch_size,
    const uint8_t* pw0, const uint8_t* nw0,
    const uint8_t* pw1, const uint8_t* nw1,
    const uint8_t* pw2, const uint8_t* nw2,
    const uint8_t* pw3, const uint8_t* nw3,
    const uint8_t* pw4, const uint8_t* nw4,
    const uint8_t* pw5, const uint8_t* nw5,
    const uint8_t* pw6, const uint8_t* nw6,
    const uint8_t* pw7, const uint8_t* nw7,
    float          sums[8])
{
    float32x4_t s0l=vdupq_n_f32(0), s0h=vdupq_n_f32(0);
    float32x4_t s1l=vdupq_n_f32(0), s1h=vdupq_n_f32(0);
    float32x4_t s2l=vdupq_n_f32(0), s2h=vdupq_n_f32(0);
    float32x4_t s3l=vdupq_n_f32(0), s3h=vdupq_n_f32(0);
    float32x4_t s4l=vdupq_n_f32(0), s4h=vdupq_n_f32(0);
    float32x4_t s5l=vdupq_n_f32(0), s5h=vdupq_n_f32(0);
    float32x4_t s6l=vdupq_n_f32(0), s6h=vdupq_n_f32(0);
    float32x4_t s7l=vdupq_n_f32(0), s7h=vdupq_n_f32(0);

    const float32x4_t* lut = ternary_lut.entries;

    int k = 0;
    for (; k + 8 <= patch_size; k += 8) {
        const float32x4_t xl = vld1q_f32(patch + k);
        const float32x4_t xh = vld1q_f32(patch + k + 4);
        const int bi = k >> 3;

// 1 table load + 1 FMA per OC per 4 elements, vs ~14 insns with ACCUM8.
#define LUT8(sl, sh, pw, nw) \
        { const uint8_t pb=(pw)[bi], nb=(nw)[bi]; \
          (sl)=vmlaq_f32((sl),xl,lut[((pb & 0xF)<<4)|(nb & 0xF)]); \
          (sh)=vmlaq_f32((sh),xh,lut[((pb >> 4) <<4)|(nb >> 4)]); }

        LUT8(s0l,s0h,pw0,nw0) LUT8(s1l,s1h,pw1,nw1)
        LUT8(s2l,s2h,pw2,nw2) LUT8(s3l,s3h,pw3,nw3)
        LUT8(s4l,s4h,pw4,nw4) LUT8(s5l,s5h,pw5,nw5)
        LUT8(s6l,s6h,pw6,nw6) LUT8(s7l,s7h,pw7,nw7)
#undef LUT8
    }

    sums[0]=hsum_neon(s0l,s0h); sums[1]=hsum_neon(s1l,s1h);
    sums[2]=hsum_neon(s2l,s2h); sums[3]=hsum_neon(s3l,s3h);
    sums[4]=hsum_neon(s4l,s4h); sums[5]=hsum_neon(s5l,s5h);
    sums[6]=hsum_neon(s6l,s6h); sums[7]=hsum_neon(s7l,s7h);

    for (; k < patch_size; k++) {
        float xv = patch[k];
        int bi = k & 7, by = k >> 3;
        auto acc1 = [&](float& s, const uint8_t* pw, const uint8_t* nw) {
            int p=(pw[by]>>bi)&1, n=(nw[by]>>bi)&1;
            if (p|n) s += xv*(float)(p-n);
        };
        acc1(sums[0],pw0,nw0); acc1(sums[1],pw1,nw1);
        acc1(sums[2],pw2,nw2); acc1(sums[3],pw3,nw3);
        acc1(sums[4],pw4,nw4); acc1(sums[5],pw5,nw5);
        acc1(sums[6],pw6,nw6); acc1(sums[7],pw7,nw7);
    }
}

#endif // __ARM_NEON

// ----------------------------------------------------------------------------
// Main 2-D convolution (single-threaded reference; kept for completeness)
// ----------------------------------------------------------------------------

void ggml_bitnet_conv2d_f32(
    const float*   x,
    const uint8_t* pos_w,
    const uint8_t* neg_w,
    float*         out,
    float          scale,
    int N, int IC, int H_in, int W_in,
    int OC, int KH, int KW,
    int stride, int pad)
{
    const int Ho      = (H_in + 2 * pad - KH) / stride + 1;
    const int Wo      = (W_in + 2 * pad - KW) / stride + 1;
    const int patch   = IC * KH * KW;
    const int w_bytes = (patch + 7) / 8;

    float* patch_buf = (float*)malloc((size_t)patch * sizeof(float));
    float  oc_sums[OC_TILE];

    for (int n = 0; n < N; n++) {
        for (int ho = 0; ho < Ho; ho++) {
            const int h_start = ho * stride - pad;
            for (int wo = 0; wo < Wo; wo++) {
                const int w_start = wo * stride - pad;

                if (h_start >= 0 && h_start + KH <= H_in &&
                    w_start >= 0 && w_start + KW <= W_in)
                    collect_patch_fast(patch_buf, x, n, IC, H_in, W_in,
                                       h_start, w_start, KH, KW);
                else
                    collect_patch_padded(patch_buf, x, n, IC, H_in, W_in,
                                         h_start, w_start, KH, KW, patch);

                float* out_base = out + ((int64_t)n * OC * Ho + ho) * Wo + wo;
                int oc = 0;
#if defined(__AVX2__)
                for (; oc + OC_TILE <= OC; oc += OC_TILE) {
                    dot_4oc_avx2(patch_buf, patch,
                        pos_w+(size_t)(oc+0)*w_bytes, neg_w+(size_t)(oc+0)*w_bytes,
                        pos_w+(size_t)(oc+1)*w_bytes, neg_w+(size_t)(oc+1)*w_bytes,
                        pos_w+(size_t)(oc+2)*w_bytes, neg_w+(size_t)(oc+2)*w_bytes,
                        pos_w+(size_t)(oc+3)*w_bytes, neg_w+(size_t)(oc+3)*w_bytes,
                        oc_sums);
                    for (int j = 0; j < OC_TILE; j++)
                        out_base[(oc+j)*Ho*Wo] = oc_sums[j]*scale;
                }
                for (; oc < OC; oc++)
                    out_base[oc*Ho*Wo] = dot_1oc_avx2(patch_buf,
                        pos_w+(size_t)oc*w_bytes, neg_w+(size_t)oc*w_bytes, patch)*scale;
#elif defined(__ARM_NEON)
                for (; oc + OC_TILE <= OC; oc += OC_TILE) {
                    dot_8oc_neon(patch_buf, patch,
                        pos_w+(size_t)(oc+0)*w_bytes, neg_w+(size_t)(oc+0)*w_bytes,
                        pos_w+(size_t)(oc+1)*w_bytes, neg_w+(size_t)(oc+1)*w_bytes,
                        pos_w+(size_t)(oc+2)*w_bytes, neg_w+(size_t)(oc+2)*w_bytes,
                        pos_w+(size_t)(oc+3)*w_bytes, neg_w+(size_t)(oc+3)*w_bytes,
                        pos_w+(size_t)(oc+4)*w_bytes, neg_w+(size_t)(oc+4)*w_bytes,
                        pos_w+(size_t)(oc+5)*w_bytes, neg_w+(size_t)(oc+5)*w_bytes,
                        pos_w+(size_t)(oc+6)*w_bytes, neg_w+(size_t)(oc+6)*w_bytes,
                        pos_w+(size_t)(oc+7)*w_bytes, neg_w+(size_t)(oc+7)*w_bytes,
                        oc_sums);
                    for (int j = 0; j < OC_TILE; j++)
                        out_base[(oc+j)*Ho*Wo] = oc_sums[j]*scale;
                }
                for (; oc < OC; oc++)
                    out_base[oc*Ho*Wo] = dot_1oc_neon(patch_buf,
                        pos_w+(size_t)oc*w_bytes, neg_w+(size_t)oc*w_bytes, patch)*scale;
#else
                for (; oc < OC; oc++) {
                    const uint8_t* pw = pos_w+(size_t)oc*w_bytes;
                    const uint8_t* nw = neg_w+(size_t)oc*w_bytes;
                    float sum = 0.0f;
                    for (int k = 0; k < patch; k++) {
                        int bi = k&7, by = k>>3;
                        if ((pw[by]>>bi)&1) sum += patch_buf[k];
                        if ((nw[by]>>bi)&1) sum -= patch_buf[k];
                    }
                    out_base[oc*Ho*Wo] = sum*scale;
                }
#endif
            }
        }
    }

    free(patch_buf);
}

// ----------------------------------------------------------------------------
// Thread-safe slice: processes output positions [hw_start, hw_end) for image n.
// patch_buf: caller-owned scratch (IC*KH*KW floats).
// ----------------------------------------------------------------------------
void ggml_bitnet_conv2d_f32_slice(
    const float*   x,
    const uint8_t* pos_w,
    const uint8_t* neg_w,
    float*         out,
    float          scale,
    int n, int IC, int H_in, int W_in,
    int OC, int KH, int KW, int stride, int pad,
    int Ho, int Wo,
    int hw_start, int hw_end,
    float* patch_buf)
{
    const int patch   = IC * KH * KW;
    const int w_bytes = (patch + 7) / 8;
    float oc_sums[OC_TILE];

    for (int hw = hw_start; hw < hw_end; hw++) {
        const int ho      = hw / Wo;
        const int wo      = hw % Wo;
        const int h_start = ho * stride - pad;
        const int w_start = wo * stride - pad;

        if (h_start >= 0 && h_start + KH <= H_in &&
            w_start >= 0 && w_start + KW <= W_in)
            collect_patch_fast(patch_buf, x, n, IC, H_in, W_in,
                               h_start, w_start, KH, KW);
        else
            collect_patch_padded(patch_buf, x, n, IC, H_in, W_in,
                                 h_start, w_start, KH, KW, patch);

        float* out_base = out + ((int64_t)n * OC * Ho + ho) * Wo + wo;
        int oc = 0;

#if defined(__AVX2__)
        for (; oc + OC_TILE <= OC; oc += OC_TILE) {
            dot_4oc_avx2(patch_buf, patch,
                pos_w+(size_t)(oc+0)*w_bytes, neg_w+(size_t)(oc+0)*w_bytes,
                pos_w+(size_t)(oc+1)*w_bytes, neg_w+(size_t)(oc+1)*w_bytes,
                pos_w+(size_t)(oc+2)*w_bytes, neg_w+(size_t)(oc+2)*w_bytes,
                pos_w+(size_t)(oc+3)*w_bytes, neg_w+(size_t)(oc+3)*w_bytes,
                oc_sums);
            for (int j = 0; j < OC_TILE; j++)
                out_base[(oc+j)*Ho*Wo] = oc_sums[j]*scale;
        }
        for (; oc < OC; oc++)
            out_base[oc*Ho*Wo] = dot_1oc_avx2(patch_buf,
                pos_w+(size_t)oc*w_bytes, neg_w+(size_t)oc*w_bytes, patch)*scale;
#elif defined(__ARM_NEON)
        for (; oc + OC_TILE <= OC; oc += OC_TILE) {
            dot_8oc_neon(patch_buf, patch,
                pos_w+(size_t)(oc+0)*w_bytes, neg_w+(size_t)(oc+0)*w_bytes,
                pos_w+(size_t)(oc+1)*w_bytes, neg_w+(size_t)(oc+1)*w_bytes,
                pos_w+(size_t)(oc+2)*w_bytes, neg_w+(size_t)(oc+2)*w_bytes,
                pos_w+(size_t)(oc+3)*w_bytes, neg_w+(size_t)(oc+3)*w_bytes,
                pos_w+(size_t)(oc+4)*w_bytes, neg_w+(size_t)(oc+4)*w_bytes,
                pos_w+(size_t)(oc+5)*w_bytes, neg_w+(size_t)(oc+5)*w_bytes,
                pos_w+(size_t)(oc+6)*w_bytes, neg_w+(size_t)(oc+6)*w_bytes,
                pos_w+(size_t)(oc+7)*w_bytes, neg_w+(size_t)(oc+7)*w_bytes,
                oc_sums);
            for (int j = 0; j < OC_TILE; j++)
                out_base[(oc+j)*Ho*Wo] = oc_sums[j]*scale;
        }
        for (; oc < OC; oc++)
            out_base[oc*Ho*Wo] = dot_1oc_neon(patch_buf,
                pos_w+(size_t)oc*w_bytes, neg_w+(size_t)oc*w_bytes, patch)*scale;
#else
        for (; oc < OC; oc++) {
            const uint8_t* pw = pos_w+(size_t)oc*w_bytes;
            const uint8_t* nw = neg_w+(size_t)oc*w_bytes;
            float sum = 0.0f;
            for (int k = 0; k < patch; k++) {
                int bi = k&7, by = k>>3;
                if ((pw[by]>>bi)&1) sum += patch_buf[k];
                if ((nw[by]>>bi)&1) sum -= patch_buf[k];
            }
            out_base[oc*Ho*Wo] = sum*scale;
        }
#endif
    }
}
