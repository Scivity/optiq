// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

// The K-quant family as the engine sees it: every block of 256 weights has sub-blocks of SB weights, a multiplier ls
// (and for the affine types a multiplier lm) per sub-block, an fp16 scale d (and dmin) per block and a code q per weight:
//
//     w_hat = d (ls - offs) (q - offq) - dmin lm
//
//   type   SB  q range  offq  ls range (offs)   lm range   dmin
//   Q2_K   16  0..3     0     0..15  (0)        0..15      yes
//   Q3_K   16  0..7     4     0..63  (32)       -          no
//   Q4_K   32  0..15    0     0..63  (0)        0..63      yes
//   Q5_K   32  0..31    0     0..63  (0)        0..63      yes
//   Q6_K   16  0..63    32    0..255 (128)      -          no
//
// the I-quants with a table of values: the code is an index into a table of 16 values and the weight is d (ls - offs) T[q]
//
//   IQ4_NL 32  0..15    -     1 (the constant)  -          no      T = kvalues_iq4nl (OQ_IQ4NL_VALUES)
//   IQ4_XS 32  0..15    -     0..63  (32)       -          no      one fp16 d per block of 256
//
//   MXFP4  32  0..15    -     1 (the constant)  -          no      T = the e2m1 values (OQ_MXFP4_VALUES), d a power of two
//
// (oq_fmt.lut = 1: the value of a code is T[q] and not q - offq; the step from a code to the next is T[q + 1] - T[q]; lut = 2:
// the table of MXFP4. ggml orders its codes 0, 1, .. 12 and then -0, -1, .. -12; the engine's codes are the same 16 values in
// increasing order, so that a step of a code is a step of the value through zero too, and oq_pack / oq_unpack translate.
// oq_fmt.pow2 = 1: the scale is an E8M0 exponent, d = 2^(e - 128): the engine keeps it as an fp16 power of two)
//
// oq_unpack / oq_pack convert supported K, legacy and IQ ggml blocks to/from the engine fields; the
// layouts follow dequantize_row_* of ggml-quants.c. d and dmin are the fp16 bit patterns.

#include <stdint.h>

#ifdef __CUDACC__
#define OQ_HD __host__ __device__
#else
#define OQ_HD
#endif

enum { OQ_Q2_K = 2, OQ_Q3_K = 3, OQ_Q4_K = 4, OQ_Q5_K = 5, OQ_Q6_K = 6, OQ_Q4_0 = 10, OQ_Q4_1 = 11, OQ_Q5_0 = 12, OQ_Q5_1 = 13, OQ_Q8_0 = 14,
       OQ_IQ2_XXS = 16, OQ_IQ2_XS = 17, OQ_IQ3_XXS = 18, OQ_IQ4_NL = 20, OQ_IQ3_S = 21, OQ_IQ2_S = 22, OQ_IQ4_XS = 23, OQ_MXFP4 = 24 };

// the values of the 16 codes of IQ4_NL and IQ4_XS (kvalues_iq4nl of ggml)
#define OQ_IQ4NL_VALUES -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
static constexpr int8_t oq_iq4nl_values[16] = { OQ_IQ4NL_VALUES };
// the values of the engine's 16 codes of MXFP4 (kvalues_mxfp4 of ggml, twice the e2m1 values, in increasing order: -0 and +0
// are the codes 7 and 8)
#define OQ_MXFP4_VALUES -12, -8, -6, -4, -3, -2, -1, 0, 0, 1, 2, 3, 4, 6, 8, 12
static constexpr int8_t oq_mxfp4_values[16] = { OQ_MXFP4_VALUES };
// the nibble ggml stores for an engine code, and back (ggml: 0..7 the values 0, 1, 2, 3, 4, 6, 8, 12; 8..15 the same negated)
OQ_HD static inline uint8_t oq_mxfp4_nibble(int code) { return (uint8_t) (code <= 6 ? 15 - code : code == 7 ? 8 : code - 8); }
OQ_HD static inline uint8_t oq_mxfp4_code(int nibble) { return (uint8_t) (nibble >= 9 ? 15 - nibble : nibble == 8 ? 7 : nibble + 8); }

typedef struct {
    int type, SB, sbs, nsbb, nmax, offq, offs, lsmax, lmmax, has_min, blk_bytes;
    int qk;      // weights per fp16 scale: 256 for K/grid IQ/IQ4_XS; 32 for legacy/IQ4_NL
    int nols;    // 1: no multipliers to move (the legacy types have one scale per block of 32 and nothing between scale and code)
    int lut;     // 1: the value of a code is the entry of a table (IQ4_NL, IQ4_XS), not q - offq
    int grid;    // 1: a grid I-quant (optiq-iqgrid.h): q is bit 7 the sign and bits 0..6 the magnitude, the weights of a unit come from a codebook
    int gw;      // the width of an entry of the grid: 8 or 4 weights
    int parity;  // 1: the signs of a unit of 8 have an even number of minus signs (7 of the 8 bits are stored)
    float gscale;   // grid types: the factor of the magnitude that the engine's multiplier ls = 2 s + 1 leaves out
    int pow2;       // 1: the scale d is a power of two (MXFP4: an E8M0 exponent)
} oq_fmt;

// the value of code q of the format (the factor of d (ls - offs)); host side, the engine has its own on the device
static inline float oq_value(const oq_fmt & F, int q) {
    if (F.grid) return ((q & 0x80) ? -1.0f : 1.0f) * (float) (q & 0x7F) * F.gscale;
    if (F.lut == 2) return (float) oq_mxfp4_values[q & 15];
    return F.lut ? (float) oq_iq4nl_values[q] : (float) (q - F.offq);
}

// MXFP4: the fp16 bits of the power of two d = 2^(e - 128) (0 below the range of fp16, where the weights are below 2^-21), and
// the exponent of an fp16 power of two (e = 0 for 0: ggml reads 2^-128 there)
OQ_HD static inline uint16_t oq_e8m0_to_half(uint8_t e) {
    const int p = (int) e - 128;
    if (p < -24) return 0;
    if (p > 15) return (uint16_t) (30 << 10);              // 2^15, the largest power of two of fp16
    return p >= -14 ? (uint16_t) ((p + 15) << 10) : (uint16_t) (1u << (p + 24));
}
OQ_HD static inline uint8_t oq_half_to_e8m0(uint16_t h) {
    h &= 0x7FFF;
    if (!h) return 0;
    const int exp = h >> 10, man = h & 0x3FF;
    int p;
    if (exp) p = exp - 15 + (man >= 0x200 ? 1 : 0);        // a power of two has man = 0; anything else is rounded to the nearer
    else { p = -24; for (int m = man; m > 1; m >>= 1) ++p; }
    return (uint8_t) (p + 128);
}

#include "optiq-iqgrid.h"

static inline oq_fmt oq_fmt_of(int type) {
    switch (type) {
        case OQ_Q2_K: return { OQ_Q2_K, 16, 4, 16, 3,  0, 0,   15, 15, 1, 84,  256, 0, 0 };
        case OQ_Q3_K: return { OQ_Q3_K, 16, 4, 16, 7,  4, 32,  63, 0,  0, 110, 256, 0, 0 };
        case OQ_Q5_K: return { OQ_Q5_K, 32, 5, 8,  31, 0, 0,   63, 63, 1, 176, 256, 0, 0 };
        case OQ_Q6_K: return { OQ_Q6_K, 16, 4, 16, 63, 32, 128, 255, 0, 0, 210, 256, 0, 0 };
        // w = d (q - offq) [- dmin lm with lm = 1] per block of 32: the multiplier ls is the constant 1
        case OQ_Q4_0: return { OQ_Q4_0, 32, 5, 1,  15, 8,  0,   1, 0, 0, 18,  32, 1, 0 };
        case OQ_Q4_1: return { OQ_Q4_1, 32, 5, 1,  15, 0,  0,   1, 1, 1, 20,  32, 1, 0 };
        case OQ_Q5_0: return { OQ_Q5_0, 32, 5, 1,  31, 16, 0,   1, 0, 0, 22,  32, 1, 0 };
        case OQ_Q5_1: return { OQ_Q5_1, 32, 5, 1,  31, 0,  0,   1, 1, 1, 24,  32, 1, 0 };
        case OQ_Q8_0: return { OQ_Q8_0, 32, 5, 1,  255, 128, 0, 1, 0, 0, 34,  32, 1, 0 };      // the int8 code stored as q + 128
        // a table of 16 values: w = d (ls - offs) T[q]; IQ4_NL has the scale of a block of 32 only, IQ4_XS a 6-bit multiplier per 32 and the fp16 d of 256
        case OQ_IQ4_NL: return { OQ_IQ4_NL, 32, 5, 1, 15, 0, 0,  1, 0, 0, 18,  32,  1, 1 };
        case OQ_IQ4_XS: return { OQ_IQ4_XS, 32, 5, 8, 15, 0, 32, 63, 0, 0, 136, 256, 0, 1 };
        // the e2m1 table of 16 values with one power-of-two scale per block of 32 (the E8M0 byte and 16 bytes of nibbles)
        case OQ_MXFP4:  return { OQ_MXFP4, 32, 5, 1, 15, 0, 0,  1, 0, 0, 17,  32,  1, 2, 0, 0, 0, 0.0f, 1 };
        // the grid types: ls = 2 s + 1 (1..31, odd), w = d ls gscale sign magnitude; the last four fields are grid, gw, parity, gscale
        case OQ_IQ2_XXS: return { OQ_IQ2_XXS, 32, 5, 8,  127, 0, 0, 31, 0, 0, 66,  256, 0, 0, 1, 8, 1, 0.125f };
        case OQ_IQ2_XS:  return { OQ_IQ2_XS,  16, 4, 16, 127, 0, 0, 31, 0, 0, 74,  256, 0, 0, 1, 8, 1, 0.125f };
        case OQ_IQ2_S:   return { OQ_IQ2_S,   16, 4, 16, 127, 0, 0, 31, 0, 0, 82,  256, 0, 0, 1, 8, 0, 0.125f };
        case OQ_IQ3_XXS: return { OQ_IQ3_XXS, 32, 5, 8,  127, 0, 0, 31, 0, 0, 98,  256, 0, 0, 1, 4, 1, 0.25f };
        case OQ_IQ3_S:   return { OQ_IQ3_S,   32, 5, 8,  127, 0, 0, 31, 0, 0, 110, 256, 0, 0, 1, 4, 0, 1.0f };
        default:      return { OQ_Q4_K, 32, 5, 8,  15, 0, 0,   63, 63, 1, 144, 256, 0, 0 };
    }
}

// scales and mins of q4_K / q5_K (get_scale_min_k4)
OQ_HD static inline void oq_k4_unpack(const uint8_t * sc, uint8_t * ls, uint8_t * lm) {
    for (int j = 0; j < 8; ++j) {
        if (j < 4) { ls[j] = sc[j] & 63; lm[j] = sc[j + 4] & 63; }
        else {
            ls[j] = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
            lm[j] = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
    }
}

OQ_HD static inline void oq_k4_pack(uint8_t * q, const uint8_t * ls, const uint8_t * lm) {
    for (int k = 0; k < 12; ++k) q[k] = 0;
    for (int j = 0; j < 8; ++j) {
        if (j < 4) { q[j] = ls[j]; q[j + 4] = lm[j]; }
        else {
            q[j + 4] = (ls[j] & 0xF) | ((lm[j] & 0xF) << 4);
            q[j - 4] |= ((ls[j] >> 4) << 6);
            q[j - 0] |= ((lm[j] >> 4) << 6);
        }
    }
}

OQ_HD static inline uint16_t oq_u16(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }
OQ_HD static inline void oq_put16(uint8_t * p, uint16_t v) { p[0] = (uint8_t) (v & 0xFF); p[1] = (uint8_t) (v >> 8); }

OQ_HD static inline void oq_unpack(int type, const uint8_t * b, uint8_t * q, uint8_t * ls, uint8_t * lm, uint16_t * d, uint16_t * dm) {
    switch (type) {
        case OQ_Q4_0: case OQ_Q4_1: case OQ_Q5_0: case OQ_Q5_1: case OQ_Q8_0: {
            const bool has_m = type == OQ_Q4_1 || type == OQ_Q5_1;
            const bool five  = type == OQ_Q5_0 || type == OQ_Q5_1;
            *d = oq_u16(b);
            // ggml keeps m (the value of code 0); the engine's min is dmin with lm = 1 and w = d q - dmin lm, so dmin = -m
            *dm = has_m ? (uint16_t) (oq_u16(b + 2) ^ 0x8000) : 0;
            ls[0] = 1; lm[0] = has_m ? 1 : 0;
            if (type == OQ_Q8_0) {
                for (int e = 0; e < 32; ++e) q[e] = (uint8_t) ((int) (int8_t) b[2 + e] + 128);
                break;
            }
            const uint8_t * qh = b + 2 + (has_m ? 2 : 0);
            const uint8_t * qs = qh + (five ? 4 : 0);
            const uint32_t hb = five ? (uint32_t) qh[0] | ((uint32_t) qh[1] << 8) | ((uint32_t) qh[2] << 16) | ((uint32_t) qh[3] << 24) : 0;
            for (int j = 0; j < 16; ++j) {
                q[j]      = (uint8_t) ((qs[j] & 0xF) | (five ? (((hb >> j) & 1) << 4) : 0));
                q[j + 16] = (uint8_t) ((qs[j] >> 4)  | (five ? (((hb >> (j + 16)) & 1) << 4) : 0));
            }
        } break;
        case OQ_IQ2_XXS: oq_grid_unpack<OQ_IQ2_XXS>(b, q, ls, d); *dm = 0; for (int j = 0; j < 256 / oq_grid<OQ_IQ2_XXS>::SB; ++j) lm[j] = 0; break;
        case OQ_IQ2_XS:  oq_grid_unpack<OQ_IQ2_XS>(b, q, ls, d);  *dm = 0; for (int j = 0; j < 256 / oq_grid<OQ_IQ2_XS>::SB; ++j) lm[j] = 0; break;
        case OQ_IQ2_S:   oq_grid_unpack<OQ_IQ2_S>(b, q, ls, d);   *dm = 0; for (int j = 0; j < 256 / oq_grid<OQ_IQ2_S>::SB; ++j) lm[j] = 0; break;
        case OQ_IQ3_XXS: oq_grid_unpack<OQ_IQ3_XXS>(b, q, ls, d); *dm = 0; for (int j = 0; j < 256 / oq_grid<OQ_IQ3_XXS>::SB; ++j) lm[j] = 0; break;
        case OQ_IQ3_S:   oq_grid_unpack<OQ_IQ3_S>(b, q, ls, d);   *dm = 0; for (int j = 0; j < 256 / oq_grid<OQ_IQ3_S>::SB; ++j) lm[j] = 0; break;
        case OQ_IQ4_NL: {                                  // d, then 16 bytes: the low nibble is the weight j, the high one j + 16
            *d = oq_u16(b); *dm = 0; ls[0] = 1; lm[0] = 0;
            for (int j = 0; j < 16; ++j) { q[j] = b[2 + j] & 0xF; q[j + 16] = b[2 + j] >> 4; }
        } break;
        case OQ_MXFP4: {                                   // the E8M0 byte, then 16 bytes of nibbles as IQ4_NL
            *d = oq_e8m0_to_half(b[0]); *dm = 0; ls[0] = 1; lm[0] = 0;
            for (int j = 0; j < 16; ++j) { q[j] = oq_mxfp4_code(b[1 + j] & 0xF); q[j + 16] = oq_mxfp4_code(b[1 + j] >> 4); }
        } break;
        case OQ_IQ4_XS: {                                  // d, scales_h (16 bits), scales_l (4 bytes), 128 bytes of nibbles
            const uint32_t sh = oq_u16(b + 2);
            const uint8_t * sl = b + 4, * qs = b + 8;
            *d = oq_u16(b); *dm = 0;
            for (int ib = 0; ib < 8; ++ib) {
                ls[ib] = (uint8_t) (((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4));
                lm[ib] = 0;
                for (int j = 0; j < 16; ++j) { q[32 * ib + j] = qs[16 * ib + j] & 0xF; q[32 * ib + 16 + j] = qs[16 * ib + j] >> 4; }
            }
        } break;
        case OQ_Q2_K: {
            for (int j = 0; j < 16; ++j) { ls[j] = b[j] & 15; lm[j] = b[j] >> 4; }
            const uint8_t * qs = b + 16;
            for (int e = 0; e < 256; ++e) {
                const int n = e / 128, j = (e % 128) / 32, l = e % 32;
                q[e] = (qs[32 * n + l] >> (2 * j)) & 3;
            }
            *d = oq_u16(b + 80); *dm = oq_u16(b + 82);
        } break;
        case OQ_Q3_K: {
            const uint8_t * hm = b, * qs = b + 32, * sc = b + 96;
            for (int i = 0; i < 16; ++i) {
                const int g = i / 4, k = i % 4;
                ls[i] = (uint8_t) (((sc[(g & 1) * 4 + k] >> (4 * (g >> 1))) & 0xF) | (((sc[8 + k] >> (2 * g)) & 3) << 4));
                lm[i] = 0;
            }
            for (int e = 0; e < 256; ++e) {
                const int n = e / 128, j = (e % 128) / 32, l = e % 32;
                q[e] = (uint8_t) (((qs[32 * n + l] >> (2 * j)) & 3) | (((hm[l] >> (4 * n + j)) & 1) << 2));
            }
            *d = oq_u16(b + 108); *dm = 0;
        } break;
        case OQ_Q5_K: {
            oq_k4_unpack(b + 4, ls, lm);
            const uint8_t * qh = b + 16, * qs = b + 48;
            for (int g = 0; g < 4; ++g) for (int l = 0; l < 32; ++l) {
                const uint8_t by = qs[32 * g + l];
                q[64 * g + l]      = (uint8_t) ((by & 0xF) | (((qh[l] >> (2 * g)) & 1) << 4));
                q[64 * g + 32 + l] = (uint8_t) ((by >> 4)  | (((qh[l] >> (2 * g + 1)) & 1) << 4));
            }
            *d = oq_u16(b); *dm = oq_u16(b + 2);
        } break;
        case OQ_Q6_K: {
            const uint8_t * ql = b, * qh = b + 128;
            for (int i = 0; i < 16; ++i) { ls[i] = (uint8_t) ((int) (int8_t) b[192 + i] + 128); lm[i] = 0; }
            for (int n = 0; n < 2; ++n) for (int l = 0; l < 32; ++l) {
                const uint8_t h = qh[32 * n + l];
                q[128 * n + l]      = (uint8_t) ((ql[64 * n + l] & 0xF)      | (((h >> 0) & 3) << 4));
                q[128 * n + 32 + l] = (uint8_t) ((ql[64 * n + 32 + l] & 0xF) | (((h >> 2) & 3) << 4));
                q[128 * n + 64 + l] = (uint8_t) ((ql[64 * n + l] >> 4)       | (((h >> 4) & 3) << 4));
                q[128 * n + 96 + l] = (uint8_t) ((ql[64 * n + 32 + l] >> 4)  | (((h >> 6) & 3) << 4));
            }
            *d = oq_u16(b + 208); *dm = 0;
        } break;
        default: {                                         // Q4_K
            oq_k4_unpack(b + 4, ls, lm);
            const uint8_t * qs = b + 16;
            for (int g = 0; g < 4; ++g) for (int l = 0; l < 32; ++l) {
                q[64 * g + l]      = qs[32 * g + l] & 0xF;
                q[64 * g + 32 + l] = qs[32 * g + l] >> 4;
            }
            *d = oq_u16(b); *dm = oq_u16(b + 2);
        }
    }
}

OQ_HD static inline void oq_pack(int type, uint8_t * b, const uint8_t * q, const uint8_t * ls, const uint8_t * lm, uint16_t d, uint16_t dm) {
    switch (type) {
        case OQ_Q4_0: case OQ_Q4_1: case OQ_Q5_0: case OQ_Q5_1: case OQ_Q8_0: {
            const bool has_m = type == OQ_Q4_1 || type == OQ_Q5_1;
            const bool five  = type == OQ_Q5_0 || type == OQ_Q5_1;
            oq_put16(b, d);
            if (has_m) oq_put16(b + 2, (uint16_t) (dm ^ 0x8000));
            if (type == OQ_Q8_0) {
                for (int e = 0; e < 32; ++e) b[2 + e] = (uint8_t) (int8_t) ((int) q[e] - 128);
                break;
            }
            uint8_t * qh = b + 2 + (has_m ? 2 : 0);
            uint8_t * qs = qh + (five ? 4 : 0);
            uint32_t hb = 0;
            for (int j = 0; j < 16; ++j) {
                qs[j] = (uint8_t) ((q[j] & 0xF) | ((q[j + 16] & 0xF) << 4));
                if (five) hb |= (uint32_t) ((q[j] >> 4) & 1) << j | (uint32_t) ((q[j + 16] >> 4) & 1) << (j + 16);
            }
            if (five) { qh[0] = hb & 0xFF; qh[1] = (hb >> 8) & 0xFF; qh[2] = (hb >> 16) & 0xFF; qh[3] = (hb >> 24) & 0xFF; }
        } break;
        case OQ_IQ2_XXS: oq_grid_pack<OQ_IQ2_XXS>(b, q, ls, d); break;
        case OQ_IQ2_XS:  oq_grid_pack<OQ_IQ2_XS>(b, q, ls, d);  break;
        case OQ_IQ2_S:   oq_grid_pack<OQ_IQ2_S>(b, q, ls, d);   break;
        case OQ_IQ3_XXS: oq_grid_pack<OQ_IQ3_XXS>(b, q, ls, d); break;
        case OQ_IQ3_S:   oq_grid_pack<OQ_IQ3_S>(b, q, ls, d);   break;
        case OQ_IQ4_NL: {
            oq_put16(b, d);
            for (int j = 0; j < 16; ++j) b[2 + j] = (uint8_t) ((q[j] & 0xF) | ((q[j + 16] & 0xF) << 4));
        } break;
        case OQ_MXFP4: {
            b[0] = oq_half_to_e8m0(d);
            for (int j = 0; j < 16; ++j) b[1 + j] = (uint8_t) (oq_mxfp4_nibble(q[j] & 0xF) | (oq_mxfp4_nibble(q[j + 16] & 0xF) << 4));
        } break;
        case OQ_IQ4_XS: {
            oq_put16(b, d);
            uint32_t sh = 0;
            uint8_t * sl = b + 4, * qs = b + 8;
            for (int i = 0; i < 4; ++i) sl[i] = 0;
            for (int ib = 0; ib < 8; ++ib) {
                sl[ib / 2] |= (uint8_t) ((ls[ib] & 0xF) << (4 * (ib % 2)));
                sh |= (uint32_t) ((ls[ib] >> 4) & 3) << (2 * ib);
                for (int j = 0; j < 16; ++j) qs[16 * ib + j] = (uint8_t) ((q[32 * ib + j] & 0xF) | ((q[32 * ib + 16 + j] & 0xF) << 4));
            }
            oq_put16(b + 2, (uint16_t) sh);
        } break;
        case OQ_Q2_K: {
            for (int j = 0; j < 16; ++j) b[j] = (uint8_t) ((ls[j] & 15) | ((lm[j] & 15) << 4));
            uint8_t * qs = b + 16;
            for (int i = 0; i < 64; ++i) qs[i] = 0;
            for (int e = 0; e < 256; ++e) {
                const int n = e / 128, j = (e % 128) / 32, l = e % 32;
                qs[32 * n + l] |= (uint8_t) ((q[e] & 3) << (2 * j));
            }
            oq_put16(b + 80, d); oq_put16(b + 82, dm);
        } break;
        case OQ_Q3_K: {
            uint8_t * hm = b, * qs = b + 32, * sc = b + 96;
            for (int i = 0; i < 32; ++i) hm[i] = 0;
            for (int i = 0; i < 64; ++i) qs[i] = 0;
            for (int i = 0; i < 12; ++i) sc[i] = 0;
            for (int i = 0; i < 16; ++i) {
                const int g = i / 4, k = i % 4;
                sc[(g & 1) * 4 + k] |= (uint8_t) ((ls[i] & 0xF) << (4 * (g >> 1)));
                sc[8 + k] |= (uint8_t) (((ls[i] >> 4) & 3) << (2 * g));
            }
            for (int e = 0; e < 256; ++e) {
                const int n = e / 128, j = (e % 128) / 32, l = e % 32;
                qs[32 * n + l] |= (uint8_t) ((q[e] & 3) << (2 * j));
                hm[l] |= (uint8_t) (((q[e] >> 2) & 1) << (4 * n + j));
            }
            oq_put16(b + 108, d);
        } break;
        case OQ_Q5_K: {
            oq_k4_pack(b + 4, ls, lm);
            uint8_t * qh = b + 16, * qs = b + 48;
            for (int i = 0; i < 32; ++i) qh[i] = 0;
            for (int g = 0; g < 4; ++g) for (int l = 0; l < 32; ++l) {
                const uint8_t a = q[64 * g + l], c = q[64 * g + 32 + l];
                qs[32 * g + l] = (uint8_t) ((a & 0xF) | ((c & 0xF) << 4));
                qh[l] |= (uint8_t) ((((a >> 4) & 1) << (2 * g)) | (((c >> 4) & 1) << (2 * g + 1)));
            }
            oq_put16(b, d); oq_put16(b + 2, dm);
        } break;
        case OQ_Q6_K: {
            uint8_t * ql = b, * qh = b + 128;
            for (int i = 0; i < 16; ++i) b[192 + i] = (uint8_t) (int8_t) ((int) ls[i] - 128);
            for (int n = 0; n < 2; ++n) for (int l = 0; l < 32; ++l) {
                const uint8_t a = q[128 * n + l], c = q[128 * n + 32 + l], e = q[128 * n + 64 + l], f = q[128 * n + 96 + l];
                ql[64 * n + l]      = (uint8_t) ((a & 0xF) | ((e & 0xF) << 4));
                ql[64 * n + 32 + l] = (uint8_t) ((c & 0xF) | ((f & 0xF) << 4));
                qh[32 * n + l] = (uint8_t) (((a >> 4) & 3) | (((c >> 4) & 3) << 2) | (((e >> 4) & 3) << 4) | (((f >> 4) & 3) << 6));
            }
            oq_put16(b + 208, d);
        } break;
        default: {                                         // Q4_K
            oq_k4_pack(b + 4, ls, lm);
            uint8_t * qs = b + 16;
            for (int g = 0; g < 4; ++g) for (int l = 0; l < 32; ++l)
                qs[32 * g + l] = (uint8_t) ((q[64 * g + l] & 0xF) | (q[64 * g + 32 + l] << 4));
            oq_put16(b, d); oq_put16(b + 2, dm);
        }
    }
}
