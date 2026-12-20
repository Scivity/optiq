// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

// The grid I-quants (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) as the engine sees them. Included by optiq-fmt.h after the
// type numbers and OQ_HD; not a header of its own.
//
// What these types have in common. A block of 256 weights is 32 units of 8 weights. A unit has one sign byte (8 signs) and
// its magnitudes are entries of a codebook (the grid): one entry of 8 magnitudes (IQ2_*), or two entries of 4 (IQ3_*). The
// block has an fp16 d and a 4-bit scale s per sub-block of SB weights, and the weight is
//
//     w = d * kappa * (s + 1/2) * sign * magnitude           kappa = 1/4 (IQ2_*), 1/2 (IQ3_XXS), 2 (IQ3_S)
//
// The engine keeps the block as q[256] (bit 7 the sign, bits 0..6 the magnitude), ls[SB sub-blocks] = 2 s + 1 (so that the
// factor of the multiplier is ls and the constant kappa / 2 goes into the magnitude: F.gscale) and d.
// Where the types differ: the sign byte is free (IQ2_S, IQ3_S) or has to have an even number of minus signs (the other three:
// 7 bits are stored and the eighth is the parity), the size of the grid, SB, and where the bits of a unit are in the block.
// Everything above the layout of the bits (pack, unpack, the search for the entry of a group of magnitudes) is written once
// over the traits oq_grid<T>.

#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

enum { OQ_GRID_TOTAL = 2560 };                 // entries of all the grids: IQ2_XXS 256, IQ2_XS 512, IQ2_S 1024, IQ3_XXS 256, IQ3_S 512

// the grids on the host (optiq-iqtables.cpp, from ggml-common.h): NGRID entries, byte j of an entry is the magnitude of weight j
const uint64_t * oq_iq_grid_host(int type);

OQ_HD static inline int oq_grid_off(int type) {
    switch (type) {
        case OQ_IQ2_XXS: return 0;
        case OQ_IQ2_XS:  return 256;
        case OQ_IQ2_S:   return 768;
        case OQ_IQ3_XXS: return 1792;
        default:         return 2048;          // OQ_IQ3_S
    }
}

#ifdef __CUDACC__
// the same tables on the device, filled by oq_upload_grids() of the engine
static __constant__ uint64_t c_oq_grid[OQ_GRID_TOTAL];
#endif

OQ_HD static inline uint64_t oq_grid_at(int type, int idx) {
#ifdef __CUDA_ARCH__
    return c_oq_grid[oq_grid_off(type) + idx];
#else
    return oq_iq_grid_host(type)[idx];
#endif
}

// sign byte of a 7-bit index: the index with the parity of its bits as the eighth bit (ksigns_iq2xs of ggml)
OQ_HD static inline uint8_t oq_ksigns(int idx7) {
    int p = idx7 ^ (idx7 >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return (uint8_t) (idx7 | ((p & 1) << 7));
}

// the bits of one unit of 8 weights of a block, wherever the type keeps them
struct oq_unit {
    int idx[2];          // the entries of the grid (one for the 8-wide types, two for the 4-wide ones)
    uint8_t signs;       // the sign byte: bit j set, weight j is negative
};

template <int T> struct oq_grid;

// ---- IQ2_XXS: d, 8 x (4 bytes of entries (8 bits), 4 x 7 bits of signs and the 4-bit scale of the 32 weights)
template <> struct oq_grid<OQ_IQ2_XXS> {
    static constexpr int GW = 8, NGRID = 256, SB = 32, BLK = 66, PARITY = 1;
    OQ_HD static inline uint32_t aux1(const uint8_t * b, int ib32) { const uint8_t * p = b + 2 + 8 * ib32 + 4; return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t) p[3] << 24); }
    OQ_HD static inline oq_unit get(const uint8_t * b, int u) {
        const int ib32 = u >> 2, l = u & 3;
        oq_unit r; r.idx[0] = b[2 + 8 * ib32 + l]; r.idx[1] = 0; r.signs = oq_ksigns((aux1(b, ib32) >> (7 * l)) & 127);
        return r;
    }
    OQ_HD static inline int get_scale(const uint8_t * b, int sb) { return (int) (aux1(b, sb) >> 28); }
    // the fields of one 32-weight sub-block are written together: u0 is its first unit
    OQ_HD static inline void put(uint8_t * b, int sb, const oq_unit * u, int s) {
        uint32_t a = (uint32_t) s << 28;
        for (int l = 0; l < 4; ++l) { b[2 + 8 * sb + l] = (uint8_t) u[l].idx[0]; a |= (uint32_t) (u[l].signs & 127) << (7 * l); }
        uint8_t * p = b + 2 + 8 * sb + 4;
        p[0] = (uint8_t) a; p[1] = (uint8_t) (a >> 8); p[2] = (uint8_t) (a >> 16); p[3] = (uint8_t) (a >> 24);
    }
    static constexpr int UNITS_PER_PUT = 4;      // units written by one put()
    static constexpr int PUTS = 8;
};

// ---- IQ2_XS: d, 32 x 16 bits (9-bit entry, 7 bits of signs per 8 weights), 8 bytes of scales (a nibble per 16 weights)
template <> struct oq_grid<OQ_IQ2_XS> {
    static constexpr int GW = 8, NGRID = 512, SB = 16, BLK = 74, PARITY = 1;
    OQ_HD static inline oq_unit get(const uint8_t * b, int u) {
        const uint32_t v = b[2 + 2 * u] | (b[3 + 2 * u] << 8);
        oq_unit r; r.idx[0] = (int) (v & 511); r.idx[1] = 0; r.signs = oq_ksigns((int) (v >> 9));
        return r;
    }
    OQ_HD static inline int get_scale(const uint8_t * b, int sb) { return (b[66 + (sb >> 1)] >> (4 * (sb & 1))) & 0xF; }
    OQ_HD static inline void put(uint8_t * b, int sb, const oq_unit * u, int s) {       // sub-block of 16: two units
        for (int l = 0; l < 2; ++l) {
            const int uu = 2 * sb + l;
            const uint32_t v = (uint32_t) u[l].idx[0] | ((uint32_t) (u[l].signs & 127) << 9);
            b[2 + 2 * uu] = (uint8_t) v; b[3 + 2 * uu] = (uint8_t) (v >> 8);
        }
        if (sb & 1) b[66 + (sb >> 1)] = (uint8_t) ((b[66 + (sb >> 1)] & 0x0F) | (s << 4)); else b[66 + (sb >> 1)] = (uint8_t) s;
    }
    static constexpr int UNITS_PER_PUT = 2;
    static constexpr int PUTS = 16;
};

// ---- IQ2_S: d, 64 bytes (32 low bytes of the entries, 32 bytes of free signs), 8 bytes of high bits (2 per entry), 8 bytes of scales
template <> struct oq_grid<OQ_IQ2_S> {
    static constexpr int GW = 8, NGRID = 1024, SB = 16, BLK = 82, PARITY = 0;
    OQ_HD static inline oq_unit get(const uint8_t * b, int u) {
        const int ib32 = u >> 2, l = u & 3;
        oq_unit r;
        r.idx[0] = b[2 + u] | ((b[66 + ib32] << (8 - 2 * l)) & 0x300); r.idx[1] = 0;
        r.signs = b[2 + 32 + u];
        return r;
    }
    OQ_HD static inline int get_scale(const uint8_t * b, int sb) { return (b[74 + (sb >> 1)] >> (4 * (sb & 1))) & 0xF; }
    OQ_HD static inline void put(uint8_t * b, int sb, const oq_unit * u, int s) {
        for (int l = 0; l < 2; ++l) {
            const int uu = 2 * sb + l, ib32 = uu >> 2, ll = uu & 3;
            b[2 + uu] = (uint8_t) u[l].idx[0];
            b[2 + 32 + uu] = u[l].signs;
            b[66 + ib32] = (uint8_t) ((b[66 + ib32] & ~(3 << (2 * ll))) | (((u[l].idx[0] >> 8) & 3) << (2 * ll)));
        }
        if (sb & 1) b[74 + (sb >> 1)] = (uint8_t) ((b[74 + (sb >> 1)] & 0x0F) | (s << 4)); else b[74 + (sb >> 1)] = (uint8_t) s;
    }
    static constexpr int UNITS_PER_PUT = 2;
    static constexpr int PUTS = 16;
};

// ---- IQ3_XXS: d, 64 bytes of entries (two of 8 bits per unit), 8 x (4 x 7 bits of signs and the 4-bit scale of the 32 weights)
template <> struct oq_grid<OQ_IQ3_XXS> {
    static constexpr int GW = 4, NGRID = 256, SB = 32, BLK = 98, PARITY = 1;
    OQ_HD static inline uint32_t aux(const uint8_t * b, int ib32) { const uint8_t * p = b + 66 + 4 * ib32; return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t) p[3] << 24); }
    OQ_HD static inline oq_unit get(const uint8_t * b, int u) {
        const int ib32 = u >> 2, l = u & 3;
        oq_unit r; r.idx[0] = b[2 + 8 * ib32 + 2 * l]; r.idx[1] = b[2 + 8 * ib32 + 2 * l + 1]; r.signs = oq_ksigns((aux(b, ib32) >> (7 * l)) & 127);
        return r;
    }
    OQ_HD static inline int get_scale(const uint8_t * b, int sb) { return (int) (aux(b, sb) >> 28); }
    OQ_HD static inline void put(uint8_t * b, int sb, const oq_unit * u, int s) {
        uint32_t a = (uint32_t) s << 28;
        for (int l = 0; l < 4; ++l) {
            b[2 + 8 * sb + 2 * l] = (uint8_t) u[l].idx[0]; b[2 + 8 * sb + 2 * l + 1] = (uint8_t) u[l].idx[1];
            a |= (uint32_t) (u[l].signs & 127) << (7 * l);
        }
        uint8_t * p = b + 66 + 4 * sb;
        p[0] = (uint8_t) a; p[1] = (uint8_t) (a >> 8); p[2] = (uint8_t) (a >> 16); p[3] = (uint8_t) (a >> 24);
    }
    static constexpr int UNITS_PER_PUT = 4;
    static constexpr int PUTS = 8;
};

// ---- IQ3_S: d, 64 bytes (low bytes of the entries), 8 bytes of the ninth bits, 32 bytes of free signs, 4 bytes of scales
template <> struct oq_grid<OQ_IQ3_S> {
    static constexpr int GW = 4, NGRID = 512, SB = 32, BLK = 110, PARITY = 0;
    OQ_HD static inline oq_unit get(const uint8_t * b, int u) {
        const int ib32 = u >> 2, l = u & 3;
        oq_unit r;
        r.idx[0] = b[2 + 8 * ib32 + 2 * l]     | ((b[66 + ib32] << (8 - 2 * l)) & 256);
        r.idx[1] = b[2 + 8 * ib32 + 2 * l + 1] | ((b[66 + ib32] << (7 - 2 * l)) & 256);
        r.signs = b[74 + u];
        return r;
    }
    OQ_HD static inline int get_scale(const uint8_t * b, int sb) { return (b[106 + (sb >> 1)] >> (4 * (sb & 1))) & 0xF; }
    OQ_HD static inline void put(uint8_t * b, int sb, const oq_unit * u, int s) {
        uint8_t h = 0;
        for (int l = 0; l < 4; ++l) {
            b[2 + 8 * sb + 2 * l] = (uint8_t) u[l].idx[0]; b[2 + 8 * sb + 2 * l + 1] = (uint8_t) u[l].idx[1];
            b[74 + 4 * sb + l] = u[l].signs;
            h |= (uint8_t) (((u[l].idx[0] >> 8) & 1) << (2 * l)) | (uint8_t) (((u[l].idx[1] >> 8) & 1) << (2 * l + 1));
        }
        b[66 + sb] = h;
        if (sb & 1) b[106 + (sb >> 1)] = (uint8_t) ((b[106 + (sb >> 1)] & 0x0F) | (s << 4)); else b[106 + (sb >> 1)] = (uint8_t) s;
    }
    static constexpr int UNITS_PER_PUT = 4;
    static constexpr int PUTS = 8;
};

// The entry with the given magnitudes. The device has a table indexed by the magnitudes themselves: the magnitudes of a grid have
// few values (IQ2_*: 8, 25, 43; IQ3_S: the odd numbers 1..15; IQ3_XXS: 4, 12 .. 52, 62), a magnitude is its rank among them, and the ranks of the weights of
// an entry are a number in base 3 (8 weights) or base 8 (4 weights). The entry of a group is one read of that table, where
// looking for it in the grid takes up to a thousand reads of the constant memory a thread, and the pack of a tensor does 64 of
// them per block of a million blocks.
enum { OQ_REV_TOTAL = 3 * 6561 + 2 * 4096 };
OQ_HD static inline int oq_rev_off(int type) {
    switch (type) {
        case OQ_IQ2_XXS: return 0;
        case OQ_IQ2_XS:  return 6561;
        case OQ_IQ2_S:   return 13122;
        case OQ_IQ3_XXS: return 19683;
        default:         return 23779;         // OQ_IQ3_S
    }
}
OQ_HD static inline int oq_mag_rank(int type, int m) {
    if (type == OQ_IQ3_S)   return (m - 1) >> 1;               // 1, 3, 5 .. 15
    if (type == OQ_IQ3_XXS) return (m - 4) >> 3;               // 4, 12, 20, 28, 36, 44, 52, 62
    return m == 8 ? 0 : (m == 25 ? 1 : 2);                      // IQ2_*: 8, 25, 43
}
// the number of the magnitudes in byte j of `key` (j < gw)
OQ_HD static inline int oq_rev_key(int type, uint64_t key, int gw) {
    const int base = (type == OQ_IQ3_XXS || type == OQ_IQ3_S) ? 8 : 3;
    int k = 0;
    for (int j = gw - 1; j >= 0; --j) k = k * base + oq_mag_rank(type, (int) ((key >> (8 * j)) & 0x7F));
    return k;
}
#ifdef __CUDACC__
static __device__ uint16_t d_oq_rev[OQ_REV_TOTAL];          // entry + 1, 0 where no entry has these magnitudes; filled by oq_upload_grids()
#endif

// the entry of the grid with these magnitudes (byte j of `key` is the magnitude of weight j); -1 when there is none
template <int T>
OQ_HD static inline int oq_grid_find(uint64_t key) {
#ifdef __CUDA_ARCH__
    return (int) d_oq_rev[oq_rev_off(T) + oq_rev_key(T, key, oq_grid<T>::GW)] - 1;
#else
    for (int i = 0; i < oq_grid<T>::NGRID; ++i) if (oq_grid_at(T, i) == key) return i;
    return -1;
#endif
}

// the block of ggml to the fields of the engine: q (bit 7 sign, bits 0..6 magnitude), ls = 2 s + 1 per sub-block, d
template <int T>
OQ_HD static inline void oq_grid_unpack(const uint8_t * b, uint8_t * q, uint8_t * ls, uint16_t * d) {
    typedef oq_grid<T> G;
    *d = (uint16_t) (b[0] | (b[1] << 8));
    for (int u = 0; u < 32; ++u) {
        const oq_unit r = G::get(b, u);
        for (int h = 0; h < 8 / G::GW; ++h) {
            const uint64_t e = oq_grid_at(T, r.idx[h]);
            for (int k = 0; k < G::GW; ++k) {
                const int j = h * G::GW + k;
                q[8 * u + j] = (uint8_t) (((e >> (8 * k)) & 0x7F) | (((r.signs >> j) & 1) << 7));
            }
        }
    }
    for (int sb = 0; sb < 256 / G::SB; ++sb) ls[sb] = (uint8_t) (2 * G::get_scale(b, sb) + 1);
}

// and back; the groups of magnitudes have to be entries of the grid and the signs of a type with parity must have an even
// number of minus signs in every unit (the engine keeps both)
template <int T>
OQ_HD static inline void oq_grid_pack(uint8_t * b, const uint8_t * q, const uint8_t * ls, uint16_t d) {
    typedef oq_grid<T> G;
    for (int i = 0; i < G::BLK; ++i) b[i] = 0;
    b[0] = (uint8_t) (d & 0xFF); b[1] = (uint8_t) (d >> 8);
    for (int p = 0; p < G::PUTS; ++p) {
        oq_unit un[4];
        for (int l = 0; l < G::UNITS_PER_PUT; ++l) {
            const int u = p * G::UNITS_PER_PUT + l;
            un[l].signs = 0;
            for (int h = 0; h < 8 / G::GW; ++h) {
                uint64_t key = 0;
                for (int k = 0; k < G::GW; ++k) {
                    const int j = h * G::GW + k;
                    const uint8_t v = q[8 * u + j];
                    key |= (uint64_t) (v & 0x7F) << (8 * k);
                    un[l].signs |= (uint8_t) ((v >> 7) << j);
                }
                un[l].idx[h] = oq_grid_find<T>(key);
                if (un[l].idx[h] < 0) un[l].idx[h] = 0;          // not a codebook entry: the caller broke an invariant
            }
            if (8 / G::GW == 1) un[l].idx[1] = 0;
        }
        const int sb = p;                                          // the put of a sub-block (SB / 8 units)
        G::put(b, sb, un, ((int) ls[sb] - 1) >> 1);
    }
}
