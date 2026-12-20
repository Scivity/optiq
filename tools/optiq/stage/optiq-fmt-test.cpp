// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Checks K, legacy and IQ layouts against ggml: quantize random rows, unpack and pack again (the bytes must
// come back unchanged) and rebuild the weights from the unpacked fields with the engine's formula (they must equal
// ggml's dequantization)
#include "ggml.h"
#include "optiq-fmt.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static float h2f(uint16_t h) { return ggml_fp16_to_fp32((ggml_fp16_t) h); }

int oq_ksigns_ggml(int idx7);                    // optiq-iqtables.cpp

// optiq-fmt-test --rows <tensor>.q <type>: the rows that the engine wrote (raw blocks of ggml, with the moves of the search in them) are decoded
// by ggml and by optiq-fmt.h, the weights must be equal, and packed again from the unpacked fields, the bytes must come back
static int check_rows(const char * path, const char * tname) {
    const struct { const char * name; ggml_type g; int oq; } T[] = {
        { "q2_K", GGML_TYPE_Q2_K, OQ_Q2_K }, { "q3_K", GGML_TYPE_Q3_K, OQ_Q3_K }, { "q4_K", GGML_TYPE_Q4_K, OQ_Q4_K }, { "q5_K", GGML_TYPE_Q5_K, OQ_Q5_K },
        { "q6_K", GGML_TYPE_Q6_K, OQ_Q6_K }, { "q8_0", GGML_TYPE_Q8_0, OQ_Q8_0 }, { "iq4_nl", GGML_TYPE_IQ4_NL, OQ_IQ4_NL }, { "iq4_xs", GGML_TYPE_IQ4_XS, OQ_IQ4_XS },
        { "iq2_xxs", GGML_TYPE_IQ2_XXS, OQ_IQ2_XXS }, { "iq2_xs", GGML_TYPE_IQ2_XS, OQ_IQ2_XS }, { "iq2_s", GGML_TYPE_IQ2_S, OQ_IQ2_S },
        { "iq3_xxs", GGML_TYPE_IQ3_XXS, OQ_IQ3_XXS }, { "iq3_s", GGML_TYPE_IQ3_S, OQ_IQ3_S }, { "mxfp4", GGML_TYPE_MXFP4, OQ_MXFP4 } };
    ggml_type g = GGML_TYPE_COUNT;
    int oq = 0;
    for (const auto & t : T) if (!strcmp(t.name, tname)) { g = t.g; oq = t.oq; }
    if (g == GGML_TYPE_COUNT) { printf("unknown type %s\n", tname); return 2; }
    FILE * f = fopen(path, "rb");
    if (!f) { printf("cannot open %s\n", path); return 2; }
    std::vector<uint8_t> raw;
    uint8_t chunk[1 << 16];
    for (size_t k; (k = fread(chunk, 1, sizeof chunk, f)) > 0; ) raw.insert(raw.end(), chunk, chunk + k);
    fclose(f);
    const oq_fmt F = oq_fmt_of(oq);
    if (raw.size() % F.blk_bytes) { printf("%s: %zu bytes are not a whole number of blocks of %d\n", tname, raw.size(), F.blk_bytes); return 1; }
    const int64_t nblk = (int64_t) (raw.size() / F.blk_bytes);
    ggml_quantize_init(g);
    std::vector<float> ref((size_t) nblk * F.qk);
    ggml_get_type_traits(g)->to_float(raw.data(), ref.data(), (int64_t) nblk * F.qk);
    std::vector<uint8_t> again(raw.size());
    size_t mism = 0;
    double worst = 0;
    for (int64_t b = 0; b < nblk; ++b) {
        uint8_t cq[256], ls[16], lm[16];
        uint16_t d, dm;
        oq_unpack(F.type, raw.data() + b * F.blk_bytes, cq, ls, lm, &d, &dm);
        oq_pack(F.type, again.data() + b * F.blk_bytes, cq, ls, lm, d, dm);
        for (int i = 0; i < F.blk_bytes; ++i) mism += raw[b * F.blk_bytes + i] != again[b * F.blk_bytes + i];
        for (int e = 0; e < F.qk; ++e) {
            const int j = e >> F.sbs;
            const float w = h2f(d) * (float) ((int) ls[j] - F.offs) * oq_value(F, cq[e]) - h2f(dm) * (float) lm[j];
            worst = std::fmax(worst, std::fabs(w - ref[b * F.qk + e]) / (std::fabs(ref[b * F.qk + e]) + 1e-6));
        }
    }
    printf("%s rows %s: %lld blocks, ggml against optiq-fmt.h: largest relative difference of the weights %.2e, bytes differing after unpack/pack %zu  %s\n",
           tname, path, (long long) nblk, worst, mism, (mism == 0 && worst < 1e-5) ? "ok" : "BAD");
    return (mism == 0 && worst < 1e-5) ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc >= 4 && !strcmp(argv[1], "--rows")) return check_rows(argv[2], argv[3]);
    const int n = 2048, R = 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) R * n);
    for (auto & v : x) { const float g = nd(rng); v = g * (std::fabs(g) > 2.5f ? 6.f : 1.f); }     // some outliers
    int bad = 0;
    const struct { ggml_type g; int oq; const char * name; } T[] = {
        { GGML_TYPE_Q2_K, OQ_Q2_K, "q2_K" }, { GGML_TYPE_Q3_K, OQ_Q3_K, "q3_K" }, { GGML_TYPE_Q4_K, OQ_Q4_K, "q4_K" },
        { GGML_TYPE_Q5_K, OQ_Q5_K, "q5_K" }, { GGML_TYPE_Q6_K, OQ_Q6_K, "q6_K" },
        { GGML_TYPE_Q4_0, OQ_Q4_0, "q4_0" }, { GGML_TYPE_Q4_1, OQ_Q4_1, "q4_1" }, { GGML_TYPE_Q5_0, OQ_Q5_0, "q5_0" },
        { GGML_TYPE_Q5_1, OQ_Q5_1, "q5_1" }, { GGML_TYPE_Q8_0, OQ_Q8_0, "q8_0" },
        { GGML_TYPE_IQ4_NL, OQ_IQ4_NL, "iq4_nl" }, { GGML_TYPE_IQ4_XS, OQ_IQ4_XS, "iq4_xs" },
        { GGML_TYPE_IQ2_XXS, OQ_IQ2_XXS, "iq2_xxs" }, { GGML_TYPE_IQ2_XS, OQ_IQ2_XS, "iq2_xs" }, { GGML_TYPE_IQ2_S, OQ_IQ2_S, "iq2_s" },
        { GGML_TYPE_IQ3_XXS, OQ_IQ3_XXS, "iq3_xxs" }, { GGML_TYPE_IQ3_S, OQ_IQ3_S, "iq3_s" }, { GGML_TYPE_MXFP4, OQ_MXFP4, "mxfp4" } };
    int ksigns_bad = 0;
    {   // MXFP4: the engine's codes are the values of ggml in increasing order, and the E8M0 exponents of fp16 come back
        int order_bad = 0, scale_bad = 0;
        static const int8_t ggml_values[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
        for (int c = 0; c < 16; ++c) {
            order_bad += ggml_values[oq_mxfp4_nibble(c)] != oq_mxfp4_values[c] || oq_mxfp4_code(oq_mxfp4_nibble(c)) != c;
            if (c && oq_mxfp4_values[c] < oq_mxfp4_values[c - 1]) ++order_bad;
        }
        for (int e = 104; e <= 143; ++e) scale_bad += oq_half_to_e8m0(oq_e8m0_to_half((uint8_t) e)) != e ||
                                                       h2f(oq_e8m0_to_half((uint8_t) e)) != std::ldexp(1.0f, e - 128);
        printf("mxfp4 codes: %d wrong, scales: %d of 40 exponents wrong  %s\n", order_bad, scale_bad, (order_bad || scale_bad) ? "BAD" : "ok");
        bad += (order_bad || scale_bad) ? 1 : 0;
    }
    for (int i = 0; i < 128; ++i) ksigns_bad += oq_ksigns_ggml(i) != oq_ksigns(i);
    printf("sign table: %d of 128 entries differ from ggml  %s\n", ksigns_bad, ksigns_bad ? "BAD" : "ok");
    bad += ksigns_bad != 0;
    {   // the table of the device that gives the entry of a group of magnitudes: the key of every entry of a grid must be its own
        const struct { int t; int n; int gw; int space; } G[] = { { OQ_IQ2_XXS, 256, 8, 6561 }, { OQ_IQ2_XS, 512, 8, 6561 }, { OQ_IQ2_S, 1024, 8, 6561 },
                                                                   { OQ_IQ3_XXS, 256, 4, 4096 }, { OQ_IQ3_S, 512, 4, 4096 } };
        for (const auto & g : G) {
            std::vector<int> seen(g.space, 0);
            int clash = 0, out = 0;
            for (int i = 0; i < g.n; ++i) {
                const int k = oq_rev_key(g.t, oq_iq_grid_host(g.t)[i], g.gw);
                if (k < 0 || k >= g.space) ++out; else clash += seen[k]++ > 0;
            }
            printf("grid %d: %d entries, keys out of range %d, shared %d  %s\n", g.t, g.n, out, clash, (out || clash) ? "BAD" : "ok");
            bad += (out || clash) ? 1 : 0;
        }
    }
    const std::vector<float> imat(n, 1.0f);                  // the 2-bit types need an importance of the weights to quantize
    for (const auto & t : T) {
        const oq_fmt F = oq_fmt_of(t.oq);
        ggml_quantize_init(t.g);
        const size_t rs = ggml_row_size(t.g, n);
        if ((int) (rs / (n / F.qk)) != F.blk_bytes) { printf("%s: block bytes %d, ggml %zu\n", t.name, F.blk_bytes, rs / (n / F.qk)); ++bad; continue; }
        std::vector<uint8_t> q(rs * R), q2(rs * R);
        ggml_quantize_chunk(t.g, x.data(), q.data(), 0, R, n, F.grid ? imat.data() : nullptr);
        std::vector<float> ref((size_t) R * n);
        ggml_get_type_traits(t.g)->to_float(q.data(), ref.data(), (int64_t) R * n);
        size_t mism = 0;
        double worst = 0;
        const int64_t nblk = (int64_t) R * n / F.qk;
        for (int64_t b = 0; b < nblk; ++b) {
            uint8_t cq[256], ls[16], lm[16];
            uint16_t d, dm;
            oq_unpack(F.type, q.data() + b * F.blk_bytes, cq, ls, lm, &d, &dm);
            oq_pack(F.type, q2.data() + b * F.blk_bytes, cq, ls, lm, d, dm);
            for (int i = 0; i < F.blk_bytes; ++i) mism += q[b * F.blk_bytes + i] != q2[b * F.blk_bytes + i];
            for (int e = 0; e < F.qk; ++e) {
                const int j = e >> F.sbs;
                const float w = h2f(d) * (float) ((int) ls[j] - F.offs) * oq_value(F, cq[e]) - h2f(dm) * (float) lm[j];
                const float r = ref[b * F.qk + e];
                worst = std::fmax(worst, std::fabs(w - r) / (std::fabs(r) + 1e-6));
                if ((F.grid ? (cq[e] & 0x7F) : cq[e]) > F.nmax || ls[j] > F.lsmax || (F.has_min && lm[j] > F.lmmax)) ++mism;
            }
        }
        printf("%s: %lld blocks, bytes differing after unpack/pack %zu, largest relative error of the rebuilt weights %.2e  %s\n",
               t.name, (long long) nblk, mism, worst, (mism == 0 && worst < 1e-5) ? "ok" : "BAD");
        bad += !(mism == 0 && worst < 1e-5);
    }
    return bad ? 1 : 0;
}
