// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// the grids of the I-quants on the host: the tables of ggml are static to its files, so ggml-common.h is included here for them
// and they are handed out as entries of 8 magnitude bytes (the 4-wide grids of IQ3_* in the low 4 bytes)
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include "optiq-fmt.h"

#include <vector>

namespace {
struct oq_host_grids {
    std::vector<uint64_t> g[5];                 // IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
    oq_host_grids() {
        g[0].assign(iq2xxs_grid, iq2xxs_grid + 256);
        g[1].assign(iq2xs_grid,  iq2xs_grid  + 512);
        g[2].assign(iq2s_grid,   iq2s_grid   + 1024);
        for (int i = 0; i < 256; ++i) g[3].push_back(iq3xxs_grid[i]);
        for (int i = 0; i < 512; ++i) g[4].push_back(iq3s_grid[i]);
    }
};
}

const uint64_t * oq_iq_grid_host(int type) {
    static const oq_host_grids T;
    switch (type) {
        case OQ_IQ2_XXS: return T.g[0].data();
        case OQ_IQ2_XS:  return T.g[1].data();
        case OQ_IQ2_S:   return T.g[2].data();
        case OQ_IQ3_XXS: return T.g[3].data();
        default:         return T.g[4].data();   // OQ_IQ3_S
    }
}

// the sign table of ggml, to check oq_ksigns against (optiq-fmt-test)
int oq_ksigns_ggml(int idx7) { return ksigns_iq2xs[idx7]; }
