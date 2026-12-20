// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/optiq-capture-layout.h"
#include <cstdio>
#include <stdexcept>

static void check(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
int main() {
    try {
        // Grouped W[n, r, group] and a permuted A[n, token, group].
        ggml_tensor a{}; a.type = GGML_TYPE_F32;
        a.ne[0] = 3; a.ne[1] = 5; a.ne[2] = 2; a.ne[3] = 1;
        a.nb[0] = 4; a.nb[1] = 24; a.nb[2] = 12; a.nb[3] = 120;
        std::vector<float> raw(30), packed(30);
        for (int t = 0; t < 5; ++t) for (int g = 0; g < 2; ++g) for (int n = 0; n < 3; ++n) raw[t * 6 + g * 3 + n] = 100 * t + 10 * g + n;
        const optiq_capture_layout layout(a, 2);
        check(layout.tokens() == 5 && layout.groups() == 2, "group/token count mismatch");
        layout.pack(packed.data(), raw.data(), 0, layout.rows());
        check(packed == raw, "permuted grouped rows were not canonicalized");
        // Contiguous [n, token, group] has group-major physical rows but token-major output.
        a.nb[1] = 12; a.nb[2] = 60;
        for (int g = 0; g < 2; ++g) for (int t = 0; t < 5; ++t) for (int n = 0; n < 3; ++n) raw[g * 15 + t * 3 + n] = 100 * t + 10 * g + n;
        optiq_capture_layout(a, 2).pack(packed.data(), raw.data(), 0, 10);
        for (int t = 0; t < 5; ++t) for (int g = 0; g < 2; ++g) for (int n = 0; n < 3; ++n) check(packed[(t * 2 + g) * 3 + n] == 100 * t + 10 * g + n, "group order mismatch");
        // Both matrix-batch axes and broadcasts in dimension 2.
        a.ne[1] = 2; a.ne[2] = 4; a.ne[3] = 3;
        a.nb[1] = 12; a.nb[2] = 24; a.nb[3] = 96;
        raw.resize(72); packed.resize(72);
        for (int i = 0; i < 72; ++i) raw[i] = i;
        optiq_capture_layout batch(a, 2, 3);
        batch.pack(packed.data(), raw.data(), 0, 24);
        for (int token = 0; token < 4; ++token) for (int group = 0; group < 6; ++group) for (int n = 0; n < 3; ++n) {
            const int i1 = token % 2, i2 = (group % 2) * 2 + token / 2, i3 = group / 2;
            check(packed[(token * 6 + group) * 3 + n] == raw[i3 * 24 + i2 * 6 + i1 * 3 + n], "broadcast coordinates mismatch");
        }
        // Non-unit channel stride and BF16 source.
        a.type = GGML_TYPE_BF16; a.ne[0] = 2; a.ne[1] = 2; a.ne[2] = a.ne[3] = 1;
        a.nb[0] = 4; a.nb[1] = 8; a.nb[2] = a.nb[3] = 16;
        const uint16_t bf16[] = {0x3f80, 0, 0x4000, 0, 0x4040, 0, 0x4080, 0};
        packed.resize(4); optiq_capture_layout(a).pack(packed.data(), bf16, 0, 2);
        check(packed == std::vector<float>({1, 2, 3, 4}), "strided BF16 conversion mismatch");
        puts("capture layouts: grouped/permuted/broadcast inputs, 4D matrix banks and strided BF16 OK");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
