// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// RWKV7 channel mix has separate key -> ReLU^2 -> value projections.
static const optiq_arch optiq_arch_rwkv7 = [] {
    auto a = optiq_rwkv7_base();
    a.names = { "rwkv7" };
    a.stages.push_back({ { "channel_mix_key" } });
    a.stages.push_back({ { "channel_mix_value" } });
    a.feedforward_writers = { "channel_mix_value" };
    return a;
}();
