// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Common RWKV7 time-mix contract, shared by actual RWKV7 and ARWKV7 models.
// V from layer 0 is used by later layers: token shifts/WKV state alone are not
// enough for residual-only injection, so the graph must replay the prefix.
static optiq_arch optiq_rwkv7_base() {
    optiq_arch a;
    a.out_node = "l_out"; a.inject_node = "optiq_in"; a.replay_prefix = true;
    a.mid_nodes = { "ffn_inp" };
    a.stages = {
        { { "time_mix_receptance", "time_mix_key", "time_mix_value", "time_mix_w1", "time_mix_a1", "time_mix_v1", "time_mix_g1" } },
        { { "time_mix_w2", "time_mix_a2", "time_mix_v2", "time_mix_g2" } },
        { { "time_mix_output" } },
    };
    a.attention_writers = { "time_mix_output" };
    a.preserve_weights = { "time_mix_lerp_fused", "channel_mix_lerp_k" };
    return a;
}
