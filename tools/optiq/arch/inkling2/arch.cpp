// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// inkling2 (Inkling 2): short-convolved attention, MoE feed-forward without a shared expert, and attention residuals over
// blocks: a layer reads a learned mix of the inputs of the earlier block starts and of its own stream, so the state between
// layers is the stream plus those inputs (`blocks`)
static const optiq_arch optiq_arch_inkling2 = {
    { "inkling2", "inkling2_loop" },
    "l_out",
    "optiq_in",
    "ffn_moe_weighted",
    "",
    {
        // everything that reads the attention input: q, k, v, the relative-position and sink projections, the gate, and the
        // projections that make the dynamic taps of the K and V convolutions (full-attention layers)
        { { "attn_q", "attn_k", "attn_v", "attn_rel", "attn_sink_proj", "attn_gate", "attn_k_conv_proj", "attn_v_conv_proj" } },
        { { "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate_up_exps" } },
        { { "ffn_down_exps" }, true },
    },
    true, { "ffn_inp" }, "", {}, false, {}, { "attn_output" }, { "ffn_down_exps" },
    { "attn_res_query", "ffn_res_query", "attn_q_clip", "attn_rel_bias", "attn_rel_clip", "attn_k_conv", "attn_v_conv", "attn_post_conv", "ffn_post_conv" },
    false, false, { { "attn_output", "attn_post_conv" }, { "ffn_down_exps", "ffn_post_conv" } }, "optiq_entry",
};
