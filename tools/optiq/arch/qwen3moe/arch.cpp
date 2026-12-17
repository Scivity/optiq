// Qwen3 MoE: per-head Q/K norm, a separate router stage and one routed-output
// group. There is no shared expert in this architecture.
static const optiq_arch optiq_arch_qwen3moe = {
    { "qwen3moe" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "attn_qkv", "attn_q", "attn_k", "attn_v" } },
        { { "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate_exps", "ffn_up_exps" } },
        { { "ffn_down_exps" }, true },
    },
    false, { "ffn_inp" }, "",
    {
        { "attn_q", "attn_q_norm", optiq_norm_layout::query },
        { "attn_k", "attn_k_norm", optiq_norm_layout::key },
        { "attn_qkv", "attn_q_norm", optiq_norm_layout::qkv_qk },
    },
};
