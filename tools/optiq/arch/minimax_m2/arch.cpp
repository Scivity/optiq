// MiniMax M2 normalizes each complete Q/K projection BEFORE reshaping into heads.
// The grouping is all query channels / all key channels, not per attention head.
static const optiq_arch optiq_arch_minimax_m2 = {
    { "minimax-m2" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "attn_qkv", "attn_q", "attn_k", "attn_v" } },
        { { "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate_exps", "ffn_up_exps" } },
        { { "ffn_down_exps" }, true },
    },
    false, { "ffn_inp" }, "",
    {
        { "attn_q", "attn_q_norm", optiq_norm_layout::channels },
        { "attn_k", "attn_k_norm", optiq_norm_layout::channels },
    },
};
