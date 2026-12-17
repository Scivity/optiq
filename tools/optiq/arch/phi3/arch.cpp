// Phi3 uses one packed up projection (gate+up) with sequential SwiGLU, and has
// both full-cache and interleaved-SWA graph instantiations.
static const optiq_arch optiq_arch_phi3 = {
    { "phi3" }, "l_out", "optiq_in", "", "",
    {
        { { "attn_qkv", "attn_q", "attn_k", "attn_v" } },
        { { "attn_output" } },
        { { "ffn_up" } },
        { { "ffn_down" } },
    },
    false, { "ffn_inp" },
};
