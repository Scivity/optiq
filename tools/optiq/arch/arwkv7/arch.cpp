// ARWKV7 shares time-mix but uses a regular SwiGLU FFN, not RWKV channel mix.
static const optiq_arch optiq_arch_arwkv7 = [] {
    auto a = optiq_rwkv7_base();
    a.names = { "arwkv7" };
    a.stages.push_back({ { "ffn_gate", "ffn_up" } });
    a.stages.push_back({ { "ffn_down" } });
    return a;
}();
