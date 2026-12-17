// Trunk loader/graph are inherited from Nemotron-H. Preserve the same complete
// stage contract; the separate MTP graph in nemotron-h-moe.cpp is not the trunk.
static const optiq_arch optiq_arch_nemotron_h_moe = [] {
    optiq_arch a = optiq_arch_nemotron_h;
    a.names = { "nemotron_h_moe" };
    return a;
}();
