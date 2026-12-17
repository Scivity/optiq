#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "optiq-storage.h"

struct optiq_arch;

// the inputs of the matmuls of one stage over the sample set, X [rows][C]; for expert weights ids [tokens][nu] is the
// router's choices for shared input rows, or one id per activation row (slot_routing).
// Batched matrix banks also use token-major/group-minor rows.
struct optiq_dump {
    int64_t C = 0, ne1 = 0;
    optiq_buffer<float> X;
    optiq_buffer<uint16_t> Xh;           // BF16 reference rows; omitted when complete pairing permits delta_only
    optiq_buffer<uint16_t> delta;        // paired FP32 difference, rounded after subtraction; populated on reference dumps
    bool half = false;                   // X is empty, the rows are in Xh or delta
    bool delta_only = false;             // complete positional pairing: retain delta and shape, not reference activations
    size_t values() const { return half ? (delta_only ? delta.size() : Xh.size()) : X.size(); }
    std::vector<int32_t> ids;
    int64_t nu = 0;
    int64_t token_stride = 1; // adjacent activation rows belonging to the same token (slots or static matrix groups)
    bool slot_routing = false; // ids are per activation row rather than a list of experts sharing one input row
    int64_t weight_rows = 0, weight_groups = 0; // optional logical matrix-bank shape for non-matmul dot products
    int sequence_length = 0; // 0: caller default, -1: unknown/inconsistent, >0: input rows per sequence
    size_t captured = 0; // decoder-owned append position; X is writer-owned until capture drains
};

// the dumps of a stage by name: in memory (filled by the capture) or, for what is not there, read from files
// <dir><name>.f32 / .shape / .ids / .idshape / .layout; .alias names a shared dump.
// Paired reference deltas and consumer geometry are passed in memory, not exported by capture-only mode.
struct optiq_pull_geometry {
    int head = 0;
    float rms_eps = 0;
    std::vector<uint8_t> groups; // one flag per head; empty means all groups are normalized
};

struct optiq_dumps {
    std::map<std::string, std::shared_ptr<optiq_dump>> mem;
    std::string dir;
    std::map<std::string, float> writer_gain; // constant multiplier between a writer projection and its residual addition
    std::map<std::string, optiq_pull_geometry> pull; // consumer geometry is per tensor, even when inputs alias
};

extern std::vector<std::string> g_models;
// tokens of a sequence of the calibration: the dumps hold the sequences one after another, and the first token of each is never pulled to the vanilla
// output (0: unknown, the pull has no such guard)
extern int g_seq_len;

// Quantizes one architecture stage to a supported K, legacy or IQ ggml_type; qout is keyed by tensor name.
// and, when out_dir is not empty, are also written to <out_dir>/<name>.q
// ref (optional): the same dumps taken on the vanilla (bf16) model from the stream the vanilla model would have at this layer. A tensor is then
// fitted with local J on Aq, a vanilla RMS bound and a clipped reference pull in kappa2.
// MoE groups compare the summed output using reference routing. Calls are stage-serial (shared recipe/reference state).
int optiq_run_stage(int layer, int stage, int device, optiq_dumps & dumps, std::map<std::string, std::vector<uint8_t>> * qout,
                    const std::string & out_dir, int qtype, const optiq_dumps * ref = nullptr);

// starts reading the weights of the layer's stages in the background (bf16 to float and the plain quantization), in the order
// of the stages; a stage takes what is ready. Call it as early as the layer is known (the next layer's while this one runs)
void optiq_prefetch_layer(int layer, int qtype);

// the architecture the stages belong to (the layer driver takes it from the loaded model, optiq-stage from the gguf)
void optiq_set_arch(const optiq_arch * a);
#include <set>
void optiq_set_present(const std::set<std::string> * have);
const optiq_arch * optiq_arch_of_file(const std::string & path);

// the recipe of the run: the ggml type of the tensors it names, the tensors left to the vanilla quantizer, and the type of the rest
void optiq_set_recipe(const std::map<std::string, int> & types, const std::set<std::string> & skip, int default_type);
int optiq_type_of(const std::string & tensor);
bool optiq_wanted(const std::string & tensor);
