// OptiQ over layers in one process: the model is loaded once, the quantized residual stream is carried from layer to
// layer (or the quantized prefix is replayed when required), inputs use RAM or temporary file mappings, several sequences are decoded
// in one batch, and the quantized tensors are swapped into the loaded model, so nothing is reloaded between stages and layers
//
// usage: optiq-layer -m shard1.gguf -f pansophia.txt -c 512 -ngl 99 --ol-model shard1 [--ol-model shard2 ...]
//            [--ol-from 0] [--ol-to <last layer>] [--ol-seqs <the whole vocabulary>] [--ol-chunks 100] [--ol-out rows] [--ol-seed 1] [--ol-par 4]
//            [--ol-type TYPE]   K, legacy or supported IQ type (default q4_K); recipe overrides per tensor
//            [--ol-recipe recipe.yaml]   the type and method of every tensor (llama-quantize --recipe-out writes one)
//            [--ol-no-quant --ol-dir dir]   only capture: the inputs of every stage are written to <dir>/L<layer>.s<stage>/
//            [--ol-no-vanilla]   without the pull of every tensor to the bf16 tensor on the stream of the bf16 model (see below)
//
// The vanilla reference: next to the carried stream x_q the distance d = x_q - x_v from the stream x_v that the bf16 model has at the layer is
// carried (in bf16). Before a stage the layer runs once more with its bf16 weights from x_q - d and captures the same nodes (the weights of the
// stages before it are swapped back for it), so a tensor is fitted to W a_v, the bf16 tensor on the vanilla input, as well as to W a. The carry
// runs the quantized layer and then the bf16 one over the same group of batches, and keeps the new d: nothing of x_v is kept on its own.
// This reference is disabled for prefix replay, looped/block-residual graphs and cross-layer KV reads. Dense J uses local error on Aq
// with a vanilla RMS bound; the clipped pull enters kappa2. Positional deltas are subtracted in FP32 before BF16 compression.
//
// the sample set is sequences of tokens cut from random permutations of the vocabulary (control tokens excluded, BOS in
// front; by default enough of them for every token to appear once, ol-seqs for a number of your own) and ol-chunks chunks of the text file; every position of every sequence is one sample of the state the
// layer sees. ol-par sequences are decoded together (one batch of ol-par * c tokens, a sequence id each). For every
// layer the stages of optiq_run_stage run in graph order; before a stage the layer is run over the whole sample set with
// the earlier stages already swapped in, which captures the inputs of the stage, and the graph is stopped as soon as the
// stage has them. <ol-out>/<tensor>.q keeps the quantized tensors
// needs the QS_START / QS_STOP graph cut in the graph of the architecture (src/models/optiq-cut.h) and an entry for the
// architecture in tools/optiq/arch
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "optiq-stage.h"
#include "imatrix-loader.h"
#include "optiq-progress.h"
#include "optiq-capture.h"
#include "optiq-capture-layout.h"
#include "optiq-reference.h"
#include "optiq-drift.h"
#include "optiq-pull-geometry.h"
#include "../arch/arch.h"
#include "../recipe/recipe-yaml.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>


using optiq_streams = std::vector<optiq_buffer<float>>;
// The bf16 distance from the vanilla stream, contiguous in sequence order.
// All sequences have the same length; the unfilled suffix of the first carry has zero distance.
struct optiq_deltas {
    optiq_buffer<uint16_t> values;
    size_t sequence_size = 0;
    size_t ready_sequences = 0;         // initialized prefix; later sequences have no distance yet

    void prepare(size_t count, size_t size) {
        if (size && count > SIZE_MAX / size) throw std::length_error("stream distance size overflow");
        if (values.empty()) {
            values.resize_uninitialized(count * size);
            sequence_size = size;
        } else if (sequence_size != size || values.size() != count * size) {
            throw std::runtime_error("the distance of the vanilla stream does not match the stream");
        }
    }
    const uint16_t * sequence(size_t i) const { return values.data() + i * sequence_size; }
    uint16_t * sequence(size_t i) { return values.data() + i * sequence_size; }
};

static inline float bf16_to_float(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t float_to_bf16(float f) {                    // round to nearest even
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);       // nan stays a nan
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// fn(begin, end) over [0, n) on all cores
template<class F> static void par_range(size_t n, F && fn, size_t min_chunk = 1 << 16) {
    const size_t nt = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), n / min_chunk));
    if (nt <= 1) { fn(size_t(0), n); return; }
    std::vector<std::thread> th;
    for (size_t t = 0; t < nt; ++t) th.emplace_back([&, t] { fn(n * t / nt, n * (t + 1) / nt); });
    for (auto & x : th) x.join();
}

struct capture {
    int layer = 0, stage = 0;
    std::string prefix;
    bool half = false;             // the dumps of the weights are taken in bf16 (the vanilla reference): the capture is the one of the reference
    optiq_dumps * D = nullptr;
    std::vector<optiq_direct_input> direct;
    const optiq_dumps * paired = nullptr; // FP32 quantized captures for subtraction before reference compression
    const optiq_dumps * paired_stream = nullptr; // positional residual pairing, independent of expert routing
    std::set<std::string> only;    // the weights of the stage (full tensor names)
    bool want_moe = false;
    bool want_out = false;
    bool mid = false;              // the stream between the attention block and the feed-forward block is dumped as "stream_mid" (the arch's mid_nodes)
    bool hcw = false;              // hyper-connections: the weights the two blocks of the layer are written into the streams with, "hc_post_w.0" and ".1"
    std::map<std::string, int> occ;    // how many times a node of this name was evaluated in this batch (the arch's nodes that a layer has twice)
    const optiq_owned_array<float> * inject = nullptr;
    std::map<std::string, optiq_owned_array<float>> extra;      // the streams of the further injection nodes of the batch (optiq_blk<j>)
    optiq_capture_queue * writer = nullptr;
    optiq_streams * out = nullptr;
    size_t out_first = 0, out_count = 0, out_tokens = 0;
    bool out_seen = false;
    // how many times a dump was taken in this batch; a weight a graph uses `visits` times (the core layers of a looped model run
    // once per pass, with the same weights) is dumped on every use
    std::map<std::string, int> seen;
    int visits = 1;
    // a looped model: the nodes of the later passes are named after the cache slot (n_phys and up), not the layer
    int n_phys = 0, loop_start = 0, loop_end = 0;
    // weights fed by the same graph node (and the same routing) share one dump object; by_ptr is per batch (the graph
    // nodes are rebuilt)
    struct first { std::string name; const ggml_tensor * ids; int64_t g2 = 1, g3 = 1; };
    std::map<const ggml_tensor *, first> by_ptr;
    // the dumps a stage needs; when all of them were seen in a batch the graph is stopped there (the observer returns
    // false, ggml aborts the rest of the layer); not while the layer output is wanted
    std::set<std::string> want;
    size_t n_batches = 1;          // decodes of a capture, to reserve the dumps
    double t_dump = 0;             // seconds spent in the observer copying dumps (profile)
    std::string error;
};

static capture C;

static const optiq_arch * A = nullptr;          // the architecture of the loaded model (its stages and graph nodes)

// true when the stage has everything it needs from this batch: the graph can stop
static bool stage_done() {
    if (C.want_out || C.want.empty()) {
        return false;
    }
    for (const auto & k : C.want) {
        const auto it = C.seen.find(k);
        if (it == C.seen.end() || it->second < C.visits) {
            return false;
        }
    }
    return true;
}

static std::vector<uint8_t> raw(const ggml_tensor * t) {
    std::vector<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    return b;
}

// Append canonical token/group rows. A paired half capture retains BF16(Aq-Av) only;
// an unpaired reference (including MoE inputs) retains BF16 Av for its own routing.
static void dump_node(const std::string & key, const ggml_tensor * a, bool half = false, int64_t g2 = 1, int64_t g3 = 1, int64_t token_stride = 0,
                      int64_t width = 0) {
    int & n_seen = C.seen[key];
    if (n_seen >= C.visits) {
        return;
    }
    ++n_seen;
    auto & d = C.D->mem[key];
    if (!d) {
        d = std::make_shared<optiq_dump>();
        d->C = width > 0 ? width : a->ne[0];
        d->ne1 = a->ne[1];
        d->half = half;
    }
    const optiq_capture_layout layout(*a, g2, g3);
    const size_t old = d->captured, elements = layout.elements();
    if (g2 * g3 > 1) {
        d->nu = 1;
        d->slot_routing = true;
        const size_t offset = d->ids.size();
        d->ids.resize(offset + (size_t) layout.rows());
        for (int64_t i = 0; i < layout.rows(); ++i) d->ids[offset + i] = (int32_t) (i % layout.groups());
    }
    d->token_stride = token_stride > 0 ? token_stride : layout.groups();
    if (C.out_count) {
        const int64_t tokens = layout.rows() / d->token_stride;
        const int length = tokens % C.out_count ? -1 : (int) (tokens / C.out_count);
        if (!old) d->sequence_length = length;
        else if (d->sequence_length != length) d->sequence_length = -1;
    }
    if (elements > SIZE_MAX - old) throw std::length_error("capture append overflow");
    const size_t visits = size_t(std::max(1, C.visits));
    if (C.n_batches > SIZE_MAX / visits || elements > SIZE_MAX / (C.n_batches * visits)) throw std::length_error("capture reservation overflow");
    const size_t reserve = elements * C.n_batches * visits;
    d->captured += elements;
    std::shared_ptr<const optiq_dump> paired;
    const auto * pairs = key == "stream_mid" || key.compare(0, 12, "hc_residual.") == 0 ? C.paired_stream : C.paired;
    if (half && pairs) {
        const auto it = pairs->mem.find(key);
        if (it != pairs->mem.end()) paired = it->second;
    }
    if (!old && half) d->delta_only = paired != nullptr;
    C.writer->snapshot(ggml_nbytes(a), [&](void * dst) { ggml_backend_tensor_get(a, dst, 0, ggml_nbytes(a)); },
        [d, paired, layout, old, elements, reserve](const void * src) {
            if (d->half) {
                optiq_owned_array<float> packed;
                const float * values = static_cast<const float *>(src);
                if (!layout.direct) {
                    packed = optiq_owned_array<float>(elements);
                    layout.pack(packed.data(), src, 0, (size_t) layout.rows());
                    values = packed.data();
                }
                optiq_reference::append(*d, paired.get(), values, old, elements, reserve,
                    [](size_t count, auto && fn) { par_range(count, fn); });
                return;
            }
            if (!old) d->X.reserve(reserve);
            d->X.resize_uninitialized(old + elements);
            float * dst = d->X.data() + old;
            if (layout.direct) optiq_parallel_copy(dst, src, elements * sizeof(float));
            else par_range((size_t) layout.rows(), [&](size_t b, size_t e) { layout.pack(dst, src, b, e); }, 256);
        });
}

// the router's choice of every token of the batch, compact [tokens][n_used]
static void dump_ids(const std::string & key, const ggml_tensor * ids) {
    auto & d = C.D->mem[key];
    const std::vector<uint8_t> b = raw(ids);
    const int64_t nu = ids->ne[0], nt = ids->ne[1];
    d->nu = nu;
    const size_t old = d->ids.size();
    d->ids.resize(old + (size_t) (nu * nt));
    for (int64_t t = 0; t < nt; ++t) {
        for (int64_t k = 0; k < nu; ++k) {
            d->ids[old + t * nu + k] = *(const int32_t *) (b.data() + t * ids->nb[1] + k * ids->nb[0]);
        }
    }
}

// the node `name` is <base>-<slot> of the layer being captured (a slot of a later loop pass has the weights of its physical layer)
static bool node_of_layer(const char * name, const std::string & base) {
    const size_t n = base.size();
    if (strncmp(name, base.c_str(), n) != 0 || name[n] != '-') {
        return false;
    }
    char * end = nullptr;
    const int slot = (int) strtol(name + n + 1, &end, 10);
    if (end == name + n + 1 || *end != '\0') {          // the name ends with the slot (not "... (view)", "... (copy)")
        return false;
    }
    const int phys = C.n_phys > 0 && slot >= C.n_phys ? C.loop_start + (slot - C.n_phys) % (C.loop_end - C.loop_start) : slot;
    return phys == C.layer;
}

static bool cb_eval_impl(ggml_tensor * t, bool ask) {
    if (!C.extra.empty() && !strncmp(t->name, "optiq_blk", 9)) {
        const auto it = C.extra.find(t->name);
        if (it != C.extra.end()) {
            if (ask) {
                return true;
            }
            if (ggml_nbytes(t) != it->second.size() * sizeof(float)) {
                LOG_ERR("the kept stream has %zu floats, the node %s of the graph %zu\n", it->second.size(), t->name, (size_t) ggml_nelements(t));
                C.error = "invalid kept layer state";
                return false;
            }
            ggml_backend_tensor_set(t, it->second.data(), 0, ggml_nbytes(t));
            return true;
        }
    }
    if (t->name == A->inject_node) {
        if (ask) {
            return C.inject != nullptr;
        }
        if (C.inject) {
            if (ggml_nbytes(t) != C.inject->size() * sizeof(float)) {
                LOG_ERR("the carried stream has %zu floats, the node %s of the graph %zu\n", C.inject->size(), t->name, (size_t) ggml_nelements(t));
                C.error = "invalid carried layer state";
                return false;
            }
            ggml_backend_tensor_set(t, C.inject->data(), 0, ggml_nbytes(t));
        }
        return true;
    }
    const std::string sfx = "-" + std::to_string(C.layer);
    if (C.want_out && t->name == A->out_node + sfx) {
        if (ask) {
            return true;
        }
        if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
            const size_t elements = size_t(ggml_nelements(t));
            if (!C.out || !C.out_count || elements % (C.out_count * C.out_tokens)) {
                C.error = "invalid carried layer output shape"; return false;
            }
            auto * out = C.out;
            const size_t first = C.out_first, count = C.out_count, per_seq = elements / count;
            C.writer->snapshot(ggml_nbytes(t), [&](void * dst) { ggml_backend_tensor_get(t, dst, 0, ggml_nbytes(t)); },
                [out, first, count, per_seq](const void * src) {
                    std::vector<optiq_copy_region> regions;
                    for (size_t k = 0; k < count; ++k) {
                        auto & state = (*out)[first + k];
                        state.resize_uninitialized(per_seq);
                        regions.push_back({state.data(), static_cast<const float *>(src) + k * per_seq, per_seq * sizeof(float)});
                    }
                    optiq_copies().copy(regions);
                });
            C.out_seen = true;
        }
        return true;
    }
    for (const auto & direct : C.direct) {
        if (!node_of_layer(t->name, direct.node)) continue;
        if (ask) return true;
        ggml_tensor view = *t;
        int64_t groups = 1;
        if (direct.group_axis == 1) {
            groups = view.ne[1];
            std::swap(view.ne[1], view.ne[2]); std::swap(view.nb[1], view.nb[2]);
        }
        const std::string name = C.prefix + direct.weight + ".weight";
        dump_node(name, &view, C.half, groups);
        if (direct.group_axis == 1) {
            C.D->mem[name]->weight_rows = 1;
            C.D->mem[name]->weight_groups = groups;
        }
        return !stage_done();
    }

    if (C.mid) {
        for (const auto & mn : A->mid_nodes) {
            if (!node_of_layer(t->name, mn)) continue;
            if (ask) {
                return true;
            }
            if (C.occ[mn]++ == 0 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {        // the first one of the layer (a hc graph has a second after the feed-forward block)
                // the rows of the dump are tokens: with hyper-connections the node is [n_embd, hc, tokens], a token is all its streams
                dump_node("stream_mid", t, C.half, 1, 1, 0, ggml_nelements(t) / t->ne[ggml_n_dims(t) - 1]);
            }
            return !stage_done();
        }
    }
    if (C.hcw && !A->hc_weight_node.empty() && node_of_layer(t->name, A->hc_weight_node)) {
        if (ask) {
            return true;
        }
        const int k = C.occ[A->hc_weight_node]++;
        if (k < 2 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
            dump_node("hc_post_w." + std::to_string(k), t); // keep both sets of injection weights in FP32
        }
        return !stage_done();
    }
    if (C.hcw && node_of_layer(t->name, "hc_block_out")) {
        if (ask) return true;
        const int k = C.occ["hc_block_out"]++;
        if (C.half && k < 2 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t))
            dump_node("hc_block_out." + std::to_string(k), t);
        return !stage_done();
    }
    if (C.hcw && node_of_layer(t->name, "hc_residual")) {
        if (ask) return true;
        const int k = C.occ["hc_residual"]++;
        if (k < 2 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t))
            dump_node("hc_residual." + std::to_string(k), t, C.half, 1, 1, 0,
                ggml_nelements(t) / t->ne[ggml_n_dims(t) - 1]);
        return !stage_done();
    }
    const bool is_weights = C.want_moe && node_of_layer(t->name, A->moe_weights_node);
    if (is_weights || (C.want_moe && !A->shexp_gate_node.empty() && node_of_layer(t->name, A->shexp_gate_node))) {
        if (ask) {
            return true;
        }
        const bool weighted = is_weights;
        const ggml_tensor * a = weighted ? t->src[1] : t;
        if (a->type == GGML_TYPE_F32 && ggml_is_contiguous(a)) {
            dump_node(weighted ? "moe_weights" : "shexp_gate", a);
        }
        return !stage_done();
    }
    if (C.only.empty() || (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }
    const ggml_tensor * w = t->src[0];
    if (!w || !C.only.count(w->name)) {
        return false;
    }
    if (ask) {
        return true;
    }
    const std::string name = w->name;
    if (C.seen.count(name) && C.seen[name] >= C.visits) {
        return true;
    }
    const ggml_tensor * a = t->src[1];
    if (a->type != GGML_TYPE_F32 && !ggml_get_type_traits(a->type)->to_float) {
        LOG_WRN("%s: unsupported activation type %s, skipped\n", name.c_str(), ggml_type_name(a->type));
        C.seen[name] = C.visits;
        return true;
    }
    const ggml_tensor * ids_t = t->op == GGML_OP_MUL_MAT_ID ? t->src[2] : nullptr;
    const auto same = C.by_ptr.find(a);
    const bool paired_alias = !C.paired || (C.paired->mem.count(name) && same != C.by_ptr.end() &&
        C.paired->mem.count(same->second.name) && C.paired->mem.at(name) == C.paired->mem.at(same->second.name));
    const int64_t g2 = ids_t ? 1 : w->ne[2], g3 = ids_t ? 1 : w->ne[3];
    if (same != C.by_ptr.end() && same->second.ids == ids_t && paired_alias && same->second.g2 == g2 && same->second.g3 == g3) {
        C.D->mem[name] = C.D->mem[same->second.name];      // the same node: one dump
        ++C.seen[name];
        return !stage_done();
    }
    C.by_ptr[a] = { name, ids_t, g2, g3 };
    const auto td = std::chrono::steady_clock::now();
    const int64_t slot_stride = ids_t && a->ne[1] == ids_t->ne[0] ? ids_t->ne[0] : 0;
    dump_node(name, a, C.half, g2, g3, slot_stride);
    if (ids_t) C.D->mem[name]->slot_routing = slot_stride > 1;
    if (ids_t) {
        dump_ids(name, ids_t);
    }
    C.t_dump += std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
    return !stage_done();
}

static bool cb_eval(ggml_tensor * t, bool ask, void *) {
    try { return cb_eval_impl(t, ask); }
    catch (const std::exception & e) { C.error = e.what(); return false; }
    catch (...) { C.error = "capture callback failed"; return false; }
}

// true when the rows of the tensor had to be padded (the graph of the loaded context has to be built again)
static bool set_quant(ggml_tensor * t, ggml_type type, const std::vector<uint8_t> & q) {
    const int64_t ne0_before = t->ne[0];
    t->type  = type;
    t->ne[0] = (t->ne[0] + ggml_blck_size(type) - 1) / ggml_blck_size(type) * ggml_blck_size(type);   // rows padded to whole blocks
    t->nb[0] = ggml_type_size(type);
    t->nb[1] = ggml_row_size(type, t->ne[0]);
    t->nb[2] = t->nb[1] * t->ne[1];
    t->nb[3] = t->nb[2] * t->ne[2];
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
    return t->ne[0] != ne0_before;
}

// analysis mode: the dumps of a stage as files <dir>/ad.<name>.f32 / .shape / .ids / .idshape, a shared dump once and
// the others as <name>.alias
static void save_dumps(const optiq_dumps & D, const std::string & dir) {
    std::map<const optiq_dump *, std::string> first;
    auto put = [](const std::string & path, const void * p, size_t n, const char * mode) {
        FILE * f = fopen(path.c_str(), mode);
        fwrite(p, 1, n, f);
        fclose(f);
    };
    for (const auto & kv : D.mem) {
        const std::string pfx = dir + "/ad." + kv.first;
        auto it = first.find(kv.second.get());
        if (it != first.end()) {
            put(pfx + ".alias", it->second.data(), it->second.size(), "w");
            continue;
        }
        first[kv.second.get()] = pfx;
        const optiq_dump & d = *kv.second;
        put(pfx + ".f32", d.X.data(), d.X.size() * 4, "wb");
        const std::string sh = std::to_string(d.C) + " " + std::to_string(d.X.size() / std::max<int64_t>(d.C, 1)) + " 1\n";
        put(pfx + ".shape", sh.data(), sh.size(), "w");
        const std::string layout = std::to_string(d.token_stride) + " " + std::to_string(d.slot_routing) + " " +
            std::to_string(d.weight_rows) + " " + std::to_string(d.weight_groups) + " " + std::to_string(d.sequence_length) + "\n";
        put(pfx + ".layout", layout.data(), layout.size(), "w");
        if (d.nu > 0) {
            put(pfx + ".ids", d.ids.data(), d.ids.size() * 4, "wb");
            const std::string is = std::to_string(d.nu) + " " + std::to_string(d.ids.size() / d.nu) + "\n";
            put(pfx + ".idshape", is.data(), is.size(), "w");
        }
    }
}

// the types the search does: the K types, the legacy blocks of 32, the I-quants it has codebooks for, and MXFP4
static bool searchable(int t) {
    return t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q8_0 ||
           t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S ||
           t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_MXFP4;
}

static int main_impl(int argc, char ** argv) {
    optiq_mem::init();
    std::setlocale(LC_NUMERIC, "C");
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);

    int from = 0, to = -1, n_seqs = 0, n_chunks = 100, seed = 1, device = -1, par = 4;   // device -1: all devices
    bool quantize = true;
    bool vanilla_ref = true;       // fit every tensor also to the bf16 tensor on the stream the bf16 model would have (--ol-no-vanilla: as before)
    std::string dir = "/dev/shm/ol", out = "rows", qtype_name = "q4_K", recipe_path, load_rows, imatrix_file;
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ol-from" && i + 1 < argc) from = atoi(argv[++i]);
        else if (a == "--ol-to" && i + 1 < argc) to = atoi(argv[++i]);
        else if (a == "--ol-seqs" && i + 1 < argc) n_seqs = atoi(argv[++i]);
        else if (a == "--ol-chunks" && i + 1 < argc) n_chunks = atoi(argv[++i]);
        else if (a == "--ol-seed" && i + 1 < argc) seed = atoi(argv[++i]);
        else if (a == "--ol-device" && i + 1 < argc) device = atoi(argv[++i]);
        else if (a == "--ol-par" && i + 1 < argc) par = std::max(1, atoi(argv[++i]));
        else if (a == "--ol-type" && i + 1 < argc) qtype_name = argv[++i];
        else if (a == "--ol-recipe" && i + 1 < argc) recipe_path = argv[++i];
        else if (a == "--ol-dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--ol-out" && i + 1 < argc) out = argv[++i];
        else if (a == "--ol-load-rows" && i + 1 < argc) load_rows = argv[++i];
        else if (a == "--ol-model" && i + 1 < argc) g_models.push_back(argv[++i]);
        else if (a == "--ol-no-quant") quantize = false;
        else if (a == "--ol-no-vanilla") vanilla_ref = false;
        else if (a == "--ol-imatrix" && i + 1 < argc) imatrix_file = argv[++i];
        else args.push_back(argv[i]);
    }
    const std::map<std::string, ggml_type> types = { {"q2_K", GGML_TYPE_Q2_K}, {"q3_K", GGML_TYPE_Q3_K}, {"q4_K", GGML_TYPE_Q4_K},
                                                      {"q5_K", GGML_TYPE_Q5_K}, {"q6_K", GGML_TYPE_Q6_K}, {"q4_0", GGML_TYPE_Q4_0}, {"q4_1", GGML_TYPE_Q4_1},
                                                      {"q5_0", GGML_TYPE_Q5_0}, {"q5_1", GGML_TYPE_Q5_1}, {"q8_0", GGML_TYPE_Q8_0},
                                                      {"iq4_nl", GGML_TYPE_IQ4_NL}, {"iq4_xs", GGML_TYPE_IQ4_XS},
                                                      {"iq2_xxs", GGML_TYPE_IQ2_XXS}, {"iq2_xs", GGML_TYPE_IQ2_XS}, {"iq2_s", GGML_TYPE_IQ2_S},
                                                      {"iq3_xxs", GGML_TYPE_IQ3_XXS}, {"iq3_s", GGML_TYPE_IQ3_S}, {"mxfp4", GGML_TYPE_MXFP4} };
    if (!types.count(qtype_name)) {
        fprintf(stderr, "unknown --ol-type %s (q2_K q3_K q4_K q5_K q6_K q4_0 q4_1 q5_0 q5_1 q8_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4)\n", qtype_name.c_str());
        return 1;
    }
    ggml_type qtype = types.at(qtype_name);

    // the recipe (YAML): the type of every tensor it names; a tensor whose type is not a K type, or whose method is plain or keep,
    // is left to the vanilla quantizer (llama-quantize --optiq-dir), the others are searched by OptiQ with that type
    std::map<std::string, int> recipe_types;
    std::set<std::string> recipe_skip;
    std::map<std::string, int> rows_types;                  // method: rows, the rows come from --ol-load-rows as they are
    if (!recipe_path.empty()) {
        recipe rc;
        std::string err;
        if (!recipe_read(recipe_path, rc, err)) {
            fprintf(stderr, "recipe: %s\n", err.c_str());
            return 1;
        }
        auto type_by_name = [](const std::string & n) {
            for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
                if (ggml_type_name((ggml_type) t) && n == ggml_type_name((ggml_type) t)) return t;
            }
            return -1;
        };
        auto is_k = [](int t) { return searchable(t); };
        if (!rc.default_type.empty()) {
            const int t = type_by_name(rc.default_type);
            if (t >= 0 && is_k(t)) { qtype = (ggml_type) t; }
            else { LOG_WRN("recipe: default_type %s is not a type the search does; the tensors that name no type get %s\n", rc.default_type.c_str(), ggml_type_name(qtype)); }
        }
        for (const recipe_entry & e : rc.tensors) {
            const int t = type_by_name(e.type);
            if (t < 0) {
                fprintf(stderr, "recipe: unknown type '%s' for %s\n", e.type.c_str(), e.name.c_str());
                return 1;
            }
            const std::string method = e.method.empty() ? (is_k(t) ? "optiq" : "plain") : e.method;
            if (method != "optiq" && method != "plain" && method != "keep" && method != "rows") {
                fprintf(stderr, "recipe: unknown method '%s' for %s (optiq, plain, keep or rows)\n", method.c_str(), e.name.c_str());
                return 1;
            }
            if (method == "rows") {
                if (!is_k(t) || load_rows.empty()) {
                    fprintf(stderr, "recipe: %s is method rows: it needs a type the search does (K types and q4_0 ... q8_0) and --ol-load-rows\n", e.name.c_str());
                    return 1;
                }
                rows_types[e.name] = t;
                recipe_skip.insert(e.name);
                continue;
            }
            if (method == "optiq" && !is_k(t)) {
                // the search needs the codes and the multipliers of the format (K types and q4_0 ... q8_0); an IQ type is an index into a codebook
                LOG_WRN("recipe: %s is %s, which the search does not do (K types and q4_0 ... q8_0); it is left to the vanilla quantizer\n", e.name.c_str(), e.type.c_str());
            }
            if (method == "optiq" && is_k(t)) {
                recipe_types[e.name] = t;
            } else {
                recipe_skip.insert(e.name);
            }
        }
        LOG_INF("recipe %s: %zu tensors for OptiQ, %zu left to the vanilla quantizer, default %s\n", recipe_path.c_str(), recipe_types.size(), recipe_skip.size(), ggml_type_name(qtype));
    }
    optiq_set_recipe(recipe_types, recipe_skip, (int) qtype);

    common_params params;
    common_init();
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    if (params.n_ctx <= 0) {
        params.n_ctx = 512;
    }
    const int seq_len = params.n_ctx;                  // tokens of a sequence, BOS included
    g_seq_len = seq_len;
    // `par` sequences per decode: one unified cache, a sequence id each, the whole batch in one ubatch
    params.n_parallel = par;
    params.kv_unified = true;
    params.n_ctx = seq_len * par;
    params.n_batch = params.n_ubatch = params.n_ctx;
    params.warmup = false;
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = nullptr;

    setenv("QS_START", "0", 1);
    setenv("QS_STOP", "-1", 1);
    llama_backend_init();
    LOG_INF("%s\n", optiq_mem::describe().c_str());
    auto init = common_init_from_params(params, true);
    llama_model * model = init->model();
    if (!model) {
        LOG_ERR("failed to init\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    const llama_token bos = llama_vocab_bos(vocab);
    const int per = seq_len - (add_bos ? 1 : 0);

    std::vector<std::vector<llama_token>> chunks;
    {
        std::vector<llama_token> usable;
        const int nv = llama_vocab_n_tokens(vocab);
        for (int t = 0; t < nv; ++t) {
            if (!llama_vocab_is_control(vocab, t) && !llama_vocab_is_eog(vocab, t)) {
                usable.push_back(t);
            }
        }
        // the random sequences are cut from a stream of random permutations of the vocabulary, so every token of it appears once
        // before any token appears twice; without --ol-seqs there are as many sequences as cover the whole vocabulary
        std::mt19937_64 rng(seed);
        if (n_seqs <= 0) {
            n_seqs = (int) ((usable.size() + per - 1) / per);
        }
        std::vector<llama_token> perm = usable;
        size_t at = perm.size();
        auto next_token = [&]() {
            if (at == perm.size()) {
                std::shuffle(perm.begin(), perm.end(), rng);
                at = 0;
            }
            return perm[at++];
        };
        for (int s = 0; s < n_seqs; ++s) {
            std::vector<llama_token> c(per);
            for (auto & t : c) {
                t = next_token();
            }
            chunks.push_back(std::move(c));
        }
        if (!params.prompt.empty() && n_chunks > 0) {
            const std::vector<llama_token> tokens = common_tokenize(vocab, params.prompt, false, true);
            const int nc = std::min(n_chunks, (int) (tokens.size() / per));
            for (int c = 0; c < nc; ++c) {
                chunks.emplace_back(tokens.begin() + (size_t) c * per, tokens.begin() + (size_t) (c + 1) * per);
            }
        }
    }
    {   // without --ol-to the search goes to the last layer of the model
        const int n_layer = llama_model_n_layer(model);
        if (to >= n_layer) {
            LOG_WRN("--ol-to %d is past the last layer, using %d\n", to, n_layer - 1);
        }
        if (to < 0 || to >= n_layer) {
            to = n_layer - 1;
        }
    }
    LOG_INF("%zu sequences of %d tokens (%d random, rest text), %d per decode, layers %d..%d, %s\n", chunks.size(), seq_len, n_seqs, par, from, to, qtype_name.c_str());

    std::string arch_name_s;
    {
        char arch_name[64] = { 0 };
        llama_model_meta_val_str(model, "general.architecture", arch_name, sizeof(arch_name));
        A = optiq_arch_find(arch_name);
        arch_name_s = arch_name;
        if (!A) {
            LOG_ERR("the architecture '%s' is not known to OptiQ (tools/optiq/arch)\n", arch_name);
            return 1;
        }
        optiq_set_arch(A);
        if (quantize && !imatrix_file.empty()) {
            // the importance matrix of the calibration text, from llama-imatrix on the same text and chunks: the start of the
            // search of every K-quant is then the stock quantizer's own start of the tensor
            static common_imatrix imatrix;
            if (!common_imatrix_load(imatrix_file, imatrix)) throw std::runtime_error("cannot load the importance matrix: " + imatrix_file);
            LOG_INF("OptiQ: importance matrix of %d chunks, %zu tensors: the search starts from the stock quantization\n", imatrix.chunk_count, imatrix.entries.size());
            optiq_set_imatrix(&imatrix);
        }
    }

    std::vector<recipe_entry> done_tensors;                     // what OptiQ quantized, for the recipe it writes
    std::map<std::string, ggml_tensor *> tmap;
    static std::set<std::string> have;
    for (const auto & kv : llama_internal_get_tensor_map(model)) {
        tmap[kv.first] = kv.second;
        have.insert(kv.first);
    }
    optiq_set_present(&have);
    std::filesystem::create_directories(out);
    // A source tensor in a type the search does that is not larger than its target (the MXFP4 experts of a native FP4 model
    // under q4_K, a q8_0 tensor under q8_0) is searched in its own type: the same size and the same kernels as the source,
    // with the search's error instead of the source's. A larger target would only be bloat over the same information
    {
        size_t native = 0;
        auto bpw = [](ggml_type t) { return double(ggml_type_size(t)) * 8.0 / double(ggml_blck_size(t)); };
        for (const auto & kv : tmap) {
            const ggml_type source = kv.second->type, target = ggml_type(optiq_type_of(kv.first));
            if (source == target || !searchable(source) || !optiq_wanted(kv.first) || rows_types.count(kv.first)) continue;
            if (kv.second->ne[0] % ggml_blck_size(source) || bpw(source) > bpw(target)) continue;
            bool staged = false;
            for (const auto & stage : A->stages) for (const auto & w : stage.weights) {
                int layer = -1;
                if (sscanf(kv.first.c_str(), "blk.%d.", &layer) == 1 && kv.first == "blk." + std::to_string(layer) + "." + w + ".weight") staged = true;
            }
            if (!staged) continue;
            recipe_types[kv.first] = source;
            ++native;
        }
        if (native) {
            optiq_set_recipe(recipe_types, recipe_skip, (int) qtype);
            LOG_INF("%zu tensors of the source are not larger than their target: they are searched in their own type\n", native);
        }
    }

    // The vanilla reference needs a layer to be a function of the stream that enters it alone: not a looped model (the core layers run from the
    // embeddings), not attention residuals over blocks (they read the inputs of earlier blocks), not a layer that reads the cache of an earlier one
    bool use_ref = vanilla_ref && quantize;
    if (use_ref) {
        std::string why;
        char b[32];
        if (A->replay_prefix) why = "the architecture requires its full prefix state (residual-only vanilla injection is not valid)";
        else if (llama_model_meta_val_str(model, (arch_name_s + ".loop.start").c_str(), b, sizeof(b)) > 0) why = "a looped model";
        else if (A->blocks && model->hparams.attn_res_block_size > 0) why = "attention residuals over blocks";
        else for (int k = from; k <= to && why.empty(); ++k) if ((int) model->hparams.kv_source(k) < k) why = "a layer reads the cache of an earlier one";
        if (!why.empty()) {
            LOG_WRN("the vanilla reference is off: %s\n", why.c_str());
            use_ref = false;
        }
    }
    // a tensor as the model file has it (type and row widths as the graph reads them, and the bytes), and the rows it holds when it is quantized
    struct tensor_ref { ggml_type type = GGML_TYPE_F32; int64_t ne0 = 0; size_t nb[4] = { 0, 0, 0, 0 }; std::vector<uint8_t> bytes; };
    struct tensor_q { ggml_type type = GGML_TYPE_F32; std::vector<uint8_t> bytes; };
    auto snapshot = [&](const ggml_tensor * t) {
        tensor_ref r;
        r.type = t->type; r.ne0 = t->ne[0];
        for (int i = 0; i < 4; ++i) r.nb[i] = t->nb[i];
        r.bytes = raw(t);
        return r;
    };
    // the way back to the bf16 tensor: its type and strides as they were, its bytes (the buffer is the one it always had: the quantized rows are smaller)
    auto restore = [&](ggml_tensor * t, const tensor_ref & r) {
        t->type = r.type; t->ne[0] = r.ne0;
        for (int i = 0; i < 4; ++i) t->nb[i] = r.nb[i];
        ggml_backend_tensor_set(t, r.bytes.data(), 0, r.bytes.size());
    };
    // Only the current layer needs both versions for the vanilla reference.
    std::map<std::string, tensor_ref> layer_ref;
    std::map<std::string, tensor_q> layer_q;
    auto load_method_rows = [&](const std::string & name, ggml_type type, bool keep_reference) {
        auto * tensor = tmap.at(name);
        const int64_t width = (tensor->ne[0] + ggml_blck_size(type) - 1) / ggml_blck_size(type) * ggml_blck_size(type);
        const size_t bytes = ggml_row_size(type, width) * size_t(ggml_nelements(tensor) / tensor->ne[0]);
        const auto source = std::filesystem::path(load_rows) / (name + ".q");
        if (!std::filesystem::exists(source) || std::filesystem::file_size(source) != bytes || bytes > ggml_nbytes(tensor))
            throw std::runtime_error("invalid saved rows: " + source.string());
        std::vector<uint8_t> rows(bytes);
        std::ifstream f(source, std::ios::binary);
        if (!f.read(reinterpret_cast<char *>(rows.data()), std::streamsize(bytes)))
            throw std::runtime_error("cannot read saved rows: " + source.string());
        if (keep_reference) layer_ref[name] = snapshot(tensor);
        const bool padded = set_quant(tensor, type, rows);
        if (keep_reference) layer_q[name] = { type, std::move(rows) };
        const auto destination = std::filesystem::path(out) / source.filename();
        if (!std::filesystem::exists(destination) || !std::filesystem::equivalent(source, destination))
            std::filesystem::copy_file(source, destination, std::filesystem::copy_options::overwrite_existing);
        done_tensors.push_back({name, ggml_type_name(type), "optiq"});
        return padded;
    };
    // the saved rows are swapped into the model (after the vanilla prefix of a run that starts above layer 0, which needs the bf16 weights)
    auto swap_in_saved_rows = [&]() {
    if (!load_rows.empty()) {
        if (from <= 0 && rows_types.empty()) throw std::runtime_error("--ol-load-rows requires --ol-from > 0 or tensors of method rows in the recipe");
        std::set<std::string> loaded;
        for (int L = 0; L < from; ++L) for (const auto & stage : A->stages) for (const auto & base : stage.weights) {
            const std::string name = "blk." + std::to_string(L) + "." + base + ".weight";
            const auto it = tmap.find(name);
            if (it == tmap.end() || !optiq_wanted(name) || !loaded.insert(name).second) continue;
            auto * tensor = it->second;
            const ggml_type type = ggml_type(optiq_type_of(name));
            const int64_t width = (tensor->ne[0] + ggml_blck_size(type) - 1) / ggml_blck_size(type) * ggml_blck_size(type);
            const size_t bytes = ggml_row_size(type, width) * size_t(ggml_nelements(tensor) / tensor->ne[0]);
            const auto source = std::filesystem::path(load_rows) / (name + ".q");
            if (std::filesystem::file_size(source) != bytes || bytes > ggml_nbytes(tensor))
                throw std::runtime_error("invalid saved rows: " + source.string());
            std::vector<uint8_t> rows(bytes);
            std::ifstream f(source, std::ios::binary);
            if (!f.read(reinterpret_cast<char *>(rows.data()), std::streamsize(bytes)))
                throw std::runtime_error("cannot read saved rows: " + source.string());
            set_quant(tensor, type, rows);
            const auto destination = std::filesystem::path(out) / source.filename();
            if (!std::filesystem::exists(destination) || !std::filesystem::equivalent(source, destination))
                std::filesystem::copy_file(source, destination, std::filesystem::copy_options::overwrite_existing);
            done_tensors.push_back({name, ggml_type_name(type), "optiq"});
        }
        if (from > 0) LOG_INF("loaded %zu saved tensors from layers 0..%d; carried state will be recomputed with those weights\n", loaded.size(), from - 1);
        // method: rows, on any layer: the saved rows are the weights of the tensor, the search skips it
        size_t pasted = 0, deferred = 0;
        for (const auto & kv : rows_types) {
            if (!tmap.count(kv.first)) continue;
            int tensor_layer = -1;
            // With an independent vanilla reference, future layers are not read until their turn.
            // Graphs that revisit earlier layers keep the eager installation path.
            if (use_ref && sscanf(kv.first.c_str(), "blk.%d.", &tensor_layer) == 1 && tensor_layer >= from && tensor_layer <= to) {
                ++deferred;
                continue;
            }
            load_method_rows(kv.first, (ggml_type) kv.second, false);
            ++pasted;
        }
        if (deferred) LOG_INF("method rows: %zu tensors will be loaded on entry to their layer\n", deferred);
        if (pasted) LOG_INF("method rows: %zu tensors taken from %s as they are\n", pasted, load_rows.c_str());
    }
    };
    LOG_INF("CPU pipeline: %zu copy workers, 2 pinned capture slots, up to 2 prefetched inputs\n", optiq_copies().threads());
    auto save_recipe = [&](int last) {
        const std::string path = out + "/optiq.yaml", temporary = path + ".tmp";
        std::map<std::string, recipe_entry> all;
        int first = load_rows.empty() ? from : 0;
        recipe old; std::string error;
        if (recipe_read(path, old, error)) for (const auto & e : old.tensors) {
            int L = -1;
            if (sscanf(e.name.c_str(), "blk.%d.", &L) == 1 && L < from) { all[e.name] = e; first = std::min(first, L); }
        }
        for (const auto & e : done_tensors) all[e.name] = e;
        try {
            std::ofstream f(temporary);
            f << "# Completed OptiQ layers; raw rows in <name>.q\nversion: 1\ndefault_type: " << ggml_type_name(qtype)
              << "\nlayers: " << first << "-" << last << "\nsequences: " << n_seqs << "\nchunks: " << n_chunks
              << "\nseq_len: " << seq_len << "\nseed: " << seed << "\ntensors:\n";
            for (const auto & kv : all) f << "  - {name: " << kv.second.name << ", type: " << kv.second.type << ", method: " << kv.second.method << "}\n";
            f.close();
            if (!f) throw std::runtime_error("cannot write recipe checkpoint");
            std::filesystem::rename(temporary, path);
        } catch (...) {
            std::error_code ec; std::filesystem::remove(temporary, ec); throw;
        }
    };
    C.n_batches = (chunks.size() + par - 1) / par;

    llama_context * ctx = nullptr;
    // the context of the other state of the layer, only when the quantized rows are wider than the bf16 ones (rows padded to whole blocks: the
    // graph reads the widths): the one built for the bf16 layer is kept while the quantized one is in use, and the other way round
    llama_context * ctx_other = nullptr;
    struct context_cleanup {
        llama_context * & ctx;
        llama_context * & other;
        ~context_cleanup() { if (ctx) llama_free(ctx); if (other) llama_free(other); }
    } context_guard{ctx, ctx_other};
    auto new_ctx = [&](int start, int stop) {
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
        setenv("QS_START", std::to_string(start).c_str(), 1);
        setenv("QS_STOP", std::to_string(stop).c_str(), 1);
        llama_context_params cp = common_context_params_to_llama(params);
        ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            LOG_ERR("failed to create a context\n");
            throw std::runtime_error("failed to create layer context");
        }
    };
    // The vanilla reference of the layer being run. The tensors of the layer are swapped into the model stage by stage; `layer_q` holds the rows of
    // those that are quantized now, `layer_ref` how each of them was (taken just before it was swapped, when it was still bf16)
    bool ctx_swapped = false;                             // ctx is the one of the bf16 widths, ctx_other the quantized one
    // the layer to its bf16 self, and back: the tensors that hold quantized rows get their bf16 type, strides and bytes, and the context built for that
    // state is the one in use (the same one unless the rows were padded)
    auto to_vanilla = [&]() {
        for (const auto & kv : layer_q) restore(tmap.at(kv.first), layer_ref.at(kv.first));
        if (ctx_other && !ctx_swapped) { std::swap(ctx, ctx_other); ctx_swapped = true; }
    };
    auto to_quant = [&]() {
        for (const auto & kv : layer_q) set_quant(tmap.at(kv.first), kv.second.type, kv.second.bytes);
        if (ctx_other && ctx_swapped) { std::swap(ctx, ctx_other); ctx_swapped = false; }
    };
    // runs the whole sample set through the built layers, `par` sequences per decode; the stream entering them comes
    // from `in` (or the embeddings when null), the stream leaving layer `layer` is stored in `outs` when asked for
    const size_t seq_tokens = (size_t) (per + (add_bos ? 1 : 0));    using streams = optiq_streams;
    // consume_in: `in` is read for the last time (the pass that makes the stream of the next layer): a sequence is freed as soon as its
    // batch has been decoded, so the stream that leaves and the one that enters are not both resident (34 GB each at 1 M tokens)
    // delta: the stream that enters is `in` minus delta (the stream of the vanilla model: `in` is the carried one, delta its distance from it).
    // [first_batch, end_batch): the batches of `par` sequences to run, the rest of `outs` is left as it is (the carry of a group of batches)
    auto run_all = [&](const streams * in, streams * outs, const std::map<std::string, const streams *> * extra = nullptr, bool consume_in = false,
                       const optiq_deltas * delta = nullptr, size_t first_batch = 0, size_t end_batch = SIZE_MAX) {
        const size_t c_begin = std::min(chunks.size(), first_batch * (size_t) par), c_end = std::min(chunks.size(), end_batch == SIZE_MAX ? chunks.size() : end_batch * (size_t) par);
        if (outs && outs->size() != chunks.size()) {
            outs->assign(chunks.size(), {});
        }
        C.want_out = outs != nullptr;
        const std::string phase = "L" + std::to_string(C.layer) + "/S" + std::to_string(C.stage) + (outs ? " carry" : " capture");
        optiq_progress progress(phase, int64_t((c_end - c_begin + par - 1) / par), true, "batches");
        optiq_capture_queue writer;
        C.writer = &writer; C.out = outs;
        struct capture_reset {
            ~capture_reset() { C.writer = nullptr; C.out = nullptr; C.inject = nullptr; C.extra.clear(); C.want_out = false; }
        } capture_guard;
        struct prepared_input {
            optiq_owned_array<float> inject;
            std::map<std::string, optiq_owned_array<float>> extra;
        };
        auto prepare = [&](size_t index) {
            prepared_input result;
            const size_t first = c_begin + index * par, count = std::min<size_t>(par, c_end - first);
            std::vector<optiq_copy_region> regions;
            auto gather = [&](const streams & source, optiq_owned_array<float> & target) {
                size_t total = 0;
                for (size_t k = 0; k < count; ++k) {
                    if (source[first + k].size() > SIZE_MAX - total) throw std::length_error("carried stream size overflow");
                    total += source[first + k].size();
                }
                target = optiq_owned_array<float>(total);
                size_t offset = 0;
                for (size_t k = 0; k < count; ++k) {
                    const auto & state = source[first + k];
                    if (!state.empty()) regions.push_back({target.data() + offset, state.data(), state.size() * sizeof(float)});
                    offset += state.size();
                }
            };
            if (in) gather(*in, result.inject);
            if (extra) for (const auto & kv : *extra) gather(*kv.second, result.extra[kv.first]);
            optiq_copies().copy(regions);
            if (in && delta) {                                  // the stream of the vanilla model: the carried one minus its distance
                float * o = result.inject.data();
                for (size_t k = 0; k < count; ++k) {
                    const size_t sz = (*in)[first + k].size();
                    if (first + k < delta->ready_sequences) {
                        if (delta->sequence_size != sz) throw std::runtime_error("the distance of the vanilla stream does not match the stream");
                        const uint16_t * dd = delta->sequence(first + k);
                        par_range(sz, [&](size_t b, size_t e) { for (size_t i = b; i < e; ++i) o[i] -= bf16_to_float(dd[i]); });
                    }
                    o += sz;
                }
            }
            return result;
        };
        optiq_prefetch<prepared_input> prepared((c_end - c_begin + par - 1) / par, prepare, in || (extra && !extra->empty()));
        double t_build = 0, t_proc = 0;
        C.t_dump = 0;
        auto clk = [] { return std::chrono::steady_clock::now(); };
        auto sec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        for (size_t c0 = c_begin; c0 < c_end; c0 += par) {
            const auto tb0 = clk();
            const size_t ns = std::min<size_t>(par, c_end - c0);
            common_batch batch(ctx);
            for (size_t k = 0; k < ns; ++k) {
                int pos = 0;
                if (add_bos) {
                    batch.add(bos, pos++, (llama_seq_id) k, true);
                }
                for (llama_token t : chunks[c0 + k]) {
                    batch.add(t, pos++, (llama_seq_id) k, true);
                }
            }
            optiq_mem::check_exhausted();
            auto input = prepared.next();
            C.inject = in ? &input.inject : nullptr;
            C.extra = std::move(input.extra);
            C.out_first = c0; C.out_count = ns; C.out_tokens = seq_tokens; C.out_seen = false;
            C.seen.clear();
            C.by_ptr.clear();
            C.occ.clear();
            C.error.clear();
            llama_memory_clear(llama_get_memory(ctx), true);
            const auto tb1 = clk();
            const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (!C.error.empty()) throw std::runtime_error(C.error);
            if (rc != 0 && !(rc == 2 && !C.want_out && stage_done())) {
                throw std::runtime_error("capture decode failed: " + std::to_string(rc));
            }
            const auto tb2 = clk();
            t_build += sec(tb0, tb1); t_proc += sec(tb1, tb2);
            C.inject = nullptr;
            C.extra.clear();
            if (outs && !C.out_seen) throw std::runtime_error("capture did not produce the layer output");
            if (consume_in && in) for (size_t k = 0; k < ns; ++k) const_cast<streams &>(*in)[c0 + k].clear();
            progress.advance();
        }
        writer.drain();
        progress.finish();
        C.want_out = false;
        if (getenv("OPTIQ_PROFILE")) LOG_INF("capture profile: batch build and cache clear %.2f s, llama_process %.2f s of which the observer copies %.2f s\n", t_build, t_proc, C.t_dump);
    };

    // A layer that reads the KV cache of an earlier layer (shared KV) needs that layer in its graph: the graph of layer L
    // starts at first_for(L), and the stream entering that layer is kept (`kept`) when the sweep passes it
    const llama_hparams & hp = model->hparams;
    auto first_for = [&](int L) {
        int s = L;
        for (int k = L; k >= s;) {
            const int src = (int) hp.kv_source(k);
            if (src < s) {
                s = src;
                k = L;
            } else {
                --k;
            }
        }
        return s;
    };
    // a looped model (the core layers [start, end) run `count` times, once per pass, with the same weights): the weights of a
    // core layer see the inputs of every pass, which depend on each other through the passes, so the graph is run whole from
    // the embeddings (the layers below are already quantized) and a core weight is dumped on every use
    bool loop_mode = false;
    int loop_start = 0, loop_end = 0, loop_count = 1;
    {
        char b[32];
        const std::string pre = std::string(arch_name_s) + ".loop.";
        if (llama_model_meta_val_str(model, (pre + "start").c_str(), b, sizeof(b)) > 0) {
            loop_start = atoi(b);
            if (llama_model_meta_val_str(model, (pre + "end").c_str(), b, sizeof(b)) > 0) loop_end = atoi(b);
            if (llama_model_meta_val_str(model, (pre + "count").c_str(), b, sizeof(b)) > 0) loop_count = atoi(b);
            loop_mode = loop_end > loop_start && loop_count > 1;
            if (loop_mode && llama_model_meta_val_str(model, (std::string(arch_name_s) + ".block_count").c_str(), b, sizeof(b)) > 0) {
                C.n_phys = atoi(b);
                C.loop_start = loop_start;
                C.loop_end = loop_end;
            }
        }
    }
    const bool replay_prefix = loop_mode || A->replay_prefix;
    if (A->replay_prefix) LOG_INF("OptiQ: replaying the quantized prefix for every capture to preserve cross-layer state\n");
    const int bs = (A->blocks && !replay_prefix) ? (int) hp.attn_res_block_size : 0;   // attention residuals over blocks: the inputs of the block starts
    std::set<int> retain;
    std::map<int, int> last_use;
    for (int L = from; !replay_prefix && L <= to; ++L) {
        if (first_for(L) < L) {
            retain.insert(first_for(L));
            last_use[first_for(L)] = L;
        }
        for (int j = 1; bs > 0 && j * bs < L; ++j) {
            retain.insert(j * bs);
            last_use[j * bs] = L;
        }
    }
    std::map<int, streams> kept;       // the streams entering the layers of `retain`
    streams stream_in, stream_out;
    optiq_deltas delta_in;             // the distance of stream_in from the vanilla reference
    bool have_stream = false;
    streams stream_v0;                 // the stream of the vanilla model that enters layer `from`, until the carried one has been made
    if (use_ref && from > 0) {
        // the layers below `from` run once on the bf16 weights, before the saved rows are swapped in: the one run of a vanilla prefix there is
        C.layer = from - 1;
        new_ctx(0, from - 1);
        run_all(nullptr, &stream_v0);
    }
    swap_in_saved_rows();
    for (int s : retain) {
        if (s < from && s > 0) {                                // before the first layer of the run: from the bf16 model
            C.layer = s - 1;
            new_ctx(0, s - 1);
            run_all(nullptr, &kept[s]);
        }
    }
    if (from > 0 && !replay_prefix) {
        C.layer = from - 1;
        new_ctx(0, from - 1);
        run_all(nullptr, &stream_out);
        stream_in = std::move(stream_out);
        have_stream = true;
    }
    if (use_ref) {
        if (!stream_v0.empty()) {
            for (size_t i = 0; i < chunks.size(); ++i) {
                const size_t sz = stream_in[i].size();
                if (stream_v0[i].size() != sz) throw std::runtime_error("the vanilla prefix and the carried one do not agree in size");
                delta_in.prepare(chunks.size(), sz);
                uint16_t * d = delta_in.sequence(i);
                const float * q = stream_in[i].data(), * v = stream_v0[i].data();
                par_range(sz, [&](size_t b, size_t e) { for (size_t j = b; j < e; ++j) d[j] = float_to_bf16(q[j] - v[j]); });
                delta_in.ready_sequences = std::max(delta_in.ready_sequences, i + 1);
                stream_v0[i].clear();
            }
            stream_v0.clear();
        }
    }

    if (quantize) {
        optiq_prefetch_layer(from, (int) qtype);          // the weights of the layer and their plain quantization, in the background
    }
    const auto run_start = std::chrono::steady_clock::now();
    std::vector<double> stage_sum(A->stages.size(), 0);
    std::vector<int> stage_count(A->stages.size(), 0);
    double carry_sum = 0;
    int carry_count = 0, stages_done = 0, stages_total = 0;
    // A PLE layer (the layer of a model that reads a table of tens of GB through the page cache) takes several times as long as the
    // others, and there are few of them. It is left out of the averages of the stages (one such layer would raise the ETA of all
    // the others), and is charged by its own slowdown: the one measured on the PLE layers that are done, 4x before any is.
    // Inside a PLE layer the slowdown is that of the stages already done against the same stages of a normal layer.
    auto is_ple_layer = [&](int L) { return L >= 0 && L < LLAMA_MAX_LAYERS && hp.is_ple((uint32_t) L); };
    const double ple_guess = 4.0;
    double ple_scale_sum = 0;
    int ple_seen = 0;
    double cur_elapsed = 0, cur_normal = 0;               // the layer being run: what its done stages took, and what they take in a normal layer
    bool cur_normal_known = true;
    auto stage_exists = [&](int L, size_t si) {
        for (const auto & w : A->stages[si].weights) {
            const std::string name = "blk." + std::to_string(L) + "." + w + ".weight";
            if (tmap.count(name) && !rows_types.count(name)) return true;       // (a stage of method rows only is not run)
        }
        return false;
    };
    for (int L = from; L <= to; ++L) for (size_t si = 0; si < A->stages.size(); ++si) stages_total += stage_exists(L, si);
    auto ple_pending = [&](int L) { for (int next = L + 1; next <= to; ++next) if (is_ple_layer(next)) return true; return false; };
    auto ple_scale = [&]() { return ple_seen ? ple_scale_sum / ple_seen : ple_guess; };
    // seconds to the end of the run from the point after stage `after` of layer L (the carry of L still to come if carry_left)
    auto estimate = [&](int L, int after, bool carry_left, bool & known) {
        known = replay_prefix || carry_count > 0;
        const double carry = !replay_prefix && carry_count ? carry_sum / carry_count : 0;
        double rest = 0;
        for (size_t k = after + 1; k < A->stages.size(); ++k) if (stage_exists(L, k)) {
            if (!stage_count[k]) known = false; else rest += stage_sum[k] / stage_count[k];
        }
        if (carry_left) rest += carry;
        double total = rest * (is_ple_layer(L) ? (cur_normal_known && cur_normal > 0 ? cur_elapsed / cur_normal : ple_scale()) : 1.0);
        for (int next = L + 1; next <= to; ++next) {
            double layer = carry;
            for (size_t k = 0; k < A->stages.size(); ++k) if (stage_exists(next, k)) {
                if (!stage_count[k]) known = false; else layer += stage_sum[k] / stage_count[k];
            }
            total += layer * (is_ple_layer(next) ? ple_scale() : 1.0);
        }
        return total;
    };
    for (int L = from; L <= to; ++L) {
        const auto t_layer = std::chrono::steady_clock::now();
        const bool ple_layer = is_ple_layer(L);
        cur_elapsed = 0; cur_normal = 0; cur_normal_known = true;
        if (quantize && L + 1 <= to) {
            optiq_prefetch_layer(L + 1, (int) qtype);     // the next layer's while this one runs (the CPU is idle during captures)
        }
        C.layer = L;
        C.prefix = "blk." + std::to_string(L) + ".";
        if (retain.count(L)) {
            kept[L] = stream_in;                                // empty at layer 0: the graph starts from the embeddings
        }
        C.visits = loop_mode && L >= loop_start && L < loop_end ? loop_count : 1;
        const int start = replay_prefix ? 0 : first_for(L);
        const streams * enter = nullptr;   // the stream the graph of this layer starts from
        if (replay_prefix) {
            enter = nullptr;
        } else if (start == L) {
            enter = have_stream ? &stream_in : nullptr;
        } else if (start > 0) {
            enter = &kept[start];
        }
        std::map<std::string, const streams *> blocks_in;      // the streams entering the block starts below this layer
        for (int j = 1; bs > 0 && j * bs < L; ++j) {
            blocks_in["optiq_blk" + std::to_string(j)] = &kept[j * bs];
        }
        const int stop = loop_mode ? -1 : L;                    // a looped graph is not cut: it ends when the stage has what it needs
        if (ctx_other) { llama_free(ctx_other); ctx_other = nullptr; }
        ctx_swapped = false;
        layer_ref.clear();
        layer_q.clear();
        new_ctx(start, stop);                                // bf16 widths, before installing this layer's saved rows
        bool saved_padded = false;
        if (use_ref) {
            for (auto it = rows_types.lower_bound(C.prefix); it != rows_types.end() && it->first.compare(0, C.prefix.size(), C.prefix) == 0; ++it) {
                if (tmap.count(it->first)) saved_padded = load_method_rows(it->first, (ggml_type) it->second, true) || saved_padded;
            }
        }
        if (saved_padded) {
            ctx_other = ctx; ctx = nullptr;                  // keep the bf16 context for to_vanilla()
            new_ctx(start, stop);
        }
        streams check_v;                    // OPTIQ_CHECK: the vanilla output of the first batch before anything of the layer is swapped
        if (use_ref && getenv("OPTIQ_CHECK")) {
            to_vanilla();
            run_all(enter, &check_v, nullptr, false, &delta_in, 0, 1);
            to_quant();
        }
        for (size_t si = 0; si < A->stages.size(); ++si) {
            const optiq_stage & sd = A->stages[si];
            const int stage = (int) si + 1;
            std::vector<std::string> present;                      // the weights of the stage this layer has
            for (const auto & w : sd.weights) {
                if (tmap.count(C.prefix + w + ".weight")) {
                    present.push_back(w);
                }
            }
            if (!stage_exists(L, si)) {
                continue;
            }
            if (present.empty()) {
                continue;
            }
            C.stage = stage;
            optiq_progress stage_progress("L" + std::to_string(L) + "/S" + std::to_string(stage) + "/" + std::to_string(A->stages.size()) + " " + present.front(), 0, true, "steps",
                                          stage_count[si] ? stage_sum[si] / stage_count[si] : 0);
            // the end of the previous stage: its dumps are freed; hand the allocator's leftovers back and say what the run holds
            optiq_mem::trim_heap();
            LOG_INF("layer %d stage %d: %s\n", L, stage, optiq_mem::report().c_str());
            optiq_dumps D;
            C.D = &D;
            C.want.clear();
            C.only.clear();
            for (const auto & w : present) {
                C.want.insert(C.prefix + w + ".weight");
                C.only.insert(C.prefix + w + ".weight");
            }
            if (sd.group) {
                C.want.insert("moe_weights");
                if (!A->shexp_gate_node.empty() && present.size() > 1) {
                    C.want.insert("shexp_gate");
                }
            }
            C.direct.clear();
            for (const auto & direct : A->direct_inputs)
                if (C.only.count(C.prefix + direct.weight + ".weight")) C.direct.push_back(direct);
            C.want_moe = sd.group;
            // the tensors that write into the stream are pulled also to the distance the stream already has where they write: the one that closes the
            // attention (convolution) block to the distance it entered the layer with, the one that closes the feed-forward block (the routed and shared
            // experts as a group) to the distance the stream had after the attention block, which the capture takes from the graph
            auto has = [&](const char * w) { return std::find(present.begin(), present.end(), w) != present.end(); };
            const bool closes_attn = std::any_of(A->attention_writers.begin(), A->attention_writers.end(), [&](const auto & w) { return has(w.c_str()); });
            const bool closes_ffn = sd.group || std::any_of(A->feedforward_writers.begin(), A->feedforward_writers.end(), [&](const auto & w) { return has(w.c_str()); });
            C.mid = use_ref && !A->mid_nodes.empty() && closes_ffn;
            // with hyper-connections the block is written into every stream with its own weight, taken from the quantized model: the weights of the
            // block that this stage closes come after its matmul in the graph, so the stage waits for them
            C.hcw = use_ref && !A->hc_weight_node.empty() && !A->mid_nodes.empty() && (closes_attn || closes_ffn);
            if (C.hcw) {
                C.mid = false; // the paired post-combination base supersedes the layer-entry/midpoint drift
                C.want.insert(closes_attn ? "hc_post_w.0" : "hc_post_w.1");
                C.want.insert(closes_attn ? "hc_residual.0" : "hc_residual.1");
            }
            // the same nodes on the vanilla stream: the layer on its bf16 weights (the stages before this one swapped back), from the carried
            // stream minus its distance from the vanilla one. At layer 0 before any swap the two are one run, and the reference is the capture
            optiq_dumps Dv;
            const auto t0 = std::chrono::steady_clock::now();
            run_all(enter, nullptr, &blocks_in);               // retain Aq in FP32 before capturing Av
            for (const auto & consumer : A->normalized_outputs) {
                const std::string name = C.prefix + consumer.projection + ".weight";
                const auto dump = D.mem.find(name);
                const auto weight = tmap.find(name);
                if (dump == D.mem.end() || weight == tmap.end()) continue;
                int64_t head = hp.n_embd_head_v(L);
                if (!consumer.norm.empty()) {
                    const auto norm = tmap.find(C.prefix + consumer.norm + ".weight");
                    if (norm == tmap.end()) continue;            // optional norm absent in this layer
                    head = norm->second->ne[0];
                }
                auto geometry = optiq_normalized_geometry(consumer.layout, weight->second->ne[1], head,
                    hp.n_head(L), hp.n_head_kv(L), consumer.epsilon >= 0 ? consumer.epsilon : hp.f_norm_rms_eps);
                if (geometry.head) D.pull[name] = std::move(geometry);
            }
            if (use_ref && !(enter == nullptr && layer_q.empty())) {
                to_vanilla();
                C.D = &Dv; C.half = true;
                C.paired = sd.group ? nullptr : &D;           // groups use the vanilla routing/output, not an elementwise input delta
                C.paired_stream = &D;
                if (C.hcw) C.want.insert(closes_attn ? "hc_block_out.0" : "hc_block_out.1");
                run_all(enter, nullptr, &blocks_in, false, &delta_in);
                C.paired = nullptr;
                C.paired_stream = nullptr;
                C.half = false; C.D = &D;
                to_quant();
                if (closes_attn && !delta_in.values.empty()) {
                    // Share the carried distance with the stage; sequence order already matches the dumps.
                    auto dd = std::make_shared<optiq_dump>();
                    dd->half = true;
                    dd->C = (int64_t) (delta_in.sequence_size / (size_t) seq_len);
                    dd->ne1 = (int64_t) (delta_in.values.size() / (size_t) dd->C);
                    dd->Xh = delta_in.values;
                    Dv.mem["stream_drift"] = dd;
                }
            }
            // the inputs of the weights go to the search in bf16 (OPTIQ_A16=0: fp32): their distance from the vanilla inputs was
            // taken in fp32 above, and what the rounding moves is the error of a tensor by 2^-9 of itself, far below the noise of the
            // sample (the kernels of the model read the inputs no finer). Half the memory, half the bus, half the resident inputs
            static const bool a16 = !(getenv("OPTIQ_A16") && !strcmp(getenv("OPTIQ_A16"), "0"));
            if (a16 && quantize) for (auto & kv : D.mem) {          // (the analysis mode writes the fp32 captures as they are)
                const size_t k = kv.first.size();
                if (kv.second && !kv.second->half && k > 7 && kv.first.compare(k - 7, 7, ".weight") == 0)
                    kv.second->compress([](size_t count, auto && fn) { par_range(count, fn); });
            }
            if (A->residual_scaled && hp.f_residual_scale != 0 && hp.f_residual_scale != 1) {
                for (const auto & w : present) {
                    if (sd.group || std::find(A->attention_writers.begin(), A->attention_writers.end(), w) != A->attention_writers.end() ||
                        std::find(A->feedforward_writers.begin(), A->feedforward_writers.end(), w) != A->feedforward_writers.end())
                        D.writer_gain[C.prefix + w + ".weight"] = hp.f_residual_scale;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            stage_progress.set(1); // capture complete; quantization follows
            C.only.clear();
            C.want.clear();
            C.want_moe = false;
            C.direct.clear();
            C.mid = false;
            C.hcw = false;
            if (!quantize) {
                const std::string sdir = dir + "/L" + std::to_string(L) + ".s" + std::to_string(stage);
                std::filesystem::remove_all(sdir);
                std::filesystem::create_directories(sdir);
                save_dumps(D, sdir);
                LOG_INF("layer %d stage %d: captured in %.1f s, dumps in %s\n", L, stage, std::chrono::duration<double>(t1 - t0).count(), sdir.c_str());
                {
                    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    cur_elapsed += took;
                    if (stage_count[si]) cur_normal += stage_sum[si] / stage_count[si]; else cur_normal_known = false;
                    if (!ple_layer) { stage_sum[si] += took; ++stage_count[si]; }
                    ++stages_done;
                }
                stage_progress.finish();
                continue;
            }
            std::map<std::string, std::vector<uint8_t>> q;
            if (optiq_run_stage(L, stage, device, D, &q, out, (int) qtype, use_ref && !Dv.mem.empty() ? &Dv : nullptr) != 0) {
                LOG_ERR("layer %d stage %d failed\n", L, stage);
                return 1;
            }
            Dv.mem.clear();
            const auto t2 = std::chrono::steady_clock::now();
            stage_progress.set(2); // search complete; install the quantized rows
            bool padded = false;
            for (const auto & w : present) {
                const std::string name = C.prefix + w + ".weight";
                const auto it = q.find(name);
                if (it != q.end()) {
                    const ggml_type tq = (ggml_type) optiq_type_of(name);
                    if (use_ref) {
                        if (!layer_ref.count(name)) layer_ref[name] = snapshot(tmap[name]);       // as the model file has it, before it is swapped
                        layer_q[name] = { tq, it->second };
                    }
                    padded = set_quant(tmap[name], tq, it->second) || padded;
                    done_tensors.push_back({ name, ggml_type_name(tq), "optiq" });
                }
            }
            if (padded) {
                // the graph reads the padded widths; the context of the bf16 widths is kept for the runs on the bf16 layer
                if (use_ref && !ctx_other) { ctx_other = ctx; ctx = nullptr; }
                new_ctx(start, stop);
            }
            LOG_INF("layer %d stage %d: capture %.1f s, quantize %.1f s\n", L, stage,
                    std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
            C.D = nullptr;
            {
                const double took = std::chrono::duration<double>(t2 - t0).count();
                cur_elapsed += took;
                if (stage_count[si]) cur_normal += stage_sum[si] / stage_count[si]; else cur_normal_known = false;
                if (!ple_layer) { stage_sum[si] += took; ++stage_count[si]; }
                ++stages_done;
            }
            stage_progress.finish();
            bool known = false;
            const double remaining = estimate(L, (int) si, true, known);
            LOG_INF("progress overall: stages %d/%d, layer %d/%d, elapsed %s, ETA~ %s\n", stages_done, stages_total, L - from + 1, to - from + 1,
                    optiq_duration(std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count()).c_str(),
                    known ? optiq_duration(remaining).c_str() : "learning (waiting for first complete layer)");
        }
        if (!replay_prefix) {                                 // replay modes reconstruct all auxiliary state from the prefix
            C.stage = 0;
            const auto carry_start = std::chrono::steady_clock::now();
            if (use_ref) {
                // The carry with the reference: over a group of batches the quantized layer, then the bf16 layer from the vanilla stream, and the new
                // distance from the two outputs; replace the group's old distance in place and release its input. Only one group's vanilla
                // output and one contiguous bf16 distance are held. The group is what the memory allows
                const size_t nb = (chunks.size() + par - 1) / par;
                streams v_out;
                size_t group = 1;
                std::vector<optiq_drift::sample> rel;           // token diagnostics; first positions are retained and labelled by sequence offset
                for (size_t gb = 0; gb < nb;) {
                    const size_t ge = std::min(nb, gb + group);
                    run_all(enter, &stream_out, &blocks_in, false, nullptr, gb, ge);
                    to_vanilla();
                    run_all(enter, &v_out, nullptr, false, &delta_in, gb, ge);
                    to_quant();
                    const size_t c_lo = gb * par, c_hi = std::min(chunks.size(), ge * par);
                    size_t bytes = 0;
                    for (size_t i = c_lo; i < c_hi; ++i) {
                        const size_t sz = stream_out[i].size();
                        if (v_out[i].size() != sz) throw std::runtime_error("the vanilla layer and the quantized one gave outputs of different sizes");
                        bytes += sz * sizeof(float);
                        if (gb == 0 && i < c_lo + par && !check_v.empty()) {      // OPTIQ_CHECK: the bf16 layer after the swaps is the bf16 layer before them
                            const float * a = check_v[i].data(), * b = v_out[i].data();
                            double worst = 0, scale = 0;
                            for (size_t j = 0; j < sz; ++j) { worst = std::max(worst, (double) std::fabs(a[j] - b[j])); scale = std::max(scale, (double) std::fabs(a[j])); }
                            LOG_INF("OPTIQ_CHECK layer %d sequence %zu: vanilla output before and after the swaps differ by at most %.3e (largest |x| %.3e)\n", L, i, worst, scale);
                        }
                        // This group's vanilla run has consumed its old distance; replace it in place.
                        delta_in.prepare(chunks.size(), sz);
                        uint16_t * d = delta_in.sequence(i);
                        const float * qo = stream_out[i].data(), * vo = v_out[i].data();
                        // the next layer reads a token through its RMS norm: what counts is the distance of a token relative to its own size
                        const size_t width = sz / (size_t) seq_len;
                        const size_t base = rel.size();
                        rel.resize(base + (size_t) seq_len);
                        par_range((size_t) seq_len, [&](size_t b, size_t e) {
                            for (size_t t = b; t < e; ++t) {
                                double sd = 0, sx = 0, sq = 0, dot = 0;
                                for (size_t j = t * width; j < (t + 1) * width; ++j) {
                                    const float diff = qo[j] - vo[j];
                                    d[j] = float_to_bf16(diff);
                                    sd += (double) diff * diff; sx += (double) vo[j] * vo[j];
                                    sq += (double) qo[j] * qo[j]; dot += (double) vo[j] * diff;
                                }
                                rel[base + t] = optiq_drift::measure(sd, sx, sq, dot, width, hp.f_norm_rms_eps);
                            }
                        }, 64);
                        delta_in.ready_sequences = std::max(delta_in.ready_sequences, i + 1);
                        v_out[i].clear();
                        if (enter == &stream_in) stream_in[i].clear();
                    }
                    const size_t per_batch = std::max<size_t>(1, bytes / (ge - gb));
                    gb = ge;
                    const size_t avail = optiq_mem::available(), keep = optiq_mem::reserve();
                    group = std::max<size_t>(1, ((avail > keep ? avail - keep : 0) / 4) / (2 * per_batch));      // two outputs are held for a group
                }
                const auto all = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.relative; });
                const auto normalized = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.normalized; });
                const auto radial = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return std::fabs(x.radial); });
                const auto radial_signed = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.radial; });
                const auto perpendicular = optiq_drift::summarize(rel, seq_len, [](const auto & x) { return x.perpendicular; });
                LOG_INF("layer %d: stream drift p99.9 all %.5g, non-first %.5g; first p50/p95/max %.5g/%.5g/%.5g; first share of top 0.1%% %.2f%%\n",
                        L, all.all999, all.nonfirst999, all.first50, all.first95, all.firstmax, 100 * optiq_drift::tail_share(all));
                LOG_INF("layer %d: unit-gamma RMS drift p99.9 all/non-first %.5g/%.5g; |radial| %.5g/%.5g; perpendicular %.5g/%.5g\n",
                        L, normalized.all999, normalized.nonfirst999, radial.all999, radial.nonfirst999, perpendicular.all999, perpendicular.nonfirst999);
                LOG_INF("layer %d: signed radial drift mean %.5g, median %.5g\n", L, radial_signed.mean, radial_signed.all50);
                const std::string stats_path = out + "/L" + std::to_string(L) + ".drift.json";
                std::ofstream stats(stats_path);
                if (!stats) throw std::runtime_error("cannot write drift statistics: " + stats_path);
                stats << std::setprecision(9) << "{\"layer\":" << L << ",\"sequence_length\":" << seq_len
                      << ",\"rms_epsilon\":" << hp.f_norm_rms_eps << ",\"normalization\":\"unit_gamma_full_stream_RMS\",\"relative\":";
                optiq_drift::write(stats, all); stats << ",\"normalized\":"; optiq_drift::write(stats, normalized);
                stats << ",\"radial_absolute\":"; optiq_drift::write(stats, radial);
                stats << ",\"radial_signed\":"; optiq_drift::write(stats, radial_signed);
                stats << ",\"perpendicular\":"; optiq_drift::write(stats, perpendicular); stats << "}\n";
                stats.close();
                if (!stats) throw std::runtime_error("cannot finish drift statistics: " + stats_path);
            } else {
                run_all(enter, &stream_out, &blocks_in, enter == &stream_in);
            }
            const double carried = std::chrono::duration<double>(std::chrono::steady_clock::now() - carry_start).count();
            cur_elapsed += carried;
            if (carry_count) cur_normal += carry_sum / carry_count; else cur_normal_known = false;
            if (!ple_layer) { carry_sum += carried; ++carry_count; }
            stream_in = std::move(stream_out);
            have_stream = true;
        }
        for (auto it = kept.begin(); it != kept.end();) {
            if (last_use.at(it->first) <= L) it = kept.erase(it);
            else ++it;
        }
        layer_ref.clear();
        layer_q.clear();
        for (const auto & base : A->preserve_weights) {
            std::string name = C.prefix + base + ".weight";
            auto tensor = tmap.find(name);
            if (tensor == tmap.end()) { name = C.prefix + base; tensor = tmap.find(name); }
            if (tensor != tmap.end() && !rows_types.count(name)) done_tensors.push_back({name, ggml_type_name(tensor->second->type), "keep"});
        }
        save_recipe(L);
        optiq_mem::shed();
        LOG_INF("layer %d: %s\n", L, optiq_mem::report().c_str());
        LOG_INF("layer %d done in %.1f s\n", L, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_layer).count());
        if (ple_layer && cur_normal_known && cur_normal > 0) { ple_scale_sum += cur_elapsed / cur_normal; ++ple_seen; }
        bool layer_eta_known = false;
        const double layer_eta = estimate(L, (int) A->stages.size() - 1, false, layer_eta_known);
        LOG_INF("progress overall: layers %d/%d, stages %d/%d, ETA~ %s%s\n", L - from + 1, to - from + 1, stages_done, stages_total,
                layer_eta_known ? optiq_duration(layer_eta).c_str() : "learning",
                layer_eta_known && !ple_seen && ple_pending(L) ? " (a PLE layer still to come is counted at 4x)" : "");
    }
    save_recipe(to);
    LOG_INF("recipe of the run: %s/optiq.yaml\n", out.c_str());
    return 0;
}

int main(int argc, char ** argv) {
    int result = 1;
    try { result = main_impl(argc, argv); }
    catch (const std::exception & e) { LOG_ERR("optiq-layer: %s\n", e.what()); }
    catch (...) { LOG_ERR("optiq-layer: unknown failure\n"); }
    optiq_prefetch_clear();
    llama_backend_free();
    return result;
}
