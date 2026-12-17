// OptiQ for one architecture stage: search K, legacy or IQ formats against the inputs
// dumped over the sample set (with the earlier stages already swapped in); optiq-layer calls it for every stage
//
//   optiq-stage --model shard1.gguf [--model shard2.gguf ...] --layer <L> --dump <dir/ad.> --out <dir> --stage <k> [--qtype q4_K]
//   optiq-stage --model ... --layer <L> --out <dir> --baseline plain|imat [--imatrix file] [--qtype q4_K]
//
// the stages of a layer are those of its architecture (arch/<name>/arch.cpp), in graph order. A stage of plain weights
// scores every weight at its own output; a group stage (the MoE down projections) scores the routed experts and the
// shared expert at the MoE output D = sum_k w_k D_k + g D_shexp with the real router weights w and shared expert gate g,
// members optimised in turn against the rest of the group.
// Writes <out>/<weight>.q (raw rows of --qtype, experts in order) and prints a report per weight.
#include "ggml.h"
#include "gguf.h"
#include "imatrix-loader.h"
#include "optiq-engine.h"
#include "../arch/arch.h"
#include "optiq-fmt.h"
#include "optiq-stage.h"
#include "optiq-progress.h"
#include "optiq-residual.h"
#include "optiq-reference.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <deque>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

struct wtensor {
    std::string name;
    int64_t ne0 = 0, ne1 = 0, ne2 = 1;     // ne0 is padded with zero channels to whole blocks of its type (ne0_orig before)
    int64_t ne0_orig = 0;
    std::vector<float> data;          // ne2 x ne1 x ne0
};

std::vector<std::string> g_models;
int g_seq_len = 0;

static const optiq_arch * g_arch = nullptr;     // the architecture of the model: its stages and graph nodes

void optiq_set_arch(const optiq_arch * a) { g_arch = a; }

// the tensors the loaded model has (the layer driver sets it): a weight of the model that the weight files do not hold is an
// error, not something to skip
static const std::set<std::string> * g_have = nullptr;

void optiq_set_present(const std::set<std::string> * have) { g_have = have; }

static bool must_have(const std::string & name) { return g_have && g_have->count(name); }

// the architecture entry of a model file (general.architecture)
const optiq_arch * optiq_arch_of_file(const std::string & path) {
    gguf_init_params ip = { true, nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (!g) return nullptr;
    const int64_t k = gguf_find_key(g, "general.architecture");
    const optiq_arch * a = k >= 0 ? optiq_arch_find(gguf_get_val_str(g, k)) : nullptr;
    gguf_free(g);
    return a;
}

static int g_qtype = GGML_TYPE_Q4_K;          // the quantization type of the tensors the recipe does not name

// the recipe: the type of a tensor, and the tensors it leaves to the vanilla quantizer (method plain or keep, or a type the
// search does not do)
static std::map<std::string, int> g_types;
static std::set<std::string> g_skip;
static int type_for(const std::string & name) { const auto it = g_types.find(name); return it != g_types.end() ? it->second : g_qtype; }
static bool wanted(const std::string & name) { return !g_skip.count(name); }

void optiq_set_recipe(const std::map<std::string, int> & types, const std::set<std::string> & skip, int default_type) {
    g_types = types;
    g_skip = skip;
    g_qtype = default_type;
    ggml_quantize_init((ggml_type) g_qtype);
    for (const auto & kv : g_types) ggml_quantize_init((ggml_type) kv.second);
}
int optiq_type_of(const std::string & name) { return type_for(name); }
bool optiq_wanted(const std::string & name) { return wanted(name); }

static int oq_type_of(int ggml_type) {
    switch (ggml_type) {
        case GGML_TYPE_Q2_K: return OQ_Q2_K;
        case GGML_TYPE_Q3_K: return OQ_Q3_K;
        case GGML_TYPE_Q5_K: return OQ_Q5_K;
        case GGML_TYPE_Q6_K: return OQ_Q6_K;
        case GGML_TYPE_Q4_0: return OQ_Q4_0;
        case GGML_TYPE_Q4_1: return OQ_Q4_1;
        case GGML_TYPE_Q5_0: return OQ_Q5_0;
        case GGML_TYPE_Q5_1: return OQ_Q5_1;
        case GGML_TYPE_Q8_0: return OQ_Q8_0;
        case GGML_TYPE_IQ4_NL: return OQ_IQ4_NL;
        case GGML_TYPE_IQ4_XS: return OQ_IQ4_XS;
        case GGML_TYPE_IQ2_XXS: return OQ_IQ2_XXS;
        case GGML_TYPE_IQ2_XS:  return OQ_IQ2_XS;
        case GGML_TYPE_IQ2_S:   return OQ_IQ2_S;
        case GGML_TYPE_IQ3_XXS: return OQ_IQ3_XXS;
        case GGML_TYPE_IQ3_S:   return OQ_IQ3_S;
        default:             return OQ_Q4_K;
    }
}

// fn(begin, end) over contiguous ranges of [0, n) on all hardware threads
template <class F>
static void par_for(int64_t n, F fn, int64_t min_chunk = 1) {
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(std::thread::hardware_concurrency(), n / std::max<int64_t>(min_chunk, 1)));
    if (nt <= 1) {
        fn((int64_t) 0, n);
        return;
    }
    std::vector<std::thread> th;
    const int64_t per = (n + nt - 1) / nt;
    for (int64_t i = 0; i < nt; ++i) {
        const int64_t b = i * per, e = std::min(n, b + per);
        if (b < e) th.emplace_back([=, &fn]() { fn(b, e); });
    }
    for (auto & t : th) t.join();
}

// pread of a whole range on all threads
static bool read_par(const std::string & path, size_t off, void * dst, size_t n) {
    FILE * probe = fopen(path.c_str(), "rb");
    if (!probe) return false;
    const int fd = fileno(probe);
    std::atomic<bool> ok{true};
    par_for((int64_t) n, [&](int64_t b, int64_t e) {
        size_t done = 0;
        while ((int64_t) done < e - b) {
            const ssize_t r = pread(fd, (char *) dst + b + done, (size_t) (e - b) - done, (off_t) (off + b + done));
            if (r <= 0) { ok = false; return; }
            done += (size_t) r;
        }
    }, 1 << 22);
    fclose(probe);
    return ok;
}

static bool load_weight(const std::string & name, wtensor & w) {
    for (const std::string & path : g_models) {
        ggml_context * ctx = nullptr;
        gguf_init_params ip = { true, &ctx };
        gguf_context * g = gguf_init_from_file(path.c_str(), ip);
        if (!g) continue;
        const int64_t id = gguf_find_tensor(g, name.c_str());
        if (id < 0) { gguf_free(g); ggml_free(ctx); continue; }
        ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
        w.name = name; w.ne0 = t->ne[0]; w.ne1 = t->ne[1]; w.ne2 = t->ne[2] * t->ne[3];
        const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
        const size_t ne = (size_t) ggml_nelements(t);
        std::vector<uint8_t> raw(ggml_nbytes(t));
        if (!read_par(path, off, raw.data(), raw.size())) { gguf_free(g); ggml_free(ctx); return false; }
        w.data.resize(ne);
        const auto * tr = ggml_get_type_traits(t->type);
        if (t->type == GGML_TYPE_F32) memcpy(w.data.data(), raw.data(), ne * 4);
        else {
            // whole rows per task so that block types convert on block boundaries
            const int64_t row = t->ne[0], nrow = (int64_t) ne / row, tsz = ggml_row_size(t->type, row);
            par_for(nrow, [&](int64_t b, int64_t e) { tr->to_float(raw.data() + b * tsz, w.data.data() + b * row, (e - b) * row); });
        }
        gguf_free(g); ggml_free(ctx);
        w.ne0_orig = w.ne0;
        const int64_t blck = ggml_blck_size((ggml_type) type_for(name));      // 256 for the K types, 32 for the legacy ones
        if (w.ne0 % blck != 0) {
            // the K-quants store whole super-blocks: the rows are padded with zero channels (the inputs get the same zero
            // channels, so the padded weights change neither the output error nor its Gram matrix)
            const int64_t n0 = (w.ne0 + blck - 1) / blck * blck, rows = w.ne1 * w.ne2;
            std::vector<float> padded((size_t) rows * n0, 0.0f);
            par_for(rows, [&](int64_t b, int64_t e) { for (int64_t r = b; r < e; ++r) memcpy(padded.data() + r * n0, w.data.data() + r * w.ne0, (size_t) w.ne0 * 4); });
            w.data = std::move(padded);
            w.ne0 = n0;
        }
        return true;
    }
    return false;
}

// the inputs of a weight with padded rows get the same zero channels (once: dumps shared by several weights are padded together)
static void pad_dump(optiq_dump & d, int64_t n) {
    if (d.C >= n) return;
    if (!d.delta.empty()) {
        const size_t values = d.values();
        if (d.delta.size() == values) {
            const int64_t rows = (int64_t) values / d.C;
            optiq_buffer<uint16_t> padded((size_t) rows * n, (uint16_t) 0);
            const auto & delta = d.delta;
            for (int64_t r = 0; r < rows; ++r) memcpy(padded.data() + r * n, delta.data() + r * d.C, (size_t) d.C * 2);
            d.delta = std::move(padded);
        } else d.delta.clear();
    }
    if (d.half && d.delta_only) { d.C = n; return; }
    if (d.half) {                                         // a dump of the vanilla reference: the rows in bf16 (a zero is a zero in both)
        const int64_t rows = (int64_t) d.Xh.size() / d.C;
        optiq_buffer<uint16_t> padded((size_t) rows * n, (uint16_t) 0);
        for (int64_t r = 0; r < rows; ++r) memcpy(padded.data() + r * n, d.Xh.data() + r * d.C, (size_t) d.C * 2);
        d.Xh = std::move(padded);
        d.C = n;
        return;
    }
    const int64_t rows = (int64_t) d.X.size() / d.C;
    optiq_buffer<float> padded((size_t) rows * n, 0.0f);
    for (int64_t r = 0; r < rows; ++r) memcpy(padded.data() + r * n, d.X.data() + r * d.C, (size_t) d.C * 4);
    d.X = std::move(padded);
    d.C = n;
}

// What depends on the weights only is done ahead, by a background thread, while the capture and the device work (the CPU is
// idle then): the bf16 weights as float and their plain quantization (the second start of the engine, which does not see
// the activations). A stage takes what is ready (waits for what is being made, makes what nobody asked for)
struct prepared {
    wtensor w;
    int qt = 0;                           // the ggml type of its quantization
    std::vector<uint8_t> plain;           // quantize_chunk without an imatrix of all rows of w (experts one after the other)
};
static void quantize_rows(const float * x, int64_t nrow, int64_t n, const float * imat, std::vector<uint8_t> & out, int qt);
static std::mutex g_prep_mu;
static std::map<std::string, std::shared_future<std::shared_ptr<prepared>>> g_prep;
static std::vector<std::future<void>> g_prep_threads;

static std::shared_ptr<prepared> prepare_tensor(const std::string & name) {
    auto p = std::make_shared<prepared>();
    if (!load_weight(name, p->w)) return nullptr;
    p->qt = type_for(name);
    quantize_rows(p->w.data.data(), p->w.ne1 * p->w.ne2, p->w.ne0, nullptr, p->plain, p->qt);
    return p;
}

static void put_tensor(const std::string & name, std::shared_ptr<prepared> p) {
    std::promise<std::shared_ptr<prepared>> pr;
    pr.set_value(std::move(p));
    std::lock_guard<std::mutex> lk(g_prep_mu);
    g_prep[name] = pr.get_future().share();
}

static std::shared_ptr<prepared> take_tensor(const std::string & name) {
    std::shared_future<std::shared_ptr<prepared>> f;
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        auto it = g_prep.find(name);
        if (it != g_prep.end()) { f = it->second; g_prep.erase(it); }
    }
    return f.valid() ? f.get() : prepare_tensor(name);
}

using dumpf = optiq_dump;

static bool load_dump(const std::string & pfx, dumpf & d) {
    std::ifstream sh(pfx + ".shape");
    if (!sh) return false;
    std::vector<std::array<int64_t, 3>> shapes;
    int64_t a, b, c;
    while (sh >> a >> b >> c) shapes.push_back({a, b, c});
    d.C = shapes[0][0]; d.ne1 = shapes[0][1];
    {
        std::ifstream f(pfx + ".f32", std::ios::binary | std::ios::ate);
        const size_t bytes = f.tellg();
        d.X.resize_uninitialized(bytes / 4);
        if (!read_par(pfx + ".f32", 0, d.X.data(), bytes)) return false;
    }
    std::ifstream is(pfx + ".idshape");
    if (is) {
        std::vector<std::pair<int64_t, int64_t>> ish;
        while (is >> a >> b) ish.push_back({a, b});
        d.nu = ish[0].first;
        const int64_t nt = ish[0].second;
        std::ifstream fi(pfx + ".ids", std::ios::binary | std::ios::ate);
        const size_t ib = fi.tellg();
        std::vector<int32_t> raw(ib / 4);
        if (!read_par(pfx + ".ids", 0, raw.data(), ib)) return false;
        const int64_t per = (int64_t) raw.size() / (int64_t) ish.size();
        const int64_t stride = nt > 1 ? (per - d.nu) / (nt - 1) : d.nu;
        d.ids.resize(ish.size() * nt * d.nu);
        par_for((int64_t) ish.size(), [&](int64_t b0, int64_t b1) {
            for (int64_t bch = b0; bch < b1; ++bch)
                for (int64_t t = 0; t < nt; ++t)
                    for (int64_t k = 0; k < d.nu; ++k) d.ids[(bch * nt + t) * d.nu + k] = raw[bch * per + t * stride + k];
        });
    }
    std::ifstream meta(pfx + ".layout");
    if (meta) meta >> d.token_stride >> d.slot_routing >> d.weight_rows >> d.weight_groups >> d.sequence_length;
    return true;
}

// weights fed by the same node of the graph (gate and up of the experts, of the shared expert) share one dump: in memory
// the same object, on disk the dump of the second is only <prefix>.alias with the prefix of the first
static std::shared_ptr<dumpf> get_dump(optiq_dumps & D, const std::string & name) {
    auto it = D.mem.find(name);
    if (it != D.mem.end()) return it->second;
    std::string pfx = D.dir + name, key = pfx;
    {
        std::ifstream a(pfx + ".alias");
        std::string t;
        if (a && std::getline(a, t) && !t.empty()) key = t;
    }
    for (auto & kv : D.mem) {                        // an alias of something already loaded
        if (D.dir + kv.first == key) { D.mem[name] = kv.second; return kv.second; }
    }
    auto d = std::make_shared<dumpf>();
    if (!load_dump(key, *d)) return nullptr;
    D.mem[name] = d;
    return d;
}

// The vanilla reference of the stage being run (optiq_run_stage sets it, null without): the dumps of the same nodes taken on the bf16 model
// from the stream it would have without the quantization of the layers before this one, in bf16
static const optiq_dumps * g_ref = nullptr;

static inline float bf16_to_float(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// any dump of the reference by name (the router weights and the gate of the shared expert are small and stay in float)
static std::shared_ptr<optiq_dump> ref_find(const std::string & name) {
    if (!g_ref) return nullptr;
    const auto it = g_ref->mem.find(name);
    return it == g_ref->mem.end() ? nullptr : it->second;
}

// the dump of a node of the reference in bf16 (padded to `width` like the dump it is paired with), null when the reference has none
static std::shared_ptr<optiq_dump> ref_dump(const std::string & name, int64_t width) {
    auto d = ref_find(name);
    if (!d || !d->half) return nullptr;
    if (width > 0) pad_dump(*d, width);
    return d;
}

static inline uint16_t float_to_bf16(float f) {                    // round to nearest even
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);       // nan stays a nan
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

// A minus the input of the same tensor on the vanilla stream, row for row, in bf16: the difference is small against the activations, and the
// engine reads it in tiles and widens it on the device (null: no reference for it, the tensor is fitted as before)
static std::shared_ptr<const optiq_buffer<uint16_t>> make_delta(const optiq_dump & dq, const std::string & name) {
    const auto dv = ref_dump(name, dq.C);
    if (!dv) return nullptr;
    if (dv->C != dq.C || dv->values() != dq.X.size()) {
        fprintf(stderr, "%s: the vanilla reference has %zu values of width %lld, the dump %zu of width %lld: the tensor is fitted without the pull\n",
                name.c_str(), dv->values(), (long long) dv->C, dq.X.size(), (long long) dq.C);
        return nullptr;
    }
    if (dv->delta.size() != dq.X.size()) {
        fprintf(stderr, "%s: no complete paired FP32 input difference: the tensor is fitted without the pull\n", name.c_str());
        return nullptr;
    }
    return std::shared_ptr<const optiq_buffer<uint16_t>>(dv, &dv->delta);
}

// The distance of the carried stream from the vanilla one at the place where the tensor writes into it, [T][R] in bf16, R the output width of the
// tensor (null: the tensor does not close a block or the distance is not known there). The tensor that closes the attention (convolution) block
// writes where the stream entered the layer; the one that closes the feed-forward block (the dense down projection, the MoE group) where it was after
// the attention block, which the capture took from the graph on both streams.
// With hyper-connections the stream is hc channels sets wide and the block output y is written into every one of them with a weight w_s of its own
// after the block it is d_s + wq_s D + (wq_s-wv_s)y. Fold both the incoming drift and the injection-weight error into S so that the energy is
// W2 (D+S)^2 + const. W2's token weighting is not included in the search. `y` is the reference block output, before scatter.
template<class Get>
static std::shared_ptr<const optiq_buffer<uint16_t>> fold_streams(Get && get, int64_t C, int64_t R, int64_t T,
    const optiq_dump * w, const optiq_dump * v = nullptr, const optiq_dump * y = nullptr) {
    auto s = std::make_shared<optiq_buffer<uint16_t>>();
    s->resize_uninitialized((size_t) (T * R));
    uint16_t * o = s->data();
    if (!w) {
        par_for(T * R, [&](int64_t i0, int64_t i1) { for (int64_t i = i0; i < i1; ++i) o[i] = float_to_bf16(get(i / R, i % R)); }, 1 << 16);
        return s;
    }
    const int64_t hc = C / R;
    par_for(T, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            const float * ws = w->X.data() + t * hc;
            const float * vs = v->X.data() + t * hc;
            const optiq_residual::scatter scatter(ws, vs, hc);
            for (int64_t r = 0; r < R; ++r) {
                o[t * R + r] = float_to_bf16(scatter.correction([&](int64_t k) { return get(t, k * R + r); }, y->X[t * R + r]));
            }
        }
    }, 16);
    return s;
}

// the weights of block k (0: attention, 1: feed-forward) of the quantized model, when the streams are hc wide
static const optiq_dump * hc_weights(const optiq_dumps & D, int k, int64_t C, int64_t R, int64_t T) {
    if (C % R != 0) return nullptr;
    const auto it = D.mem.find("hc_post_w." + std::to_string(k));
    if (it == D.mem.end() || it->second->X.size() != (size_t) (T * (C / R))) return nullptr;
    return it->second.get();
}

static bool hc_reference(int k, int64_t C, int64_t R, int64_t T, const optiq_dump * & v, const optiq_dump * & y) {
    if (C == R && g_arch->hc_weight_node.empty()) return true;
    if (!g_ref) return false;
    v = hc_weights(*g_ref, k, C, R, T);
    const auto output = ref_find("hc_block_out." + std::to_string(k));
    y = output.get();
    return v && y && !y->half && y->C == R && y->X.size() == (size_t) (T * R);
}

static std::shared_ptr<const optiq_buffer<uint16_t>> drift_attn(const optiq_dumps & D, int64_t R, int64_t T);

// Paired base snapshots include PLE and, for mHC, the independently evaluated
// comb matrices. Layer-entry drift alone is not in this insertion-point frame.
static std::shared_ptr<const optiq_buffer<uint16_t>> drift_hc(const optiq_dumps & D, int k, int64_t R, int64_t T) {
    const std::string name = "hc_residual." + std::to_string(k);
    const auto q = D.mem.find(name);
    const auto v = ref_find(name);
    if (R <= 0 || T <= 0 || q == D.mem.end() || q->second->half || !v || !v->half) return nullptr;
    const int64_t C = q->second->C;
    if (C < R || C % R || v->C != C || q->second->X.size() != (size_t) (T * C) || v->delta.size() != q->second->X.size()) return nullptr;
    const optiq_dump * w = hc_weights(D, k, C, R, T), * vw = nullptr, * y = nullptr;
    if (!w || !hc_reference(k, C, R, T, vw, y)) return nullptr;
    const uint16_t * b = v->delta.data();
    return fold_streams([&](int64_t t, int64_t c) { return bf16_to_float(b[t * C + c]); }, C, R, T, w, vw, y);
}

static std::shared_ptr<const optiq_buffer<uint16_t>> drift_mid(const optiq_dumps & D, int64_t R, int64_t T) {
    if (g_arch->ffn_at_entry) return drift_attn(D, R, T);
    if (!g_arch->hc_weight_node.empty()) return drift_hc(D, 1, R, T);
    if (!g_ref) return nullptr;
    const auto q = D.mem.find("stream_mid");
    const auto v = ref_find("stream_mid");
    if (q == D.mem.end() || q->second->half || !v || !v->half) return nullptr;
    const int64_t C = q->second->C;
    if (C < R || v->C != C || q->second->X.size() != (size_t) (T * C) || v->delta.size() != q->second->X.size()) return nullptr;
    const optiq_dump * w = hc_weights(D, 1, C, R, T);
    const optiq_dump * vw = nullptr, * y = nullptr;
    if ((C != R && !w) || !hc_reference(1, C, R, T, vw, y)) return nullptr;
    const uint16_t * b = v->delta.data();
    return fold_streams([&](int64_t t, int64_t c) { return bf16_to_float(b[t * C + c]); }, C, R, T, w, vw, y);
}

// the distance the stream entered the layer with (the block output is written into the stream there)
static std::shared_ptr<const optiq_buffer<uint16_t>> drift_attn(const optiq_dumps & D, int64_t R, int64_t T) {
    if (!g_arch->hc_weight_node.empty()) return drift_hc(D, 0, R, T);
    const std::shared_ptr<const optiq_dump> d = ref_find("stream_drift");
    if (!d && g_ref) {
        // The first layer can have zero entry drift but already changed HC weights.
        const auto weights = D.mem.find("hc_post_w.0");
        if (weights == D.mem.end() || T <= 0 || weights->second->X.size() % T) return nullptr;
        const int64_t C = (int64_t) (weights->second->X.size() / T) * R;
        const optiq_dump * w = hc_weights(D, 0, C, R, T), * vw = nullptr, * y = nullptr;
        if (!w || !hc_reference(0, C, R, T, vw, y)) return nullptr;
        return fold_streams([](int64_t, int64_t) { return 0.0f; }, C, R, T, w, vw, y);
    }
    if (!d || !d->half || d->C < R || d->Xh.size() != (size_t) (T * d->C)) return nullptr;
    if (d->C == R) return std::shared_ptr<const optiq_buffer<uint16_t>>(d, &d->Xh);
    const optiq_dump * w = hc_weights(D, 0, d->C, R, T);
    const optiq_dump * vw = nullptr, * y = nullptr;
    if (!w || !hc_reference(0, d->C, R, T, vw, y)) return nullptr;
    const int64_t C = d->C;
    const uint16_t * b = d->Xh.data();
    return fold_streams([&](int64_t t, int64_t c) { return bf16_to_float(b[t * C + c]); }, C, R, T, w, vw, y);
}

// Express a residual-stream distance in the raw writer's output units. A constant
// residual multiplier scales the complete energy by gain^2, leaving its minimizer unchanged.
static std::shared_ptr<const optiq_buffer<uint16_t>> writer_units(std::shared_ptr<const optiq_buffer<uint16_t>> drift,
                                                               const optiq_dumps & D, const std::string & name) {
    const auto gain = D.writer_gain.find(name);
    if (!drift || gain == D.writer_gain.end() || gain->second == 1) return drift;
    if (!std::isfinite(gain->second) || gain->second == 0) return nullptr;
    auto scaled = std::make_shared<optiq_buffer<uint16_t>>(); scaled->resize_uninitialized(drift->size());
    uint16_t * out = scaled->data();
    par_for((int64_t) drift->size(), [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) out[i] = float_to_bf16(bf16_to_float((*drift)[i]) / gain->second);
    }, 1 << 16);
    return scaled;
}

static std::shared_ptr<const optiq_buffer<uint16_t>> make_drift(const optiq_dumps & D, const std::string & name, int64_t R, int64_t T) {
    if (!g_ref) return nullptr;
    auto matches = [&](const std::vector<std::string> & writers) {
        for (const auto & w : writers) {
            const std::string suffix = "." + w + ".weight";
            if (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) return true;
        }
        return false;
    };
    if (matches(g_arch->attention_writers)) return writer_units(drift_attn(D, R, T), D, name);
    return matches(g_arch->feedforward_writers) ? writer_units(drift_mid(D, R, T), D, name) : nullptr;
}

// 1 on the first token of every sequence of a dump of T tokens (the rows `rows` of it when given), null without a sequence length
static std::shared_ptr<const std::vector<uint8_t>> first_tokens(int64_t T, const std::vector<int64_t> * rows = nullptr, int sequence_length = 0) {
    const int seq = sequence_length ? sequence_length : g_seq_len;
    if (seq <= 0) return nullptr;
    auto f = std::make_shared<std::vector<uint8_t>>(rows ? rows->size() : (size_t) T, 0);
    for (size_t i = 0; i < f->size(); ++i) (*f)[i] = ((rows ? (*rows)[i] : (int64_t) i) % seq) == 0;
    return f;
}

// where the quantized rows go: memory for the caller, files when asked
struct sink {
    std::map<std::string, std::vector<uint8_t>> * mem = nullptr;
    std::string dir;
};

static void write_file(const std::string & path, const void * p, size_t n);

static void emit(sink & k, const std::string & name, std::vector<uint8_t> && q) {
    if (!k.dir.empty()) write_file(k.dir + "/" + name + ".q", q.data(), q.size());
    if (k.mem) (*k.mem)[name] = std::move(q);
}

static void quantize_rows(const float * x, int64_t nrow, int64_t n, const float * imat, std::vector<uint8_t> & out, int qt) {
    const size_t rs = ggml_row_size((ggml_type) qt, n);
    out.resize(rs * nrow);
    std::vector<float> flat;                                // the 2-bit types of ggml do not quantize without an importance of the weights: all equal then
    if (!imat && ggml_quantize_requires_imatrix((ggml_type) qt)) { flat.assign((size_t) n, 1.0f); imat = flat.data(); }
    std::atomic<int64_t> next{0};
    std::vector<std::thread> th;
    const int64_t chunks = (nrow + 63) / 64;                 // no more threads than there are chunks of rows
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(std::thread::hardware_concurrency(), chunks));
    auto work = [&]() {
        for (int64_t r; (r = next.fetch_add(64)) < nrow; ) {
            const int64_t m = std::min<int64_t>(64, nrow - r);
            ggml_quantize_chunk((ggml_type) qt, x + r * n, out.data() + r * rs, 0, m, n, imat);
        }
    };
    for (int64_t i = 1; i < nt; ++i) th.emplace_back(work);
    work();
    for (auto & t : th) t.join();
}

static void dequant(const uint8_t * q, int64_t nrow, int64_t n, std::vector<float> & out, int qt) {
    out.resize(nrow * n);
    ggml_get_type_traits((ggml_type) qt)->to_float(q, out.data(), nrow * n);
}

static void write_file(const std::string & path, const void * p, size_t n) {
    const std::string temporary = path + ".tmp";
    FILE * f = fopen(temporary.c_str(), "wb");
    if (!f) throw std::system_error(errno, std::generic_category(), temporary);
    try {
        if (fwrite(p, 1, n, f) != n || fflush(f) || fsync(fileno(f)))
            throw std::system_error(errno ? errno : EIO, std::generic_category(), temporary);
        const int rc = fclose(f); f = nullptr;
        if (rc) throw std::system_error(errno, std::generic_category(), temporary);
        std::filesystem::rename(temporary, path);
    } catch (...) {
        if (f) fclose(f);
        std::error_code ec; std::filesystem::remove(temporary, ec); throw;
    }
}

struct result {
    std::vector<uint8_t> blocks;
    optiq_report rep{};
};

static std::vector<float> diag_m2(const float * A, int64_t T, int n);

// the devices to work on: all of them (at most OPTIQ_DEVICES) or the one asked for
static std::vector<int> devices_for(int device) {
    if (device >= 0) return { device };
    int n = optiq_device_count();
    if (const char * e = getenv("OPTIQ_DEVICES")) n = std::min(n, atoi(e));
    std::vector<int> d;
    for (int i = 0; i < std::max(n, 1); ++i) d.push_back(i);
    return d;
}

// the activations of a slice and their diagonal second moment; id names them to the engine (equal id: equal inputs)
struct inputs {
    std::shared_ptr<const optiq_buffer<float>> A;
    std::shared_ptr<const optiq_buffer<uint16_t>> Ad;   // A minus the same input on the vanilla stream, bf16 (null: no reference)
    std::shared_ptr<const std::vector<uint8_t>> first;  // 1 on the first token of a sequence, never pulled (null: not known)
    std::shared_ptr<const optiq_buffer<uint16_t>> S;    // the distance of the stream where the tensor writes into it, [T][R] bf16 (null: none)
    std::vector<float> m2;
    int64_t T = 0;
    uint64_t id = 0;
    int pull_head = 0;
    float pull_rms_eps = 0;
    std::vector<uint8_t> pull_groups;
};

static std::atomic<uint64_t> g_share_id{0};

static std::shared_ptr<inputs> make_inputs(std::shared_ptr<const optiq_buffer<float>> A, int n) {
    auto p = std::make_shared<inputs>();
    p->A = std::move(A);
    p->T = (int64_t) p->A->size() / n;
    p->id = ++g_share_id;
    if (p->T > 0) p->m2 = diag_m2(p->A->data(), p->T, n);
    return p;
}

// Slice starts: imatrix weights from the inputs and precomputed plain rows.
// IQ searches use only the imatrix start; other formats compare both.
struct starts_t {
    const uint8_t * plain = nullptr;      // the plain quantization of the rows (prepared ahead)
    std::vector<uint8_t> s_mse;
};

static starts_t make_starts(const float * x, int64_t R, int n, const inputs & in, const uint8_t * plain, int qt) {
    starts_t st;
    st.plain = plain;
    if (in.T > 0) quantize_rows(x, R, n, in.m2.data(), st.s_mse, qt);
    return st;
}

static std::vector<float> diag_m2(const float * A, int64_t T, int n) {
    std::vector<double> s(n, 0);
    optiq_progress progress("CPU input moments n=" + std::to_string(n), T, size_t(T) * n * 4 >= (size_t(1) << 30), "tokens");
    std::mutex mu;
    par_for(T, [&](int64_t b, int64_t e) {
        std::vector<double> loc(n, 0);
        for (int64_t t0 = b; t0 < e; t0 += 1024) {
            const int64_t end = std::min<int64_t>(e, t0 + 1024);
            for (int64_t t = t0; t < end; ++t) for (int l = 0; l < n; ++l) loc[l] += (double) A[t * n + l] * A[t * n + l];
            progress.advance(end - t0);
        }
        std::lock_guard<std::mutex> lk(mu);
        for (int l = 0; l < n; ++l) s[l] += loc[l];
    }, 256);
    progress.finish();
    std::vector<float> d(n);
    for (int l = 0; l < n; ++l) d[l] = (float) (s[l] / std::max<int64_t>(T, 1));
    return d;
}

static void merge_report(optiq_report & tot, const optiq_report & r) {
    tot.start_broken += r.start_broken; tot.end_broken += r.end_broken; tot.k2 += r.k2;
    tot.dmax = std::max(tot.dmax, r.dmax); tot.passes = std::max(tot.passes, r.passes); tot.j_iters += r.j_iters;
}

// The I-quants are made with the importance of the weights, and a start without it is not what they are for: the search starts from the imatrix
// quantization only (the plain one stays for what the search does not touch)
static bool is_iquant(int qt) {
    switch ((ggml_type) qt) {
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: return true;
        default: return false;
    }
}

// one slice against its own output on one device
static bool run_slice(const float * x, int64_t R, int n, const inputs & in, const starts_t & st, result & res, double & secs, int device, int qt) {
    const void * starts[2] = { st.s_mse.data(), st.plain };
    optiq_slice sl{};
    sl.x = x; sl.nrow = R; sl.n = n; sl.A = in.A->data(); sl.Ad = in.Ad ? in.Ad->data() : nullptr; sl.first = in.first ? in.first->data() : nullptr; sl.T = in.T;
    sl.S = in.S ? in.S->data() : nullptr; sl.S_ld = R;
    sl.pull_head = in.pull_head; sl.pull_rms_eps = in.pull_rms_eps;
    sl.pull_groups = in.pull_groups.empty() ? nullptr : in.pull_groups.data();
    sl.starts = starts; sl.n_starts = is_iquant(qt) ? 1 : 2; sl.device = device; sl.share_id = in.id; sl.type = oq_type_of(qt);
    res.blocks.resize(ggml_row_size((ggml_type) qt, n) * R);
    auto t0 = std::chrono::steady_clock::now();
    const int rc = optiq_engine_run(&sl, res.blocks.data(), &res.rep);
    secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rc == 0;
}

// a big tensor: its rows are independent, every device takes a share of them
static bool run_split(const float * x, int64_t R, int n, const inputs & in, const starts_t & st, result & res, double & secs, const std::vector<int> & devs, int qt) {
    const int64_t unit = in.pull_head > 0 ? in.pull_head : 1;
    const int64_t nd = std::min<int64_t>(devs.size(), R / unit);
    if (nd < 2 || R < 256) return run_slice(x, R, n, in, st, res, secs, devs[0], qt);
    const size_t rb = ggml_row_size((ggml_type) qt, n);
    res.blocks.resize(rb * R);
    std::vector<optiq_report> reps(nd);
    std::vector<int> rcs(nd, 0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int64_t d = 0; d < nd; ++d) th.emplace_back([&, d]() {
        const int64_t r0 = (R / unit * d / nd) * unit, r1 = (R / unit * (d + 1) / nd) * unit;
        const void * starts[2] = { st.s_mse.data() + r0 * rb, st.plain + r0 * rb };
        optiq_slice sl{};
        sl.x = x + (size_t) r0 * n; sl.nrow = r1 - r0; sl.n = n; sl.A = in.A->data(); sl.Ad = in.Ad ? in.Ad->data() : nullptr;
        sl.first = in.first ? in.first->data() : nullptr; sl.T = in.T;
        sl.S = in.S ? in.S->data() + r0 : nullptr; sl.S_ld = R;
        sl.pull_head = in.pull_head; sl.pull_rms_eps = in.pull_rms_eps;
        sl.pull_groups = in.pull_groups.empty() ? nullptr : in.pull_groups.data() + r0 / unit;
        sl.starts = starts; sl.n_starts = is_iquant(qt) ? 1 : 2; sl.device = devs[d]; sl.type = oq_type_of(qt);
        try { rcs[d] = optiq_engine_run(&sl, res.blocks.data() + r0 * rb, &reps[d]); }
        catch (const std::exception & e) { fprintf(stderr, "tensor worker: %s\n", e.what()); rcs[d] = -1; }
        catch (...) { fprintf(stderr, "tensor worker failed\n"); rcs[d] = -1; }
        optiq_engine_release();
    });
    for (auto & t : th) t.join();
    secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    res.rep = {};
    for (int64_t d = 0; d < nd; ++d) { if (rcs[d]) return false; merge_report(res.rep, reps[d]); }
    return true;
}

static void report(const std::string & name, const char * what, const optiq_report & r, int64_t rows, double secs) {
    optiq_log::write(stdout, "tensor", optiq_log::tone::complete,
        "%s%s%s | rows %lld | broken %lld -> %lld | kappa2 %.4e | max|D|/t %.3f | passes %d | J batches %d | %.1fs",
        name.c_str(), *what ? " / " : "", what, (long long) rows, (long long) r.start_broken, (long long) r.end_broken,
        r.k2 / std::max<int64_t>(rows, 1), r.dmax, r.passes, r.j_iters, secs);
}

struct item {
    std::shared_ptr<prepared> pw;
    wtensor w;
    int qt = 0;
    std::shared_ptr<dumpf> d;
    std::vector<uint8_t> all_q;
};

// Non-group stages score each tensor at its own output; matrix-bank members are independent slices.
static int run_plain_stage(const std::vector<std::string> & bases, const std::string & L, const std::vector<int> & devs,
                           optiq_dumps & D, sink & out) {
    std::vector<item> items;
    for (size_t i = 0; i < bases.size(); ++i) {
        item it;
        if (!wanted(L + bases[i] + ".weight")) continue;         // left to the vanilla quantizer by the recipe
        it.pw = take_tensor(L + bases[i] + ".weight");
        if (!it.pw) {
            if (must_have(L + bases[i] + ".weight")) { fprintf(stderr, "%s%s.weight is in the model but not in the weight files (--ol-model lists every shard)\n", L.c_str(), bases[i].c_str()); return 1; }
            continue;                                          // the layer does not have this weight
        }
        it.d = get_dump(D, it.pw->w.name);
        if (!it.d) {
            // loaded but not used by the graph (the K and V projections of a shared-KV layer): nothing depends on it, it gets
            // the plain quantization
            fprintf(stderr, "%s: not used by the graph, plain quantization\n", it.pw->w.name.c_str());
            emit(out, it.pw->w.name, std::vector<uint8_t>(it.pw->plain));
            continue;
        }
        it.qt = it.pw->qt;
        it.w = std::move(it.pw->w);
        if (it.d->weight_groups > 0) {
            if (it.d->weight_groups * it.d->weight_rows != it.w.ne1 * it.w.ne2) throw std::runtime_error("logical matrix-bank shape mismatch: " + it.w.name);
            it.w.ne1 = it.d->weight_rows; it.w.ne2 = it.d->weight_groups;
        }
        pad_dump(*it.d, it.w.ne0);
        if (it.w.ne2 == 1 && getenv("OPTIQ_ROWS")) it.w.ne1 = std::min<int64_t>(it.w.ne1, atoll(getenv("OPTIQ_ROWS")));
        items.push_back(std::move(it));
    }
    if (items.empty()) return 0;
    // single tensors; the ones fed by the same dump (gate and up of the shared expert) share inputs, A and its Gram matrix
    std::map<const dumpf *, std::shared_ptr<inputs>> shared;
    for (item & it : items) {
        if (it.w.ne2 != 1) continue;
        const int n = (int) it.w.ne0;
        auto & inp = shared[it.d.get()];
        if (!inp) {
            inp = make_inputs(std::shared_ptr<const optiq_buffer<float>>(it.d, &it.d->X), n);
            inp->Ad = make_delta(*it.d, it.w.name);
            inp->first = first_tokens(inp->T, nullptr, it.d->sequence_length);
        }
        // Input/Gram storage can be shared by Q/K/V, but the consumer geometry and stream pull are tensor-specific.
        const auto geometry = D.pull.find(it.w.name);
        const int head = geometry != D.pull.end() ? geometry->second.head : 0;
        inp->pull_head = inp->Ad && head > 0 && it.w.ne1 % head == 0 ? head : 0;
        inp->pull_rms_eps = geometry != D.pull.end() ? geometry->second.rms_eps : 0;
        inp->pull_groups = inp->pull_head ? geometry->second.groups : std::vector<uint8_t>{};
        if (inp->pull_head) {
            const int64_t total = it.w.ne1 / head;
            const int64_t active = inp->pull_groups.empty() ? total : std::count_if(inp->pull_groups.begin(), inp->pull_groups.begin() + total, [](uint8_t x) { return x != 0; });
            fprintf(stderr, "%s: reference-ray pull on %lld/%lld normalized groups of width %d, epsilon %.3g\n", it.w.name.c_str(),
                    (long long) active, (long long) total, head, inp->pull_rms_eps);
        }
        inp->S = inp->Ad ? make_drift(D, it.w.name, it.w.ne1, inp->T) : nullptr;
        const starts_t st = make_starts(it.w.data.data(), it.w.ne1, n, *inp, it.pw->plain.data(), it.qt);
        result res;
        double secs;
        if (!run_split(it.w.data.data(), it.w.ne1, n, *inp, st, res, secs, devs, it.qt)) { fprintf(stderr, "engine failed on %s\n", it.w.name.c_str()); return 1; }
        report(it.w.name, "", res.rep, it.w.ne1, secs);
        it.all_q = std::move(res.blocks);
    }
    // experts: a pool of workers, four per device; a worker takes an expert and does all the expert tensors of the stage
    // on it (gate and up see the same tokens: one gather, one upload of A, one Gram matrix)
    std::vector<int> ex;
    for (size_t i = 0; i < items.size(); ++i) if (items[i].w.ne2 > 1) ex.push_back((int) i);
    if (!ex.empty()) {
        const int64_t E = items[ex[0]].w.ne2;
        const int n = (int) items[ex[0]].w.ne0;
        std::map<const dumpf *, std::vector<std::vector<int64_t>>> erm;          // tokens of every expert, per dump
        for (int i : ex) {
            const dumpf * dp = items[i].d.get();
            if (erm.count(dp)) continue;
            auto & er = erm[dp];
            er.resize(E);
            const int64_t ntok = (int64_t) dp->X.size() / n;
            if (dp->nu <= 0 || dp->ids.size() != (size_t) ntok * (dp->slot_routing ? 1 : dp->nu))
                throw std::runtime_error("expert input/routing shape mismatch");
            for (int64_t t = 0; t < ntok; ++t) {
                const int64_t choices = dp->slot_routing ? 1 : dp->nu;
                for (int64_t k = 0; k < choices; ++k) {
                    const int32_t e = dp->ids[t * choices + k];
                    if (e < 0 || e >= E) throw std::runtime_error("expert id outside matrix bank");
                    if (er[e].empty() || er[e].back() != t) er[e].push_back(t);
                }
            }
        }
        for (int i : ex) items[i].all_q.resize((size_t) E * items[i].w.ne1 * ggml_row_size((ggml_type) items[i].qt, n));
        // the pull to the vanilla input, token rows like the dump: an expert takes the rows of its tokens from it as it does from the dump
        std::map<const dumpf *, std::shared_ptr<const optiq_buffer<uint16_t>>> edelta;
        for (int i : ex) if (!edelta.count(items[i].d.get())) edelta[items[i].d.get()] = make_delta(*items[i].d, items[i].w.name);
        std::vector<optiq_report> tot(items.size());
        std::vector<double> esecs(items.size(), 0.0);
        // seconds the workers spend per phase, all workers added (OPTIQ_PROFILE)
        std::atomic<long long> ph_gather{0}, ph_inputs{0}, ph_starts{0}, ph_engine{0};
        auto us = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return (long long) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count(); };
        std::mutex mu;
        std::atomic<int64_t> next{0}, done{0};
        std::atomic<bool> failed{false};
        const auto t_all = std::chrono::steady_clock::now();
        optiq_progress expert_progress(L + "experts", E, true, "experts");
        auto work = [&](int widx) {
            const int dev = devs[widx % devs.size()];
            while (!failed) {
                if (optiq_mem::exhausted().load()) { fprintf(stderr, "stopping: the memory is exhausted\n"); failed = true; break; }
                const int64_t e = next.fetch_add(1);
                if (e >= E) break;
                std::map<const dumpf *, std::shared_ptr<inputs>> mine;
                // one reservation for everything this expert gathers (A and what is made of it, once per dump), taken before
                // anything is gathered: a worker that held one and waited for another could wait for the others for ever
                size_t need = 0;
                {
                    std::set<const dumpf *> counted;
                    for (int i : ex) if (counted.insert(items[i].d.get()).second) need += erm[items[i].d.get()][e].size() * (size_t) n * sizeof(float) * (edelta[items[i].d.get()] ? 5 : 4) / 2;
                }
                optiq_mem::gate gate(need, "expert inputs");
                for (int i : ex) {
                    item & it = items[i];
                    const int64_t R = it.w.ne1;
                    const float * x = it.w.data.data() + (size_t) e * R * n;
                    auto & inp = mine[it.d.get()];
                    if (!inp) {
                        const auto tg0 = std::chrono::steady_clock::now();
                        const auto & rows = erm[it.d.get()][e];
                        auto A = std::make_shared<optiq_buffer<float>>();
                        A->reserve(rows.size() * n);
                        for (int64_t t : rows) A->insert(A->end(), it.d->X.begin() + t * n, it.d->X.begin() + (t + 1) * n);
                        const auto tg1 = std::chrono::steady_clock::now();
                        inp = make_inputs(A, n);
                        if (const auto & dl = edelta[it.d.get()]) {
                            auto Ad = std::make_shared<optiq_buffer<uint16_t>>();
                            Ad->reserve(rows.size() * n);
                            for (int64_t t : rows) Ad->insert(Ad->end(), dl->begin() + t * n, dl->begin() + (t + 1) * n);
                            inp->Ad = Ad;
                            std::vector<int64_t> tokens(rows.size());
                            for (size_t i = 0; i < rows.size(); ++i) tokens[i] = rows[i] / std::max<int64_t>(1, it.d->token_stride);
                            inp->first = first_tokens(0, &tokens, it.d->sequence_length);
                        }
                        ph_gather += us(tg0, tg1); ph_inputs += us(tg1, std::chrono::steady_clock::now());
                    }
                    const auto ts0 = std::chrono::steady_clock::now();
                    const size_t rbytes = (size_t) R * ggml_row_size((ggml_type) it.qt, n);
                    const starts_t st = make_starts(x, R, n, *inp, it.pw->plain.data() + (size_t) e * rbytes, it.qt);
                    ph_starts += us(ts0, std::chrono::steady_clock::now());
                    const auto te0 = std::chrono::steady_clock::now();
                    result res;
                    double secs = 0;
                    if (inp->T == 0) {
                        res.blocks.assign(st.plain, st.plain + rbytes);   // an expert the sample set never reached
                    } else if (!run_slice(x, R, n, *inp, st, res, secs, dev, it.qt)) {
                        fprintf(stderr, "engine failed on %s expert %lld\n", it.w.name.c_str(), (long long) e);
                        failed = true;
                        break;
                    }
                    ph_engine += us(te0, std::chrono::steady_clock::now());
                    memcpy(it.all_q.data() + (size_t) e * R * ggml_row_size((ggml_type) it.qt, n), res.blocks.data(), res.blocks.size());
                    std::lock_guard<std::mutex> lk(mu);
                    if (inp->T > 0) merge_report(tot[i], res.rep);
                    esecs[i] += secs;
                }
                ++done;
                expert_progress.advance();
            }
            optiq_engine_release();
        };
        std::vector<std::thread> th;
        // CPU (starts) and GPU (descent) were both about half busy with two workers per device: four keep both fed
        const size_t per_dev = getenv("OPTIQ_WORKERS") ? (size_t) std::max(1, atoi(getenv("OPTIQ_WORKERS"))) : 4;
        for (size_t w = 0; w < per_dev * devs.size(); ++w) th.emplace_back([&, w] {
            try { work(int(w)); }
            catch (const std::exception & e) { fprintf(stderr, "expert worker: %s\n", e.what()); failed = true; }
            catch (...) { fprintf(stderr, "expert worker failed\n"); failed = true; }
            optiq_engine_release();
        });
        for (auto & t : th) t.join();
        if (failed) return 1;
        expert_progress.finish();
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        if (getenv("OPTIQ_PROFILE"))
            fprintf(stderr, "experts: wall %.1f s; worker seconds: gather %.1f, moments %.1f, starts %.1f, engine call %.1f (%zu workers)\n", wall,
                    ph_gather / 1e6, ph_inputs / 1e6, ph_starts / 1e6, ph_engine / 1e6, th.size());
        for (int i : ex) report(items[i].w.name, "experts", tot[i], items[i].w.ne1 * items[i].w.ne2, wall);
    }
    optiq_engine_release();                 // the shared A and Gram matrix of this thread
    for (item & it : items) emit(out, it.w.name, std::move(it.all_q));
    return 0;
}

// group stage: the MoE output D = sum_k w_k D_k + g D_shexp over all tokens of the sample set, kept on the device; the
// members (the shared expert first, then the experts) are optimised in turn against the rest of the group. The rows (the
// output channels) of the group do not interact at all, every one has its own D, sigma and objective, so the rows are cut
// into shards that run independently, one thread, stream and piece of the group each, two per device: the same arithmetic
// as one pass over all rows, the devices and the tails of the slow rows keep each other busy
static int run_group_stage(const std::string & L, const optiq_stage & st, const std::vector<int> & devs, optiq_dumps & D, sink & out) {
    const auto t_enter = std::chrono::steady_clock::now();
    wtensor wd, ws;
    const std::string name_sh = st.weights.size() > 1 ? L + st.weights[1] + ".weight" : "";
    if (!wanted(L + st.weights[0] + ".weight")) {                // the routed experts are left to the vanilla quantizer
        return !name_sh.empty() && wanted(name_sh) ? run_plain_stage({ st.weights[1] }, L, devs, D, out) : 0;
    }
    auto pwd = take_tensor(L + st.weights[0] + ".weight");
    if (!pwd) {                                                  // a layer without routed experts
        if (must_have(L + st.weights[0] + ".weight")) { fprintf(stderr, "%s%s.weight is in the model but not in the weight files (--ol-model lists every shard)\n", L.c_str(), st.weights[0].c_str()); return 1; }
        return name_sh.empty() ? 0 : run_plain_stage({ st.weights[1] }, L, devs, D, out);
    }
    std::shared_ptr<prepared> pws = name_sh.empty() || !wanted(name_sh) ? nullptr : take_tensor(name_sh);
    if (!name_sh.empty() && !pws && must_have(name_sh)) { fprintf(stderr, "%s is in the model but not in the weight files (--ol-model lists every shard)\n", name_sh.c_str()); return 1; }
    // the shared expert joins the group when it writes to the same space as the routed experts (not with a latent MoE,
    // where the routed experts work in a narrower space and a projection brings them back); otherwise it has its own stage
    const bool has_sh = pws && pws->w.ne1 == pwd->w.ne1;
    if (pws && !has_sh) {
        put_tensor(name_sh, pws);
        pws = nullptr;
    }
    wd = std::move(pwd->w);
    if (has_sh) ws = std::move(pws->w);
    auto dd = get_dump(D, wd.name), ds = has_sh ? get_dump(D, ws.name) : nullptr;
    auto dw = get_dump(D, "moe_weights"), dg = has_sh ? get_dump(D, "shexp_gate") : nullptr;
    if (!dd || !dw || (has_sh && !ds)) { fprintf(stderr, "missing group dumps\n"); return 1; }
    pad_dump(*dd, wd.ne0);
    if (has_sh) pad_dump(*ds, ws.ne0);
    if (has_sh && !dg) {                                         // an ungated shared expert: factor 1
        dg = std::make_shared<optiq_dump>();
        dg->C = 1;
        dg->X.assign(ds->X.size() / ds->C, 1.0f);
    }
    const int n = (int) wd.ne0;
    const int64_t R = wd.ne1;                    // output channels
    const int64_t E = wd.ne2, NU = dd->nu;
    const int64_t M = E + (has_sh ? 1 : 0);                            // members: the routed experts, then the shared expert
    const int64_t TA = (int64_t) dw->X.size() / NU;                    // all tokens
    if ((int64_t) dd->X.size() / n != TA * NU || (has_sh && (int64_t) dg->X.size() != TA)) {
        fprintf(stderr, "group dump sizes do not match: rows %lld tokens %lld weights %lld gate %lld\n", (long long) (dd->X.size() / n),
                (long long) TA, (long long) dw->X.size(), (long long) (dg ? dg->X.size() : 0));
        return 1;
    }
    if (getenv("OPTIQ_VERBOSE")) {
        auto nf = [](const auto & v) { int64_t c = 0; for (float x : v) c += !std::isfinite(x); return c; };
        for (size_t i = 0; i < dd->X.size(); ++i) if (!std::isfinite(dd->X[i])) {
            const int64_t row = (int64_t) (i / n), tk = row / NU;
            fprintf(stderr, "group non-finite at token %lld slot %lld channel %lld value %g expert %d router weight %g; row max |x| of the same token slots:", (long long) tk, (long long) (row % NU), (long long) (i % n), (double) dd->X[i], (int) dd->ids[row], (double) dw->X[row]);
            for (int64_t k = 0; k < NU; ++k) { float mx = 0; for (int l = 0; l < n; ++l) { float v = dd->X[(tk * NU + k) * n + l]; if (std::isfinite(v)) mx = std::max(mx, std::fabs(v)); } fprintf(stderr, " %g", (double) mx); }
            fprintf(stderr, "\n");
        }
        fprintf(stderr, "group non-finite: expert inputs %lld, router weights %lld, shexp gate %lld, shexp inputs %lld\n",
                (long long) nf(dd->X), (long long) nf(dw->X), (long long) (dg ? nf(dg->X) : 0), (long long) (ds ? nf(ds->X) : 0));
    }
    // members: expert e over its (token, slot) rows with c = router weight; the shared expert over all tokens with c = gate
    std::vector<std::vector<int64_t>> erows(E);           // row index into dd->X (token * NU + slot)
    std::vector<std::vector<int64_t>> first_rows(M);     // local positions in each member's gathered inputs, shared by all output shards
    for (int64_t t = 0; t < TA; ++t) {
        const bool first = g_seq_len > 0 && t % g_seq_len == 0;
        for (int64_t k = 0; k < NU; ++k) {
            const int64_t m = dd->ids[t * NU + k];
            if (first) first_rows[m].push_back((int64_t) erows[m].size());
            erows[m].push_back(t * NU + k);
        }
        if (first && has_sh) first_rows[E].push_back(t);
    }
    auto member_x = [&](int64_t m) { return m < E ? wd.data.data() + (size_t) m * R * n : ws.data.data(); };
    // The pull to the vanilla output: the same MoE output made by the bf16 experts from the inputs of the vanilla stream, with the routing the
    // vanilla model made there. The group starts as minus that output; what the quantized members put on a token is added to it, so the group
    // holds D = quantized - vanilla, and every member is searched, in the sweeps as before, against a rest that includes the constant
    const std::shared_ptr<optiq_dump> rdd = ref_dump(wd.name, wd.ne0), rdw = ref_find("moe_weights");
    const std::shared_ptr<optiq_dump> rds = has_sh ? ref_dump(ws.name, ws.ne0) : nullptr, rdg = has_sh ? ref_find("shexp_gate") : nullptr;
    const bool ref_ok = rdd && rdw && rdd->nu == NU && rdd->C == wd.ne0 && (int64_t) rdw->X.size() == TA * NU && rdd->Xh.size() == (size_t) (TA * NU) * n &&
                        (!has_sh || (rds && rds->C == ws.ne0 && rds->Xh.size() == (size_t) TA * ws.ne0 && (!rdg || (int64_t) rdg->X.size() == TA)));
    if (g_ref && !ref_ok) fprintf(stderr, "%s: the vanilla reference of the group does not match the dumps: the group is fitted without the pull\n", wd.name.c_str());
    std::vector<std::vector<int64_t>> erows_v;            // the vanilla routing: row index into rdd (token * NU + slot)
    if (ref_ok) {
        erows_v.resize(E);
        for (int64_t t = 0; t < TA; ++t) for (int64_t k = 0; k < NU; ++k) erows_v[rdd->ids[t * NU + k]].push_back(t * NU + k);
    }

    // The group closes the feed-forward block: it writes into the stream, which already is some distance from the vanilla one after the attention
    // block; that distance is part of what the output of the group is pulled to take back (null: the graph did not give it)
    const std::shared_ptr<const optiq_buffer<uint16_t>> drift = ref_ok ? writer_units(drift_mid(D, R, TA), D, wd.name) : nullptr;
    if (ref_ok && !drift && g_ref) fprintf(stderr, "%s: the distance of the stream after the attention block is not known: the group is pulled to the vanilla output only\n", wd.name.c_str());

    // Rows of the group are split over the devices. Every shard keeps its error group (rows x tokens floats) resident while the
    // members go through it, so a member's input rows cross the PCIe bus once per device and pass. With one shard per device
    // that is 4 uploads of a member (Y, D, two sweeps); many small shards uploaded it 4 times each. When the devices cannot
    // hold their share, the rows are cut into more shards (a multiple of the number of devices) that run one after another.
    const int64_t nd = (int64_t) devs.size();
    std::vector<int64_t> cap(nd);
    int64_t cap_sum = 0, cap_min = R;
    for (int64_t i = 0; i < nd; ++i) { cap[i] = optiq_group_row_capacity(devs[i], TA, R); cap_sum += cap[i]; cap_min = std::min(cap_min, cap[i]); }
    // OPTIQ_GROUP_WORKERS shards per device run at the same time (rows of the output do not depend on each other; one engine call
    // is a chain of small kernels that keeps a GPU about half busy, so several of them fill it). The shards are the rows cut in
    // that many parts per device
    const int workers = getenv("OPTIQ_GROUP_WORKERS") ? std::max(1, std::min(16, atoi(getenv("OPTIQ_GROUP_WORKERS")))) : 2;
    const size_t min_shards = std::max<size_t>(getenv("OPTIQ_SHARDS") ? (size_t) std::max(1, atoi(getenv("OPTIQ_SHARDS"))) : 1,
                                               (size_t) std::min<int64_t>(R, (int64_t) nd * workers));
    int64_t S;
    std::vector<int64_t> bound;                       // the rows of shard si are bound[si] .. bound[si + 1]
    if (cap_min >= (R + nd - 1) / nd && min_shards <= (size_t) nd) {
        S = nd;
        for (int64_t i = 0; i <= nd; ++i) bound.push_back(R * i / nd);
    } else if (cap_sum >= R && cap_min >= 1 && min_shards <= (size_t) nd) {   // unequal devices: rows in proportion to what fits
        S = nd;
        std::vector<int64_t> rows(nd);
        int64_t given = 0;
        for (int64_t i = 0; i < nd; ++i) { rows[i] = std::min(cap[i], R * cap[i] / cap_sum); given += rows[i]; }
        for (int64_t i = 0; given < R; i = (i + 1) % nd) if (rows[i] < cap[i]) { ++rows[i]; ++given; }
        bound.push_back(0);
        for (int64_t i = 0; i < nd; ++i) bound.push_back(bound.back() + rows[i]);
    } else {
        if (cap_min < 1) { fprintf(stderr, "no workspace for one MoE output row\n"); return 1; }
        const int64_t requested = std::max<int64_t>((R + cap_min - 1) / cap_min, (int64_t) min_shards);
        S = std::min<int64_t>(R, ((requested + nd - 1) / nd) * nd);
        for (int64_t i = 0; i <= S; ++i) bound.push_back(R * i / S);
    }
    const std::string group_scope = "L" + L.substr(4, L.size() - 5) + "/MoE";
    optiq_log::write(stderr, group_scope, optiq_log::tone::label,
        "%lld routed experts + %d shared | %lld output-row shards | %lld GPUs | build 2 passes + search 2 sweeps",
        (long long) E, has_sh ? 1 : 0, (long long) S, (long long) nd);
    struct sweep_stat { double k2 = 0, dmax = 0, secs = 0; int64_t brk = 0, sb = 0, eb = 0; };
    std::vector<std::vector<std::vector<uint8_t>>> qshard(S, std::vector<std::vector<uint8_t>>(M));
    std::vector<std::array<sweep_stat, 2>> stat(S);
    std::atomic<bool> failed{false};
    const auto t_all = std::chrono::steady_clock::now();
    const double t_load = std::chrono::duration<double>(t_all - t_enter).count();
    // Every expert is visited once per shard in each of four phases. These are
    // work visits, not neurons or distinct experts; build/search costs differ.
    std::array<std::atomic<int64_t>, 4> phase_done;
    for (auto & phase : phase_done) phase.store(0);
    optiq_progress group_progress(group_scope, S * M * 4, true, "", 0, [&] {
        const char * names[] = {ref_ok ? "reference" : "signal", "starts", "search 1/2", "search 2/2"};
        std::string text;
        for (int i = 0; i < 4; ++i) {
            char percent[32];
            std::snprintf(percent, sizeof(percent), " %.0f%%", 100.0 * double(phase_done[i].load()) / double(S * M));
            if (i) text += " | ";
            text += names[i]; text += percent;
        }
        return text;
    });
    auto visit_done = [&](int phase) { ++phase_done[phase]; group_progress.advance(); };

    auto shard = [&](int64_t si) {
        const int device = devs[si % devs.size()];
        const int64_t r0 = bound[si], r1 = bound[si + 1], Rs = r1 - r0;
        auto & qcur = qshard[si];
        // the members differ in the width of their inputs (the routed experts and the shared expert have their own hidden widths)
        auto nm = [&](int64_t m) { return m < E ? (int) wd.ne0 : (int) ws.ne0; };
        auto qm = [&](int64_t m) { return m < E ? pwd->qt : pws->qt; };                    // and the type of its quantization
        auto xs = [&](int64_t m) { return member_x(m) + (size_t) r0 * nm(m); };        // the rows of this shard
        // what a member needs on the host; built by a task that runs while the device works on the member before
        struct memb {
            optiq_owned_array<float> Aown;      // short-lived gather target: plain memory, never a scratch file
            std::vector<float> c, err;
            std::vector<int32_t> tok;
            const float * A = nullptr;
            int64_t T = 0;
            optiq_mem::gate hold;                 // the memory of Aown, from the issue of the member to its use
        };
        auto member_bytes = [&](int64_t m) -> size_t { return m < E ? erows[m].size() * (size_t) nm(m) * sizeof(float) : 0; };
        // the vanilla member: its rows come from the bf16 dump as floats, the shared expert too (it has all the tokens)
        auto member_bytes_v = [&](int64_t m) -> size_t { return m < E ? erows_v[m].size() * (size_t) nm(m) * sizeof(float) : (size_t) TA * nm(m) * sizeof(float); };
        auto make_memb = [&](int64_t m, bool init, bool vanilla = false) {
            const int n = nm(m);
            memb mb;
            if (vanilla) {
                // the member on the vanilla stream: the inputs of the bf16 expert there, the router weights of the vanilla routing
                const uint16_t * src = m < E ? rdd->Xh.data() : rds->Xh.data();
                if (m < E) {
                    const auto & rows = erows_v[m];
                    mb.T = (int64_t) rows.size();
                    mb.c.resize(mb.T); mb.tok.resize(mb.T);
                    if (mb.T) mb.Aown = optiq_owned_array<float>((size_t) mb.T * n);
                    float * dst = mb.T ? mb.Aown.data() : nullptr;
                    par_for(mb.T, [&](int64_t b, int64_t e) {
                        for (int64_t i = b; i < e; ++i) {
                            const uint16_t * s = src + (size_t) rows[i] * n;
                            float * d = dst + (size_t) i * n;
                            // Routes may differ (or be reordered): only compare
                            // the same expert on the same output token.
                            const int64_t token = rows[i] / NU;
                            const float * actual = nullptr;
                            for (int64_t slot = 0; slot < NU; ++slot) {
                                const int64_t row = token * NU + slot;
                                if (dd->ids[row] == m) { actual = static_cast<const optiq_dump &>(*dd).X.data() + size_t(row) * n; break; }
                            }
                            for (int l = 0; l < n; ++l) d[l] = actual
                                ? optiq_reference::within_reference_precision(actual[l], s[l]) : bf16_to_float(s[l]);
                            mb.c[i] = rdw->X[rows[i]];
                            mb.tok[i] = (int32_t) (rows[i] / NU);
                        }
                    }, 256);
                } else {
                    mb.T = TA;
                    mb.Aown = optiq_owned_array<float>((size_t) TA * n);
                    float * dst = mb.Aown.data();
                    par_for(TA, [&](int64_t b, int64_t e) {
                        for (int64_t t = b; t < e; ++t) {
                            const uint16_t * s = src + (size_t) t * n;
                            float * d = dst + (size_t) t * n;
                            const float * actual = static_cast<const optiq_dump &>(*ds).X.data() + size_t(t) * n;
                            for (int l = 0; l < n; ++l)
                                d[l] = optiq_reference::within_reference_precision(actual[l], s[l]);
                        }
                    }, 256);
                    if (rdg) mb.c.assign(rdg->X.begin(), rdg->X.end()); else mb.c.assign((size_t) TA, 1.0f);
                    mb.tok.resize(TA);
                    for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
                }
                mb.A = mb.T ? mb.Aown.data() : nullptr;
                return mb;
            }
            if (m < E) {
                const auto & rows = erows[m];
                mb.T = (int64_t) rows.size();
                mb.Aown = optiq_owned_array<float>((size_t) mb.T * n);
                mb.c.resize(mb.T); mb.tok.resize(mb.T);
                // the rows of one expert are scattered over the whole dump: gather them on all cores
                const optiq_buffer<float> & rows_x = dd->X, & weights_x = dw->X;
                const float * src = rows_x.data();
                float * dst = mb.Aown.data();
                par_for(mb.T, [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        memcpy(dst + (size_t) i * n, src + (size_t) rows[i] * n, (size_t) n * 4);
                        mb.c[i] = weights_x[rows[i]];
                        mb.tok[i] = (int32_t) (rows[i] / NU);
                    }
                }, 1024);
                mb.A = mb.Aown.data();
            } else {
                mb.T = TA;
                mb.A = ds->X.data();
                mb.c.assign(dg->X.begin(), dg->X.end());
                mb.tok.resize(TA);
                for (int64_t t = 0; t < TA; ++t) mb.tok[t] = (int32_t) t;
            }
            if (mb.T == 0) {
                if (qcur[m].empty()) quantize_rows(xs(m), Rs, n, nullptr, qcur[m], qm(m));
                return mb;
            }
            if (init) {
                // start of the member: the imatrix path with E a^2 of its inputs, and its error
                const std::vector<float> m2 = diag_m2(mb.A, mb.T, n);
                quantize_rows(xs(m), Rs, n, m2.data(), qcur[m], qm(m));
                std::vector<float> xq;
                dequant(qcur[m].data(), Rs, n, xq, qm(m));
                mb.err.resize((size_t) Rs * n);
                const float * x = xs(m);
                // what the member adds to the group: its error; with the pull to the vanilla output, the whole start (the bf16 part of it is the
                // output of the member on its own input, which the vanilla output is compared with)
                par_for((int64_t) mb.err.size(), [&](int64_t b, int64_t e) { for (int64_t i = b; i < e; ++i) mb.err[i] = ref_ok ? xq[i] : xq[i] - x[i]; }, 1 << 16);
            }
            return mb;
        };

        // members gathered ahead of the device. The sweeps used to look one member ahead and spent their time waiting for
        // a single-threaded gather: the engine itself was idle for most of the stage
        const size_t kAhead = getenv("OPTIQ_AHEAD") ? (size_t) std::max(1, atoi(getenv("OPTIQ_AHEAD"))) : 4;
        // two passes over the members, one error group alive at a time: the bf16 output of the group (only for the row sizes
        // t_r) and then the error of the start. Both groups at once would not fit next to the model for the rows of a device
        // With the pull to the vanilla output the group of the first pass (minus the vanilla output) is the one the second pass adds the
        // quantized members to: one group, as before, not two
        std::unique_ptr<optiq_group, decltype(&optiq_group_free)> gD_owner(nullptr, optiq_group_free), vanilla_group(nullptr, optiq_group_free);
        std::vector<float> tsig(Rs);
        for (int pass = 0; pass < 2 && !failed; ++pass) {
            std::unique_ptr<optiq_group, decltype(&optiq_group_free)> own(ref_ok && pass == 1 ? vanilla_group.release() : optiq_group_create(device, Rs, TA), optiq_group_free);
            if (!own) { fprintf(stderr, "no memory for the output group (%lld x %lld)\n", (long long) Rs, (long long) TA); failed = true; return; }
            std::deque<std::future<memb>> ahead;
            int64_t issued = 0;
            const bool init = pass == 1;
            const bool vanilla = ref_ok && pass == 0;           // the members of the first pass are the vanilla ones
            auto fill = [&]() {
                while (ahead.size() < kAhead && issued < M) {
                    optiq_mem::gate g(vanilla ? member_bytes_v(issued) : member_bytes(issued), "MoE member", ahead.empty());
                    if (!g.ok()) break;               // not enough memory for one more ahead: the device gets on with what it has
                    const int64_t m = issued++;
                    ahead.push_back(std::async(std::launch::async, [&make_memb, m, init, vanilla, g = std::move(g)]() mutable {
                        memb mb = make_memb(m, init, vanilla);
                        mb.hold = std::move(g);
                        return mb;
                    }));
                }
            };
            fill();
            for (int64_t m = 0; m < M && !failed; ++m) {
                if (optiq_mem::exhausted().load()) { fprintf(stderr, "stopping: the memory is exhausted\n"); failed = true; break; }
                memb mb = ahead.front().get();
                ahead.pop_front();
                fill();
                if (mb.T == 0) { visit_done(pass); continue; }
                const int n = nm(m);
                const auto & first = first_rows[m];
                const int rc = init && ref_ok && !first.empty()
                    ? optiq_group_add_start(own.get(), mb.A, mb.T, n, mb.err.data(), Rs, mb.c.data(), mb.tok.data(), xs(m), first.data(), (int64_t) first.size())
                    : optiq_group_add(own.get(), mb.A, mb.T, n, init ? mb.err.data() : xs(m), Rs, mb.c.data(), mb.tok.data(), vanilla ? -1.0f : 1.0f);
                if (rc) { failed = true; break; }
                visit_done(pass);
            }
            if (failed) return;
            if (!init) {
                std::vector<double> s2(Rs), mx(Rs);
                if (optiq_group_row_stats(own.get(), s2.data(), mx.data())) { failed = true; return; }
                for (int64_t r = 0; r < Rs; ++r) tsig[r] = (float) sqrt(s2[r] / (double) TA);
                if (ref_ok) {
                    // tsig includes every vanilla token. BOS then starts at zero: only quantization error is fitted there.
                    if (g_seq_len > 0 && optiq_group_clear_first(own.get(), g_seq_len)) { failed = true; return; }
                    if (drift && optiq_group_add_drift(own.get(), drift->data(), R, r0, g_seq_len)) { failed = true; return; }
                    vanilla_group = std::move(own);
                }
            } else {
                gD_owner = std::move(own);
            }
        }
        if (failed) return;
        optiq_group * gD = gD_owner.get();
        for (int sweep = 0; sweep < 2 && !failed; ++sweep) {
            optiq_report tot{};
            double secs_tot = 0;
            std::deque<std::future<memb>> sweep_ahead;
            int64_t sweep_issued = M - 1;
            auto sweep_fill = [&]() {
                while (sweep_ahead.size() < kAhead && sweep_issued >= 0) {
                    optiq_mem::gate g(member_bytes(sweep_issued), "MoE member", sweep_ahead.empty());
                    if (!g.ok()) break;
                    const int64_t m = sweep_issued--;
                    sweep_ahead.push_back(std::async(std::launch::async, [&make_memb, m, g = std::move(g)]() mutable {
                        memb mb = make_memb(m, false);
                        mb.hold = std::move(g);
                        return mb;
                    }));
                }
            };
            sweep_fill();
            for (int64_t m = M - 1; m >= 0 && !failed; --m) {              // the shared expert first, then the experts
                if (optiq_mem::exhausted().load()) { fprintf(stderr, "stopping: the memory is exhausted\n"); failed = true; break; }
                memb mb = sweep_ahead.front().get();
                sweep_ahead.pop_front();
                sweep_fill();
                if (mb.T == 0) { visit_done(2 + sweep); continue; }
                const int n = nm(m);
                const size_t rb = ggml_row_size((ggml_type) qm(m), n);
                const uint8_t * plain = (m < E ? pwd->plain.data() + (size_t) m * R * rb : pws->plain.data()) + (size_t) r0 * rb;
                const void * starts[2] = { qcur[m].data(), plain };
                optiq_slice sl{};
                sl.group = gD; sl.tok = mb.tok.data();
                sl.x = xs(m); sl.nrow = Rs; sl.n = n; sl.A = mb.A; sl.T = mb.T; sl.c = mb.c.data(); sl.t = tsig.data();
                sl.starts = starts; sl.n_starts = is_iquant(qm(m)) ? 1 : 2; sl.device = device; sl.type = oq_type_of(qm(m));
                result res;
                res.blocks.resize(ggml_row_size((ggml_type) qm(m), n) * Rs);
                auto t0 = std::chrono::steady_clock::now();
                if (optiq_engine_run(&sl, res.blocks.data(), &res.rep)) { fprintf(stderr, "engine failed on member %lld\n", (long long) m); failed = true; break; }
                visit_done(2 + sweep);
                secs_tot += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                tot.start_broken += res.rep.start_broken; tot.end_broken += res.rep.end_broken;
                qcur[m] = std::move(res.blocks);
            }
            if (failed) break;
            // the group after the sweep: kappa2 and broken rows of the MoE output
            std::vector<double> s2(Rs), mx(Rs);
            if (optiq_group_row_stats(gD, s2.data(), mx.data())) { failed = true; break; }
            sweep_stat & st = stat[si][sweep];
            for (int64_t r = 0; r < Rs; ++r) {
                st.k2 += s2[r] / (double) TA;
                st.brk += mx[r] > tsig[r];
                st.dmax = std::max(st.dmax, mx[r] / tsig[r]);
            }
            st.sb = tot.start_broken; st.eb = tot.end_broken; st.secs = secs_tot;
        }
        gD_owner.reset();
        optiq_engine_release();
    };
    // S is a multiple of the number of devices; thread j takes the shards j, j + T, ... of its device (T threads: the devices
    // times the workers)
    const int64_t nthreads = std::min<int64_t>(S, nd * workers);
    optiq_engine_set_device_workers((int) std::max<int64_t>(1, nthreads / nd));
    std::vector<std::thread> th;
    for (int64_t j = 0; j < nthreads; ++j) th.emplace_back([&, j] {
        try {
            for (int64_t si = j; si < S && !failed; si += nthreads) shard(si);
        } catch (const std::exception & e) {
            fprintf(stderr, "group worker: %s\n", e.what()); failed = true;
        } catch (...) { fprintf(stderr, "group worker failed\n"); failed = true; }
        optiq_engine_release();
    });
    for (auto & t : th) t.join();
    optiq_engine_set_device_workers(1);
    if (failed) return 1;
    group_progress.finish();
    for (int sweep = 0; sweep < 2; ++sweep) {
        double k2 = 0, dmax = 0, secs = 0;
        int64_t brk = 0, sb = 0, eb = 0;
        for (int64_t si = 0; si < S; ++si) {
            const sweep_stat & st = stat[si][sweep];
            k2 += st.k2; brk += st.brk; sb += st.sb; eb += st.eb; dmax = std::max(dmax, st.dmax); secs = std::max(secs, st.secs);
        }
        optiq_log::write(stdout, group_scope, optiq_log::tone::complete,
            "search %d/2 | output rows %lld | broken %lld | kappa2 %.4e | max|D|/t %.3f | expert-row checks broken %lld -> %lld | %.1fs",
            sweep + 1, (long long) R, (long long) brk, k2 / R, dmax, (long long) sb, (long long) eb, secs);
    }
    optiq_log::write(stdout, group_scope, optiq_log::tone::complete, "done | load %.1fs | build + search %.1fs", t_load,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());
    // the rows of a member: the shards one after the other
    std::vector<uint8_t> all_q;
    for (int64_t m = 0; m < E; ++m) for (int64_t si = 0; si < S; ++si) all_q.insert(all_q.end(), qshard[si][m].begin(), qshard[si][m].end());
    emit(out, wd.name, std::move(all_q));
    if (has_sh) {
        std::vector<uint8_t> sh;
        for (int64_t si = 0; si < S; ++si) sh.insert(sh.end(), qshard[si][E].begin(), qshard[si][E].end());
        emit(out, ws.name, std::move(sh));
    } else if (!name_sh.empty()) {
        if (run_plain_stage({ st.weights[1] }, L, devs, D, out)) return 1;
    }
    return 0;
}

void optiq_prefetch_layer(int layer, int qtype) {
    g_qtype = qtype;
    ggml_quantize_init((ggml_type) g_qtype);
    const std::string L = "blk." + std::to_string(layer) + ".";
    std::vector<std::pair<std::string, std::promise<std::shared_ptr<prepared>>>> jobs;
    {
        std::lock_guard<std::mutex> lk(g_prep_mu);
        for (const optiq_stage & st : g_arch->stages) {
            for (const std::string & b : st.weights) {
                const std::string name = L + b + ".weight";
                if (g_prep.count(name) || !wanted(name)) continue;
                jobs.emplace_back(name, std::promise<std::shared_ptr<prepared>>());
                g_prep[name] = jobs.back().second.get_future().share();
            }
        }
    }
    {   // the threads of the earlier layers are done: join them (a finished thread keeps its stack and its allocator arena until then)
        std::lock_guard<std::mutex> lk(g_prep_mu);
        for (auto it = g_prep_threads.begin(); it != g_prep_threads.end();) {
            if (it->wait_for(std::chrono::seconds(0)) == std::future_status::ready) it = g_prep_threads.erase(it); else ++it;
        }
    }
    g_prep_threads.push_back(std::async(std::launch::async, [jobs = std::move(jobs)]() mutable {
        for (auto & j : jobs) {
            try { j.second.set_value(prepare_tensor(j.first)); } catch (...) { j.second.set_value(nullptr); }
        }
    }));
}

int optiq_run_stage(int layer, int stage, int device, optiq_dumps & dumps, std::map<std::string, std::vector<uint8_t>> * qout,
                    const std::string & out_dir, int qtype, const optiq_dumps * ref) {
    g_qtype = qtype;
    ggml_quantize_init((ggml_type) g_qtype);
    const std::string L = "blk." + std::to_string(layer) + ".";
    if (!g_arch || stage < 1 || stage > (int) g_arch->stages.size()) { fprintf(stderr, "bad stage %d\n", stage); return 1; }
    const optiq_stage & st = g_arch->stages[stage - 1];
    const std::vector<int> devs = devices_for(device);
    sink out;
    out.mem = qout;
    out.dir = out_dir;
    g_ref = ref;
    const int rc = st.group ? run_group_stage(L, st, devs, dumps, out) : run_plain_stage(st.weights, L, devs, dumps, out);
    g_ref = nullptr;
    optiq_engine_trim();                    // the pools keep what the stage allocated (the sizes differ from stage to stage): give it back
    return rc;
}

#ifndef OPTIQ_STAGE_NO_MAIN
static int main_impl(int argc, char ** argv) {
    optiq_mem::init();
    int layer = 0, stage = 0, device = -1;
    std::string dump, out, baseline, imat_path, qtype = "q4_K";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model") g_models.push_back(argv[++i]);
        else if (a == "--layer") layer = atoi(argv[++i]);
        else if (a == "--dump") dump = argv[++i];
        else if (a == "--out") out = argv[++i];
        else if (a == "--stage") stage = atoi(argv[++i]);
        else if (a == "--baseline") baseline = argv[++i];
        else if (a == "--imatrix") imat_path = argv[++i];
        else if (a == "--device") device = atoi(argv[++i]);
        else if (a == "--qtype") qtype = argv[++i];
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    {
        const std::map<std::string, int> types = { {"q2_K", GGML_TYPE_Q2_K}, {"q3_K", GGML_TYPE_Q3_K}, {"q4_K", GGML_TYPE_Q4_K},
                                                    {"q5_K", GGML_TYPE_Q5_K}, {"q6_K", GGML_TYPE_Q6_K} };
        auto it = types.find(qtype);
        if (it == types.end()) { fprintf(stderr, "unknown --qtype %s (q2_K q3_K q4_K q5_K q6_K)\n", qtype.c_str()); return 1; }
        g_qtype = it->second;
    }
    ggml_quantize_init((ggml_type) g_qtype);
    const std::string L = "blk." + std::to_string(layer) + ".";
    g_arch = optiq_arch_of_file(g_models.empty() ? "" : g_models[0]);
    if (!g_arch) { fprintf(stderr, "the architecture of the model is not known to OptiQ (tools/optiq/arch)\n"); return 1; }
    std::vector<std::string> all;
    for (const optiq_stage & st : g_arch->stages) all.insert(all.end(), st.weights.begin(), st.weights.end());

    if (!baseline.empty()) {
        common_imatrix imx;
        if (baseline == "imat" && !common_imatrix_load(imat_path, imx)) { fprintf(stderr, "cannot load %s\n", imat_path.c_str()); return 1; }
        for (const std::string & base : all) {
            wtensor w;
            if (!load_weight(L + base + ".weight", w)) continue;                  // the layer does not have it
            std::vector<uint8_t> q, all_q;
            for (int64_t e = 0; e < w.ne2; ++e) {
                const float * im = nullptr;
                std::vector<float> iv;
                if (baseline == "imat") {
                    auto it = imx.entries.find(w.name);
                    if (it != imx.entries.end() && (int64_t) it->second.sums.size() == w.ne0 * w.ne2) {
                        const auto & en = it->second;
                        iv.resize(w.ne0);
                        const float cnt = en.counts.size() > (size_t) e ? (float) en.counts[e] : (float) en.counts[0];
                        for (int64_t l = 0; l < w.ne0; ++l) iv[l] = cnt > 0 ? en.sums[e * w.ne0 + l] / cnt : 1.0f;
                        im = iv.data();
                    }
                }
                quantize_rows(w.data.data() + (size_t) e * w.ne1 * w.ne0, w.ne1, w.ne0, im, q, g_qtype);
                all_q.insert(all_q.end(), q.begin(), q.end());
            }
            write_file(out + "/" + w.name + ".q", all_q.data(), all_q.size());
            printf("%-34s %s %lld x %lld x %lld\n", w.name.c_str(), baseline.c_str(), (long long) w.ne2, (long long) w.ne1, (long long) w.ne0);
        }
        return 0;
    }

    optiq_dumps D;
    D.dir = dump;
    return optiq_run_stage(layer, stage, device, D, nullptr, out, g_qtype);
}
int main(int argc, char ** argv) {
    try { return main_impl(argc, argv); }
    catch (const std::exception & e) { fprintf(stderr, "optiq-stage: %s\n", e.what()); return 1; }
    catch (...) { fprintf(stderr, "optiq-stage: unknown failure\n"); return 1; }
}
#endif
