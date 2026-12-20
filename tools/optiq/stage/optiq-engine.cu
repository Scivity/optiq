// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// OptiQ GPU search for K-quants, legacy blocks and IQ codebooks on real inputs.
//
// For a row x with error e the output error on token t is D_t = c_t (A_t . e) + R_t, where A are the real inputs of the
// slice, c_t a per token factor (router weight, shared expert gate, else 1) and R_t the error the other members of an
// output group put on the same output (other experts, the shared expert). Per row:
//   primary  : J estimates ln P(|D| > t_r) from the empirical cumulant function K(s) = ln mean_t exp(s D_t) over all
//              tokens of the output (two saddle points), t_r = RMS of the reference output (no mean subtraction);
//              J = -inf when no token gets an error as large as the output itself
//   secondary: kappa2 = mean_t D_t^2 (the exact second moment over the tokens, full Gram matrix)
// Rows with J = -inf minimise kappa2 under the constraint that they stay at J = -inf; rows with broken tokens minimise
// J first. Dense reference pull is added only to kappa2; J still sees local error, with the bound RMS(c W Av).
// Group D includes reference/routing/residual corrections when supplied. Moves respect the selected format's codes,
// multipliers, fp16 scales and optional min; grid IQ moves whole codebook units. kappa2 uses g = G e + v kept up
// to date (O(n) per accepted move); J moves use the tilted moments of the exact token distribution and every pass is
// verified on the exact D (GEMM), rows that broke or got worse are reverted.
//
// The output group lives on the device. Of the TA tokens of the output only the T tokens of the slice change while a
// slice is searched; what the other members put on the remaining tokens is constant, so for every row its largest
// values and its sum of squares are taken once, the objective of a candidate reads only the T slice tokens, and the
// full token set is read only by the rows whose error reaches the size of the output (the saddle point sums).
//
// Host side: device memory comes from the stream ordered pool (no synchronisation on free), every host thread has its
// own default stream, cuBLAS handle and cached device state, so worker threads can drive several slices (and GPUs)
// at the same time.
#include "optiq-engine.h"
#include "optiq-fmt.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include <memory>
#include <functional>
#include "optiq-cuda-memory.cuh"
#include "optiq-progress.h"

// Set by a call that failed for want of device memory (the retry in optiq_engine_run looks at it), and the share of the workspace
// that a retry is allowed to take.
static thread_local bool   oq_oom = false;
static thread_local double oq_vram_scale = 1.0;
static thread_local bool   oq_group_touched = false;   // a member of an output group has put its error into the group: it is not repeated
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { if (e_ == cudaErrorMemoryAllocation) oq_oom = true; fprintf(stderr, "optiq-engine %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return -1; } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { if (s_ == CUBLAS_STATUS_ALLOC_FAILED) oq_oom = true; fprintf(stderr, "optiq-engine %s:%d cublas %d\n", __FILE__, __LINE__, (int) s_); return -1; } } while (0)
#define DA(p, bytes) CK(dalloc(&(p), (size_t) (bytes)))

static const int QKMAX = 256;                 // the largest block of one fp16 scale; QK of a format is F.qk (256, or 32 for the legacy types)

struct optiq_group {
    int      device;
    int64_t  R, TA;
    float *  D;
};

// ---------------------------------------------------------------- device memory and cuBLAS

static void pool_setup(int device) {
    static std::mutex mu;
    static bool done[16];
    std::lock_guard<std::mutex> lk(mu);
    if (device < 0 || device >= 16 || done[device]) return;
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) {
        // what the pool keeps after a free. Unbounded, it held the high-water mark of the biggest call (and the cached A of
        // every size seen) until the end of the stage, away from the group buffers and the model; the driver gives back
        // what is above this at the next synchronization
        const uint64_t thr = oq_env_mb("OPTIQ_POOL_KEEP_MB", size_t(1) << 30);
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, (void *) &thr);
    }
    done[device] = true;
}

template <class T>
static cudaError_t dalloc(T ** p, size_t bytes) {
    if (oq_current_allocations) {
        const auto & scope = *oq_current_allocations;
        if (scope.external > scope.limit || scope.allocated > scope.limit - scope.external ||
            bytes > scope.limit - scope.external - scope.allocated) {
            fprintf(stderr, "optiq-engine: workspace budget exceeded (request %zu MiB, live %zu MiB, external %zu MiB, limit %zu MiB)\n",
                    bytes >> 20, (scope.allocated + scope.external) >> 20, scope.external >> 20, scope.limit >> 20);
            if (getenv("OPTIQ_DEBUG_ALLOC")) for (const auto & e : scope.live) fprintf(stderr, "   live %zu MiB\n", e.bytes >> 20);
            return cudaErrorMemoryAllocation;
        }
    }
    const auto e = cudaMallocAsync((void **) p, bytes ? bytes : 1, cudaStreamPerThread);
    if (getenv("OPTIQ_DEBUG_ALLOC") && bytes >= (size_t(16) << 20)) fprintf(stderr, "optiq-engine: alloc %zu MiB\n", bytes >> 20);
    if (e == cudaSuccess && oq_current_allocations) {
        int dev = 0; cudaGetDevice(&dev);
        try { oq_current_allocations->live.push_back({ *p, dev, bytes }); oq_current_allocations->allocated += bytes; }
        catch (...) { cudaFreeAsync(*p, cudaStreamPerThread); *p = nullptr; return cudaErrorMemoryAllocation; }
    }
    return e;
}

static void dfree(void * p) {
    if (p && cudaFreeAsync(p, cudaStreamPerThread) == cudaSuccess) {
        for (auto * scope = oq_current_allocations; scope; scope = scope->previous) scope->forget(p);
    }
}

static cublasHandle_t blas() {
    struct handles {
        cublasHandle_t h[16] = {};
        ~handles() {
            int original = 0; cudaGetDevice(&original);
            for (int d = 0; d < 16; ++d) if (h[d]) { cudaSetDevice(d); cublasDestroy(h[d]); }
            cudaSetDevice(original);
        }
    };
    thread_local handles owner;
    auto & h = owner.h;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    if (!h[dev]) {
        if (cublasCreate(&h[dev]) != CUBLAS_STATUS_SUCCESS) { h[dev] = nullptr; return nullptr; }
        cublasSetStream(h[dev], cudaStreamPerThread);
        // OPTIQ_TF32=1: the fp32 GEMMs (the Gram matrix, D = E A', the pull) on the tensor cores of Ampere and later, with
        // 10-bit mantissas in the products and fp32 sums. Off by default: it changes the rows, check it on the quality tool
        static const bool tf32 = getenv("OPTIQ_TF32") && !strcmp(getenv("OPTIQ_TF32"), "1");
        if (tf32) cublasSetMathMode(h[dev], CUBLAS_TF32_TENSOR_OP_MATH);
    }
    return h[dev];
}

extern "C" void optiq_engine_trim(void) {
    int cur = 0, n = 0;
    cudaGetDevice(&cur);
    if (cudaGetDeviceCount(&n) != cudaSuccess) return;
    for (int d = 0; d < n; ++d) {
        cudaMemPool_t pool;
        if (cudaSetDevice(d) != cudaSuccess) continue;
        cudaDeviceSynchronize();
        if (cudaDeviceGetDefaultMemPool(&pool, d) == cudaSuccess) cudaMemPoolTrimTo(pool, 0);
    }
    cudaSetDevice(cur);
}

// The maximum dynamic shared memory of a kernel is a property of the function, shared by every thread that launches it: set to
// what one row needs it would be changed under the feet of another thread working on a row of another width. It is set once
// per function and device to everything the device allows after the static shared memory of the kernel; a launch asks for
// what it needs
#include <set>
template <class K>
static cudaError_t max_dyn_smem(K fn) {
    static std::mutex mu;
    static std::set<std::pair<const void *, int>> done;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    if (done.count({ (const void *) fn, dev })) return cudaSuccess;
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaError_t e = cudaFuncGetAttributes(&fa, (const void *) fn);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int) fa.sharedSizeBytes);
    if (e == cudaSuccess) done.insert({ (const void *) fn, dev });
    return e;
}

// the codebooks of the grid I-quants into the constant memory of the current device, once per device
static cudaError_t oq_upload_grids() {
    static std::mutex mu;
    static std::set<int> done;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    if (done.count(dev)) return cudaSuccess;
    std::vector<uint64_t> all(OQ_GRID_TOTAL, 0);
    const int types[5] = { OQ_IQ2_XXS, OQ_IQ2_XS, OQ_IQ2_S, OQ_IQ3_XXS, OQ_IQ3_S };
    const int sizes[5] = { 256, 512, 1024, 256, 512 };
    for (int i = 0; i < 5; ++i) memcpy(all.data() + oq_grid_off(types[i]), oq_iq_grid_host(types[i]), (size_t) sizes[i] * 8);
    cudaError_t e = cudaMemcpyToSymbol(c_oq_grid, all.data(), (size_t) OQ_GRID_TOTAL * 8);
    if (e != cudaSuccess) return e;
    // the table that gives the entry of a group of magnitudes (oq_grid_find on the device)
    std::vector<uint16_t> rev(OQ_REV_TOTAL, 0);
    for (int i = 0; i < 5; ++i) {
        const int gw = (types[i] == OQ_IQ3_XXS || types[i] == OQ_IQ3_S) ? 4 : 8;
        for (int idx = 0; idx < sizes[i]; ++idx) rev[(size_t) oq_rev_off(types[i]) + oq_rev_key(types[i], oq_iq_grid_host(types[i])[idx], gw)] = (uint16_t) (idx + 1);
    }
    e = cudaMemcpyToSymbol(d_oq_rev, rev.data(), (size_t) OQ_REV_TOTAL * 2);
    if (e == cudaSuccess) done.insert(dev);
    return e;
}

extern "C" int optiq_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

// ---------------------------------------------------------------- K-quant structure

// unpacked state of the rows: codes, multipliers, fp16 scale and min of every super-block
struct stp {
    uint8_t * q;      // [R][n]
    uint8_t * ls;     // [R][n/SB]
    uint8_t * lm;     // [R][n/SB]
    __half  * d;      // [R][n/256]
    __half  * dm;     // [R][n/256]
};

// one thread per super-block
__global__ void k_unpack(const uint8_t * B, oq_fmt F, int64_t nblk_total, stp s) {
    const int QK = F.qk;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nblk_total) return;
    oq_unpack(F.type, B + bi * F.blk_bytes, s.q + bi * QK, s.ls + bi * F.nsbb, s.lm + bi * F.nsbb,
              (uint16_t *) (s.d + bi), (uint16_t *) (s.dm + bi));
}

__global__ void k_pack(uint8_t * B, oq_fmt F, int64_t nblk_total, stp s) {
    const int QK = F.qk;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nblk_total) return;
    oq_pack(F.type, B + bi * F.blk_bytes, s.q + bi * QK, s.ls + bi * F.nsbb, s.lm + bi * F.nsbb,
            *(const uint16_t *) (s.d + bi), *(const uint16_t *) (s.dm + bi));
}

// the value of code q (the factor of d (ls - offs)): q - offq for the K and legacy types, the entry of the table for the I-quants
// with one (F.lut), and the step of the value when the code moves by dq (+-1)
// The 16 values are four registers of bytes and a lookup is a select and a shift: the index differs from thread to thread, which
// constant memory serves one thread at a time
constexpr uint32_t oq_lut_word(int i) {
    return (uint32_t) (uint8_t) oq_iq4nl_values[i] | ((uint32_t) (uint8_t) oq_iq4nl_values[i + 1] << 8) |
           ((uint32_t) (uint8_t) oq_iq4nl_values[i + 2] << 16) | ((uint32_t) (uint8_t) oq_iq4nl_values[i + 3] << 24);
}
constexpr uint32_t OQ_LUT_W0 = oq_lut_word(0), OQ_LUT_W1 = oq_lut_word(4), OQ_LUT_W2 = oq_lut_word(8), OQ_LUT_W3 = oq_lut_word(12);
__device__ __forceinline__ float oq_lut(int q) {
    const uint32_t w = (q & 8) ? ((q & 4) ? OQ_LUT_W3 : OQ_LUT_W2) : ((q & 4) ? OQ_LUT_W1 : OQ_LUT_W0);
    return (float) (int) (int8_t) ((w >> (8 * (q & 3))) & 0xFF);
}
constexpr uint32_t oq_mx_word(int i) {
    return (uint32_t) (uint8_t) oq_mxfp4_values[i] | ((uint32_t) (uint8_t) oq_mxfp4_values[i + 1] << 8) |
           ((uint32_t) (uint8_t) oq_mxfp4_values[i + 2] << 16) | ((uint32_t) (uint8_t) oq_mxfp4_values[i + 3] << 24);
}
constexpr uint32_t OQ_MX_W0 = oq_mx_word(0), OQ_MX_W1 = oq_mx_word(4), OQ_MX_W2 = oq_mx_word(8), OQ_MX_W3 = oq_mx_word(12);
__device__ __forceinline__ float oq_lut_mx(int q) {
    const uint32_t w = (q & 8) ? ((q & 4) ? OQ_MX_W3 : OQ_MX_W2) : ((q & 4) ? OQ_MX_W1 : OQ_MX_W0);
    return (float) (int) (int8_t) ((w >> (8 * (q & 3))) & 0xFF);
}
__device__ __forceinline__ float oq_table(const oq_fmt & F, int q) { return F.lut == 2 ? oq_lut_mx(q & 15) : oq_lut(q & 15); }
__device__ __forceinline__ float oq_v(const oq_fmt & F, int q) {
    if (F.grid) return ((q & 0x80) ? -1.0f : 1.0f) * (float) (q & 0x7F) * F.gscale;        // the grid types: bit 7 the sign, the rest the magnitude
    return F.lut ? oq_table(F, q) : (float) (q - F.offq);
}
__device__ __forceinline__ float oq_dv(const oq_fmt & F, int q, int dq) { return F.lut ? oq_table(F, q + dq) - oq_table(F, q) : (float) dq; }

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// The fp16 scale a line search lands on: the nearest fp16 to nv; for a power-of-two scale (MXFP4) the better of the two powers
// of two around it for the quadratic change 2 delta lin + delta^2 quad of the objective (positive: the sign is in the codes)
// END mathematical exposition.
__device__ __forceinline__ __half oq_scale_to(const oq_fmt & F, float nv, float hv, float lin, float quad) {
    if (!F.pow2) return __float2half_rn(nv);
    const float lo_min = 5.9604645e-8f, hi_max = 32768.0f;  // 2^-24 and 2^15: the powers of two fp16 has
    const float v = fminf(fmaxf(nv, lo_min), hi_max);
    const float lo = exp2f(floorf(log2f(v))), hi = fminf(2.0f * lo, hi_max);
    auto df = [&](float s) { const float d = s - hv; return 2.0f * d * lin + d * d * quad; };
    return __float2half_rn(df(hi) < df(lo) ? hi : lo);
}

__device__ __forceinline__ float recon(const oq_fmt & F, const uint8_t * q, const uint8_t * ls, const uint8_t * lm, const __half * d, const __half * dm, int l) {
    const int QK = F.qk;
    const int j = l >> F.sbs, s = l / QK;
    return __half2float(d[s]) * (float) ((int) ls[j] - F.offs) * oq_v(F, q[l]) - __half2float(dm[s]) * (float) lm[j];
}

// e = x_hat - x, optionally packed from the global rows in rowmap
__global__ void k_err(const float * X, int n, oq_fmt F, int64_t total, stp s, float * E, const int * rowmap = nullptr) {
    const int QK = F.qk;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t row = rowmap ? rowmap[i / n] : i / n;
    const int l = (int) (i % n);
    const int nsb = n >> F.sbs;
    E[i] = recon(F, s.q + row * n, s.ls + row * nsb, s.lm + row * nsb, s.d + row * (n / QK), s.dm + row * (n / QK), l) - X[row * n + l];
}

// the rows with mask[row] set are copied from src to dst: one launch instead of five copies per row
__global__ void k_copy_rows(const uint8_t * mask, int n, int nsb, int QK, stp dst, stp src) {
    const int row = blockIdx.x;
    if (!mask[row]) return;
    const int nb = n / QK;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst.q[(size_t) row * n + i] = src.q[(size_t) row * n + i];
    for (int i = threadIdx.x; i < nsb; i += blockDim.x) {
        dst.ls[(size_t) row * nsb + i] = src.ls[(size_t) row * nsb + i];
        dst.lm[(size_t) row * nsb + i] = src.lm[(size_t) row * nsb + i];
    }
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        dst.d[(size_t) row * nb + i]  = src.d[(size_t) row * nb + i];
        dst.dm[(size_t) row * nb + i] = src.dm[(size_t) row * nb + i];
    }
}

// ---------------------------------------------------------------- block reductions on shuffles

struct ff { float hi, lo; };
__device__ __forceinline__ void ff_add(ff & a, float x) { const float s = a.hi + x, bp = s - a.hi; a.lo += (a.hi - (s - bp)) + (x - bp); a.hi = s; }
__device__ __forceinline__ ff ff_merge(ff a, ff b) { const float s = a.hi + b.hi, bp = s - a.hi; const float lo = (a.hi - (s - bp)) + (b.hi - bp) + a.lo + b.lo; const float hi = s + lo; return { hi, lo - (hi - s) }; }

// sh: at least NT / 32 entries; every thread gets the result, summed in the same order
template <int NT>
__device__ __forceinline__ float sum_block(float v, float * sh) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = sh[0];
    #pragma unroll
    for (int i = 1; i < NT / 32; ++i) r += sh[i];
    __syncthreads();
    return r;
}

template <int NT>
__device__ __forceinline__ float block_max(float v, float * sh) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = sh[0];
    #pragma unroll
    for (int i = 1; i < NT / 32; ++i) r = fmaxf(r, sh[i]);
    __syncthreads();
    return r;
}

// shv / shi hold two sets of NT / 32 slots, par picks one: a call needs no barrier after its reads, the next call with the
// same par is at least one barrier later (the caller alternates par and keeps a barrier between calls of equal par)
template <int NT>
__device__ __forceinline__ float2 argmin_block(float v, int idx, float * shv, int * shi, int par) {
    shv += par * (NT / 32); shi += par * (NT / 32);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, v, o);
        const int oi = __shfl_xor_sync(0xffffffff, idx, o);
        if (ov < v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if ((threadIdx.x & 31) == 0) { shv[threadIdx.x >> 5] = v; shi[threadIdx.x >> 5] = idx; }
    __syncthreads();
    float bv = shv[0];
    int bi = shi[0];
    #pragma unroll
    for (int i = 1; i < NT / 32; ++i) if (shv[i] < bv || (shv[i] == bv && shi[i] < bi)) { bv = shv[i]; bi = shi[i]; }
    return make_float2(bv, __int_as_float(bi));
}

// sh: at least 3 * NT / 32 entries
template <int NT>
__device__ void block_red3(ff a, ff b, ff c, ff * sh, double & ra, double & rb, double & rc) {
    constexpr int NW = NT / 32;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const ff oa = { __shfl_xor_sync(0xffffffff, a.hi, o), __shfl_xor_sync(0xffffffff, a.lo, o) };
        const ff ob = { __shfl_xor_sync(0xffffffff, b.hi, o), __shfl_xor_sync(0xffffffff, b.lo, o) };
        const ff oc = { __shfl_xor_sync(0xffffffff, c.hi, o), __shfl_xor_sync(0xffffffff, c.lo, o) };
        a = ff_merge(a, oa); b = ff_merge(b, ob); c = ff_merge(c, oc);
    }
    if ((threadIdx.x & 31) == 0) { const int w = threadIdx.x >> 5; sh[w] = a; sh[NW + w] = b; sh[2 * NW + w] = c; }
    __syncthreads();
    ff ta = sh[0], tb = sh[NW], tc = sh[2 * NW];
    #pragma unroll
    for (int i = 1; i < NW; ++i) { ta = ff_merge(ta, sh[i]); tb = ff_merge(tb, sh[NW + i]); tc = ff_merge(tc, sh[2 * NW + i]); }
    ra = (double) ta.hi + ta.lo; rb = (double) tb.hi + tb.lo; rc = (double) tc.hi + tc.lo;
    __syncthreads();
}

// ---------------------------------------------------------------- objective over tokens, one block per row

// tilted sums at s of z = sign * D over the slice tokens D[0, T) and, in group mode, over the tokens of the output the
// slice does not reach (mask == 0) of the group row G[0, TA): K(s) = M + ln(S0 / TO), K' = S1 / S0,
// K'' = S2 / S0 - K'^2 (shift M = s max z)
template <int NT>
__device__ void tilt(const float * D, int64_t T, const float * G, int64_t TA, const uint8_t * mask, int64_t TO, int sign, double s,
                     float zmax, ff * sh, double & K, double & K1, double & K2) {
    ff a = {0, 0}, b = {0, 0}, c = {0, 0};
    for (int64_t t = threadIdx.x; t < T; t += NT) {
        const float z = sign * D[t];
        const float w = __expf((float) (s * (z - zmax)));
        ff_add(a, w); ff_add(b, w * z); ff_add(c, w * z * z);
    }
    if (G) {
        for (int64_t t = threadIdx.x; t < TA; t += NT) {
            if (mask[t]) continue;
            const float z = sign * G[t];
            const float w = __expf((float) (s * (z - zmax)));
            ff_add(a, w); ff_add(b, w * z); ff_add(c, w * z * z);
        }
    }
    double S0, S1, S2;
    block_red3<NT>(a, b, c, sh, S0, S1, S2);
    K = s * zmax + log(S0 / (double) TO);
    K1 = S1 / S0;
    K2 = fmax(S2 / S0 - K1 * K1, 0.0);
}

struct robj {
    double J;          // ln P(|D| > t), -inf when no token reaches t
    double k2;         // mean D^2
    float  s[2];       // saddle points (+, -)
    float  pi[2];      // side weights
    float  zmax[2];
    float  K[2];       // K at the saddle point of each side
    float  dmax;       // max |D| / t
};

// D: [rows of this launch][T], the slice tokens; G: the group [R][TA] (NULL without a group) with the outside statistics
// omaxp / omaxn / osq of its rows; row r of the launch is group row rowmap[r] (or row0 + r)
template <int NT>
__global__ void k_objective(const float * D, int64_t T, int64_t TO, const float * tvec, robj * out, const float * G, int64_t TA,
                            const uint8_t * mask, const float * omaxp, const float * omaxn, const double * osq,
                            const int * rowmap, int64_t row0) {
    constexpr int NW = NT / 32;
    __shared__ ff sh[3 * NW];
    __shared__ float shm[NW];
    const int row = rowmap ? rowmap[blockIdx.x] : (int) (row0 + blockIdx.x);
    const float * d = D + (size_t) blockIdx.x * T;
    const float * g = G ? G + (size_t) row * TA : nullptr;
    const double t = tvec[row];
    // max of both signs and kappa2
    float mp = -INFINITY, mn = -INFINITY;
    ff q2 = {0, 0}, z0 = {0, 0};
    for (int64_t i = threadIdx.x; i < T; i += NT) { mp = fmaxf(mp, d[i]); mn = fmaxf(mn, -d[i]); ff_add(q2, d[i] * d[i]); }
    mp = block_max<NT>(mp, shm);
    mn = block_max<NT>(mn, shm);
    double k2, dummy1, dummy2;
    block_red3<NT>(q2, z0, z0, sh, k2, dummy1, dummy2);
    if (g) { mp = fmaxf(mp, omaxp[row]); mn = fmaxf(mn, omaxn[row]); k2 += osq[row]; }
    k2 /= (double) TO;
    double lp[2] = { -INFINITY, -INFINITY };
    float sv[2] = { 0, 0 }, kv[2] = { 0, 0 };
    int on[2] = { 0, 0 };
    const float zm[2] = { mp, mn };
    for (int k = 0; k < 2; ++k) {
        const int sign = k == 0 ? 1 : -1;
        if (!(zm[k] > t)) continue;                 // no token beyond t on this side
        double K, K1, K2;
        tilt<NT>(d, T, g, TA, mask, TO, sign, 0.0, zm[k], sh, K, K1, K2);
        if (K1 >= t) { on[k] = 1; lp[k] = 0; kv[k] = (float) K; continue; }
        double lo = 0, hi = (t - K1) / fmax(K2, 1e-300);
        for (int it = 0; it < 200; ++it) {
            tilt<NT>(d, T, g, TA, mask, TO, sign, hi, zm[k], sh, K, K1, K2);
            if (K1 > t) break;
            lo = hi; hi *= 2;
        }
        double r = 0.5 * (lo + hi);
        for (int it = 0; it < 100; ++it) {
            tilt<NT>(d, T, g, TA, mask, TO, sign, r, zm[k], sh, K, K1, K2);
            const double f = K1 - t;
            if (f > 0) hi = r; else lo = r;
            double rn = K2 > 0 ? r - f / K2 : 0.5 * (lo + hi);
            if (!(rn > lo && rn < hi)) rn = 0.5 * (lo + hi);
            if (fabs(rn - r) <= 1e-7 * r) { r = rn; break; }
            r = rn;
        }
        tilt<NT>(d, T, g, TA, mask, TO, sign, r, zm[k], sh, K, K1, K2);
        on[k] = 1; sv[k] = (float) (sign * r); lp[k] = K - r * t; kv[k] = (float) K;
    }
    if (threadIdx.x == 0) {
        robj o;
        o.k2 = k2; o.zmax[0] = zm[0]; o.zmax[1] = zm[1]; o.K[0] = kv[0]; o.K[1] = kv[1];
        o.dmax = (float) (fmaxf(mp, mn) / t);
        if (!on[0] && !on[1]) {
            o.J = -INFINITY; o.s[0] = o.s[1] = 0; o.pi[0] = o.pi[1] = 0;
        } else {
            const double mx = on[0] && on[1] ? fmax(lp[0], lp[1]) : (on[0] ? lp[0] : lp[1]);
            double z = 0;
            for (int k = 0; k < 2; ++k) z += on[k] ? exp(lp[k] - mx) : 0;
            o.J = mx + log(z);
            for (int k = 0; k < 2; ++k) { o.pi[k] = on[k] ? (float) exp(lp[k] - o.J) : 0.0f; o.s[k] = sv[k]; }
        }
        out[blockIdx.x] = o;
    }
}

// tilted weights of the rows with J > -inf, over the slice tokens: in terms of D, side k tilts by exp(s_k D_t) with
// s_+ > 0 and s_- < 0, and the tilted probability of token t is w_kt = exp(s_k D_t - K_k) / TO; the linearised change
// of J along dD is sum_k pi_k (s_k sum_t w_kt dD_t + 1/2 s_k^2 sum_t w_kt dD_t^2), so W1_t = sum_k pi_k s_k w_kt,
// W2_t = sum_k pi_k s_k^2 w_kt
__global__ void k_tilt_weights(const float * D, int64_t T, int64_t TO, const robj * O, float * W1, float * W2, int64_t stride, int64_t first) {
    const int ri = blockIdx.y;
    const robj o = O[ri];
    for (int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; t < T; t += (int64_t) gridDim.x * blockDim.x) {
        float a = 0, b = 0;
        const float d = D[(size_t) ri * stride + first + t];
        for (int k = 0; k < 2; ++k) {
            if (!(o.pi[k] > 0)) continue;
            const float w = __expf(o.s[k] * d - o.K[k]) / (float) TO;
            a += o.pi[k] * o.s[k] * w;
            b += o.pi[k] * o.s[k] * o.s[k] * w;
        }
        W1[(size_t) ri * T + t] = a;
        W2[(size_t) ri * T + t] = b;
    }
}

// ---------------------------------------------------------------- kappa2 descent: one block per row
//
// f(e) = e' G e + 2 v' e up to a constant, g = G e + v; a code move of element l by dq changes e_l by
// delta = d_eff dq and f by 2 delta g_l + delta^2 G_ll; a multiplier move of sub-block j changes its 32 errors by
// d_blk q_l (ls) or -dmin_blk (lm); a fp16 step of the super-block scale or min changes its 256 errors.
// Moves are taken steepest first (the best of all candidates of the row) until none improves f.

// diagonal blocks of G in compact form, shared by all rows: Gs[j] = G[SB j.., SB j..] (SB x SB), Gb[s] (256 x 256)
__global__ void k_diag_blocks(const float * G, int n, int SB, int QK, float * Gs, float * Gb) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ns = (int64_t) (n / SB) * SB * SB, nbk = (int64_t) (n / QK) * QK * QK;
    if (i < ns) {
        const int64_t j = i / (SB * SB), a = (i % (SB * SB)) / SB, c = i % SB;
        Gs[i] = G[(j * SB + a) * n + j * SB + c];
    } else if (i < ns + nbk) {
        const int64_t k = i - ns, sb = k / (QK * QK), a = (k % (QK * QK)) / QK, c = k % QK;
        Gb[k] = G[(sb * QK + a) * n + sb * QK + c];
    }
}

// kappa2 descent of one row per block (NT = 128 or 256 threads): f(e) = e'Ge + 2v'e, g = Ge + v given in G0 (from a GEMM).
// Tiers: code moves (O(1) per candidate), then multiplier moves (SB x SB form), then fp16 super-block moves
// (256 x 256 form, one candidate at a time by the whole block); any accepted move returns to the code tier. A move
// is taken only when it lowers f by more than tol = 1e-7 of |e'(g - v)| + 2|v'e|, so the descent terminates.
template <int NT>
__global__ void k_k2_descent(const float * X, int n, oq_fmt F, const float * G, const float * Gs, const float * Gb, const float * G0,
                             const float * V, const int * rows, stp S, float * E, int max_moves,
                             unsigned long long * stats, unsigned long long * prof, int mode) {
    const int QK = F.qk;
    extern __shared__ float smem[];
    float * g = smem;                 // [n]
    // mode 0: g, e, w_d and w_m in shared memory; 1: g and e (no w); 2: g only, e is the output row E itself, in global memory
    // (the host picks the first that fits the shared memory of the device: 48 KB on sm_61, 99 KB or more later)
    float * e = mode == 2 ? E + (size_t) rows[blockIdx.x] * n : g + n;
    // w_d = Gb u_d and w_m = Gb u_m of every super-block (u_d: change of the error per unit of d, u_m per unit of dmin),
    // kept up to date by the moves, so that a tier 3 candidate is two dot products of length 256 instead of a 256 x 256
    // matrix-vector product read from memory (a row of up to 4096 weights; wider rows use the plain evaluation)
    const bool use_w = mode == 0;
    float * wd = e + n;               // [n]
    float * wm = wd + n;              // [n], affine types only
    __shared__ float s_du, s_u[32];
    __shared__ int s_sp, s_ll, s_i0, s_ismin;
    __shared__ float shv[2 * (NT / 32)];
    __shared__ int shi[2 * (NT / 32)];
    __shared__ float s_del[QKMAX];
    __shared__ int s_l0, s_cnt;
    const int SB = F.SB, sbs = F.sbs, SB2 = SB * SB, SBS = SB + 1;
    const int row = rows[blockIdx.x];
    const int nsb = n >> sbs, nsp = n / QK;
    const int nlm = F.has_min ? 2 : 1;                    // candidates per sub-block / block: the multiplier (and the min)
    uint8_t * q = S.q + (size_t) row * n;
    uint8_t * ls = S.ls + (size_t) row * nsb;
    uint8_t * lm = S.lm + (size_t) row * nsb;
    __half * dh = S.d + (size_t) row * nsp;
    __half * dmh = S.dm + (size_t) row * nsp;
    const float * x = X + (size_t) row * n;
    float scale = 0, ref = 0;
    for (int l = threadIdx.x; l < n; l += NT) {
        e[l] = recon(F, q, ls, lm, dh, dmh, l) - x[l];
        g[l] = G0[(size_t) row * n + l];
        const float vl = V ? V[(size_t) row * n + l] : 0.0f;
        scale += fabsf(e[l] * (g[l] - vl)) + 2.0f * fabsf(vl * e[l]);
        ref += Gs[(size_t) (l >> sbs) * SB2 + (l & (SB - 1)) * SBS] * x[l] * x[l];
    }
    // a gain below the rounding noise of the energy of the output itself (ref = sum G_ll x_l^2) is no gain: without
    // the floor a row whose error is already ~0 (few tokens, rank deficient G) cycles on rounding noise forever
    const float tol = 1e-7f * sum_block<NT>(scale, shv) + 1e-9f * sum_block<NT>(ref, shv) + 1e-30f;
    max_moves = min(max_moves, 64 * n);
    if (use_w) {
        for (int sp = 0; sp < nsp; ++sp) {
            for (int pass = 0; pass < (F.has_min ? 2 : 1); ++pass) {
                for (int a = threadIdx.x; a < QK; a += NT) {
                    const int la = sp * QK + a;
                    s_del[a] = pass == 0 ? (float) ((int) ls[la >> sbs] - F.offs) * oq_v(F, q[la]) : -(float) lm[la >> sbs];
                }
                __syncthreads();
                float * w = pass == 0 ? wd : wm;
                for (int a = threadIdx.x; a < QK; a += NT) {
                    const float * B = Gb + (size_t) sp * QK * QK + a;
                    float acc = 0;
                    for (int b2 = 0; b2 < QK; ++b2) acc += B[(size_t) b2 * QK] * s_del[b2];
                    w[sp * QK + a] = acc;
                }
                __syncthreads();
            }
        }
    }
    int accepted = 0, ev2 = 0, ev3 = 0, mv2 = 0, mv3 = 0;
    long long c_t1 = 0, c_t2 = 0, c_t3 = 0, c_ap = 0, c_init = 0;
    const long long k_start = prof ? clock64() : 0;
    long long pd = k_start;                // stamps: the clock64 around the phases of a move, kept for thread 0 only
    if (prof) c_init = 0;
    for (int mv = 0; mv < max_moves; ++mv) {
        const long long p0 = prof ? clock64() : 0;
        // tier 1: code moves (the grid types have none: the code of a weight is part of an entry of the codebook, k_grid_sweep moves those)
        float best = 0.0f;
        int bi = -1;
        for (int l = threadIdx.x; l < (F.grid ? 0 : n); l += NT) {
            const int j = l >> sbs;
            const float deff = __half2float(dh[l / QK]) * (float) ((int) ls[j] - F.offs);
            const float Gll = Gs[(size_t) j * SB2 + (l & (SB - 1)) * SBS];
            for (int dq = -1; dq <= 1; dq += 2) {
                const int nq = q[l] + dq;
                if (nq < 0 || nq > F.nmax) continue;
                const float del = deff * oq_dv(F, q[l], dq);
                const float df = 2 * del * g[l] + del * del * Gll;
                if (df < best) { best = df; bi = l * 2 + (dq > 0); }
            }
        }
        float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
        int kind = 0;
        unsigned short bnh = 0;                // tier 3: the chosen new fp16 value
        const long long pa = prof ? clock64() : 0;
        long long pb = pa, pc = pa;
        if (!(r.x < -tol)) {
            __syncthreads();                   // tiers 2 and 3 read the g and q of other threads (the end of a move has no barrier)
            ++ev2;
            // tier 2: multiplier moves; every (sub-block, ls or lm) is a line along u (per unit of the multiplier), the
            // change of f for s units is 2 s lin + s^2 quad exactly, so the best integer s comes in one evaluation:
            // candidate c = nlm j + (lm), packed as c * 1024 + s + 512
            best = 0.0f; bi = -1;
            for (int c = threadIdx.x; c < (F.nols ? 0 : nsb * nlm); c += NT) {
                const int j = F.has_min ? c / 2 : c, sp = (j * SB) / QK;
                const bool isls = F.has_min ? (c & 1) == 0 : true;
                const float db = __half2float(dh[sp]), dmb = __half2float(dmh[sp]);
                const float * B = Gs + (size_t) j * SB2;
                float lin = 0, quad = 0;
                for (int a = 0; a < SB; ++a) {
                    const float da = isls ? db * oq_v(F, q[j * SB + a]) : -dmb;
                    lin += da * g[j * SB + a];
                    float row_acc = 0;
                    for (int b2 = 0; b2 < SB; ++b2) {
                        const float dbv = isls ? db * oq_v(F, q[j * SB + b2]) : -dmb;
                        row_acc += B[a * SB + b2] * dbv;
                    }
                    quad += da * row_acc;
                }
                if (!(quad > 0)) continue;
                const int cur = isls ? ls[j] : lm[j];
                const int hi = isls ? F.lsmax : F.lmmax;
                int s = (int) lrintf(-lin / quad);
                if (F.grid) {                  // the multiplier of the grid types is the odd number 2 s + 1 (1..lsmax): it moves by 2
                    s = 2 * (int) lrintf(-lin / (2.0f * quad));
                    s = max(1 - cur, min(hi - cur, s));
                } else {
                    s = max(-cur, min(hi - cur, s));
                }
                if (s == 0) continue;
                const float df = 2.0f * s * lin + (float) s * s * quad;
                if (df < best) { best = df; bi = c * 1024 + s + 512; }
            }
            r = argmin_block<NT>(best, bi, shv, shi, 1);
            kind = 1;
            if (prof) pb = clock64(); pc = pb;
        }
        if (!(r.x < -tol)) {
            ++ev3;
            // tier 3: fp16 scale (c = nlm sp) and min (c = nlm sp + 1) of a super-block, one line search per candidate:
            // u_a per unit of the fp16 value, delta = -lin / quad rounded to the nearest fp16
            best = 0.0f; bi = -1;
            for (int c = 0; c < nsp * nlm; ++c) {
                const int sp = F.has_min ? c / 2 : c;
                const bool isd = F.has_min ? (c & 1) == 0 : true;
                const __half h = isd ? dh[sp] : dmh[sp];
                float plin = 0, pquad = 0;
                if (use_w) {
                    const float * w = isd ? wd : wm;
                    for (int a = threadIdx.x; a < QK; a += NT) {
                        const int la = sp * QK + a;
                        const float u = isd ? (float) ((int) ls[la >> sbs] - F.offs) * oq_v(F, q[la]) : -(float) lm[la >> sbs];
                        plin += u * g[la];
                        pquad += u * w[la];
                    }
                } else {
                    for (int a = threadIdx.x; a < QK; a += NT) {
                        const int la = sp * QK + a;
                        s_del[a] = isd ? (float) ((int) ls[la >> sbs] - F.offs) * oq_v(F, q[la]) : -(float) lm[la >> sbs];
                    }
                    __syncthreads();
                    for (int a = threadIdx.x; a < QK; a += NT) {
                        // G is symmetric: thread a reads column a, so a warp reads consecutive floats of one row
                        const float * B = Gb + (size_t) sp * QK * QK + a;
                        float acc = 0;
                        for (int b2 = 0; b2 < QK; ++b2) acc += B[(size_t) b2 * QK] * s_del[b2];
                        plin += s_del[a] * g[sp * QK + a];
                        pquad += s_del[a] * acc;
                    }
                }
                const float lin = sum_block<NT>(plin, shv);
                const float quad = sum_block<NT>(pquad, shv);
                if (!(quad > 0)) continue;
                const float hv = __half2float(h);
                float nv = hv - lin / quad;
                if ((F.has_min && F.qk == 256) || F.grid) nv = max(nv, 0.0f);        // the affine K types have non-negative scale and min (so do the grid types); Q3_K and Q6_K scales carry a sign (the legacy ones keep their sign)
                const __half nh = oq_scale_to(F, nv, hv, lin, quad);
                const float delta = __half2float(nh) - hv;
                if (delta == 0.0f || !isfinite(delta)) continue;
                const float df = 2.0f * delta * lin + delta * delta * quad;
                if (df < best) { best = df; bi = c; bnh = __half_as_ushort(nh); }
            }
            r = make_float2(best, __int_as_float(bi));
            kind = 2;
            if (prof) pc = clock64();
        }
        const int code = __float_as_int(r.y);
        if (!(r.x < -tol) || code < 0) break;
        mv2 += kind == 1; mv3 += kind == 2;
        if (threadIdx.x == 0) {
            if (kind == 0) {
                const int l = code / 2, dq = (code & 1) ? 1 : -1;
                s_l0 = l; s_cnt = 1;
                const float dv = oq_dv(F, q[l], dq);
                s_del[0] = __half2float(dh[l / QK]) * (float) ((int) ls[l >> sbs] - F.offs) * dv;
                s_du = (float) ((int) ls[l >> sbs] - F.offs) * dv; s_sp = l / QK; s_ll = l % QK;
                q[l] = (uint8_t) (q[l] + dq);
            } else if (kind == 1) {
                const int c = code / 1024, s = code % 1024 - 512, j = F.has_min ? c / 2 : c, sp = (j * SB) / QK;
                const bool isls = F.has_min ? (c & 1) == 0 : true;
                const float db = __half2float(dh[sp]), dmb = __half2float(dmh[sp]);
                s_l0 = j * SB; s_cnt = SB;
                s_sp = sp; s_i0 = (j * SB) % QK; s_ismin = isls ? 0 : 1;
                for (int a = 0; a < SB; ++a) {
                    s_del[a] = s * (isls ? db * oq_v(F, q[j * SB + a]) : -dmb);
                    s_u[a] = isls ? (float) s * oq_v(F, q[j * SB + a]) : -(float) s;
                }
                if (isls) ls[j] = (uint8_t) (ls[j] + s); else lm[j] = (uint8_t) (lm[j] + s);
            } else {
                const int sp = F.has_min ? code / 2 : code;
                const bool isd = F.has_min ? (code & 1) == 0 : true;
                const __half h = isd ? dh[sp] : dmh[sp];
                const __half nh = __ushort_as_half(bnh);
                const float delta = __half2float(nh) - __half2float(h);
                s_l0 = sp * QK; s_cnt = QK;
                for (int a = 0; a < QK; ++a) {
                    const int la = sp * QK + a;
                    s_del[a] = isd ? delta * (float) ((int) ls[la >> sbs] - F.offs) * oq_v(F, q[la]) : -delta * (float) lm[la >> sbs];
                }
                if (isd) dh[sp] = nh; else dmh[sp] = nh;
            }
        }
        __syncthreads();
        const int l0 = s_l0, cnt = s_cnt;
        for (int l = threadIdx.x; l < n; l += NT) {
            float acc = 0;
            for (int k = 0; k < cnt; ++k) acc += s_del[k] * G[(size_t) (l0 + k) * n + l];
            g[l] += acc;
        }
        if (use_w && kind == 0) {                       // a code moved: u_d changes at one weight
            const float * Bl = Gb + (size_t) s_sp * QK * QK + (size_t) s_ll * QK;
            for (int a = threadIdx.x; a < QK; a += NT) wd[s_sp * QK + a] += Bl[a] * s_du;
        } else if (use_w && kind == 1) {                // a multiplier moved: u_d (ls) or u_m (lm) changes on the sub-block
            float * w = s_ismin ? wm : wd;
            for (int a = threadIdx.x; a < QK; a += NT) {
                float acc = 0;
                for (int i = 0; i < SB; ++i) acc += Gb[(size_t) s_sp * QK * QK + (size_t) (s_i0 + i) * QK + a] * s_u[i];
                w[s_sp * QK + a] += acc;
            }
        }
        for (int k = threadIdx.x; k < cnt; k += NT) e[l0 + k] += s_del[k];
        ++accepted;
        if (prof) { pd = clock64(); c_t1 += pa - p0; c_t2 += pb - pa; c_t3 += pc - pb; c_ap += pd - pc; }
    }
    __syncthreads();
    for (int l = threadIdx.x; l < n; l += NT) E[(size_t) row * n + l] = e[l];
    if (threadIdx.x == 0 && stats) {
        atomicAdd(&stats[0], (unsigned long long) accepted); atomicMax(&stats[1], (unsigned long long) accepted);
        atomicAdd(&stats[2], (unsigned long long) ev2); atomicAdd(&stats[3], (unsigned long long) ev3);
        atomicAdd(&stats[4], (unsigned long long) mv2); atomicAdd(&stats[5], (unsigned long long) mv3);
        if (prof) {
            atomicAdd(&prof[0], (unsigned long long) c_t1); atomicAdd(&prof[1], (unsigned long long) c_t2);
            atomicAdd(&prof[2], (unsigned long long) c_t3); atomicAdd(&prof[3], (unsigned long long) c_ap);
            atomicAdd(&prof[4], (unsigned long long) (clock64() - k_start)); atomicAdd(&prof[5], 1ull);
        }
    }
}


// The same descent as k_k2_descent with the state of a row in registers. NT * EPT = n exactly (no guards): thread t owns
// the groups of four consecutive weights 4 (t + k4 NT) + c, k4 < EPT / 4, so the rows of G, Gs, Gb come in as float4 and the
// addresses of the unrolled loops are tid * 16 plus constants. In registers per weight: g, deff and w_q (= Gs_j (q - offq) of
// the sub-block); the four codes of a group are one 32-bit register; G_ll and the block sums of Gs_j are in shared memory. All
// indices are 32 bit (a row has at most 4096 weights, G at most 4096^2 entries). Tier 2 candidates come from sums over the
// sub-block (lin and quad of a multiplier line need only u g, u w_q, and for the min g and the sum of the block), tier 3 from
// the maintained w_d, w_m. The decisions are those of k_k2_descent
template <int NT, int EPT, int MINB, bool ZV>
__global__ void __launch_bounds__(NT, MINB) k_k2_reg(const float * __restrict__ X, int n, oq_fmt F, const float * __restrict__ G,
                         const float * __restrict__ Gs, const float * __restrict__ Gb, const float * __restrict__ G0,
                         const float * __restrict__ Zd, const float * __restrict__ Zm, const float * __restrict__ V, const int * __restrict__ rows, stp S, int max_moves,
                         unsigned long long * stats, unsigned long long * prof) {
    const int QK = F.qk;
    static_assert(EPT % 4 == 0, "groups of four");
    constexpr int NG = EPT / 4;
    extern __shared__ float4 smem4[];
    float * smem = (float *) smem4;
    // ZV (rows of up to 1024 weights): z_d[sp] = G[:, block sp] u_d and z_m[sp] = G[:, block sp] u_m for every super-block, n
    // values each, kept up to date by the moves: a code move adds du G[l0][.] to z_d (the row it adds to g anyway), a tier 3
    // move changes g by delta z[sp] and costs one row instead of 256 rows of G; w_d is z_d on the block itself.
    // Otherwise w_d, w_m = the 256 values of the block only
    const int nsp0 = n / QK;
    float * g = smem;                 // [n] g, for tier 3 (written by every move)
    float * wd = g + n;               // ZV: z_d [nsp][n]; else w_d [n]
    float * wm = wd + (ZV ? nsp0 * n : n);      // ZV: z_m [nsp][n]; else w_m [n] (affine types)
    float * sGl = F.has_min ? wm + (ZV ? nsp0 * n : n) : wm;      // [n] G_ll
    float * Sj = sGl + n;             // [n / SB] sum of the entries of Gs_j
    __shared__ float shv[2 * (NT / 32)];
    __shared__ int shi[2 * (NT / 32)];
    __shared__ float s_del[QKMAX];
    __shared__ int s_l0, s_cnt, s_sp, s_ll, s_i0, s_ismin, s_dq;
    __shared__ float s_du, s_u[32], s_delta;
    __shared__ int s_isd;
    // code moves wait in a queue (the weight, its super-block, its place in it, the step, du): w_d and w_q are needed only by
    // tiers 2 and 3, which come once every ~20 moves; applied in a batch there their loads are independent of each other
    constexpr int PQ = 64;
    __shared__ int p_l[PQ], p_n;
    __shared__ float p_dq[PQ];                          // the step of the value of the code (dq for the types without a table)
    __shared__ float p_du[PQ];
    const int SB = F.SB, sbs = F.sbs, SB2 = SB * SB;
    const int tid = threadIdx.x;
    const int row = rows[blockIdx.x];
    const int nsb = n >> sbs, nsp = n / QK;
    const int nlm = F.has_min ? 2 : 1;
    uint8_t * q = S.q + row * n;
    uint8_t * ls = S.ls + row * nsb;
    uint8_t * lm = S.lm + row * nsb;
    __half * dh = S.d + row * nsp;
    __half * dmh = S.dm + row * nsp;
    const float * x = X + row * n;
    const int base = 4 * tid;                          // first weight of the first group; group k4 starts at base + 4 NT k4
    const int j0t = base >> sbs;                       // sub-block of the first group (SB >= 16 > 4: a group is in one sub-block)
    float rg[EPT], rd[EPT], rw[EPT];
    uint32_t rq4[NG];
    float scale = 0, ref = 0;
    #pragma unroll
    for (int k4 = 0; k4 < NG; ++k4) {
        rq4[k4] = 0;
        const int l4 = base + 4 * NT * k4;
        const int j = j0t + ((4 * NT * k4) >> sbs);
        const float dl = __half2float(dh[l4 / QK]);
        const float dml = __half2float(dmh[l4 / QK]);
        const int lsj = (int) ls[j] - F.offs;
        const float4 g4 = *(const float4 *) (G0 + row * n + l4);
        *(float4 *) (g + l4) = g4;
        float v4[4] = { 0.f, 0.f, 0.f, 0.f };
        if (V) { const float4 vv = *(const float4 *) (V + row * n + l4); v4[0] = vv.x; v4[1] = vv.y; v4[2] = vv.z; v4[3] = vv.w; }
        const float gg[4] = { g4.x, g4.y, g4.z, g4.w };
        float rs4 = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int l = l4 + c;
            const int qc = q[l];
            rq4[k4] |= (uint32_t) qc << (8 * c);
            rg[4 * k4 + c] = gg[c];
            rd[4 * k4 + c] = dl * (float) lsj;
            const float * Br = Gs + j * SB2 + (l & (SB - 1)) * SB;
            float w = 0, rs = 0;
            for (int b = 0; b < SB; b += 4) {
                const float4 gb = *(const float4 *) (Br + b);
                const uchar4 qb = *(const uchar4 *) (q + (j << sbs) + b);
                rs += (gb.x + gb.y) + (gb.z + gb.w);
                w += gb.x * oq_v(F, qb.x) + gb.y * oq_v(F, qb.y)
                   + gb.z * oq_v(F, qb.z) + gb.w * oq_v(F, qb.w);
            }
            rw[4 * k4 + c] = w;
            rs4 += rs;
            const float gl = Br[l & (SB - 1)];
            sGl[l] = gl;
            const float el = dl * (float) lsj * oq_v(F, qc) - dml * (float) lm[j] - x[l];
            scale += fabsf(el * (gg[c] - v4[c])) + 2.0f * fabsf(v4[c] * el);
            ref += gl * x[l] * x[l];
        }
        // the sum over the sub-block: the groups of it are on SB / 4 consecutive lanes
        for (int o = (SB >> 2) >> 1; o > 0; o >>= 1) rs4 += __shfl_xor_sync(0xffffffff, rs4, o);
        if (((base >> 2) & ((SB >> 2) - 1)) == 0) Sj[j] = rs4;
    }
    const float tol = 1e-7f * sum_block<NT>(scale, shv) + 1e-9f * sum_block<NT>(ref, shv) + 1e-30f;
    max_moves = min(max_moves, 64 * n);
    if (ZV) {                                              // z_d, z_m of the row (computed by the GEMMs of the pass)
        for (int i = tid; i < nsp * n; i += NT) {
            wd[i] = Zd[row * nsp * n + i];
            if (F.has_min) wm[i] = Zm[row * nsp * n + i];
        }
        __syncthreads();
    }
    for (int sp = 0; !ZV && sp < nsp; ++sp) {              // w_d, w_m of every super-block, exact
        for (int pass = 0; pass < (F.has_min ? 2 : 1); ++pass) {
            for (int a = tid; a < QK; a += NT) {
                const int la = sp * QK + a;
                s_del[a] = pass == 0 ? (float) ((int) ls[la >> sbs] - F.offs) * oq_v(F, q[la]) : -(float) lm[la >> sbs];
            }
            __syncthreads();
            float * w = pass == 0 ? wd : wm;
            for (int a = tid; a < QK; a += NT) {
                const float * B = Gb + sp * QK * QK + a;
                float acc = 0;
                for (int b2 = 0; b2 < QK; ++b2) acc += B[b2 * QK] * s_del[b2];
                w[sp * QK + a] = acc;
            }
            __syncthreads();
        }
    }
    if (tid == 0) p_n = 0;
    __syncthreads();
    // the queued code moves into w_d (Gb rows) and w_q (Gs rows); every thread ends at the barrier, thread 0 empties the queue
    auto flush = [&]() {
        const int np = p_n;
        if (np > 0) {
            for (int a = tid; !ZV && a < QK; a += NT) {
                float acc[8];                                  // a super-block of the queue entries at a time, independent loads
                for (int i0 = 0; i0 < np; i0 += 8) {
                    const int cn = min(8, np - i0);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        acc[u] = 0.0f;
                        if (u < cn) { const int l = p_l[i0 + u]; acc[u] = Gb[(l / QK) * QK * QK + (l % QK) * QK + a] * p_du[i0 + u]; }
                    }
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) if (u < cn) wd[(p_l[i0 + u] / QK) * QK + a] += acc[u];
                }
            }
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                const int l4 = base + 4 * NT * k4;
                const int jk = j0t + ((4 * NT * k4) >> sbs);
                for (int i = 0; i < np; ++i) {
                    const int l0 = p_l[i];
                    if ((l0 >> sbs) == jk) {
                        const float4 gv = *(const float4 *) (Gs + jk * SB2 + (l0 & (SB - 1)) * SB + (l4 & (SB - 1)));
                        const float dqf = p_dq[i];
                        rw[4 * k4 + 0] += gv.x * dqf; rw[4 * k4 + 1] += gv.y * dqf; rw[4 * k4 + 2] += gv.z * dqf; rw[4 * k4 + 3] += gv.w * dqf;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) p_n = 0;
        __syncthreads();
    };
    int accepted = 0, ev2 = 0, ev3 = 0, mv2 = 0, mv3 = 0;
    long long c_t1 = 0, c_t2 = 0, c_t3 = 0, c_ap = 0, c_ap1 = 0, c_ap2 = 0;
    const long long k_start = prof ? clock64() : 0;
    for (int mv = 0; mv < max_moves; ++mv) {
        const long long p0 = prof ? clock64() : 0;
        // tier 1: code moves, all from registers
        float best = 0.0f;
        int bi = -1;
        #pragma unroll
        for (int k4 = 0; k4 < NG; ++k4) {
            const float4 gl4 = *(const float4 *) (sGl + base + 4 * NT * k4);
            const float glv[4] = { gl4.x, gl4.y, gl4.z, gl4.w };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int k = 4 * k4 + c;
                const int qc = (int) ((rq4[k4] >> (8 * c)) & 255u);
                const float d0 = rd[k];
                const int l = base + 4 * NT * k4 + c;
                if (qc > 0) {
                    const float st = d0 * oq_dv(F, qc, -1);
                    const float df = 2.0f * st * rg[k] + st * st * glv[c];
                    if (df < best) { best = df; bi = l * 2; }
                }
                if (qc < F.nmax) {
                    const float st = d0 * oq_dv(F, qc, 1);
                    const float df = 2.0f * st * rg[k] + st * st * glv[c];
                    if (df < best) { best = df; bi = l * 2 + 1; }
                }
            }
        }
        float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
        int kind = 0;
        unsigned short bnh = 0;
        const long long pa = prof ? clock64() : 0;
        long long pb = pa, pc = pa;
        if (!(r.x < -tol) && !F.nols) {          // (the legacy types have no multiplier to move)
            ++ev2;
            flush();
            // tier 2: the multiplier of a sub-block (and its min) as a line along u
            best = 0.0f; bi = -1;
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                float s_g = 0, s_ug = 0, s_uw = 0;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int k = 4 * k4 + c;
                    const float uq = oq_v(F, ((rq4[k4] >> (8 * c)) & 255u));
                    s_g += rg[k]; s_ug += uq * rg[k]; s_uw += uq * rw[k];
                }
                for (int o = (SB >> 2) >> 1; o > 0; o >>= 1) {
                    s_g  += __shfl_xor_sync(0xffffffff, s_g,  o);
                    s_ug += __shfl_xor_sync(0xffffffff, s_ug, o);
                    s_uw += __shfl_xor_sync(0xffffffff, s_uw, o);
                }
                if (((base >> 2) & ((SB >> 2) - 1)) == 0) {
                    const int j = j0t + ((4 * NT * k4) >> sbs), sp = (j * SB) / QK;
                    const float db = __half2float(dh[sp]), dmb = __half2float(dmh[sp]);
                    for (int ci = 0; ci < nlm; ++ci) {
                        const bool isls = ci == 0;
                        const int cc = F.has_min ? 2 * j + ci : j;
                        const float lin = isls ? db * s_ug : -dmb * s_g;
                        const float quad = isls ? db * db * s_uw : dmb * dmb * Sj[j];
                        if (!(quad > 0)) continue;
                        const int cur = isls ? ls[j] : lm[j];
                        const int hi = isls ? F.lsmax : F.lmmax;
                        int st = (int) lrintf(__fdividef(-lin, quad));
                        st = max(-cur, min(hi - cur, st));
                        if (st == 0) continue;
                        const float df = 2.0f * st * lin + (float) st * st * quad;
                        if (df < best) { best = df; bi = cc * 1024 + st + 512; }
                    }
                }
            }
            r = argmin_block<NT>(best, bi, shv, shi, 1);
            kind = 1;
            if (prof) pb = clock64();
            pc = pb;
        }
        if (!(r.x < -tol)) {
            ++ev3;
            flush();                           // (tier 2 may have been skipped)
            // tier 3: fp16 scale and min of a super-block, from the maintained w_d, w_m
            best = 0.0f; bi = -1;
            for (int c = 0; c < nsp * nlm; ++c) {
                const int sp = F.has_min ? c / 2 : c;
                const bool isd = F.has_min ? (c & 1) == 0 : true;
                const __half h = isd ? dh[sp] : dmh[sp];
                float plin = 0, pquad = 0;
                const float * w = isd ? wd : wm;
                for (int a = tid; a < QK; a += NT) {
                    const int la = sp * QK + a;
                    const float u = isd ? (float) ((int) ls[la >> sbs] - F.offs) * oq_v(F, q[la]) : -(float) lm[la >> sbs];
                    plin += u * g[la];
                    pquad += u * w[ZV ? sp * n + la : la];
                }
                const float lin = sum_block<NT>(plin, shv);
                const float quad = sum_block<NT>(pquad, shv);
                if (!(quad > 0)) continue;
                const float hv = __half2float(h);
                float nv = hv - __fdividef(lin, quad);
                if (F.has_min && F.qk == 256) nv = max(nv, 0.0f);
                const __half nh = oq_scale_to(F, nv, hv, lin, quad);
                const float delta = __half2float(nh) - hv;
                if (delta == 0.0f || !isfinite(delta)) continue;
                const float df = 2.0f * delta * lin + delta * delta * quad;
                if (df < best) { best = df; bi = c; bnh = __half_as_ushort(nh); }
            }
            r = make_float2(best, __int_as_float(bi));
            kind = 2;
            if (prof) pc = clock64();
        }
        const int code = __float_as_int(r.y);
        if (!(r.x < -tol) || code < 0) break;
        mv2 += kind == 1; mv3 += kind == 2;
        const long long q0 = prof ? clock64() : 0;
        if (tid == 0) {
            if (kind == 0) {
                const int l = code / 2, dq = (code & 1) ? 1 : -1;
                const float dv = oq_dv(F, q[l], dq);
                s_l0 = l; s_cnt = 1; s_dq = dq;
                s_del[0] = __half2float(dh[l / QK]) * (float) ((int) ls[l >> sbs] - F.offs) * dv;
                s_du = (float) ((int) ls[l >> sbs] - F.offs) * dv; s_sp = l / QK; s_ll = l % QK;
                p_l[p_n] = l; p_dq[p_n] = dv; p_du[p_n] = s_du; p_n = p_n + 1;
                q[l] = (uint8_t) (q[l] + dq);
            } else if (kind == 1) {
                const int c = code / 1024, st = code % 1024 - 512, j = F.has_min ? c / 2 : c, sp = (j * SB) / QK;
                const bool isls = F.has_min ? (c & 1) == 0 : true;
                const float db = __half2float(dh[sp]), dmb = __half2float(dmh[sp]);
                s_l0 = j * SB; s_cnt = SB;
                s_sp = sp; s_i0 = (j * SB) % QK; s_ismin = isls ? 0 : 1;
                for (int a = 0; a < SB; ++a) {
                    s_del[a] = st * (isls ? db * oq_v(F, q[j * SB + a]) : -dmb);
                    s_u[a] = isls ? (float) st * oq_v(F, q[j * SB + a]) : -(float) st;
                }
                if (isls) ls[j] = (uint8_t) (ls[j] + st); else lm[j] = (uint8_t) (lm[j] + st);
            } else {
                const int sp = F.has_min ? code / 2 : code;
                const bool isd = F.has_min ? (code & 1) == 0 : true;
                const __half h = isd ? dh[sp] : dmh[sp];
                const __half nh = __ushort_as_half(bnh);
                const float delta = __half2float(nh) - __half2float(h);
                if (ZV) {
                    s_l0 = 0; s_cnt = 0; s_delta = delta; s_isd = isd ? 1 : 0; s_sp = sp;
                } else {
                    s_l0 = sp * QK; s_cnt = QK;
                    for (int a = 0; a < QK; ++a) {
                        const int la = sp * QK + a;
                        s_del[a] = isd ? delta * (float) ((int) ls[la >> sbs] - F.offs) * oq_v(F, q[la]) : -delta * (float) lm[la >> sbs];
                    }
                }
                if (isd) dh[sp] = nh; else dmh[sp] = nh;
            }
        }
        __syncthreads();
        const long long q1 = prof ? clock64() : 0;
        const int l0 = s_l0, cnt = s_cnt;
        // g += sum_k s_del[k] G[l0 + k][.]: float4 rows, the thread adds to its own groups
        if (ZV && kind == 2) {
            // a fp16 scale or min moved: g changes by delta z[sp] (z does not change: u is the same)
            const float * zs = (s_isd ? wd : wm) + s_sp * n + base;
            const float dl2 = s_delta;
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                const float4 zv = *(const float4 *) (zs + 4 * NT * k4);
                rg[4 * k4 + 0] += dl2 * zv.x; rg[4 * k4 + 1] += dl2 * zv.y; rg[4 * k4 + 2] += dl2 * zv.z; rg[4 * k4 + 3] += dl2 * zv.w;
            }
        } else if (ZV) {
            // a code (one row) or a multiplier (SB rows): g += s_del G rows, and z of the block += du G rows with the same rows
            float * zt = ((kind == 1 && s_ismin) ? wm : wd) + s_sp * n + base;
            for (int kk2 = 0; kk2 < cnt; ++kk2) {
                const float sd = s_del[kk2], su = kind == 0 ? s_du : s_u[kk2];
                const float * Gr = G + (l0 + kk2) * n + base;
                #pragma unroll
                for (int k4 = 0; k4 < NG; ++k4) {
                    const float4 gv = __ldg((const float4 *) (Gr + 4 * NT * k4));
                    rg[4 * k4 + 0] += sd * gv.x; rg[4 * k4 + 1] += sd * gv.y; rg[4 * k4 + 2] += sd * gv.z; rg[4 * k4 + 3] += sd * gv.w;
                    float4 * zp = (float4 *) (zt + 4 * NT * k4);
                    float4 zv = *zp;
                    zv.x += su * gv.x; zv.y += su * gv.y; zv.z += su * gv.z; zv.w += su * gv.w;
                    *zp = zv;
                }
            }
        } else {
        // U rows of G per step with all their loads issued first (a tier 3 move has 256 rows: the loads were one row deep)
        constexpr int U = NG <= 4 ? 4 : (NG <= 8 ? 2 : 1);
        int kk = 0;
        for (; kk + U <= cnt; kk += U) {
            float4 gv[U][NG];
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                const float * Gr = G + (l0 + kk + u) * n + base;
                #pragma unroll
                for (int k4 = 0; k4 < NG; ++k4) gv[u][k4] = __ldg((const float4 *) (Gr + 4 * NT * k4));
            }
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                const float sd = s_del[kk + u];
                #pragma unroll
                for (int k4 = 0; k4 < NG; ++k4) {
                    rg[4 * k4 + 0] += sd * gv[u][k4].x; rg[4 * k4 + 1] += sd * gv[u][k4].y;
                    rg[4 * k4 + 2] += sd * gv[u][k4].z; rg[4 * k4 + 3] += sd * gv[u][k4].w;
                }
            }
        }
        for (; kk < cnt; ++kk) {
            const float sd = s_del[kk];
            const float * Gr = G + (l0 + kk) * n + base;
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                const float4 gv = __ldg((const float4 *) (Gr + 4 * NT * k4));
                rg[4 * k4 + 0] += sd * gv.x; rg[4 * k4 + 1] += sd * gv.y; rg[4 * k4 + 2] += sd * gv.z; rg[4 * k4 + 3] += sd * gv.w;
            }
        }
        }
        #pragma unroll
        for (int k4 = 0; k4 < NG; ++k4)
            *(float4 *) (g + base + 4 * NT * k4) = make_float4(rg[4 * k4], rg[4 * k4 + 1], rg[4 * k4 + 2], rg[4 * k4 + 3]);
        const long long q2 = prof ? clock64() : 0;
        if (kind == 0) {
            const int dq = s_dq;
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                const int l4 = base + 4 * NT * k4;
                if (l0 >= l4 && l0 < l4 + 4) rq4[k4] += (uint32_t) (dq << (8 * (l0 - l4)));
            }
            if (p_n >= PQ) flush();                                  // (the queue is full: all threads see the same count)
        } else {
            #pragma unroll
            for (int k4 = 0; k4 < NG; ++k4) {
                const int l4 = base + 4 * NT * k4;
                const float dl = __half2float(dh[l4 / QK]) * (float) ((int) ls[(l4 >> sbs)] - F.offs);
                rd[4 * k4] = rd[4 * k4 + 1] = rd[4 * k4 + 2] = rd[4 * k4 + 3] = dl;
            }
            if (kind == 1 && !ZV) {
                float * w = s_ismin ? wm : wd;
                for (int a = tid; a < QK; a += NT) {
                    float acc = 0;
                    for (int i = 0; i < SB; ++i) acc += Gb[s_sp * QK * QK + (s_i0 + i) * QK + a] * s_u[i];
                    w[s_sp * QK + a] += acc;
                }
            }
        }
        ++accepted;
        if (prof) { const long long pd = clock64(); c_t1 += pa - p0; c_t2 += pb - pa; c_t3 += pc - pb; c_ap += pd - pc; c_ap1 += q1 - q0; c_ap2 += q2 - q1; }
    }
    if (tid == 0 && stats) {
        atomicAdd(&stats[0], (unsigned long long) accepted); atomicMax(&stats[1], (unsigned long long) accepted);
        atomicAdd(&stats[2], (unsigned long long) ev2); atomicAdd(&stats[3], (unsigned long long) ev3);
        atomicAdd(&stats[4], (unsigned long long) mv2); atomicAdd(&stats[5], (unsigned long long) mv3);
        if (prof) {
            atomicAdd(&prof[0], (unsigned long long) c_t1); atomicAdd(&prof[1], (unsigned long long) c_t2);
            atomicAdd(&prof[2], (unsigned long long) c_t3); atomicAdd(&prof[3], (unsigned long long) c_ap);
            atomicAdd(&prof[4], (unsigned long long) (clock64() - k_start)); atomicAdd(&prof[5], 1ull);
            atomicAdd(&prof[6], (unsigned long long) c_ap1); atomicAdd(&prof[7], (unsigned long long) c_ap2);
        }
    }
}

// ---------------------------------------------------------------- the grid I-quants: moves of a unit of 8 weights
//
// In IQ2_XXS .. IQ3_S the weight is d ls gscale sign magnitude and the magnitudes of a group of GW weights are an entry of the
// codebook of the type (optiq-iqgrid.h), so the code of a weight cannot move alone. The moves are those of a unit of 8 weights:
//   - the entry of a group replaced by any entry of the grid, the signs kept (NGRID candidates per group)
//   - the signs: one weight flipped (free signs: IQ2_S, IQ3_S) or two (the types with parity: the number of minus signs of the
//     unit stays even, which is what the 7 stored bits of the signs can hold)
// A row is swept unit by unit (Gauss-Seidel): the best candidate of a unit is taken when it lowers f by more than tol, and
// g = G e + v is brought up to date with the rows of G of the weights that moved. The multipliers and d move afterwards, in
// k_k2_descent, which has no code tier for these types. One template for all five: the traits oq_grid<T> say what differs.
template <int T, int NT>
__global__ void k_grid_sweep(const float * X, int n, oq_fmt F, const float * G, const float * G0, const float * V, const int * rows, stp S,
                             int sweeps, unsigned long long * stats) {
    typedef oq_grid<T> GT;
    constexpr int H = 8 / GT::GW;                  // entries of a unit
    constexpr int NGRID = GT::NGRID;
    extern __shared__ uint64_t gsm[];
    uint64_t * sgrid = gsm;                        // [NGRID] the grid
    float * g = (float *) (gsm + NGRID);           // [n]
    __shared__ float sG[64];                       // the 8 x 8 block of G of the unit
    __shared__ float s_g[8];                       // g of the unit
    __shared__ float s_mag[8], s_sgn[8];           // its magnitudes and signs
    __shared__ float s_new_mag[8], s_new_sgn[8];   // the move that was chosen
    __shared__ float sLin[8], sM[64];              // dscale sign g and dscale^2 sign sign G of the unit: the candidates then cost no multiplications by them
    __shared__ float shv[2 * (NT / 32)];
    __shared__ int shi[2 * (NT / 32)];
    __shared__ int s_acc;
    const int QK = F.qk;
    const int row = rows[blockIdx.x];
    const int nsb = n >> F.sbs, nsp = n / QK;
    uint8_t * q = S.q + (size_t) row * n;
    const uint8_t * ls = S.ls + (size_t) row * nsb;
    const uint8_t * lm = S.lm + (size_t) row * nsb;
    const __half * dh = S.d + (size_t) row * nsp;
    const __half * dmh = S.dm + (size_t) row * nsp;
    const float * x = X + (size_t) row * n;
    for (int i = threadIdx.x; i < NGRID; i += NT) sgrid[i] = oq_grid_at(T, i);
    float scale = 0, ref = 0;
    for (int l = threadIdx.x; l < n; l += NT) {
        g[l] = G0[(size_t) row * n + l];
        const float el = recon(F, q, ls, lm, dh, dmh, l) - x[l];
        const float vl = V ? V[(size_t) row * n + l] : 0.0f;
        scale += fabsf(el * (g[l] - vl)) + 2.0f * fabsf(vl * el);
        ref += G[(size_t) l * n + l] * x[l] * x[l];
    }
    // the same floor as the descent: a gain below the rounding noise of the energy of the output is no gain
    const float tol = 1e-7f * sum_block<NT>(scale, shv) + 1e-9f * sum_block<NT>(ref, shv) + 1e-30f;
    if (threadIdx.x == 0) s_acc = 0;
    __syncthreads();
    const int nunit = n / 8;
    for (int sw = 0; sw < sweeps; ++sw) {
        for (int u = 0; u < nunit; ++u) {
            const int l0 = u * 8;
            const float dscale = __half2float(dh[l0 / QK]) * (float) ls[l0 >> F.sbs] * F.gscale;      // the value of a unit of magnitude
            if (dscale == 0.0f) continue;
            for (int i = threadIdx.x; i < 64; i += NT) sG[i] = G[(size_t) (l0 + (i >> 3)) * n + l0 + (i & 7)];
            if (threadIdx.x < 8) {
                const int v = q[l0 + threadIdx.x];
                s_g[threadIdx.x] = g[l0 + threadIdx.x];
                s_mag[threadIdx.x] = (float) (v & 0x7F);
                s_sgn[threadIdx.x] = (v & 0x80) ? -1.0f : 1.0f;
            }
            __syncthreads();
            // the weight of a unit is dscale sign magnitude: what a candidate costs is (dm = the change of the magnitudes)
            //   f = 2 sum_k dm_k sLin_k + sum_ab dm_a dm_b sM_ab,   sLin_k = dscale sign_k g_k,   sM_ab = dscale^2 sign_a sign_b G_ab
            auto refresh = [&]() {
                for (int i = threadIdx.x; i < 64; i += NT) sM[i] = dscale * dscale * s_sgn[i >> 3] * s_sgn[i & 7] * sG[i];
                if (threadIdx.x < 8) sLin[threadIdx.x] = dscale * s_sgn[threadIdx.x] * s_g[threadIdx.x];
                __syncthreads();
            };
            refresh();
            // a move is given as the new magnitudes and signs of the 8 weights; the step of the error of weight k is dscale (new - old)
            auto apply = [&]() {
                float del[8];
                for (int k = 0; k < 8; ++k) del[k] = dscale * (s_new_sgn[k] * s_new_mag[k] - s_sgn[k] * s_mag[k]);
                for (int l = threadIdx.x; l < n; l += NT) {
                    float acc = 0;
                    for (int k = 0; k < 8; ++k) if (del[k] != 0.0f) acc += del[k] * G[(size_t) (l0 + k) * n + l];
                    g[l] += acc;
                }
                __syncthreads();
                if (threadIdx.x < 8) {
                    s_mag[threadIdx.x] = s_new_mag[threadIdx.x];
                    s_sgn[threadIdx.x] = s_new_sgn[threadIdx.x];
                    q[l0 + threadIdx.x] = (uint8_t) ((int) s_new_mag[threadIdx.x] | (s_new_sgn[threadIdx.x] < 0 ? 0x80 : 0));
                    s_g[threadIdx.x] = g[l0 + threadIdx.x];
                    if (threadIdx.x == 0) ++s_acc;
                }
                __syncthreads();
                refresh();
            };
            // the entries of the groups of the unit
            for (int h = 0; h < H; ++h) {
                const int k0 = h * GT::GW;
                float best = 0.0f;
                int bi = -1;
                for (int c = threadIdx.x; c < NGRID; c += NT) {
                    const uint64_t e = sgrid[c];
                    float dm[GT::GW];
                    float lin = 0;
                    for (int k = 0; k < GT::GW; ++k) {
                        dm[k] = (float) ((e >> (8 * k)) & 0x7F) - s_mag[k0 + k];
                        lin += dm[k] * sLin[k0 + k];
                    }
                    float quad = 0;
                    for (int a = 0; a < GT::GW; ++a) {                      // sM is symmetric: the pairs once
                        float r = 0;
                        for (int b = a + 1; b < GT::GW; ++b) r += sM[(k0 + a) * 8 + k0 + b] * dm[b];
                        quad += dm[a] * (sM[(k0 + a) * 9] * dm[a] + 2.0f * r);
                    }
                    const float df = 2.0f * lin + quad;
                    if (df < best) { best = df; bi = c; }
                }
                const float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
                const int cb = __float_as_int(r.y);
                __syncthreads();                   // (the next argmin writes the same shared memory)
                if (r.x < -tol && cb >= 0) {
                    if (threadIdx.x < 8) {
                        s_new_mag[threadIdx.x] = s_mag[threadIdx.x];
                        s_new_sgn[threadIdx.x] = s_sgn[threadIdx.x];
                        const int k = (int) threadIdx.x - k0;
                        if (k >= 0 && k < GT::GW) s_new_mag[threadIdx.x] = (float) ((sgrid[cb] >> (8 * k)) & 0x7F);
                    }
                    __syncthreads();
                    apply();
                }
            }
            // the signs: one weight (free signs) or two (parity)
            {
                float best = 0.0f;
                int bi = -1;
                int fa = -1, fb = -1;
                if (GT::PARITY) {
                    int cnt = 0;
                    for (int a = 0; a < 8; ++a) for (int b = a + 1; b < 8; ++b) { if (cnt == (int) threadIdx.x) { fa = a; fb = b; } ++cnt; }
                } else if (threadIdx.x < 8) {
                    fa = threadIdx.x;
                }
                if (fa >= 0) {                  // flipping a weight changes its magnitude-times-sign by -2 sign magnitude: dm = -2 m
                    const float ma = s_mag[fa], mb = fb >= 0 ? s_mag[fb] : 0.0f;
                    float df = -4.0f * ma * sLin[fa] + 4.0f * ma * ma * sM[fa * 9];
                    if (fb >= 0) df += -4.0f * mb * sLin[fb] + 4.0f * mb * mb * sM[fb * 9] + 8.0f * ma * mb * sM[fa * 8 + fb];
                    if (df < best) { best = df; bi = fa * 8 + (fb >= 0 ? fb : fa); }
                }
                const float2 r = argmin_block<NT>(best, bi, shv, shi, 1);
                const int cb = __float_as_int(r.y);
                __syncthreads();
                if (r.x < -tol && cb >= 0) {
                    const int a = cb >> 3, b = cb & 7;
                    if (threadIdx.x < 8) {
                        s_new_mag[threadIdx.x] = s_mag[threadIdx.x];
                        s_new_sgn[threadIdx.x] = s_sgn[threadIdx.x];
                        if ((int) threadIdx.x == a || (!GT::PARITY ? false : (int) threadIdx.x == b)) s_new_sgn[threadIdx.x] = -s_sgn[threadIdx.x];
                    }
                    __syncthreads();
                    apply();
                }
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0 && stats) atomicAdd(&stats[0], (unsigned long long) s_acc);
}

// The joint move of a sub-block of the grid types: the multiplier ls and the entries of its groups together.
//
// A step of ls moves every weight of the sub-block by a whole level of the grid, so with the entries frozen (the tier 2 of
// k_k2_descent) it is almost never a gain, and a single entry replaced under the old ls (k_grid_sweep) never reaches the optimum
// of another ls: the state is a local minimum of both, however far it is from the best of the sub-block. ggml quantizes the other
// way round, it chooses the scale and the entries together. This does the same on the exact form: for a candidate ls' the entries
// are projected onto the weights (signs kept, so the parity of the types that have one holds), then refined group by group on
//     f(de) = 2 de' g + de' G de      over the SB weights of the sub-block   (g and G of the whole row stay exact: g is brought up
//                                                                              to date with the rows of G of the weights that moved)
// and the best candidate is taken when it lowers f by more than the same floor as in the descent.
template <int T, int NT>
__global__ void k_grid_joint(const float * X, int n, oq_fmt F, const float * G, const float * G0, const float * V, const int * rows, stp S,
                             unsigned long long * stats) {
    typedef oq_grid<T> GT;
    constexpr int GW = GT::GW, NGRID = GT::NGRID, SB = GT::SB, NG = SB / GW;
    extern __shared__ uint64_t gsm[];
    uint64_t * sgrid = gsm;                        // [NGRID] the grid
    float * g = (float *) (gsm + NGRID);           // [n]
    __shared__ float sGs[SB * SB];                 // the block of G of the sub-block
    __shared__ float s_g[SB], s_gc[SB];            // g of the sub-block, and g + G de of the candidate
    __shared__ float s_mag0[SB], s_sgn[SB];        // the magnitudes and signs now
    __shared__ float s_t[SB], s_w[SB];             // the target magnitudes of the candidate and the weights of the projection (the diagonal of G)
    __shared__ float s_cmag[SB], s_bmag[SB], s_del[SB], s_dk[GW];
    __shared__ float shv[2 * (NT / 32)];
    __shared__ int shi[2 * (NT / 32)];
    __shared__ float s_bf;
    __shared__ int s_bls, s_acc;
    const int QK = F.qk;
    const int row = rows[blockIdx.x];
    const int nsb = n >> F.sbs, nsp = n / QK;
    uint8_t * q = S.q + (size_t) row * n;
    uint8_t * ls = S.ls + (size_t) row * nsb;
    const uint8_t * lm = S.lm + (size_t) row * nsb;
    const __half * dh = S.d + (size_t) row * nsp;
    const __half * dmh = S.dm + (size_t) row * nsp;
    const float * x = X + (size_t) row * n;
    for (int i = threadIdx.x; i < NGRID; i += NT) sgrid[i] = oq_grid_at(T, i);
    float scale = 0, ref = 0;
    for (int l = threadIdx.x; l < n; l += NT) {
        g[l] = G0[(size_t) row * n + l];
        const float el = recon(F, q, ls, lm, dh, dmh, l) - x[l];
        const float vl = V ? V[(size_t) row * n + l] : 0.0f;
        scale += fabsf(el * (g[l] - vl)) + 2.0f * fabsf(vl * el);
        ref += G[(size_t) l * n + l] * x[l] * x[l];
    }
    const float tol = 1e-7f * sum_block<NT>(scale, shv) + 1e-9f * sum_block<NT>(ref, shv) + 1e-30f;
    if (threadIdx.x == 0) s_acc = 0;
    __syncthreads();
    for (int j = 0; j < nsb; ++j) {
        const int b0 = j * SB;
        const int ls0 = (int) ls[j];
        const float dscale0 = __half2float(dh[b0 / QK]) * (float) ls0 * F.gscale;
        if (dscale0 == 0.0f) continue;
        for (int i = threadIdx.x; i < SB * SB; i += NT) sGs[i] = G[(size_t) (b0 + i / SB) * n + b0 + i % SB];
        if (threadIdx.x < SB) {
            const int v = q[b0 + threadIdx.x];
            s_mag0[threadIdx.x] = (float) (v & 0x7F);
            s_sgn[threadIdx.x] = (v & 0x80) ? -1.0f : 1.0f;
            s_g[threadIdx.x] = g[b0 + threadIdx.x];
        }
        if (threadIdx.x == 0) { s_bf = 0.0f; s_bls = -1; }
        __syncthreads();
        for (int ci = 0; ci < 4; ++ci) {
            const int ls1 = ls0 + (ci == 0 ? -2 : ci == 1 ? 2 : ci == 2 ? -4 : 4);
            if (ls1 < 1 || ls1 > F.lsmax) continue;
            const float ds1 = dscale0 * (float) ls1 / (float) ls0;
            if (threadIdx.x < SB) {
                s_t[threadIdx.x] = s_sgn[threadIdx.x] * x[b0 + threadIdx.x] / ds1;
                s_w[threadIdx.x] = fmaxf(sGs[threadIdx.x * SB + threadIdx.x], 1e-30f);
            }
            __syncthreads();
            // the entries nearest to the weights under the new ls, the diagonal of G as the metric (what ggml does with its weights)
            for (int h = 0; h < NG; ++h) {
                const int k0 = h * GW;
                float best = 3.4e38f;
                int bi = -1;
                for (int c = threadIdx.x; c < NGRID; c += NT) {
                    const uint64_t e = sgrid[c];
                    float cost = 0;
                    for (int k = 0; k < GW; ++k) { const float dd = (float) ((e >> (8 * k)) & 0x7F) - s_t[k0 + k]; cost += s_w[k0 + k] * dd * dd; }
                    if (cost < best) { best = cost; bi = c; }
                }
                const float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
                const int cb = __float_as_int(r.y);
                if (threadIdx.x < GW) s_cmag[k0 + threadIdx.x] = (float) ((sgrid[cb] >> (8 * threadIdx.x)) & 0x7F);
                __syncthreads();
            }
            if (threadIdx.x < SB) s_del[threadIdx.x] = s_sgn[threadIdx.x] * (ds1 * s_cmag[threadIdx.x] - dscale0 * s_mag0[threadIdx.x]);
            __syncthreads();
            if (threadIdx.x < SB) {
                float acc = s_g[threadIdx.x];
                for (int b = 0; b < SB; ++b) acc += sGs[threadIdx.x * SB + b] * s_del[b];
                s_gc[threadIdx.x] = acc;
            }
            __syncthreads();
            // the entries refined on the exact form, two rounds over the groups
            for (int round = 0; round < 2; ++round) {
                for (int h = 0; h < NG; ++h) {
                    const int k0 = h * GW;
                    float best = 0.0f;
                    int bi = -1;
                    for (int c = threadIdx.x; c < NGRID; c += NT) {
                        const uint64_t e = sgrid[c];
                        float dm[GW];
                        float lin = 0;
                        for (int k = 0; k < GW; ++k) {
                            dm[k] = ds1 * s_sgn[k0 + k] * ((float) ((e >> (8 * k)) & 0x7F) - s_cmag[k0 + k]);
                            lin += dm[k] * s_gc[k0 + k];
                        }
                        float quad = 0;
                        for (int a = 0; a < GW; ++a) {
                            float rr = 0;
                            for (int b = a + 1; b < GW; ++b) rr += sGs[(k0 + a) * SB + k0 + b] * dm[b];
                            quad += dm[a] * (sGs[(k0 + a) * SB + k0 + a] * dm[a] + 2.0f * rr);
                        }
                        const float df = 2.0f * lin + quad;
                        if (df < best) { best = df; bi = c; }
                    }
                    const float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
                    const int cb = __float_as_int(r.y);
                    __syncthreads();
                    if (r.x < -tol && cb >= 0) {
                        if (threadIdx.x < GW) {
                            const float nm = (float) ((sgrid[cb] >> (8 * threadIdx.x)) & 0x7F);
                            s_dk[threadIdx.x] = ds1 * s_sgn[k0 + threadIdx.x] * (nm - s_cmag[k0 + threadIdx.x]);
                            s_cmag[k0 + threadIdx.x] = nm;
                        }
                        __syncthreads();
                        if (threadIdx.x < SB) {
                            float acc = 0;
                            for (int k = 0; k < GW; ++k) acc += s_dk[k] * sGs[threadIdx.x * SB + k0 + k];
                            s_gc[threadIdx.x] += acc;
                        }
                        __syncthreads();
                    }
                }
            }
            // the change of f of the whole candidate: de' (g + g_c), g_c = g + G de
            float fv = 0;
            if (threadIdx.x < SB) {
                const float de = s_sgn[threadIdx.x] * (ds1 * s_cmag[threadIdx.x] - dscale0 * s_mag0[threadIdx.x]);
                fv = de * (s_g[threadIdx.x] + s_gc[threadIdx.x]);
            }
            const float fc = sum_block<NT>(fv, shv);
            if (fc < s_bf) {
                __syncthreads();
                if (threadIdx.x == 0) { s_bf = fc; s_bls = ls1; }
                if (threadIdx.x < SB) s_bmag[threadIdx.x] = s_cmag[threadIdx.x];
            }
            __syncthreads();
        }
        if (s_bf < -tol && s_bls > 0) {
            const float ds = dscale0 * (float) s_bls / (float) ls0;
            if (threadIdx.x < SB) {
                s_del[threadIdx.x] = s_sgn[threadIdx.x] * (ds * s_bmag[threadIdx.x] - dscale0 * s_mag0[threadIdx.x]);
                q[b0 + threadIdx.x] = (uint8_t) ((int) s_bmag[threadIdx.x] | (s_sgn[threadIdx.x] < 0 ? 0x80 : 0));
            }
            if (threadIdx.x == 0) { ls[j] = (uint8_t) s_bls; ++s_acc; }
            __syncthreads();
            for (int l = threadIdx.x; l < n; l += NT) {
                float acc = 0;
                for (int k = 0; k < SB; ++k) acc += s_del[k] * G[(size_t) (b0 + k) * n + l];
                g[l] += acc;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && stats) atomicAdd(&stats[0], (unsigned long long) s_acc);
}

// the changes of the error per unit of d (u_d) and of dmin (u_m) of every weight of every row
__global__ void k_build_u(int n, oq_fmt F, int64_t total, stp s, float * Ud, float * Um) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t row = i / n;
    const int l = (int) (i % n);
    const int nsb = n >> F.sbs;
    const int j = l >> F.sbs;
    Ud[i] = (float) ((int) s.ls[row * nsb + j] - F.offs) * oq_v(F, s.q[i]);
    if (Um) Um[i] = -(float) s.lm[row * nsb + j];
}

// ---------------------------------------------------------------- J descent for rows with broken tokens
//
// at the current point the linearised change of J (sides weighted by pi) along a change dD_t = c_t A_t . de is
// sum_t w1_t dD_t + 1/2 sum_t w2_t dD_t^2 with the tilted weights; with gJ = A' (c w1) and hJ = diag(A' (c^2 w2) A)
// a code move of element l by delta has the second order change delta gJ_l + 1/2 delta^2 hJ_l. Every element takes
// its best move; the whole batch is verified on the exact J by the host and halved when it does not improve.

__device__ __forceinline__ float j_gain(const oq_fmt & F, float deff, float gj, float hj, int q, int & bdq) {
    float best = 0;
    bdq = 0;
    if (F.grid) return 0.0f;           // (the code of a weight of a grid type is part of an entry of the codebook: it does not move alone)
    for (int dq = -1; dq <= 1; dq += 2) {
        const int nq = q + dq;
        if (nq < 0 || nq > F.nmax) continue;
        const float del = deff * oq_dv(F, q, dq);
        const float df = del * gj + 0.5f * del * del * hj;
        if (df < best) { best = df; bdq = dq; }
    }
    return -best;                       // predicted gain, >= 0
}

__global__ void k_j_maxgain(const int * rows, int nr, int n, oq_fmt F, const float * GJ, const float * HJ, const uint8_t * Q,
                            const uint8_t * LS, const __half * Dh, unsigned * maxgain) {
    const int QK = F.qk;
    const int ri = blockIdx.y;
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= nr || l >= n) return;
    const int row = rows[ri];
    const float deff = __half2float(Dh[(size_t) row * (n / QK) + l / QK]) * (float) ((int) LS[(size_t) row * (n >> F.sbs) + (l >> F.sbs)] - F.offs);
    int bdq;
    const float g = j_gain(F, deff, GJ[(size_t) ri * n + l], HJ[(size_t) ri * n + l], Q[(size_t) row * n + l], bdq);
    if (g > 0) atomicMax(&maxgain[ri], __float_as_uint(g));
}

// every element of a row takes its best move when its predicted gain is at least thr times the largest of the row
__global__ void k_j_moves(const int * rows, int nr, int n, oq_fmt F, const float * GJ, const float * HJ, const float * thr,
                          const unsigned * maxgain, uint8_t * Q, const uint8_t * LS, const __half * Dh, const int * active = nullptr) {
    const int QK = F.qk;
    const int ri = active ? active[blockIdx.y] : blockIdx.y;
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= nr || l >= n) return;
    const int row = rows[ri];
    const float deff = __half2float(Dh[(size_t) row * (n / QK) + l / QK]) * (float) ((int) LS[(size_t) row * (n >> F.sbs) + (l >> F.sbs)] - F.offs);
    uint8_t & q = Q[(size_t) row * n + l];
    int bdq;
    const float g = j_gain(F, deff, GJ[(size_t) ri * n + l], HJ[(size_t) ri * n + l], q, bdq);
    if (bdq != 0 && g > 0 && g >= thr[ri] * __uint_as_float(maxgain[ri])) q = (uint8_t) (q + bdq);
}

// ---------------------------------------------------------------- J descent of the grid types
//
// The same linearised change of J as for the codes (gj, hj of every element), but the moves are those of k_grid_sweep: in every unit of 8
// weights the entry of a group replaced (signs kept) or the signs flipped (one weight with free signs, two with parity). The best move of
// a unit and its predicted gain -(de' gJ + 1/2 de' H de), including cross-weight terms, go to a cache (the probes start from the same
// state, so they all use it); a unit moves when its gain is at least thr times the largest of the row, as for the codes.

// The rule of the search: the linearisation only proposes, the exact distribution decides. A move of a unit is big (an entry of the codebook,
// two or more weights at once, a whole level of the magnitude at 2 bits) and the tail is heavy, so the second order model is not trusted
// for it. By default the best model candidate is proposed; OPTIQ_J_EXACT additionally ranks the best OQ_J_SHORT on real tokens.
// In both modes the combined row proposal must improve the recomputed objective. For the optional exact bound, let
// w_{k,t} = exp(s_k D_t - K_k) / T_O (sum_t w_k = 1), with saddle points s_k and side weights pi_k
// (sum pi = 1) of the row, the exact J after a move of the unit by de (dD_t = c_t a_t . de) is bounded by
//     J(D') <= J(D) + ln sum_k pi_k [ 1 + sum_{t in slice} w_{k,t} (exp(s_k dD_t) - 1) ]
// (J = inf_s [K(s) - s t]: the old saddle point in place of the infimum; the tokens outside the slice do not change). The bound is exact in the
// step to all orders: a negative bound certifies a lower J for that isolated unit move.
#define OQ_J_SHORT 3

__device__ __forceinline__ void oq_top_insert(float (&gain)[OQ_J_SHORT], int (&code)[OQ_J_SHORT], int count, float g, int c) {
    if (!(g > gain[count - 1])) return;
    int i = count - 1;
    while (i > 0 && g > gain[i - 1]) { gain[i] = gain[i - 1]; code[i] = code[i - 1]; --i; }
    gain[i] = g; code[i] = c;
}

// The score and enumeration order are one implementation for both queue lengths.
// Only insertion uses count: selecting one candidate must not change its model.
template <int T>
__device__ __noinline__ void grid_unit_top(const uint64_t * sgrid, const uint8_t * q, const float * gj, const float * hb, int l0, float dscale,
                                         float (&gain)[OQ_J_SHORT], int (&code)[OQ_J_SHORT], int count) {
    typedef oq_grid<T> GT;
    constexpr int H = 8 / GT::GW;
    float mag[8], sgn[8];
    for (int k = 0; k < 8; ++k) { const int v = q[l0 + k]; mag[k] = (float) (v & 0x7F); sgn[k] = (v & 0x80) ? -1.0f : 1.0f; }
    // The tilted second-order model on the unit: weights move together, and its curvature term is
    // 1/2 de' H de with H = sum_t c_t^2 W2_t a_t a_t' over the weights of the unit (k_unit_hessian: the diagonal is hJ). hb has its
    // upper triangle, row by row.
    float M[8][8];
    {
        int p = 0;
        for (int a = 0; a < 8; ++a) for (int b = a; b < 8; ++b) { M[a][b] = M[b][a] = hb[p]; ++p; }
    }
    for (int i = 0; i < OQ_J_SHORT; ++i) { gain[i] = 0.0f; code[i] = -1; }
    for (int h = 0; h < H; ++h) {
        const int k0 = h * GT::GW;
        for (int c = 0; c < GT::NGRID; ++c) {
            const uint64_t e = sgrid[c];
            float d[GT::GW];
            float df = 0;
            for (int k = 0; k < GT::GW; ++k) {
                d[k] = dscale * sgn[k0 + k] * ((float) ((e >> (8 * k)) & 0x7F) - mag[k0 + k]);
                df += d[k] * gj[l0 + k0 + k];
            }
            float quad = 0;                                                             // q = d' H d, H symmetric: the pairs once
            for (int a = 0; a < GT::GW; ++a) {
                float rr = 0;
                for (int b = a + 1; b < GT::GW; ++b) rr += M[k0 + a][k0 + b] * d[b];
                quad += d[a] * (M[k0 + a][k0 + a] * d[a] + 2.0f * rr);
            }
            df += 0.5f * quad;
            oq_top_insert(gain, code, count, -df, (h << 16) | c);                  // an entry: bit 24 clear
        }
    }
    if (!GT::PARITY) {
        for (int a = 0; a < 8; ++a) {
            const float da = -2.0f * dscale * sgn[a] * mag[a];
            const float quad = da * da * M[a][a];
            const float df = da * gj[l0 + a] + 0.5f * quad;
            oq_top_insert(gain, code, count, -df, (1 << 24) | (a << 8) | a);                            // one sign: bit 24 set, the weight in both fields
        }
    } else {
        for (int a = 0; a < 8; ++a) for (int b = a + 1; b < 8; ++b) {
            const float da = -2.0f * dscale * sgn[a] * mag[a], db = -2.0f * dscale * sgn[b] * mag[b];
            const float quad = da * da * M[a][a] + db * db * M[b][b] + 2.0f * da * db * M[a][b];
            const float df = da * gj[l0 + a] + db * gj[l0 + b] + 0.5f * quad;
            oq_top_insert(gain, code, count, -df, (1 << 24) | (a << 8) | b);                            // two signs
        }
    }
}

// the shortlist of every unit of the rows b0 .. b0 + gridDim.x - 1, by the model
template <int T, int NT, int S = OQ_J_SHORT>
__global__ void k_grid_j_short(const int * rows, int b0, int n, oq_fmt F, const float * HB, const float * GJ, const uint8_t * Q, const uint8_t * LS,
                               const __half * Dh, int * scode, float * ugain, int * ucode) {
    constexpr int NGRID = oq_grid<T>::NGRID;
    extern __shared__ uint64_t gsm[];
    for (int i = threadIdx.x; i < NGRID; i += NT) gsm[i] = oq_grid_at(T, i);
    __syncthreads();
    const int ri = b0 + blockIdx.x, row = rows[ri];
    const int QK = F.qk, nsb = n >> F.sbs, nsp = n / QK, nunit = n / 8;
    for (int u = threadIdx.x; u < nunit; u += NT) {
        const int l0 = u * 8;
        const float dscale = __half2float(Dh[(size_t) row * nsp + l0 / QK]) * (float) LS[(size_t) row * nsb + (l0 >> F.sbs)] * F.gscale;
        float gain[OQ_J_SHORT];
        int code[OQ_J_SHORT];
        for (int i = 0; i < OQ_J_SHORT; ++i) { gain[i] = 0.0f; code[i] = -1; }
        if (dscale != 0.0f) grid_unit_top<T>(gsm, Q + (size_t) row * n, GJ + (size_t) ri * n, HB + ((size_t) ri * nunit + u) * 36, l0, dscale, gain, code, S);
        if constexpr (S > 1) {
            for (int i = 0; i < S; ++i) scode[((size_t) ri * nunit + u) * S + i] = code[i];
        }
        ugain[(size_t) ri * nunit + u] = gain[0];                       // the move of the unit by the model alone (the exact pass, when it runs, replaces it)
        ucode[(size_t) ri * nunit + u] = code[0];
    }
}

// the exact bound of the shortlisted candidates over the tokens of a tile of A: acc[s][k] += sum_t w_{k,t} (exp(s_k dD_t) - 1). One block a
// unit of a row; the rows of D are those of the batch (stride T), O the objectives of the rows of the batch
template <int T, int NT>
__global__ void k_grid_j_exact(const float * A, int64_t count, int64_t first, int n, oq_fmt F, int b0, const int * rows, const int * scode, const uint8_t * Q,
                               const uint8_t * LS, const __half * Dh, const float * D, int64_t stride, int64_t TO, const float * c, const robj * O, float * acc) {
    constexpr int GW = oq_grid<T>::GW;
    const int u = blockIdx.x, rl = blockIdx.y, ri = b0 + rl, row = rows[ri];
    const int QK = F.qk, nsb = n >> F.sbs, nsp = n / QK, nunit = n / 8, l0 = u * 8;
    __shared__ float s_de[OQ_J_SHORT][8];
    __shared__ int s_on[OQ_J_SHORT];
    __shared__ float s_red[OQ_J_SHORT * 2][NT / 32];
    if (threadIdx.x == 0) {
        const float dscale = __half2float(Dh[(size_t) row * nsp + l0 / QK]) * (float) LS[(size_t) row * nsb + (l0 >> F.sbs)] * F.gscale;
        float mag[8], sgn[8];
        for (int k = 0; k < 8; ++k) { const int v = Q[(size_t) row * n + l0 + k]; mag[k] = (float) (v & 0x7F); sgn[k] = (v & 0x80) ? -1.0f : 1.0f; }
        for (int s = 0; s < OQ_J_SHORT; ++s) {
            const int code = scode[((size_t) ri * nunit + u) * OQ_J_SHORT + s];
            s_on[s] = code >= 0 && dscale != 0.0f;
            for (int k = 0; k < 8; ++k) s_de[s][k] = 0.0f;
            if (!s_on[s]) continue;
            if (code & (1 << 24)) {                                  // signs: -2 sign magnitude of the weights that flip
                const int a = (code >> 8) & 0xFF, b = code & 0xFF;
                s_de[s][a] = -2.0f * dscale * sgn[a] * mag[a];
                if (b != a) s_de[s][b] = -2.0f * dscale * sgn[b] * mag[b];
            } else {                                                  // an entry of a group, the signs kept
                const int h = (code >> 16) & 0xFF, cc = code & 0xFFFF;
                const uint64_t e = oq_grid_at(T, cc);
                for (int k = 0; k < GW; ++k) s_de[s][h * GW + k] = dscale * sgn[h * GW + k] * ((float) ((e >> (8 * k)) & 0x7F) - mag[h * GW + k]);
            }
        }
    }
    __syncthreads();
    const robj o = O[rl];
    float part[OQ_J_SHORT][2];
    for (int s = 0; s < OQ_J_SHORT; ++s) { part[s][0] = 0.0f; part[s][1] = 0.0f; }
    for (int64_t t = threadIdx.x; t < count; t += NT) {
        const float d = D[(size_t) rl * stride + first + t];
        const float ct = c ? c[first + t] : 1.0f;
        float w[2];
        for (int k = 0; k < 2; ++k) w[k] = o.pi[k] > 0 ? __expf(o.s[k] * d - o.K[k]) / (float) TO : 0.0f;
        float a8[8];
        for (int k = 0; k < 8; ++k) a8[k] = A[(size_t) t * n + l0 + k];
        for (int s = 0; s < OQ_J_SHORT; ++s) {
            if (!s_on[s]) continue;
            float dd = 0;
            for (int k = 0; k < 8; ++k) dd += a8[k] * s_de[s][k];
            dd *= ct;
            for (int k = 0; k < 2; ++k) if (w[k] > 0) part[s][k] += w[k] * expm1f(o.s[k] * dd);
        }
    }
    for (int s = 0; s < OQ_J_SHORT; ++s) for (int k = 0; k < 2; ++k) {
        float v = part[s][k];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if ((threadIdx.x & 31) == 0) s_red[s * 2 + k][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x < OQ_J_SHORT * 2) {
        float v = 0;
        for (int i = 0; i < NT / 32; ++i) v += s_red[threadIdx.x][i];
        atomicAdd(&acc[((size_t) ri * nunit + u) * (OQ_J_SHORT * 2) + threadIdx.x], v);
    }
}

// the unit takes its candidate with the lowest bound B = ln sum_k pi_k (1 + acc_k); the gain is -B (> 0: J goes down)
__global__ void k_grid_j_fin(const int * scode, const float * acc, const robj * O, int b0, int nunit, float * ugain, int * ucode) {
    const int rl = blockIdx.x, ri = b0 + rl;
    const robj o = O[rl];
    for (int u = threadIdx.x; u < nunit; u += blockDim.x) {
        const size_t base = ((size_t) ri * nunit + u);
        float best = 0.0f;
        int bc = -1;
        for (int s = 0; s < OQ_J_SHORT; ++s) {
            const int code = scode[base * OQ_J_SHORT + s];
            if (code < 0) continue;
            float arg = 0;
            for (int k = 0; k < 2; ++k) if (o.pi[k] > 0) arg += o.pi[k] * (1.0f + acc[base * (OQ_J_SHORT * 2) + s * 2 + k]);
            if (!(arg > 0)) continue;
            const float gain = -logf(arg);
            if (gain > best) { best = gain; bc = code; }
        }
        ugain[base] = best;
        ucode[base] = bc;
    }
}

__global__ void k_grid_j_maxgain(int nr, int nunit, const float * ugain, unsigned * maxgain) {
    const int ri = blockIdx.x;
    for (int u = threadIdx.x; u < nunit; u += blockDim.x) {
        const float g = ugain[(size_t) ri * nunit + u];
        if (g > 0) atomicMax(&maxgain[ri], __float_as_uint(g));
    }
}

// Extract each unit's upper triangle from the accumulated sub-block Hessian.
// HS is batch-local [row][sub-block][NP]; HB is [row][unit][36] over all searched rows.
__global__ void k_unit_hessian(const float * HS, int b0, int nunit, int SB, float * HB) {
    const int u = blockIdx.x, rl = blockIdx.y, p = threadIdx.x;
    if (p >= 36) return;
    int a = 0, b = p;
    while (b >= 8 - a) { b -= 8 - a; ++a; }
    b += a;
    const int units_per_sub = SB / 8, nsb = nunit / units_per_sub, NP = SB * (SB + 1) / 2;
    const int l0 = (u % units_per_sub) * 8;
    a += l0;
    b += l0;
    HB[((size_t) (b0 + rl) * nunit + u) * 36 + p] =
        HS[((size_t) rl * nsb + u / units_per_sub) * NP + a * SB - a * (a - 1) / 2 + (b - a)];
}

template <int T, int NT>
__global__ void k_grid_j_moves(const int * rows, int nr, int n, oq_fmt F, const float * thr, const unsigned * maxgain, uint8_t * Q, const float * ugain, const int * ucode, const int * active = nullptr) {
    const int ri = active ? active[blockIdx.x] : blockIdx.x, row = rows[ri];
    const int nunit = n / 8;
    const float lim = thr[ri] * __uint_as_float(maxgain[ri]);
    for (int u = threadIdx.x; u < nunit; u += NT) {
        const float gain = ugain[(size_t) ri * nunit + u];
        const int code = ucode[(size_t) ri * nunit + u];
        if (code < 0 || !(gain > 0) || gain < lim) continue;
        uint8_t * q = Q + (size_t) row * n + u * 8;
        if (code & (1 << 24)) {                                    // signs
            const int a = (code >> 8) & 0xFF, b = code & 0xFF;
            q[a] ^= 0x80;
            if (b != a) q[b] ^= 0x80;
        } else {                                                    // an entry of a group: the magnitudes change, the signs stay
            const int h = (code >> 16) & 0xFF, c = code & 0xFFFF;
            const uint64_t e = oq_grid_at(T, c);
            for (int k = 0; k < oq_grid<T>::GW; ++k) q[h * oq_grid<T>::GW + k] = (uint8_t) (((e >> (8 * k)) & 0x7F) | (q[h * oq_grid<T>::GW + k] & 0x80));
        }
    }
}

// ---- the joint move of a sub-block on J: the multiplier ls and the entries of all its groups together
//
// When no move of a unit lowers J any more, the row sits in a minimum of the unit moves, and a step of ls (a whole level of the grid for
// every weight of the sub-block) with the entries re-chosen under it is the move that is not there. Like k_grid_joint on kappa2, but the
// form is the tilted second-order model of J: m(de) = de' gJ + 1/2 de' H de, with H its curvature over the SB weights of the
// sub-block (k_sub_pairs and one GEMM with the tilted weights W2: the blocks of the units alone do not hold the terms between
// the units of a sub-block). The model proposes, the exact J decides, as for the units.

// P[t][p] = a_ta a_tb for the NP = SB (SB + 1) / 2 pairs (a <= b, row by row) of the SB weights l0 .. l0 + SB - 1, for the tokens of a tile of A
__global__ void k_sub_pairs(const float * A, int64_t count, int n, int l0, int SB, float * P) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int NP = SB * (SB + 1) / 2;
    float v[32];
    for (int k = 0; k < SB; ++k) v[k] = A[i * n + l0 + k];
    int p = 0;
    for (int a = 0; a < SB; ++a) for (int b = a; b < SB; ++b) { P[i * NP + p] = v[a] * v[b]; ++p; }
}

// the best joint move of every sub-block of the rows b0 .. b0 + gridDim.y - 1 by the model: its gain (> 0: J goes down), the new ls (-1: none)
// and the entries of its groups. HS: the blocks of the batch [row of the batch][sub-block][NP]
template <int T, int NT>
__global__ void k_grid_j_joint_prep(const float * X, const int * rows, int b0, int n, oq_fmt F, const float * HS, const float * GJ, const uint8_t * Q,
                                    const uint8_t * LS, const __half * Dh, float * ugain, int * uls, uint16_t * uent) {
    typedef oq_grid<T> GT;
    constexpr int GW = GT::GW, NGRID = GT::NGRID, SB = GT::SB, NG = SB / GW, NP = SB * (SB + 1) / 2;
    extern __shared__ uint64_t sgrid[];
    __shared__ float sH[SB * SB], s_gj[SB], s_gc[SB], s_mag0[SB], s_sgn[SB], s_t[SB], s_w[SB], s_cmag[SB], s_bmag[SB], s_dk[GW];
    __shared__ int s_cidx[NG], s_bidx[NG];
    __shared__ float shv[2 * (NT / 32)];
    __shared__ int shi[2 * (NT / 32)];
    __shared__ float s_bf;
    __shared__ int s_bls;
    const int j = blockIdx.x, rl = blockIdx.y, ri = b0 + rl, row = rows[ri];
    const int QK = F.qk, nsb = n >> F.sbs, nsp = n / QK, bb = j * SB;
    const size_t out = (size_t) ri * nsb + j;
    const int ls0 = (int) LS[(size_t) row * nsb + j];
    const float dscale0 = __half2float(Dh[(size_t) row * nsp + bb / QK]) * (float) ls0 * F.gscale;
    if (dscale0 == 0.0f) {
        if (threadIdx.x == 0) { ugain[out] = 0.0f; uls[out] = -1; }
        return;
    }
    for (int i = threadIdx.x; i < NGRID; i += NT) sgrid[i] = oq_grid_at(T, i);
    const float * hs = HS + ((size_t) rl * nsb + j) * NP;
    for (int i = threadIdx.x; i < SB * SB; i += NT) {
        const int a = i / SB, b = i % SB, lo = min(a, b), hi = max(a, b);
        sH[i] = hs[lo * SB - lo * (lo - 1) / 2 + (hi - lo)];          // the upper triangle row by row: row lo starts after SB + (SB - 1) + ... entries
    }
    if (threadIdx.x < SB) {
        const int v = Q[(size_t) row * n + bb + threadIdx.x];
        s_mag0[threadIdx.x] = (float) (v & 0x7F);
        s_sgn[threadIdx.x] = (v & 0x80) ? -1.0f : 1.0f;
        s_gj[threadIdx.x] = GJ[(size_t) ri * n + bb + threadIdx.x];
    }
    if (threadIdx.x == 0) { s_bf = 0.0f; s_bls = -1; }
    __syncthreads();
    const float * x = X + (size_t) row * n + bb;
    for (int ci = 0; ci < 4; ++ci) {
        const int ls1 = ls0 + (ci == 0 ? -2 : ci == 1 ? 2 : ci == 2 ? -4 : 4);
        if (ls1 < 1 || ls1 > F.lsmax) continue;
        const float ds1 = dscale0 * (float) ls1 / (float) ls0;
        if (threadIdx.x < SB) {
            s_t[threadIdx.x] = s_sgn[threadIdx.x] * x[threadIdx.x] / ds1;
            s_w[threadIdx.x] = fmaxf(sH[threadIdx.x * SB + threadIdx.x], 1e-30f);
        }
        __syncthreads();
        for (int h = 0; h < NG; ++h) {                              // the entries nearest to the weights under the new ls, the diagonal of H as the metric
            const int k0 = h * GW;
            float best = 3.4e38f;
            int bi = -1;
            for (int c = threadIdx.x; c < NGRID; c += NT) {
                const uint64_t e = sgrid[c];
                float cost = 0;
                for (int k = 0; k < GW; ++k) { const float dd = (float) ((e >> (8 * k)) & 0x7F) - s_t[k0 + k]; cost += s_w[k0 + k] * dd * dd; }
                if (cost < best) { best = cost; bi = c; }
            }
            const float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
            const int cb = __float_as_int(r.y);
            if (threadIdx.x < GW) s_cmag[k0 + threadIdx.x] = (float) ((sgrid[cb] >> (8 * threadIdx.x)) & 0x7F);
            if (threadIdx.x == 0) s_cidx[h] = cb;
            __syncthreads();
        }
        if (threadIdx.x < SB) {                                     // g + H de of the candidate
            float acc = s_gj[threadIdx.x];
            for (int b = 0; b < SB; ++b) acc += sH[threadIdx.x * SB + b] * s_sgn[b] * (ds1 * s_cmag[b] - dscale0 * s_mag0[b]);
            s_gc[threadIdx.x] = acc;
        }
        __syncthreads();
        for (int round = 0; round < 2; ++round) {                  // refined on the model, group by group
            for (int h = 0; h < NG; ++h) {
                const int k0 = h * GW;
                float best = 0.0f;
                int bi = -1;
                for (int c = threadIdx.x; c < NGRID; c += NT) {
                    const uint64_t e = sgrid[c];
                    float dm[GW];
                    float lin = 0;
                    for (int k = 0; k < GW; ++k) {
                        dm[k] = ds1 * s_sgn[k0 + k] * ((float) ((e >> (8 * k)) & 0x7F) - s_cmag[k0 + k]);
                        lin += dm[k] * s_gc[k0 + k];
                    }
                    float quad = 0;
                    for (int a = 0; a < GW; ++a) {
                        float rr = 0;
                        for (int b = a + 1; b < GW; ++b) rr += sH[(k0 + a) * SB + k0 + b] * dm[b];
                        quad += dm[a] * (sH[(k0 + a) * SB + k0 + a] * dm[a] + 2.0f * rr);
                    }
                    const float df = 2.0f * lin + quad;
                    if (df < best) { best = df; bi = c; }
                }
                const float2 r = argmin_block<NT>(best, bi, shv, shi, 0);
                const int cb = __float_as_int(r.y);
                __syncthreads();
                if (r.x < 0.0f && cb >= 0) {
                    if (threadIdx.x < GW) {
                        const float nm = (float) ((sgrid[cb] >> (8 * threadIdx.x)) & 0x7F);
                        s_dk[threadIdx.x] = ds1 * s_sgn[k0 + threadIdx.x] * (nm - s_cmag[k0 + threadIdx.x]);
                        s_cmag[k0 + threadIdx.x] = nm;
                    }
                    if (threadIdx.x == 0) s_cidx[h] = cb;
                    __syncthreads();
                    if (threadIdx.x < SB) {
                        float acc = 0;
                        for (int k = 0; k < GW; ++k) acc += s_dk[k] * sH[threadIdx.x * SB + k0 + k];
                        s_gc[threadIdx.x] += acc;
                    }
                    __syncthreads();
                }
            }
        }
        float fv = 0;                                               // 2 m(de) = de' (gJ + g_c)
        if (threadIdx.x < SB) fv = s_sgn[threadIdx.x] * (ds1 * s_cmag[threadIdx.x] - dscale0 * s_mag0[threadIdx.x]) * (s_gj[threadIdx.x] + s_gc[threadIdx.x]);
        const float fc = sum_block<NT>(fv, shv);
        if (fc < s_bf) {
            __syncthreads();
            if (threadIdx.x == 0) { s_bf = fc; s_bls = ls1; }
            if (threadIdx.x < SB) s_bmag[threadIdx.x] = s_cmag[threadIdx.x];
            if (threadIdx.x < NG) s_bidx[threadIdx.x] = s_cidx[threadIdx.x];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const bool ok = s_bls > 0 && s_bf < 0.0f;
        ugain[out] = ok ? -0.5f * s_bf : 0.0f;
        uls[out] = ok ? s_bls : -1;
    }
    if (threadIdx.x < NG) uent[out * NG + threadIdx.x] = (uint16_t) s_bidx[threadIdx.x];
}

// A sub-block takes either the moves of its units or its joint move: both change the same weights (and the joint one the multiplier under
// them). By the model, the units against the joint move: the sum of the gains of the units of the sub-block (the best move of each) or the gain
// of the joint move, whichever is larger; the other is dropped for this iteration. Does not depend on the threshold of the line search.
__global__ void k_grid_j_arbiter(int nr, int nunit, int nsb, int upsb, float * ugain, int * ucode, float * sgain, int * sls) {
    const int ri = blockIdx.x;
    for (int j = threadIdx.x; j < nsb; j += blockDim.x) {
        float sum = 0;
        for (int k = 0; k < upsb; ++k) { const float g = ugain[(size_t) ri * nunit + j * upsb + k]; if (g > 0) sum += g; }
        const float sg = sgain[(size_t) ri * nsb + j];
        if (sg > sum) {
            for (int k = 0; k < upsb; ++k) { ugain[(size_t) ri * nunit + j * upsb + k] = 0.0f; ucode[(size_t) ri * nunit + j * upsb + k] = -1; }
        } else {
            sgain[(size_t) ri * nsb + j] = 0.0f;
            sls[(size_t) ri * nsb + j] = -1;
        }
    }
}

// the sub-blocks whose joint move has the gain of the threshold take it: the new ls, the new entries with the signs kept
template <int T, int NT>
__global__ void k_grid_j_jmoves(const int * rows, int nr, int n, oq_fmt F, const float * thr, const unsigned * maxgain, uint8_t * Q, uint8_t * LS,
                                const float * ugain, const int * uls, const uint16_t * uent, const int * active = nullptr) {
    constexpr int GW = oq_grid<T>::GW, SB = oq_grid<T>::SB, NG = SB / GW;
    const int ri = active ? active[blockIdx.x] : blockIdx.x, row = rows[ri];
    const int nsb = n >> F.sbs;
    const float lim = thr[ri] * __uint_as_float(maxgain[ri]);
    for (int j = threadIdx.x; j < nsb; j += NT) {
        const size_t o = (size_t) ri * nsb + j;
        const float gain = ugain[o];
        const int ls1 = uls[o];
        if (ls1 < 0 || !(gain > 0) || gain < lim) continue;
        uint8_t * q = Q + (size_t) row * n + j * SB;
        for (int h = 0; h < NG; ++h) {
            const uint64_t e = oq_grid_at(T, (int) uent[o * NG + h]);
            for (int k = 0; k < GW; ++k) q[h * GW + k] = (uint8_t) (((e >> (8 * k)) & 0x7F) | (q[h * GW + k] & 0x80));
        }
        LS[(size_t) row * nsb + j] = (uint8_t) ls1;
    }
}

// ---------------------------------------------------------------- small kernels

// J's probes change only q, and on grid formats ls. Restore just those fields
// of the rows a probe will touch; d, dm and lm remain the iteration's best.
__global__ void k_restore_j_rows(const int * rows, int n, int nsb, bool grid, stp dst, stp src) {
    const int row = rows[blockIdx.x];
    for (int l = threadIdx.x; l < n; l += blockDim.x) dst.q[(size_t) row * n + l] = src.q[(size_t) row * n + l];
    if (grid) for (int j = threadIdx.x; j < nsb; j += blockDim.x) dst.ls[(size_t) row * nsb + j] = src.ls[(size_t) row * nsb + j];
}

// D (rc x T, rows of one launch) <- c_t D + group[row][tok_t]; row r of the launch is group row rowmap[r] or row0 + r
__global__ void k_finish(float * D, int64_t T, int64_t rc, const float * c, const float * G, const int32_t * tok, int64_t TA,
                         const int * rowmap, int64_t row0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * rc) return;
    const int64_t r = i / T, t = i % T;
    float v = D[i];
    if (c) v *= c[t];
    if (G) {
        const int64_t grow = rowmap ? rowmap[r] : row0 + r;
        v += G[grow * TA + tok[t]];
    }
    D[i] = v;
}

// G[row0 + r][tok_t] += alpha c_t B[r][t]
__global__ void k_scatter_add(float * G, int64_t TA, const int32_t * tok, const float * B, int64_t T, int64_t rc, int64_t row0,
                              const float * c, float alpha) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * rc) return;
    const int64_t r = i / T, t = i % T;
    float v = B[i] * alpha;
    if (c) v *= c[t];
    G[(row0 + r) * TA + (tok ? tok[t] : t)] += v;
}

// dst[r][t] = G[row0 + r][tok_t]
__global__ void k_gather_grp(float * dst, const float * G, int64_t TA, const int32_t * tok, int64_t T, int64_t rc, int64_t row0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * rc) return;
    const int64_t r = i / T, t = i % T;
    dst[i] = G[(row0 + r) * TA + tok[t]];
}

__global__ void k_mark(uint8_t * mask, const int32_t * tok, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) mask[tok[i]] = 1;
}

__global__ void k_gather_rows(float * dst, const float * src, const int * rows, int64_t rc, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rc * n) dst[i] = src[(int64_t) rows[i / n] * n + i % n];
}

__global__ void k_scale_rows_by(float * W, int64_t T, int64_t R, const float * c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * R) return;
    W[i] *= c[i % T];
}

// flag[r] = 1 when some token of the slice has |D| above t of its row (row r of the launch is rowmap[r])
__global__ void k_slice_violators(const float * D, int64_t T, const int * rowmap, const float * tvec, uint8_t * flag) {
    __shared__ int any;
    if (threadIdx.x == 0) any = 0;
    __syncthreads();
    const float t = tvec[rowmap[blockIdx.x]];
    const float * d = D + (size_t) blockIdx.x * T;
    for (int64_t i = threadIdx.x; i < T; i += blockDim.x) if (fabsf(d[i]) > t) any = 1;
    __syncthreads();
    if (threadIdx.x == 0) flag[blockIdx.x] = (uint8_t) any;
}

__global__ void k_square(const float * a, float * b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] * a[i];
}

__global__ void k_scale_copy(float * dst, const float * src, int64_t T, int n, const float * c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * n) dst[i] = src[i] * c[i / n];
}

// what the group holds on the tokens outside the mask: largest value of both signs and the sum of squares, per row
template <int NT>
__global__ void k_out_stats(const float * G, int64_t TA, const uint8_t * mask, float * omaxp, float * omaxn, double * osq) {
    __shared__ ff sh[3 * (NT / 32)];
    __shared__ float shm[NT / 32];
    const int row = blockIdx.x;
    const float * g = G + (size_t) row * TA;
    float mp = -INFINITY, mn = -INFINITY;
    ff q = {0, 0}, z0 = {0, 0};
    for (int64_t t = threadIdx.x; t < TA; t += NT) {
        if (mask && mask[t]) continue;
        const float v = g[t];
        mp = fmaxf(mp, v); mn = fmaxf(mn, -v); ff_add(q, v * v);
    }
    mp = block_max<NT>(mp, shm);
    mn = block_max<NT>(mn, shm);
    double s2, d1, d2;
    block_red3<NT>(q, z0, z0, sh, s2, d1, d2);
    if (threadIdx.x == 0) { omaxp[row] = mp; omaxn[row] = mn; osq[row] = s2; }
}

// mask[row][t] = |D| > t_r: the tokens of a row beyond the bound of its tail, in the state of the error that D was built from
__global__ void k_mask_over(const float * D, int64_t T, const float * tvec, int64_t row0, uint8_t * mask) {
    const float t = tvec[row0 + blockIdx.x];
    const float * d = D + (size_t) blockIdx.x * T;
    uint8_t * m = mask + (size_t) blockIdx.x * T;
    for (int64_t i = threadIdx.x; i < T; i += blockDim.x) m[i] = fabsf(d[i]) > t;
}

// Project on the surviving coordinates of a complete head, not before clipping.
// Every changing pass removes at least one coordinate, so at most head+1 passes
// are needed. Rejected coordinates never re-enter. Q and U are unscaled outputs;
// the bounds and returned pull are in the weighted residual's units.
__global__ void k_pull_ray_masked(const float * Q, float * U, const float * tail, uint8_t * keep,
        int64_t count, int head, float eps, int64_t first, int64_t row0,
        const float * tvec, const float * coeff, const uint8_t * starts,
        const uint8_t * active, unsigned long long * counts) {
    const int64_t t = blockIdx.x;
    const size_t base = (size_t) blockIdx.y * head * count;
    const float c = coeff ? coeff[first + t] : 1.0f;
    const bool bos = starts && starts[first + t];
    const bool normalized = !active || active[blockIdx.y];
    unsigned long long c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int r = threadIdx.x; r < head; r += blockDim.x) {
        const size_t i = base + (size_t) r * count + t;
        const float bound = tvec[row0 + blockIdx.y * head + r];
        const bool over = fabsf(U[i] * c) > bound;
        const bool masked = tail && fabsf(tail[i] * c) > bound;
        keep[i] = !bos && !masked;
        if (bos) { c2 += over; c3 += !over; }
        else c1 += masked;
    }
    __shared__ double dots[4], norms[4];
    __shared__ float alpha;
    __shared__ int changed;
    __syncthreads();
    for (int pass = 0; pass <= head; ++pass) {
        double dot = 0, norm = 0;
        for (int r = threadIdx.x; r < head; r += blockDim.x) {
            const size_t i = base + (size_t) r * count + t;
            if (keep[i]) {
                const double q = Q[i], v = q - U[i];
                dot += q * v; norm += v * v;
            }
        }
        for (int k = 16; k; k >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, k);
            norm += __shfl_down_sync(0xffffffff, norm, k);
        }
        if ((threadIdx.x & 31) == 0) { dots[threadIdx.x / 32] = dot; norms[threadIdx.x / 32] = norm; }
        __syncthreads();
        if (threadIdx.x == 0) {
            dot = norm = 0;
            for (int k = 0; k < 4; ++k) { dot += dots[k]; norm += norms[k]; }
            // Preserve the original BF16-output target when a positive ray
            // solution is unavailable. Orthogonality is promised only for
            // the nondegenerate, positive solution, not this explicit fallback.
            float a = normalized && norm > (double) head * eps && dot > 0 ? (float) (dot / norm) : 1.0f;
            alpha = a > 0 && isfinite(a) ? a : 1.0f;
            changed = 0;
        }
        __syncthreads();
        for (int r = threadIdx.x; r < head; r += blockDim.x) {
            const size_t i = base + (size_t) r * count + t;
            const float u = c * fmaf(-alpha, Q[i] - U[i], Q[i]);
            if (keep[i] && (!isfinite(u) || fabsf(u) > tvec[row0 + blockIdx.y * head + r])) {
                keep[i] = 0; ++c0; atomicExch(&changed, 1);
            }
        }
        __syncthreads();
        if (!changed) break;
    }
    for (int r = threadIdx.x; r < head; r += blockDim.x) {
        const size_t i = base + (size_t) r * count + t;
        U[i] = keep[i] ? c * fmaf(-alpha, Q[i] - U[i], Q[i]) : 0.0f;
    }
    atomicAdd(counts, c0); atomicAdd(counts + 1, c1);
    atomicAdd(counts + 2, c2); atomicAdd(counts + 3, c3);
}

// Sum the unweighted pull energy, then weight U for A' (c U). Each row's
// token tiles are submitted in order on the same stream.
__global__ void k_pull_ray_stats(float * U, int64_t count, int64_t first, const float * coeff, double * sum) {
    __shared__ double sh[256];
    double s = 0;
    for (int64_t t = threadIdx.x; t < count; t += blockDim.x) {
        float & u = U[(size_t) blockIdx.x * count + t];
        s += double(u) * u;
        if (coeff) u *= coeff[first + t];
    }
    sh[threadIdx.x] = s; __syncthreads();
    for (int k = 128; k; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) sum[blockIdx.x] += sh[0];
}

// The pull of a token that cannot be pulled is zero: u (the pull of the row, [row][T]) is beyond t_r by itself, or the token is masked (the tail did
// not bring it inside), or it is the first token of its sequence (first: the sink, never pulled). count[0]: the pairs left out by the first, count[1]:
// by the second only; of the first tokens count[2]: those the first rule would have left out anyway, count[3]: those it would have kept
__global__ void k_pull_clip(float * U, int64_t T, const float * tvec, int64_t row0, const uint8_t * mask, const uint8_t * first, unsigned long long * count) {
    const float t = tvec[row0 + blockIdx.x];
    float * u = U + (size_t) blockIdx.x * T;
    const uint8_t * m = mask ? mask + (size_t) blockIdx.x * T : nullptr;
    unsigned long long c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int64_t i = threadIdx.x; i < T; i += blockDim.x) {
        const bool a = fabsf(u[i]) > t, b = m && m[i], f = first && first[i];
        if (f) { u[i] = 0.0f; c2 += a; c3 += !a; continue; }
        if (a || b) { u[i] = 0.0f; c0 += a; c1 += !a && b; }
    }
    atomicAdd(&count[0], c0);
    atomicAdd(&count[1], c1);
    atomicAdd(&count[2], c2);
    atomicAdd(&count[3], c3);
}

// D[row][t0 + t] += S[t][row] for a tile of tokens: the distance of the stream where the tensor writes into it; S the tile [tt][rc] in bf16 (the
// columns of the rows of the chunk), D the chunk [rc][T]
__global__ void k_add_drift(float * D, const uint16_t * S, int64_t T, int64_t rc, int64_t t0, int64_t tt) {
    const int64_t total = rc * tt;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t row = i / tt, t = i % tt;
        D[row * T + t0 + t] += __uint_as_float((uint32_t) S[t * rc + row] << 16);
    }
}

// The pull to the vanilla output enters the energy of a row and not its tail. With u the part of the output error that the upstream put on the
// tokens (c W Ad') and D the error of the tensor itself, the energy of the whole is  mean (D + u)^2 = mean D^2 + 2 e . v + mean u^2,  v = the linear
// term the descent already has (v = (c A)' u / TO): the objective of a row is evaluated on D alone (the tail, J, the broken tokens: what the rounding
// of this tensor does) and this adds the rest to its k2. E: the error rows of the launch, [rc][n]; u2: the sum of u^2 of every row of the slice
__global__ void k_pull_k2(const float * E, int n, const float * V, const int * rowmap, int64_t row0, const double * u2, int64_t TO, robj * out) {
    __shared__ double sh[32];
    const int row = rowmap ? rowmap[blockIdx.x] : (int) (row0 + blockIdx.x);
    const float * e = E + (size_t) blockIdx.x * n;
    const float * v = V + (size_t) row * n;
    double s = 0;
    for (int l = threadIdx.x; l < n; l += blockDim.x) s += (double) e[l] * v[l];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += sh[i];
        out[blockIdx.x].k2 += 2.0 * t + u2[row] / (double) TO;
    }
}

// sum of squares of the rows of D [rows][T]
template <int NT>
__global__ void k_row_sumsq(const float * D, int64_t T, double * out) {
    __shared__ ff sh[3 * (NT / 32)];
    const float * d = D + (size_t) blockIdx.x * T;
    ff q = {0, 0}, z0 = {0, 0};
    for (int64_t t = threadIdx.x; t < T; t += NT) ff_add(q, d[t] * d[t]);
    double s2, d1, d2;
    block_red3<NT>(q, z0, z0, sh, s2, d1, d2);
    if (threadIdx.x == 0) out[blockIdx.x] = s2;
}

__global__ void k_sigma(const double * s2, float * t, int64_t R, double T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) t[i] = (float) sqrt(s2[i] / T);
}

// l1[t] = c_t sum_l |a_tl|
__global__ void k_l1(const float * A, int64_t T, int n, const float * c, float * l1) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    double s = 0;
    for (int l = 0; l < n; ++l) s += fabsf(A[t * n + l]);
    l1[t] = (float) (s * (c ? fabsf(c[t]) : 1.0f));
}

// the size of the output of a row cannot count below the error that no representation avoids
__global__ void k_floor(float * t, int64_t R, float floor_t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) t[i] = fmaxf(t[i], floor_t);
}

// ---------------------------------------------------------------- shrinkage of the Gram matrix
//
// The T slice tokens give a Gram matrix of rank at most T, below the width n for the experts that few tokens reach: the
// objective is blind to the directions outside the span of the tokens and a move along them costs nothing. G is shrunk to
// its diagonal, G_eff = (1 - rho) G + rho diag(G), with the Ledoit-Wolf intensity of the estimator of S = (c o A)'(c o A) / T
// (rho = sum of the sampling variances of the off-diagonal entries over their squared size, no tuned constant): rho -> 0
// with many tokens, G_eff = diag(G) (what the imatrix assumes) when the tokens say nothing about the correlations

__global__ void k_lw_gram(const float * G, int n, double * acc) {
    double f = 0, d = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) n * n; i += (int64_t) gridDim.x * blockDim.x) {
        const double v = G[i];
        f += v * v;
        if (i / n == i % n) d += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) { f += __shfl_xor_sync(0xffffffff, f, o); d += __shfl_xor_sync(0xffffffff, d, o); }
    if ((threadIdx.x & 31) == 0) { atomicAdd(acc + 0, f); atomicAdd(acc + 1, d); }
}

// one block per token: b = column t of B (n floats), y = G b; acc: sum |b|^4, sum b'Gb, sum_i (b_i^2 - S_ii)^2
__global__ void k_lw_tok(const float * B, const float * Y, const float * G, int n, double kscale, double * acc) {
    const float * b = B + (size_t) blockIdx.x * n;
    const float * y = Y + (size_t) blockIdx.x * n;
    double bb = 0, q = 0, p = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = b[i];
        const double sii = kscale * G[(size_t) i * n + i];
        bb += v * v; q += v * y[i]; p += (v * v - sii) * (v * v - sii);
    }
    for (int o = 16; o > 0; o >>= 1) { bb += __shfl_xor_sync(0xffffffff, bb, o); q += __shfl_xor_sync(0xffffffff, q, o); p += __shfl_xor_sync(0xffffffff, p, o); }
    __shared__ double sh[3][32];
    if ((threadIdx.x & 31) == 0) { sh[0][threadIdx.x >> 5] = bb; sh[1][threadIdx.x >> 5] = q; sh[2][threadIdx.x >> 5] = p; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double x = 0, z = 0, w = 0;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) { x += sh[0][i]; z += sh[1][i]; w += sh[2][i]; }
        atomicAdd(acc + 0, x * x); atomicAdd(acc + 1, z); atomicAdd(acc + 2, w);
    }
}

__global__ void k_shrink_offdiag(float * G, int n, float keep) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < (int64_t) n * n; i += (int64_t) gridDim.x * blockDim.x)
        if (i / n != i % n) G[i] *= keep;
}

// ---------------------------------------------------------------- host

// D (R x T, row major, rows contiguous over tokens) = E A' with E R x n and A T x n (both row major)
static int gemm_D(const float * dA, int64_t T, int n, const float * dE, int64_t R, float * dD, int64_t ldd, float alpha = 1.0f, float beta = 0.0f) {
    CB(cublasSgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, (int) T, (int) R, n, &alpha, dA, n, dE, n, &beta, dD, (int) ldd));
    return 0;
}

static inline unsigned nblk(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// D = alpha A E' + beta D over the tokens of the source (tiles streamed from the host, or A resident on the device)
static int gemm_source(oq_activation_tiles * tiles, const float * dA, int64_t T, int n,
                       const float * E, int64_t R, float * D, int64_t ldd, float alpha = 1.0f, float beta = 0.0f) {
    if (!tiles) return gemm_D(dA, T, n, E, R, D, ldd, alpha, beta);
    return tiles->each([&](const float * A, int64_t first, int64_t count) -> int {
        CB(cublasSgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, (int) count, (int) R, n,
                      &alpha, A, n, E, n, &beta, D + first, (int) ldd));
        return 0;
    });
}

static size_t workspace_bytes(size_t reusable = 0, bool per_worker = true) {
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return 0;
    int device = 0; cudaGetDevice(&device);
    cudaMemPool_t pool;
    uint64_t reserved = 0, used = 0;
    if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess && reserved > used) {
        free += size_t(reserved - used);
    }
    free = std::min(total, free + reusable);
    const size_t reserve = size_t(512) << 20;
    const size_t share = per_worker ? size_t(std::max(1, oq_device_workers().load())) : 1;
    const size_t available = size_t(double(free > reserve ? free - reserve : free / 2) * oq_vram_scale) / share;
    return std::min(available, oq_env_mb("OPTIQ_VRAM_MB", available));
}

extern "C" int64_t optiq_group_row_capacity(int device, int64_t tokens, int64_t rows, int workers, int width, int64_t member_tokens) {
    oq_device_guard lock(device);
    if (tokens <= 0 || rows <= 0 || workers <= 0 || width <= 0 || member_tokens <= 0 || cudaSetDevice(device) != cudaSuccess) return 0;
    const size_t share = workspace_bytes(0, false) / size_t(workers);
    const size_t tile = std::min(oq_env_mb("OPTIQ_TILE_MB", size_t(32) << 20), std::max<size_t>(size_t(width) * 4, share / 16));
    const long double activation = (long double) member_tokens * width * 4;
    const char * mode = getenv("OPTIQ_STREAM");
    // Cover either automatic residency choice, including the two cached device tiles.
    const long double inputs = mode && !strcmp(mode, "0") ? 2 * activation + tile :
        mode && strcmp(mode, "0") ? 7.L * tile : std::max(7.L * tile, (long double) share / 2);
    const long double fixed = (long double) width * width * 4 + inputs +
        20.L * member_tokens + tokens + (size_t(32) << 20);
    const long double per_row = 4.L * tokens + 64.L * width;
    if (fixed + per_row > share) return 0;
    return (int64_t) std::min<long double>(rows, (share - fixed) / per_row);
}

// The iterator yields c*A (or A without router weights), never a different sample set.
// Both passes use the original global T/TO normalization.
template<class Each>
static int shrink_gram(float * dG, int64_t T, int n, int64_t TO, bool verbose, Each && each) {
    double rho = 1.0;
    if (T >= 2) {
        const double kscale = (double) TO / (double) T;
        double * dacc;
        DA(dacc, 5 * sizeof(double));
        CK(cudaMemset(dacc, 0, 5 * sizeof(double)));
        k_lw_gram<<<nblk((int64_t) n * n), 256>>>(dG, n, dacc);
        const int64_t tc = std::min<int64_t>(T, 8192);
        float * dY;
        DA(dY, (size_t) tc * n * 4);
        const float one = 1.0f, zero = 0.0f;
        if (each([&](const float * B, int64_t, int64_t count) -> int {
            for (int64_t first = 0; first < count; first += tc) {
                const int64_t c = std::min(tc, count - first);
                const float * tile = B + size_t(first) * n;
                CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) c, n, &one, dG, n, tile, n, &zero, dY, n));
                k_lw_tok<<<(unsigned) c, 128>>>(tile, dY, dG, n, kscale, dacc + 2);
            }
            return 0;
        })) return -1;
        double h[5];
        CK(cudaMemcpy(h, dacc, sizeof(h), cudaMemcpyDeviceToHost));
        dfree(dY); dfree(dacc);
        const double k2 = kscale * kscale, Td = (double) T;
        const double sumF = k2 * h[0], sumD = k2 * h[1];
        const double var_all = (h[2] - 2.0 * kscale * h[3] + Td * sumF) / (Td * (Td - 1.0));
        const double var_diag = h[4] / (Td * (Td - 1.0));
        const double gamma = sumF - sumD;
        if (gamma > 0) rho = std::min(1.0, std::max(0.0, (var_all - var_diag) / gamma));
    }
    if (verbose) fprintf(stderr, "optiq-engine: Gram matrix %d x %d from %lld tokens, shrinkage to the diagonal %.4f\n", n, n, (long long) T, rho);
    if (rho > 0) k_shrink_offdiag<<<nblk((int64_t) n * n), 256>>>(dG, n, (float) (1.0 - rho));
    return 0;
}

extern "C" int optiq_gemm_D(const float * A, int64_t T, int n, const float * E, int64_t R, const float * c, float * D, int device) {
    oq_device_guard lock(device);
    oq_cuda_allocations allocations;
    if (!A || !E || !D || T <= 0 || T > INT_MAX || n <= 0 || R <= 0 || R > INT_MAX) return -2;
    CK(cudaSetDevice(device)); pool_setup(device);
    const size_t requested = oq_env_mb("OPTIQ_TILE_MB", size_t(32) << 20);
    allocations.limit = workspace_bytes();
    if (!requested || !allocations.limit) return -2;
    const size_t tile_bytes = std::min(requested, std::max<size_t>(size_t(n) * 4, allocations.limit / 16));
    allocations.external = 2 * std::min(tile_bytes, size_t(T) * n * 4);
    oq_activation_tiles tiles;
    CK(tiles.init(A, T, n, tile_bytes));
    const int64_t TC = tiles.capacity();
    const int64_t RC = std::max<int64_t>(1, std::min<int64_t>(R, (size_t(32) << 20) / (size_t(TC) * 4)));
    float *dE, *dD, *dc = nullptr;
    DA(dE, size_t(R) * n * 4); DA(dD, size_t(RC) * TC * 4);
    CK(cudaMemcpy(dE, E, size_t(R) * n * 4, cudaMemcpyHostToDevice));
    if (c) { DA(dc, T * 4); CK(cudaMemcpy(dc, c, T * 4, cudaMemcpyHostToDevice)); }
    return tiles.each([&](const float * a, int64_t first, int64_t count) -> int {
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (gemm_D(a, count, n, dE + size_t(r0) * n, rc, dD, count)) return -1;
            if (dc) k_finish<<<nblk(rc * count), 256>>>(dD, count, rc, dc + first, nullptr, nullptr, 0, nullptr, 0);
            CK(cudaMemcpy2D(D + size_t(r0) * T + first, size_t(T) * 4, dD, size_t(count) * 4,
                            size_t(count) * 4, rc, cudaMemcpyDeviceToHost));
        }
        return 0;
    });
}

// ---------------------------------------------------------------- output group

// Hand the unused memory of the stream-ordered pool of a device back to the driver.
static void oq_trim_device(int device) {
    int original = 0; cudaGetDevice(&original);
    if (cudaSetDevice(device) == cudaSuccess) {
        cudaStreamSynchronize(cudaStreamPerThread);
        cudaMemPool_t pool;
        if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) cudaMemPoolTrimTo(pool, 0);
    }
    cudaSetDevice(original);
}

extern "C" optiq_group * optiq_group_create(int device, int64_t R, int64_t TA) {
    if (R <= 0 || R > INT_MAX || TA <= 0 || TA > INT_MAX || size_t(R) > SIZE_MAX / (size_t(TA) * 4)) return nullptr;
    if (cudaSetDevice(device) != cudaSuccess) return nullptr;
    pool_setup(device);
    optiq_group * g = new optiq_group{ device, R, TA, nullptr };
    if (cudaMalloc((void **) &g->D, (size_t) R * TA * 4) != cudaSuccess) {
        // what the pool keeps (this thread's and the other workers' freed memory) is not available to cudaMalloc: give it back
        cudaGetLastError();
        oq_trim_device(device);
        if (cudaMalloc((void **) &g->D, (size_t) R * TA * 4) != cudaSuccess) { cudaGetLastError(); delete g; return nullptr; }
    }
    if (cudaMemset(g->D, 0, (size_t) R * TA * 4) != cudaSuccess) { cudaFree(g->D); delete g; return nullptr; }
    return g;
}

extern "C" void optiq_group_free(optiq_group * g) {
    if (!g) return;
    cudaSetDevice(g->device);
    cudaStreamSynchronize(cudaStreamPerThread);
    cudaFree(g->D);
    delete g;
}

// Gather BOS inputs from the already uploaded member tile, together with their routing metadata.
__global__ void k_group_first_inputs(const float * A, int n, int64_t tile_first, const int64_t * rows, int64_t count,
                                     const int32_t * tok, const float * c, float * out, int32_t * otok, float * oc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * n) return;
    const int64_t t = i / n, r = rows[t];
    out[i] = A[(r - tile_first) * n + i % n];
    if (i % n == 0) { otok[t] = tok[r]; oc[t] = c ? c[r] : 1.0f; }
}

static int group_add(optiq_group * g, const float * A, int64_t T, int n, const float * E, int64_t R, const float * c,
                     const int32_t * tok, float alpha, const float * W, const int64_t * first_rows, int64_t nfirst, const optiq_activation_source * source = nullptr,
                     const uint16_t * A16 = nullptr) {
    if (!g || (!A && !source && !A16) || !E || R != g->R || T <= 0 || T > INT_MAX || n <= 0) return -2;
    if (nfirst < 0 || nfirst > T || (nfirst && (!W || !first_rows))) return -2;
    for (int64_t i = 0; i < nfirst; ++i)
        if (first_rows[i] < 0 || first_rows[i] >= T || (i && first_rows[i] <= first_rows[i - 1])) return -2;
    oq_device_guard lock(g->device);
    oq_cuda_allocations allocations;
    CK(cudaSetDevice(g->device));
    const size_t requested = oq_env_mb("OPTIQ_TILE_MB", size_t(32) << 20);
    allocations.limit = workspace_bytes();
    if (!requested || !allocations.limit) return -2;
    const size_t tile_bytes = std::min(requested, std::max<size_t>(size_t(n) * 4, allocations.limit / 16));
    allocations.external = 2 * std::min(tile_bytes, size_t(T) * n * 4);
    oq_activation_tiles tiles;
    CK(A16 && !A && !source ? tiles.init16(A16, T, n, tile_bytes) : tiles.init(A, T, n, tile_bytes, false, source));
    const int64_t TC = tiles.capacity();
    const int64_t RC = std::max<int64_t>(1, std::min<int64_t>(R, (size_t(32) << 20) / (size_t(TC) * 4)));
    float *dE, *dD, *dc = nullptr;
    int32_t * dtok;
    DA(dE, size_t(R) * n * 4); DA(dD, size_t(RC) * TC * 4); DA(dtok, T * 4);
    CK(cudaMemcpy(dE, E, size_t(R) * n * 4, cudaMemcpyHostToDevice));
    if (c) { DA(dc, T * 4); CK(cudaMemcpy(dc, c, T * 4, cudaMemcpyHostToDevice)); }
    std::vector<int32_t> identity;
    if (!tok) { identity.resize(T); for (int64_t t = 0; t < T; ++t) identity[t] = int32_t(t); tok = identity.data(); }
    CK(cudaMemcpy(dtok, tok, T * 4, cudaMemcpyHostToDevice));
    float * dW = nullptr, * dFirstA = nullptr, * dFirstC = nullptr;
    int64_t * dFirstRows = nullptr;
    int32_t * dFirstTok = nullptr;
    if (nfirst) {
        const size_t capacity = (size_t) std::min(nfirst, TC);
        DA(dW, size_t(R) * n * 4); DA(dFirstA, capacity * n * 4);
        DA(dFirstC, capacity * 4); DA(dFirstTok, capacity * 4); DA(dFirstRows, size_t(nfirst) * 8);
        CK(cudaMemcpy(dW, W, size_t(R) * n * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dFirstRows, first_rows, size_t(nfirst) * 8, cudaMemcpyHostToDevice));
    }
    int64_t bos_end = 0;
    if (tiles.each([&](const float * a, int64_t first, int64_t count) -> int {
        const int64_t bos_begin = bos_end;
        while (bos_end < nfirst && first_rows[bos_end] < first + count) ++bos_end;
        const int64_t nbos = bos_end - bos_begin;
        if (nbos) k_group_first_inputs<<<nblk(nbos * n), 256>>>(a, n, first, dFirstRows + bos_begin, nbos, dtok, dc, dFirstA, dFirstTok, dFirstC);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (gemm_D(a, count, n, dE + size_t(r0) * n, rc, dD, count)) return -1;
            k_scatter_add<<<nblk(rc * count), 256>>>(g->D, g->TA, dtok + first, dD, count, rc, r0, dc ? dc + first : nullptr, alpha);
            if (nbos) {
                if (gemm_D(dFirstA, nbos, n, dW + size_t(r0) * n, rc, dD, nbos)) return -1;
                k_scatter_add<<<nblk(rc * nbos), 256>>>(g->D, g->TA, dFirstTok, dD, nbos, rc, r0, dFirstC, -1.0f);
            }
        }
        return 0;
    })) return -1;
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

extern "C" int optiq_group_add(optiq_group * g, const float * A, int64_t T, int n, const float * E, int64_t R, const float * c,
                               const int32_t * tok, float alpha) {
    return group_add(g, A, T, n, E, R, c, tok, alpha, nullptr, nullptr, 0);
}

extern "C" int optiq_group_add_start(optiq_group * g, const float * A, int64_t T, int n, const float * E, int64_t R, const float * c,
                                     const int32_t * tok, const float * W, const int64_t * first_rows, int64_t nfirst) {
    return group_add(g, A, T, n, E, R, c, tok, 1.0f, W, first_rows, nfirst);
}

extern "C" int optiq_group_add_source(optiq_group * g, const float * A, const optiq_activation_source * source, const uint16_t * A16,
    int64_t T, int n, const float * E, int64_t R, const float * c, const int32_t * tok,
    float alpha, const float * W, const int64_t * first_rows, int64_t nfirst) {
    return group_add(g, A, T, n, E, R, c, tok, alpha, W, first_rows, nfirst, source, A16);
}

__global__ void k_group_clear_first(float * G, int64_t TA, int64_t total, int64_t first_count, int seq) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) G[(i / first_count) * TA + (i % first_count) * seq] = 0.0f;
}

extern "C" int optiq_group_clear_first(optiq_group * g, int seq) {
    if (!g || seq <= 0) return -2;
    oq_device_guard lock(g->device);
    CK(cudaSetDevice(g->device));
    const int64_t count = (g->TA + seq - 1) / seq;
    k_group_clear_first<<<nblk(g->R * count), 256>>>(g->D, g->TA, g->R * count, count, seq);
    CK(cudaGetLastError());
    return 0;
}

// G[r][t0 + t] += S[t][r] for a chunk of tokens, S the chunk as [tt][R] bf16; the tokens t0 + t that are the first of a sequence (seq > 0) are skipped
__global__ void k_group_add_drift(float * G, int64_t TA, int64_t R, const uint16_t * S, int64_t t0, int64_t tt, int seq) {
    const int64_t total = R * tt;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / tt, t = i % tt;
        if (seq > 0 && (t0 + t) % seq == 0) continue;
        G[r * TA + t0 + t] += __uint_as_float((uint32_t) S[t * R + r] << 16);
    }
}

// The group rows are the channels col0 .. col0 + R of the stream: the distance of the stream from the vanilla one where the group writes into it,
// S [TA][ld] in bf16, is added to the group (the first token of every `seq` tokens is left out, seq = 0: none)
extern "C" int optiq_group_add_drift(optiq_group * g, const uint16_t * S, int64_t ld, int64_t col0, int seq) {
    if (!g || !S || ld < col0 + g->R) return -2;
    oq_device_guard lock(g->device);
    oq_cuda_allocations allocations;
    CK(cudaSetDevice(g->device));
    allocations.limit = workspace_bytes();
    if (!allocations.limit) return -2;
    const int64_t tt_max = std::max<int64_t>(1, std::min<int64_t>(g->TA, (size_t(64) << 20) / (size_t(g->R) * 2)));
    uint16_t * dS;
    DA(dS, size_t(tt_max) * g->R * 2);
    for (int64_t t0 = 0; t0 < g->TA; t0 += tt_max) {
        const int64_t tt = std::min(tt_max, g->TA - t0);
        CK(cudaMemcpy2D(dS, (size_t) g->R * 2, S + t0 * ld + col0, (size_t) ld * 2, (size_t) g->R * 2, (size_t) tt, cudaMemcpyHostToDevice));
        k_group_add_drift<<<nblk(g->R * tt), 256>>>(g->D, g->TA, g->R, dS, t0, tt, seq);
    }
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

template <int NT>
__global__ void k_group_stats(const float * G, int64_t TA, double * sum2, float * maxabs) {
    __shared__ ff sh[3 * (NT / 32)];
    __shared__ float shm[NT / 32];
    const float * g = G + (size_t) blockIdx.x * TA;
    float mx = 0;
    ff q = {0, 0}, z0 = {0, 0};
    for (int64_t t = threadIdx.x; t < TA; t += NT) { const float v = g[t]; mx = fmaxf(mx, fabsf(v)); ff_add(q, v * v); }
    mx = block_max<NT>(mx, shm);
    double s2, d1, d2;
    block_red3<NT>(q, z0, z0, sh, s2, d1, d2);
    if (threadIdx.x == 0) { sum2[blockIdx.x] = s2; maxabs[blockIdx.x] = mx; }
}

extern "C" int optiq_group_row_stats(optiq_group * g, double * sum2, double * max_abs) {
    if (!g) return -2;
    oq_device_guard lock(g->device);
    oq_cuda_allocations allocations;
    CK(cudaSetDevice(g->device));
    double * ds;
    float * dm;
    DA(ds, (size_t) g->R * 8); DA(dm, (size_t) g->R * 4);
    k_group_stats<256><<<(unsigned) g->R, 256>>>(g->D, g->TA, ds, dm);
    std::vector<float> m(g->R);
    CK(cudaMemcpy(sum2, ds, (size_t) g->R * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(m.data(), dm, (size_t) g->R * 4, cudaMemcpyDeviceToHost));
    for (int64_t r = 0; r < g->R; ++r) max_abs[r] = m[r];
    dfree(ds); dfree(dm);
    return 0;
}

// ---------------------------------------------------------------- engine

// device copy of A and its Gram matrix kept between two calls of a thread (gate and up of one expert)
struct shared_a {
    uint64_t id = 0;
    int      dev = -1;
    int64_t  T = 0;
    int      n = 0;
    float *  dA = nullptr;
    float *  dG = nullptr;
    bool streamed = false;
};
static thread_local shared_a g_sh;

extern "C" void optiq_engine_set_device_workers(int workers) { oq_device_workers() = std::max(1, std::min(workers, 16)); }

extern "C" void optiq_engine_release(void) {
    if (g_sh.dev >= 0) cudaSetDevice(g_sh.dev);
    dfree(g_sh.dA); dfree(g_sh.dG);
    cudaStreamSynchronize(cudaStreamPerThread);
    g_sh = shared_a();
    oq_tiles_cached.release();
}

static int engine_run_once(const optiq_slice * sl, void * blocks, optiq_report * rep) {
    if (!sl || !blocks || !rep || (!sl->A && !sl->A16 && !sl->source) || !sl->x || sl->n <= 0 || sl->T <= 0 || sl->nrow <= 0 || sl->nrow > INT_MAX || sl->T > INT_MAX) return -2;
    oq_device_guard lock(sl->device);
    oq_cuda_allocations allocations;
    struct shared_cleanup {
        bool success = false;
        ~shared_cleanup() { if (!success) optiq_engine_release(); }
    } shared_guard;
    optiq_group * grp = sl->group;
    const int64_t R = sl->nrow, T = sl->T;
    const int64_t TO = grp ? grp->TA : T;
    const int n = sl->n;
    const oq_fmt F = oq_fmt_of(sl->type);
    const int QK = F.qk;
    const int nb = n / QK, nsb = n >> F.sbs;
    if (n % QK) return -2;
    if (grp && (!sl->tok || grp->R != R)) return -2;
    CK(cudaSetDevice(sl->device));
    if (F.grid) CK(oq_upload_grids());
    pool_setup(sl->device);
    if (!blas()) return -1;
    const bool verbose = getenv("OPTIQ_VERBOSE") != nullptr;
    const bool show_progress = T >= 100000;
    const std::string progress_prefix = "GPU" + std::to_string(sl->device) + " ";
    auto clk = [] { return std::chrono::steady_clock::now(); };
    auto t_start = clk();
    auto since = [&](std::chrono::steady_clock::time_point a) { return std::chrono::duration<double>(clk() - a).count(); };
    const size_t nel = (size_t) R * n;
    const float one = 1.0f, zero = 0.0f;

    const bool matching_cache = sl->share_id && !grp && g_sh.id == sl->share_id && g_sh.dev == sl->device && g_sh.T == T && g_sh.n == n && g_sh.dG;
    if (!matching_cache && (g_sh.dA || g_sh.dG)) { optiq_engine_release(); CK(cudaSetDevice(sl->device)); }
    const size_t cached_bytes = matching_cache ? size_t(n) * n * 4 + (g_sh.dA ? size_t(T) * n * 4 : 0) : 0;
    const size_t budget = workspace_bytes(cached_bytes);
    const size_t requested_tile = oq_env_mb("OPTIQ_TILE_MB", size_t(32) << 20);
    if (!budget || !requested_tile) return -2;
    const size_t tile_bytes = std::min(requested_tile, std::max<size_t>(size_t(n) * 4, budget / 16));
    const char * mode = getenv("OPTIQ_STREAM");
    if (mode && strcmp(mode, "0") && strcmp(mode, "1")) { fprintf(stderr, "OPTIQ_STREAM must be 0 or 1\n"); return -2; }
    const size_t activation_bytes = size_t(T) * n * 4;
    // the pull to the vanilla output: the difference of the inputs, the same shape as A, is read the same way as A
    const bool has_delta = sl->Ad != nullptr;
    if (has_delta && grp) return -2;
    if ((sl->pull_groups && sl->pull_head <= 0) || sl->pull_head < 0 || (sl->pull_head > 0 &&
        (R % sl->pull_head || !has_delta || grp || sl->S || !(sl->pull_rms_eps >= 0) || !std::isfinite(sl->pull_rms_eps)))) return -2;
    const size_t delta_bytes = has_delta ? activation_bytes : 0;
    // Keep repeatedly-read inputs resident when A, A squared/scaled and a useful
    // output tile fit. Otherwise stream. Never choose residency from tile size alone.
    // the types without a grid take the diagonal of the J Hessian from the squared inputs (dA2): one tile of them, made again for
    // every batch of rows, resident A or not (a full copy of a resident A was not counted, and the rows of D take what the base
    // leaves: a member whose A was between a sixth and a quarter of the budget ran out of room in the J tail)
    const bool diag_j = !F.grid;
    const bool streamed = mode ? std::strcmp(mode, "0") != 0 : activation_bytes + delta_bytes > budget / 4;
    allocations.limit = budget;
    allocations.external = streamed ? (has_delta ? 4 : 2) * std::min(tile_bytes, activation_bytes) : 0;
    const size_t base_bytes = size_t(n) * n * 4 + nel * 64 +
                              (streamed ? tile_bytes * (has_delta ? 6 : 4) : activation_bytes * 2 + delta_bytes) +
                              (diag_j ? std::min(tile_bytes, activation_bytes) : 0) +
                              size_t(T) * 16 + size_t(TO) + (size_t(32) << 20);
    if ((!mode || strcmp(mode, "0")) && (base_bytes > budget || size_t(T) * 4 > budget - base_bytes)) {
        fprintf(stderr, "optiq-engine: workspace budget insufficient: %zu MiB free for %lld rows x %d and %lld tokens\n", budget >> 20, (long long) R, n, (long long) T);
        return -1;
    }
    // a big A is read by the DMA engine in place: it is scanned many times, and the staging copy on the CPU was the slower half.
    // Declared before the tiles: they drain their copies when they go, and only then may the range be unregistered
    oq_pinned_range pinned, pinned_S;
    oq_activation_tiles tiles;
    std::unique_ptr<oq_activation_tiles> tiles_delta;
    const bool in_place = sl->A && !sl->source && streamed && activation_bytes >= (size_t(4) << 30) && !getenv("OPTIQ_NO_PIN") && pinned.acquire(sl->A, activation_bytes);
    if (streamed) CK(sl->A16 && !sl->A && !sl->source ? tiles.init16(sl->A16, T, n, tile_bytes) : tiles.init(sl->A, T, n, tile_bytes, in_place, sl->source));
    if (streamed && has_delta) {
        tiles_delta = std::make_unique<oq_activation_tiles>();
        CK(tiles_delta->init16(sl->Ad, T, n, tile_bytes));
    }
    const int64_t TC = streamed ? tiles.capacity() : T;
    float *dX, *dE, *dD, *dt, *dc = nullptr, *dV = nullptr, *dA = nullptr, *dAd = nullptr, *dG = nullptr, *dAc_own = nullptr, *dA2 = nullptr, *dEg = nullptr;
    double * dU2 = nullptr;           // with the pull: the sum of u^2 of every row (u = the part of the output error that comes from the input)
    uint16_t * dS = nullptr;          // at most 16 MiB of BF16 residual drift, packed as [token tile][row chunk]
    uint8_t * dFirst = nullptr;       // with the pull: the first tokens of the sequences
    uint8_t * dMask = nullptr;        // with the pull: the tokens of a row (a chunk of rows) that the tail did not bring inside its bound
    unsigned long long * dCount = nullptr;   // and how many (row, token) pairs are left out of the pull, by each rule
    DA(dX, nel * 4); DA(dE, nel * 4); DA(dt, R * 4);
    CK(cudaMemcpy(dX, sl->x, nel * 4, cudaMemcpyHostToDevice));
    if (sl->t) CK(cudaMemcpy(dt, sl->t, R * 4, cudaMemcpyHostToDevice));
    else if (grp) return -2;
    if (sl->c) { DA(dc, T * 4); CK(cudaMemcpy(dc, sl->c, T * 4, cudaMemcpyHostToDevice)); }

    const bool keepA = !grp && sl->share_id != 0;
    const bool reuseA = keepA && g_sh.id == sl->share_id && g_sh.dev == sl->device && g_sh.T == T && g_sh.n == n && g_sh.dG && g_sh.streamed == streamed;
    if (reuseA) allocations.external += size_t(n) * n * 4 + (streamed ? 0 : size_t(T) * n * 4);
    if (reuseA) { dA = g_sh.dA; dG = g_sh.dG; }
    else {
        if (g_sh.dA || g_sh.dG) optiq_engine_release();
        CK(cudaSetDevice(sl->device));
        if (!streamed) {
            DA(dA, size_t(T) * n * 4);
            if (sl->source) {
                // Upload directly to resident device storage, without a host compaction.
                const auto & src = *sl->source;
                if (!src.row || src.width <= 0 || src.width > n) return -2;
                if (src.width < n) CK(cudaMemsetAsync(dA, 0, activation_bytes, cudaStreamPerThread));
                for (int64_t t = 0; t < T;) {
                    const int64_t run = src.span ? src.span(src.context, t, T - t) : 1;
                    if (run <= 0 || run > T - t) return -2;
                    const float * from = src.row(src.context, t);
                    if (src.width == n) {
                        CK(cudaMemcpyAsync(dA + size_t(t) * n, from, size_t(run) * n * 4, cudaMemcpyHostToDevice, cudaStreamPerThread));
                    } else {
                        CK(cudaMemcpy2DAsync(dA + size_t(t) * n, size_t(n) * 4, from, size_t(src.width) * 4,
                            size_t(src.width) * 4, run, cudaMemcpyHostToDevice, cudaStreamPerThread));
                    }
                    t += run;
                }
                CK(cudaStreamSynchronize(cudaStreamPerThread));
            } else if (!sl->A) {
                // bf16 inputs cross the bus at half the size and are widened on the device, a piece at a time (as the difference)
                const size_t total = size_t(T) * n, piece = std::min<size_t>(total, size_t(8) << 20);
                uint16_t * dpiece;
                DA(dpiece, piece * 2);
                for (size_t off = 0; off < total; off += piece) {
                    const size_t m = std::min(piece, total - off);
                    CK(cudaMemcpy(dpiece, sl->A16 + off, m * 2, cudaMemcpyHostToDevice));
                    oq_k_bf16_to_f32<<<(unsigned) ((m + 255) / 256), 256>>>(dpiece, dA + off, (int64_t) m);
                }
                CK(cudaGetLastError());
                dfree(dpiece);
            } else CK(cudaMemcpy(dA, sl->A, size_t(T) * n * 4, cudaMemcpyHostToDevice));
        }
        DA(dG, size_t(n) * n * 4);
    }
    if (has_delta && !streamed) {
        // the difference crosses the bus in bf16 and is widened on the device, a piece at a time
        DA(dAd, size_t(T) * n * 4);
        const size_t total = size_t(T) * n, piece = std::min<size_t>(total, size_t(8) << 20);
        uint16_t * dpiece;
        DA(dpiece, piece * 2);
        for (size_t off = 0; off < total; off += piece) {
            const size_t m = std::min(piece, total - off);
            CK(cudaMemcpy(dpiece, sl->Ad + off, m * 2, cudaMemcpyHostToDevice));
            oq_k_bf16_to_f32<<<(unsigned) ((m + 255) / 256), 256>>>(dpiece, dAd + off, (int64_t) m);
        }
        CK(cudaGetLastError());
        dfree(dpiece);
    }
    auto each_A = [&](auto && f) -> int {
        if (streamed) return tiles.each(f);
        return f(dA, int64_t(0), T);
    };
    if (dc) DA(dAc_own, size_t(TC) * n * 4);
    auto each_weighted_A = [&](auto && f) -> int {
        return each_A([&](const float * a, int64_t first, int64_t count) -> int {
            if (!dc) return f(a, first, count);
            k_scale_copy<<<nblk(count * n), 256>>>(dAc_own, a, count, n, dc + first);
            return f(dAc_own, first, count);
        });
    };
    if (!reuseA) {
        optiq_progress progress(progress_prefix + "Gram", T, show_progress, "tokens");
        const float a = 1.0f / (float) TO;
        if (each_weighted_A([&](const float * A, int64_t first, int64_t count) -> int {
            const float beta = first ? 1.0f : 0.0f;
            CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_T, n, n, (int) count, &a, A, n, A, n, &beta, dG, n));
            progress.advance(count);
            return 0;
        })) return -1;
        const char * shr = getenv("OPTIQ_SHRINK");
        const bool do_shrink = shr ? !strcmp(shr, "always") : T < n;
        if (do_shrink && shrink_gram(dG, T, n, TO, verbose, each_weighted_A)) return -1;
        CK(cudaStreamSynchronize(cudaStreamPerThread));
        progress.finish();
    }
    // D retains every token so the existing global tail objective is unchanged.
    // D covers all T tokens. The two tilted-weight buffers cover TC tokens.
    // Derive row capacity from their combined cost; leave a quarter of the remaining
    // budget for library workspaces and allocator granularity, not a fixed 256 MiB cap.
    const size_t row_bytes = size_t(T) * 4 + size_t(TC) * 8;
    const size_t output_budget = budget > base_bytes ? (budget - base_bytes) / 4 * 3 : 0;
    const int64_t RC = std::max<int64_t>(1, std::min<int64_t>(R, output_budget / row_bytes));
    DA(dD, size_t(RC) * T * 4);
    auto compute_D = [&](const float * E, int64_t rows, float * D, int64_t stride) {
        return gemm_source(streamed ? &tiles : nullptr, dA, T, n, E, rows, D, stride);
    };
    // D += alpha W Ad' for the weight rows W (the tensor on the vanilla input is W a_v = W a - W (a - a_v)): the part of the output error that
    // the quantization of the layers before this one put on the input, and that no weight of this tensor made. The same tiles, the same GEMM
    auto delta_gemm = [&](const float * W, int64_t rows, float * D, float alpha) {
        return gemm_source(tiles_delta.get(), dAd, T, n, W, rows, D, T, alpha, 1.0f);
    };
    // D += W Ad' for the rows [r0, r0 + rc) of the slice
    auto add_offset = [&](int64_t r0, int64_t rc, float * D) -> int {
        return delta_gemm(dX + (size_t) r0 * n, rc, D, 1.0f);
    };
    if (verbose || show_progress || streamed) fprintf(stderr, "optiq-engine: %s A, tile %lld tokens, D rows %lld/%lld (%zu MiB), A scans/eval %lld, budget %zu MiB\n",
        streamed ? "double-buffered" : "resident", (long long) TC, (long long) RC, (long long) R, (size_t(RC) * T * 4) >> 20,
        (long long) (streamed ? (R + RC - 1) / RC : 0), budget >> 20);
    if (!sl->t) {
        // J measures local quantization error on A, but its bound is the vanilla signal RMS(c W Av).
        // Reconstruct W Av = W A - W Ad; upstream drift must not redefine the reference signal.
        optiq_progress progress(progress_prefix + "BF16 reference", R, show_progress, "rows");
        double * dS; DA(dS, size_t(R) * 8);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (compute_D(dX + size_t(r0) * n, rc, dD, T)) return -1;
            if (has_delta && delta_gemm(dX + size_t(r0) * n, rc, dD, -1.0f)) return -1;
            if (dc) k_finish<<<nblk(rc * T), 256>>>(dD, T, rc, dc, nullptr, nullptr, 0, nullptr, 0);
            k_row_sumsq<256><<<(unsigned) rc, 256>>>(dD, T, dS + r0);
            progress.advance(rc);
        }
        k_sigma<<<nblk(R), 256>>>(dS, dt, R, double(T));
        float * dl1; DA(dl1, T * 4);
        if (each_A([&](const float * a, int64_t first, int64_t count) -> int {
            k_l1<<<nblk(count), 256>>>(a, count, n, dc ? dc + first : nullptr, dl1 + first);
            return 0;
        })) return -1;
        optiq_buffer<float> l1(size_t(T), 0.0f);
        CK(cudaMemcpy(l1.data(), dl1, size_t(T) * 4, cudaMemcpyDeviceToHost));
        double acc = 0; for (float v : l1) acc += double(v) * v;
        k_floor<<<nblk(R), 256>>>(dt, R, float(ldexp(1.0, -24) * sqrt(acc / double(T))));
        dfree(dl1); dfree(dS);
        progress.finish();
    }

    // state: the current one (what the kernels work on) and the best one of every row
    uint8_t *dq, *dls, *dlm, *bq, *bls, *blm;
    __half *dd, *ddm, *bd, *bdm;
    uint8_t * dB;
    robj * dO;
    uint8_t * dmask;
    int * drows;
    unsigned * dmaxg;
    float * dthr;
    DA(dq, nel); DA(dls, (size_t) R * nsb); DA(dlm, (size_t) R * nsb); DA(dd, (size_t) R * nb * 2); DA(ddm, (size_t) R * nb * 2);
    DA(bq, nel); DA(bls, (size_t) R * nsb); DA(blm, (size_t) R * nsb); DA(bd, (size_t) R * nb * 2); DA(bdm, (size_t) R * nb * 2);
    DA(dB, (size_t) R * nb * F.blk_bytes); DA(dO, R * sizeof(robj));
    DA(dmask, R); DA(drows, R * 4); DA(dmaxg, R * 4); DA(dthr, R * 4);
    const stp cur = { dq, dls, dlm, dd, ddm }, best = { bq, bls, blm, bd, bdm };
    std::vector<robj> hO(R), hB(R);

    // output group: the slice tokens, what the group holds outside of them, the slice taken out of the group
    int32_t * dtok = nullptr;
    uint8_t * dinm = nullptr;
    float *omaxp = nullptr, *omaxn = nullptr;
    double * osq = nullptr;
    float * Gd = grp ? grp->D : nullptr;
    auto unpack_start = [&](int si) -> int {
        CK(cudaMemcpy(dB, sl->starts[si], (size_t) R * nb * F.blk_bytes, cudaMemcpyHostToDevice));
        k_unpack<<<nblk(R * nb, 128), 128>>>(dB, F, R * nb, cur);
        if (getenv("OPTIQ_CHECK_START")) {          // the error of the unpacked start on the device against the weights rebuilt on the host
            k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
            optiq_buffer<float> e_dev(nel);
            CK(cudaMemcpy(e_dev.data(), dE, nel * 4, cudaMemcpyDeviceToHost));
            double worst = 0, ref = 0;
            int64_t nbad = 0;
            std::vector<int64_t> bad_rows;
            auto h16 = [](uint16_t v) { __half_raw hr; hr.x = v; return __half2float(__half(hr)); };
            const uint8_t * blk = (const uint8_t *) sl->starts[si];
            for (int64_t row = 0; row < R; ++row) for (int64_t b = 0; b < nb; ++b) {
                uint8_t qh[256], lsh[16], lmh[16];
                uint16_t dh_, dmh_;
                oq_unpack(F.type, blk + ((size_t) row * nb + b) * F.blk_bytes, qh, lsh, lmh, &dh_, &dmh_);
                for (int e = 0; e < QK; ++e) {
                    const int j = e >> F.sbs;
                    const float w = h16(dh_) * (float) ((int) lsh[j] - F.offs) * oq_value(F, qh[e]) - h16(dmh_) * (float) lmh[j];
                    const int64_t i = row * n + b * QK + e;
                    const double diff = std::fabs(e_dev[i] - (w - sl->x[i]));
                    if (diff > 1e-4) { if (nbad < 4) fprintf(stderr, "optiq-engine: CHECK row %lld block %lld weight %d: host q %d ls %d, error device %.5f host %.5f\n", (long long) row, (long long) b, e, (int) qh[e], (int) lsh[e >> F.sbs], e_dev[i], w - sl->x[i]); ++nbad; if (!bad_rows.empty() && bad_rows.back() == row) {} else bad_rows.push_back(row); }
                    worst = std::max(worst, diff);
                    ref = std::max(ref, (double) std::fabs(sl->x[i]));
                }
            }
            fprintf(stderr, "optiq-engine: CHECK start %d type %d: largest |error on the device - error on the host| %.3e (largest |x| %.3e), %lld of %lld weights differ, in %zu rows (the first: %lld)\n", si, F.type, worst, ref, (long long) nbad, (long long) nel, bad_rows.size(), bad_rows.empty() ? -1LL : (long long) bad_rows[0]);
        }
        return 0;
    };
    // G[rows][tok] += alpha c (A E') for the error E of the current state
    auto group_add_state = [&](float alpha) -> int {
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (compute_D(dE + (size_t) r0 * n, rc, dD, T)) return -1;
            k_scatter_add<<<nblk(rc * T), 256>>>(Gd, TO, dtok, dD, T, rc, r0, dc, alpha);
        }
        return 0;
    };
    // The slice leaves the group before the search, and the search allocates more (the tail, the J moves). When one of those
    // allocations fails for want of memory, the slice is put back from its start state (the same error, added with the opposite
    // sign; (g - s) + s is g only up to the rounding of the fp32 adds, as after any member) before the buffers go, and the member is not "touched"
    // any more: optiq_engine_run repeats it with a smaller workspace. Declared after the buffers it uses, so it runs before they are freed
    struct group_undo {
        std::function<int()> undo;
        bool armed = false;
        ~group_undo() {
            if (!armed || !oq_oom) return;
            if (undo() == 0) oq_group_touched = false;
        }
    } group_guard;
    if (grp) {
        DA(dtok, T * 4); DA(dinm, TO); DA(omaxp, R * 4); DA(omaxn, R * 4); DA(osq, R * 8); DA(dV, nel * 4);
        CK(cudaMemcpy(dtok, sl->tok, T * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dinm, 0, TO));
        k_mark<<<nblk(T), 256>>>(dinm, dtok, T);
        if (unpack_start(0)) return -1;
        oq_group_touched = true;                           // from here on the member is not repeated: the group changes
        if (group_add_state(-1.0f)) return -1;            // the slice leaves the group
        group_guard.undo = [&]() -> int { if (unpack_start(0)) return -1; return group_add_state(1.0f); };
        group_guard.armed = true;
        k_out_stats<256><<<(unsigned) R, 256>>>(Gd, TO, dinm, omaxp, omaxn, osq);
        // v = (c o A)' rest / TO, rest = what the group holds on the slice tokens
        const float a = 1.0f / (float) TO;
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            k_gather_grp<<<nblk(rc * T), 256>>>(dD, Gd, TO, dtok, T, rc, r0);
            if (each_weighted_A([&](const float * A, int64_t first, int64_t count) -> int {
                const float beta = first ? 1.0f : 0.0f;
                CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) rc, (int) count, &a, A, n, dD + first, (int) T, &beta, dV + size_t(r0) * n, n));
                return 0;
            })) return -1;
        }
        CK(cudaGetLastError());
    } else if (has_delta || sl->S) {
        // what the pull to the vanilla output needs (build_pull fills it: the linear term of kappa2, the sum of squares of the pull, the mask of the
        // tokens that are not pulled, and the counts for the log); dAc_own stays for it, the scaled copy of A that the weighted GEMMs read
        DA(dV, nel * 4); DA(dU2, (size_t) R * 8); DA(dCount, 4 * sizeof(unsigned long long));
        if (!sl->pull_head) DA(dMask, (size_t) RC * T);
        if (sl->S) DA(dS, size_t(16) << 20);             // one tile of the distance of the stream, read from the host as the rows of a chunk need it
        // the distance is read again for every chunk of rows, twice a call, as strided rows: from pinned pages the DMA engine
        // reads it directly (from pageable ones the driver stages every piece); a range another slice holds stays as it is
        const size_t s_bytes = sl->S ? (size_t(T - 1) * sl->S_ld + R) * 2 : 0;
        if (s_bytes >= (size_t(64) << 20) && !getenv("OPTIQ_NO_PIN")) pinned_S.acquire(sl->S, s_bytes);
        if (sl->first) { DA(dFirst, (size_t) T); CK(cudaMemcpy(dFirst, sl->first, (size_t) T, cudaMemcpyHostToDevice)); }
    }

    // E: the error rows of the launch (the ones D was built from); with the pull their energy gets the rest of the output error of the upstream
    auto objective = [&](int64_t r0, int64_t rc, const int * rowmap, robj * out, const float * tv, const float * E) {
        k_objective<256><<<(unsigned) rc, 256>>>(dD, T, TO, tv, out, Gd, TO, dinm, omaxp, omaxn, osq, rowmap, r0);
        if (dU2) k_pull_k2<<<(unsigned) rc, 128>>>(E, n, dV, rowmap, r0, dU2, TO, out);
    };
    // D of rows [r0, r0 + rc) of the current error (dE) into dD, or of the rows rowmap[0, rc) (device list)
    auto build_D = [&](int64_t r0, int64_t rc, const int * rowmap) -> int {
        const float * src = dE + (size_t) r0 * n;
        if (rowmap) {
            if (!dEg) DA(dEg, (size_t) RC * n * 4);
            k_gather_rows<<<nblk(rc * n), 256>>>(dEg, dE, rowmap, rc, n);
            src = dEg;
        }
        if (compute_D(src, rc, dD, T)) return -1;
        if (dc || grp) k_finish<<<nblk(rc * T), 256>>>(dD, T, rc, dc, Gd, dtok, TO, rowmap, r0);
        return 0;
    };
    optiq_progress * eval_progress = nullptr;
    auto eval = [&]() -> int {
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            if (build_D(r0, rc, nullptr)) return -1;
            objective(r0, rc, nullptr, dO + r0, dt, dE + (size_t) r0 * n);
            if (eval_progress) eval_progress->advance(rc);
        }
        CK(cudaGetLastError());
        CK(cudaMemcpy(hO.data(), dO, R * sizeof(robj), cudaMemcpyDeviceToHost));
        return 0;
    };
    // the objective of the rows rl (their device list is drows[b0 ...] when the caller uploaded it there), into hO
    robj * dOl = nullptr;
    DA(dOl, RC * sizeof(robj));
    auto eval_rows = [&](const std::vector<int> & rl) -> int {
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        for (size_t b0 = 0; b0 < rl.size(); b0 += RC) {
            const int64_t bc = std::min<int64_t>(RC, (int64_t) (rl.size() - b0));
            if (build_D(0, bc, drows + b0)) return -1;
            objective(0, bc, drows + b0, dOl, dt, dEg);                // (the error rows of the batch were gathered into dEg by build_D)
            std::vector<robj> ol(bc);
            CK(cudaMemcpy(ol.data(), dOl, bc * sizeof(robj), cudaMemcpyDeviceToHost));
            for (int64_t k = 0; k < bc; ++k) hO[rl[b0 + k]] = ol[k];
        }
        CK(cudaGetLastError());
        return 0;
    };
    // Keep only tile-sized workspaces. A head may span several ordinary row chunks;
    // its mask and projection must nevertheless be solved together, again after the tail.
    auto build_ray_pull = [&](bool after_tail) -> int {
        // Account for the caller's live buffers, and release these workspaces
        // before descent allocates its own row/tail state.
        oq_cuda_allocations temporary;
        temporary.limit = budget;
        temporary.external = allocations.external + allocations.allocated;
        float * dRayQ = nullptr, * dRayU = nullptr, * dRayTail = nullptr, * dRayAd = nullptr;
        uint16_t * dRayHalf = nullptr;
        uint8_t * dRayActive = nullptr, * dRayKeep = nullptr;
        const int head = sl->pull_head;
        const int64_t max_rows = std::max<int64_t>(head, RC);
        const int64_t rayRows = max_rows / head * head;
        const size_t available = temporary.external < budget ? budget - temporary.external : 0;
        const size_t bytes_per_token = size_t(rayRows) * 13 + (streamed ? size_t(n) * 6 : 0);
        const size_t capacity = std::min(size_t(8) << 20, available / 2) / bytes_per_token;
        if (!capacity) {
            fprintf(stderr, "optiq-engine: workspace budget insufficient for one masked-ray head tile\n");
            return -1;
        }
        const int64_t rayTC = std::min<int64_t>(TC, std::min(capacity, tile_bytes / (size_t(n) * 4)));
        DA(dRayQ, size_t(rayRows) * rayTC * 4);
        DA(dRayU, size_t(rayRows) * rayTC * 4);
        DA(dRayTail, size_t(rayRows) * rayTC * 4);
        DA(dRayKeep, size_t(rayRows) * rayTC);
        if (sl->pull_groups) {
            DA(dRayActive, size_t(R / head));
            CK(cudaMemcpy(dRayActive, sl->pull_groups, size_t(R / head), cudaMemcpyHostToDevice));
        }
        if (streamed) { DA(dRayAd, size_t(rayTC) * n * 4); DA(dRayHalf, size_t(rayTC) * n * 2); }
        const float a = 1.0f / (float) TO;
        CK(cudaMemset(dU2, 0, size_t(R) * sizeof(double)));
        return each_A([&](const float * A, int64_t first, int64_t count) -> int {
            for (int64_t off = 0; off < count; off += rayTC) {
                const int64_t tt = std::min(rayTC, count - off), t0 = first + off;
                const float * Ad = dAd ? dAd + size_t(t0) * n : dRayAd;
                if (streamed) {
                    CK(cudaMemcpy(dRayHalf, sl->Ad + size_t(t0) * n, size_t(tt) * n * 2, cudaMemcpyHostToDevice));
                    oq_k_bf16_to_f32<<<nblk(tt * n), 256>>>(dRayHalf, dRayAd, tt * n);
                }
                for (int64_t r0 = 0; r0 < R; r0 += rayRows) {
                    const int64_t rows = std::min(rayRows, R - r0);
                    const float * W = dX + size_t(r0) * n;
                    if (gemm_D(A + size_t(off) * n, tt, n, W, rows, dRayQ, tt)) return -1;
                    if (gemm_D(Ad, tt, n, W, rows, dRayU, tt)) return -1;
                    if (after_tail && gemm_D(A + size_t(off) * n, tt, n, dE + size_t(r0) * n, rows, dRayTail, tt)) return -1;
                    k_pull_ray_masked<<<dim3((unsigned) tt, (unsigned) (rows / head)), 128>>>(
                        dRayQ, dRayU, after_tail ? dRayTail : nullptr, dRayKeep,
                        tt, head, sl->pull_rms_eps, t0, r0, dt, dc, dFirst,
                        dRayActive ? dRayActive + r0 / head : nullptr, dCount);
                    k_pull_ray_stats<<<(unsigned) rows, 256>>>(dRayU, tt, t0, dc, dU2 + r0);
                    const float beta = t0 ? 1.0f : 0.0f;
                    CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) rows, (int) tt,
                        &a, A + size_t(off) * n, n, dRayU, (int) tt, &beta, dV + size_t(r0) * n, n));
                }
            }
            return 0;
        });
    };

    // The pull to the vanilla output of every row, u = c W Ad' ([row][token]): its sum of squares (dU2) and the linear term of kappa2 it adds,
    // v = (c A)' u / TO (dV), built as for a member of a group (there the rest of the group is that part). A token is left out of the pull of a row when
    //  - the pull alone puts it beyond t_r, the bound of the tail of the row (the size of its bf16 output): no weight of this tensor takes back an
    //    offset as large as the signal, the tail calls such a token an outlier, and the tail is what protects it; and, when the tail has been
    //    searched (after_tail),
    //  - its own error is still beyond t_r: the tail could not bring it inside, and the energy will not.
    // Both are the bound the search already has: no constant. The error of the state in dE is the one the second rule looks at
    auto build_pull = [&](bool after_tail) -> int {
        if (!has_delta && !sl->S) return 0;
        const float a = 1.0f / (float) TO;
        CK(cudaMemset(dCount, 0, 4 * sizeof(unsigned long long)));
        if (sl->pull_head > 0) {
            if (build_ray_pull(after_tail)) return -1;
        } else for (int64_t r0 = 0; r0 < R; r0 += RC) {
            const int64_t rc = std::min(RC, R - r0);
            const uint8_t * mask = nullptr;
            if (after_tail) {
                if (build_D(r0, rc, nullptr)) return -1;
                k_mask_over<<<(unsigned) rc, 256>>>(dD, T, dt, r0, dMask);
                mask = dMask;
            }
            CK(cudaMemset(dD, 0, (size_t) rc * T * 4));
            if (has_delta && add_offset(r0, rc, dD)) return -1;
            if (dc) k_finish<<<nblk(rc * T), 256>>>(dD, T, rc, dc, nullptr, nullptr, 0, nullptr, 0);
            if (dS) {
                const int64_t tt_max = std::max<int64_t>(1, std::min<int64_t>(T, (size_t(16) << 20) / ((size_t) rc * 2)));
                for (int64_t t0 = 0; t0 < T; t0 += tt_max) {
                    const int64_t tt = std::min(tt_max, T - t0);
                    CK(cudaMemcpy2D(dS, (size_t) rc * 2, sl->S + t0 * sl->S_ld + r0, (size_t) sl->S_ld * 2, (size_t) rc * 2, (size_t) tt, cudaMemcpyHostToDevice));
                    k_add_drift<<<nblk(rc * tt), 256>>>(dD, dS, T, rc, t0, tt);
                }
            }
            k_pull_clip<<<(unsigned) rc, 256>>>(dD, T, dt, r0, mask, dFirst, dCount);
            k_row_sumsq<256><<<(unsigned) rc, 256>>>(dD, T, dU2 + r0);
            if (each_weighted_A([&](const float * A, int64_t first, int64_t count) -> int {
                const float beta = first ? 1.0f : 0.0f;
                CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) rc, (int) count, &a, A, n, dD + first, (int) T, &beta, dV + size_t(r0) * n, n));
                return 0;
            })) return -1;
        }
        CK(cudaGetLastError());
        if (verbose) {
            unsigned long long c[4];
            CK(cudaMemcpy(c, dCount, sizeof(c), cudaMemcpyDeviceToHost));
            fprintf(stderr, "optiq-engine: pull %s: left out of %lld (row, token) pairs: %llu by the pull beyond the bound, %llu more by the error the tail left; "
                            "first tokens of the sequences (always left out): %llu, of them the bound alone would have left out %llu\n",
                    after_tail ? "after the tail" : "at the start", (long long) R * (long long) T, c[0], c[1], c[2] + c[3], c[2]);
        }
        return 0;
    };
    auto better = [](const robj & a, const robj & b) {          // lexicographic: J, then kappa2
        const bool ia = std::isinf(a.J) && a.J < 0, ib = std::isinf(b.J) && b.J < 0;
        if (ia != ib) return ia;
        if (!ia && a.J != b.J) return a.J < b.J - 1e-9 * fabs(b.J);
        return a.k2 < b.k2 * (1 - 1e-7);
    };
    auto copy_to_best = [&](const std::vector<int> & rows) -> int {     // rows of the current state become their best
        if (rows.empty()) return 0;
        std::vector<uint8_t> m(R, 0);
        for (int r : rows) m[r] = 1;
        CK(cudaMemcpy(dmask, m.data(), R, cudaMemcpyHostToDevice));
        k_copy_rows<<<(unsigned) R, 256>>>(dmask, n, nsb, QK, best, cur);
        return 0;
    };
    auto load_best = [&]() -> int {
        CK(cudaMemcpy(dq, bq, nel, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dls, bls, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dlm, blm, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dd, bd, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(ddm, bdm, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        return 0;
    };
    auto store_best_all = [&]() -> int {
        CK(cudaMemcpy(bq, dq, nel, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(bls, dls, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(blm, dlm, (size_t) R * nsb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(bd, dd, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(bdm, ddm, (size_t) R * nb * 2, cudaMemcpyDeviceToDevice));
        return 0;
    };

    if (build_pull(false)) return -1;

    // ---- starts: per row the better of the given quantizations
    optiq_progress start_progress(progress_prefix + "evaluate starts", R * sl->n_starts, show_progress, "rows");
    eval_progress = &start_progress;
    for (int si = 0; si < sl->n_starts; ++si) {
        if (unpack_start(si)) return -1;
        if (eval()) return -1;
        if (si == 0) {
            hB = hO;
            if (store_best_all()) return -1;
            continue;
        }
        std::vector<int> take;
        for (int64_t r = 0; r < R; ++r) if (better(hO[r], hB[r])) { hB[r] = hO[r]; take.push_back((int) r); }
        if (verbose) fprintf(stderr, "optiq-engine: start %d better than the first one on %zu of %lld rows\n", si, take.size(), (long long) R);
        if (copy_to_best(take)) return -1;
    }
    eval_progress = nullptr;
    start_progress.finish();
    auto broken = [&](const robj & o) { return !(std::isinf(o.J) && o.J < 0); };
    rep->start_broken = 0;
    for (int64_t r = 0; r < R; ++r) rep->start_broken += broken(hB[r]);
    if (verbose) fprintf(stderr, "optiq-engine: %lld rows x %d, %lld tokens (%lld of the output): starts %.3f s, broken rows %lld\n",
                         (long long) R, n, (long long) T, (long long) TO, since(t_start), (long long) rep->start_broken);
    auto t_p1 = clk();

    // ---- phase 1: rows with broken tokens descend on J (codes, second order on the exact tilted distribution,
    //      batches verified on the exact J with a line search over the share of moves)
    rep->j_iters = 0;
    rep->j_probe_rows = rep->j_probe_rows_full = 0;
    rep->j_model_rows = rep->j_retired_rows = 0;
    optiq_progress tail_progress(progress_prefix + "tail J search", 0, show_progress);
    // OPTIQ_SEQ_SEARCH evaluates probes individually; otherwise a packet of probes shares a pass over A.
    const bool seq_search = getenv("OPTIQ_SEQ_SEARCH") != nullptr;
    const bool j_exact = getenv("OPTIQ_J_EXACT") != nullptr;
    const bool need_diag_j = diag_j;
    std::vector<uint8_t> j_retired(R, 0);                  // local to this call; a later expert sweep has a different rest
    auto restore_j = [&](const int * rows, int count) -> int {
        k_restore_j_rows<<<(unsigned) count, 256>>>(rows, n, nsb, F.grid, cur, best);
        CK(cudaGetLastError());
        return 0;
    };
    // Stop after OPTIQ_J_STALL iterations without a new minimum broken-row count (0 disables this limit).
    const int j_stall = getenv("OPTIQ_J_STALL") ? atoi(getenv("OPTIQ_J_STALL")) : 4;
    size_t best_count = SIZE_MAX;
    int stall = 0;
    // the grid types: with the moves of the units, every iteration also proposes the joint move of every sub-block (ls and entries together), from
    // the same pass over A; a sub-block takes the one of the two that the model rates higher (k_grid_j_arbiter)
    const bool joint_on = F.grid;
    for (int it = 0; it < 64; ++it) {
        std::vector<int> brk;
        size_t broken_count = 0;
        for (int64_t r = 0; r < R; ++r) if (broken(hB[r])) {
            ++broken_count;
            if (!j_retired[r]) brk.push_back((int) r);
        }
        if (!broken_count) break;
        // Retirement is not progress: stall counts all broken rows, including
        // retired rows with no positive model proposal.
        if (broken_count < best_count) { best_count = broken_count; stall = 0; }
        else if (j_stall > 0 && ++stall >= j_stall) break;
        if (brk.empty()) break;
        if (grp && !getenv("OPTIQ_J_ALLROWS")) {
            // A member changes the error only on the tokens of its slice, while a row of the group is broken by its worst token of
            // the whole group. A broken row with no violating token in the slice cannot be mended by any move here: the member
            // whose slice holds the violator does it. Only the rows with a violator in the slice are searched.
            if (load_best()) return -1;
            k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
            CK(cudaMemcpy(drows, brk.data(), brk.size() * 4, cudaMemcpyHostToDevice));
            uint8_t * dflag; DA(dflag, RC);
            std::vector<int> mine;
            optiq_buffer<uint8_t> fl(RC);
            for (size_t b0 = 0; b0 < brk.size(); b0 += (size_t) RC) {
                const int64_t bc = std::min<int64_t>(RC, (int64_t) (brk.size() - b0));
                if (build_D(0, bc, drows + b0)) return -1;
                k_slice_violators<<<(unsigned) bc, 256>>>(dD, T, drows + b0, dt, dflag);
                CK(cudaMemcpy(fl.data(), dflag, bc, cudaMemcpyDeviceToHost));
                for (int64_t k = 0; k < bc; ++k) if (fl[k]) mine.push_back(brk[b0 + k]);
            }
            dfree(dflag);
            if (verbose && it == 0) fprintf(stderr, "optiq-engine: broken rows %zu, with a violator in the slice %zu\n", brk.size(), mine.size());
            brk.swap(mine);
            if (brk.empty()) break;
        }
        tail_progress.set(it + 1);
        if (show_progress) fprintf(stderr, "progress [%stail J] iteration %d/64 max, broken rows %zu/%lld\n", progress_prefix.c_str(), it + 1, brk.size(), (long long) R);
        if (load_best()) return -1;
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        const int nr = (int) brk.size();
        rep->j_model_rows += nr;
        CK(cudaMemcpy(drows, brk.data(), nr * 4, cudaMemcpyHostToDevice));
        float *dGJ, *dHJ = nullptr, *dW1, *dW2;
        robj * dlo;
        DA(dGJ, (size_t) nr * n * 4);
        if (need_diag_j) DA(dHJ, (size_t) nr * n * 4);
        const int nunit_j = n / 8;
        // Grid types: tilted curvature on units [nr][unit][36], and in exact mode the shortlist of each unit (the
        // codes of its OQ_J_SHORT best candidates by the model), the sums of the exact bound over the tokens (2 sides each) and the move that a unit
        // takes with its gain (the best candidate by the exact bound)
        float *dHB = nullptr, *dacc = nullptr, *dug = nullptr;
        int *dsc = nullptr, *duc = nullptr;
        // the joint moves of the sub-blocks: the blocks of the Hessian of the batch [row][sub-block][SB (SB + 1) / 2], the pairs of a sub-block
        // for the tokens of a tile, the entries of the groups of every sub-block (the gains and the new ls go to dug and duc, one per sub-block)
        float *dHS = nullptr, *dPS = nullptr, *dugs = nullptr;
        int * duls = nullptr;
        uint16_t * dje = nullptr;
        const int sb_j = 1 << F.sbs, np_j = sb_j * (sb_j + 1) / 2, nsb_j = n >> F.sbs;
        if (F.grid) {
            DA(dHB, (size_t) nr * nunit_j * 36 * 4);
            if (j_exact) {
                DA(dsc, (size_t) nr * nunit_j * OQ_J_SHORT * 4);
                DA(dacc, (size_t) nr * nunit_j * OQ_J_SHORT * 2 * 4);
            }
            DA(dug, (size_t) nr * nunit_j * 4); DA(duc, (size_t) nr * nunit_j * 4);
        }
        if (joint_on) {
            DA(dHS, (size_t) RC * nsb_j * np_j * 4); DA(dPS, (size_t) TC * np_j * 4);
            DA(dje, (size_t) nr * nsb_j * (sb_j / F.gw) * 2);
            DA(dugs, (size_t) nr * nsb_j * 4); DA(duls, (size_t) nr * nsb_j * 4);
        }
        const size_t ngrid_j = F.type == OQ_IQ2_XXS ? 256 : F.type == OQ_IQ2_XS ? 512 : F.type == OQ_IQ2_S ? 1024 : F.type == OQ_IQ3_XXS ? 256 : 512;
        // Rank units by the tilted model; exact mode refines their shortlist scores with a second pass over A.
        auto grid_prepare = [&](int b0, int bc) -> int {
            #define OQ_JS_N(T_, S_) k_grid_j_short<T_, 128, S_><<<(unsigned) bc, 128, ngrid_j * 8>>>(drows, b0, n, F, dHB, dGJ, dq, dls, dd, dsc, dug, duc)
            #define OQ_JS(T_) do { if (j_exact) { OQ_JS_N(T_, OQ_J_SHORT); } else { OQ_JS_N(T_, 1); } } while (0)
            switch (F.type) {
                case OQ_IQ2_XXS: OQ_JS(OQ_IQ2_XXS); break;
                case OQ_IQ2_XS:  OQ_JS(OQ_IQ2_XS);  break;
                case OQ_IQ2_S:   OQ_JS(OQ_IQ2_S);   break;
                case OQ_IQ3_XXS: OQ_JS(OQ_IQ3_XXS); break;
                default:         OQ_JS(OQ_IQ3_S);   break;
            }
            #undef OQ_JS
            #undef OQ_JS_N
            CK(cudaGetLastError());
            // Optional exact shortlist scoring needs one additional input scan per row batch.
            if (!j_exact) return 0;
            CK(cudaMemset(dacc + (size_t) b0 * nunit_j * OQ_J_SHORT * 2, 0, (size_t) bc * nunit_j * OQ_J_SHORT * 2 * 4));
            if (each_A([&](const float * A, int64_t first, int64_t count) -> int {
                const dim3 grid((unsigned) nunit_j, (unsigned) bc);
                #define OQ_JX(T_) k_grid_j_exact<T_, 128><<<grid, 128>>>(A, count, first, n, F, b0, drows, dsc, dq, dls, dd, dD, T, TO, dc, dlo, dacc)
                switch (F.type) {
                    case OQ_IQ2_XXS: OQ_JX(OQ_IQ2_XXS); break;
                    case OQ_IQ2_XS:  OQ_JX(OQ_IQ2_XS);  break;
                    case OQ_IQ2_S:   OQ_JX(OQ_IQ2_S);   break;
                    case OQ_IQ3_XXS: OQ_JX(OQ_IQ3_XXS); break;
                    default:         OQ_JX(OQ_IQ3_S);   break;
                }
                #undef OQ_JX
                return 0;
            })) return -1;
            k_grid_j_fin<<<(unsigned) bc, 128>>>(dsc, dacc, dlo, b0, nunit_j, dug, duc);
            CK(cudaGetLastError());
            return 0;
        };
        DA(dW1, size_t(RC) * TC * 4); DA(dW2, size_t(RC) * TC * 4); DA(dlo, RC * sizeof(robj));
        // a resident A is cut into pieces of a tile for this pass: the squares are made one piece at a time
        const int64_t j_tokens = std::max<int64_t>(1, std::min<int64_t>(T, int64_t(tile_bytes / (size_t(n) * 4))));
        if (need_diag_j && !dA2) DA(dA2, size_t(streamed ? TC : j_tokens) * n * 4);
        auto each_A_j = [&](auto && f) -> int {
            if (streamed || !need_diag_j) return each_A(f);
            for (int64_t off = 0; off < T; off += j_tokens) {
                if (f(dA + size_t(off) * n, off, std::min(j_tokens, T - off))) return -1;
            }
            return 0;
        };
        for (int b0 = 0; b0 < nr; b0 += (int) RC) {
            const int bc = int(std::min<int64_t>(RC, nr - b0));
            if (build_D(0, bc, drows + b0)) return -1;
            std::vector<robj> lo(bc);
            for (int k = 0; k < bc; ++k) lo[k] = hB[brk[b0 + k]];
            CK(cudaMemcpy(dlo, lo.data(), bc * sizeof(robj), cudaMemcpyHostToDevice));
            if (each_A_j([&](const float * A, int64_t first, int64_t count) -> int {
                if (need_diag_j) k_square<<<nblk(count * n), 256>>>(A, dA2, count * n);
                dim3 grid(unsigned(std::min<int64_t>((count + 255) / 256, 2048)), unsigned(bc));
                k_tilt_weights<<<grid, 256>>>(dD, count, TO, dlo, dW1, dW2, T, first);
                if (dc) {
                    k_scale_rows_by<<<nblk(int64_t(bc) * count), 256>>>(dW1, count, bc, dc + first);
                    k_scale_rows_by<<<nblk(int64_t(bc) * count), 256>>>(dW2, count, bc, dc + first);
                    k_scale_rows_by<<<nblk(int64_t(bc) * count), 256>>>(dW2, count, bc, dc + first);
                }
                const float beta = first ? 1.0f : 0.0f;
                CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, bc, (int) count, &one, A, n, dW1, (int) count, &beta, dGJ + size_t(b0) * n, n));
                if (need_diag_j) CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, bc, (int) count, &one, dA2, n, dW2, (int) count, &beta, dHJ + size_t(b0) * n, n));
                if (joint_on) {                     // the block of the Hessian of every sub-block, over all its weights (the batch only: it is used up by the batch)
                    for (int sj = 0; sj < nsb_j; ++sj) {
                        k_sub_pairs<<<nblk(count), 256>>>(A, count, n, sj * sb_j, sb_j, dPS);
                        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, np_j, bc, (int) count, &one, dPS, np_j, dW2, (int) count, &beta,
                                       dHS + (size_t) sj * np_j, nsb_j * np_j));
                    }
                }
                return 0;
            })) return -1;
            if (F.grid) {
                k_unit_hessian<<<dim3((unsigned) nunit_j, (unsigned) bc), 64>>>(dHS, b0, nunit_j, sb_j, dHB);
                CK(cudaGetLastError());
            }
            if (F.grid && grid_prepare(b0, bc)) return -1;
            if (joint_on) {
                #define OQ_JP(T_) k_grid_j_joint_prep<T_, 128><<<dim3((unsigned) nsb_j, (unsigned) bc), 128, ngrid_j * 8>>>(dX, drows, b0, n, F, dHS, dGJ, dq, dls, dd, dugs, duls, dje)
                switch (F.type) {
                    case OQ_IQ2_XXS: OQ_JP(OQ_IQ2_XXS); break;
                    case OQ_IQ2_XS:  OQ_JP(OQ_IQ2_XS);  break;
                    case OQ_IQ2_S:   OQ_JP(OQ_IQ2_S);   break;
                    case OQ_IQ3_XXS: OQ_JP(OQ_IQ3_XXS); break;
                    default:         OQ_JP(OQ_IQ3_S);   break;
                }
                #undef OQ_JP
                CK(cudaGetLastError());
            }
        }
        if (joint_on) {                             // every sub-block takes the moves of its units or its joint move, by the model
            k_grid_j_arbiter<<<(unsigned) nr, 128>>>(nr, nunit_j, nsb_j, sb_j / 8, dug, duc, dugs, duls);
            CK(cudaGetLastError());
        }
        CK(cudaMemset(dmaxg, 0, nr * 4));
        dim3 gm((n + 255) / 256, nr);
        // the codes move one element at a time; the grid types move units of 8 weights (the best move of every unit is in dug / duc)
        auto j_gain_launch = [&]() {
            if (!F.grid) { k_j_maxgain<<<gm, 256>>>(drows, nr, n, F, dGJ, dHJ, dq, dls, dd, dmaxg); return; }
            k_grid_j_maxgain<<<(unsigned) nr, 128>>>(nr, nunit_j, dug, dmaxg);
            if (joint_on) k_grid_j_maxgain<<<(unsigned) nr, 128>>>(nr, nsb_j, dugs, dmaxg);
        };
        // active contains indices into brk and its fixed model arrays, NOT global row IDs.
        // Keep those arrays in place: rebuilding them would change the proposed moves.
        auto j_moves_launch = [&](const int * active = nullptr, int count = 0) {
            const int launch_rows = active ? count : nr;
            if (!F.grid) { k_j_moves<<<dim3((n + 255) / 256, launch_rows), 256>>>(drows, nr, n, F, dGJ, dHJ, dthr, dmaxg, dq, dls, dd, active); return; }
            if (joint_on) {
                #define OQ_JJ(T_) k_grid_j_jmoves<T_, 128><<<(unsigned) launch_rows, 128>>>(drows, nr, n, F, dthr, dmaxg, dq, dls, dugs, duls, dje, active)
                switch (F.type) {
                    case OQ_IQ2_XXS: OQ_JJ(OQ_IQ2_XXS); break;
                    case OQ_IQ2_XS:  OQ_JJ(OQ_IQ2_XS);  break;
                    case OQ_IQ2_S:   OQ_JJ(OQ_IQ2_S);   break;
                    case OQ_IQ3_XXS: OQ_JJ(OQ_IQ3_XXS); break;
                    default:         OQ_JJ(OQ_IQ3_S);   break;
                }
                #undef OQ_JJ
            }
            #define OQ_JM(T_) k_grid_j_moves<T_, 128><<<(unsigned) launch_rows, 128>>>(drows, nr, n, F, dthr, dmaxg, dq, dug, duc, active)
            switch (F.type) {
                case OQ_IQ2_XXS: OQ_JM(OQ_IQ2_XXS); break;
                case OQ_IQ2_XS:  OQ_JM(OQ_IQ2_XS);  break;
                case OQ_IQ2_S:   OQ_JM(OQ_IQ2_S);   break;
                case OQ_IQ3_XXS: OQ_JM(OQ_IQ3_XXS); break;
                default:         OQ_JM(OQ_IQ3_S);   break;
            }
            #undef OQ_JM
        };
        j_gain_launch();
        // Exhausting the finite threshold grid is not a no-move certificate.
        // Keep rows with positive proposals eligible for the next model/search.
        // Only a row for which the move kernels cannot change anything may retire.
        std::vector<unsigned> j_maxgain(nr);
        CK(cudaMemcpy(j_maxgain.data(), dmaxg, size_t(nr) * sizeof(unsigned), cudaMemcpyDeviceToHost));
        std::vector<float> thr(nr, 0.0f);
        std::vector<char> done(nr, 0);
        bool any = false;
        if (seq_search) {
            for (int tr = 0; tr < 16; ++tr) {
                if (restore_j(drows, nr)) return -1;
                CK(cudaMemcpy(dthr, thr.data(), nr * 4, cudaMemcpyHostToDevice));
                j_moves_launch();
                if (eval_rows(brk)) return -1;
                std::vector<int> keep;
                bool pending = false;
                for (int k = 0; k < nr; ++k) {
                    if (done[k]) continue;
                    const int r = brk[k];
                    if (better(hO[r], hB[r])) { hB[r] = hO[r]; keep.push_back(r); done[k] = 1; any = true; }
                    else { thr[k] = 1.0f - 0.5f * (1.0f - thr[k]); pending = pending || thr[k] < 1.0f - 1.0f / 4096; }
                }
                if (copy_to_best(keep)) return -1;
                ++rep->j_iters;
                rep->j_probe_rows += nr;
                rep->j_probe_rows_full += nr;
                if (!pending) break;
            }
            for (int k = 0; k < nr; ++k) if (!done[k] && j_maxgain[k] == 0) {
                j_retired[brk[k]] = 1;
                ++rep->j_retired_rows;
            }
        } else {
            // The probes of the line search depend only on the best state and on their own threshold (0, 1/2, 3/4, ... up to
            // 1 - 1/4096: twelve of them), never on the other probes, so a group of them is made one after the other (the
            // moves are cheap), their errors are stacked, and one pass over A gives the objective of all of them: the old
            // way read A once per probe to evaluate a few rows. The first probe that is better wins, as before.
            constexpr int NCMAX = 12;
            float thr_c[NCMAX + 1];
            thr_c[0] = 0.0f;
            for (int c = 0; c < NCMAX; ++c) thr_c[c + 1] = 1.0f - 0.5f * (1.0f - thr_c[c]);
            // the room that is left in the budget now, not a share of the whole of it: what the rows of D and the J buffers hold is live
            const size_t live_now = allocations.external + allocations.allocated;
            const size_t left_now = allocations.limit > live_now ? allocations.limit - live_now : 0;
            const size_t e_cap = std::min<size_t>(size_t(512) << 20, left_now / 2);
            const int ncg = int(std::min<size_t>(6, std::max<size_t>(1, e_cap / (size_t(nr) * n * 4))));
            float * dEc = nullptr; int * dmapc = nullptr, * dactive = nullptr;
            DA(dEc, size_t(ncg) * nr * n * 4); DA(dmapc, size_t(ncg) * nr * 4);
            DA(dactive, size_t(nr) * 4);
            std::vector<int> active, mp(size_t(ncg) * nr);
            active.reserve(nr);
            optiq_buffer<robj> hOc(size_t(ncg) * nr);
            std::vector<int> chosen(nr, -1), keep;
            auto pending = [&]() { for (int k = 0; k < nr; ++k) if (chosen[k] < 0) return true; return false; };
            for (int c0 = 0; c0 < NCMAX && pending(); c0 += ncg) {
                const int cn = std::min(ncg, NCMAX - c0);
                active.clear();
                for (int k = 0; k < nr; ++k) if (chosen[k] < 0) active.push_back(k);
                const int na = (int) active.size();
                // Stable compaction preserves probe order per row. The first map indexes
                // the fixed model; the repeated global map serves errors, group rest and t.
                const int * model_rows = na < nr ? dactive : nullptr;
                if (model_rows) CK(cudaMemcpy(dactive, active.data(), size_t(na) * 4, cudaMemcpyHostToDevice));
                for (int cc = 0; cc < cn; ++cc) for (int a = 0; a < na; ++a) mp[size_t(cc) * na + a] = brk[active[a]];
                CK(cudaMemcpy(dmapc, mp.data(), size_t(cn) * na * 4, cudaMemcpyHostToDevice));
                for (int cc = 0; cc < cn; ++cc) {
                    if (restore_j(dmapc, na)) return -1;
                    std::vector<float> uni(nr, thr_c[c0 + cc]);
                    CK(cudaMemcpy(dthr, uni.data(), nr * 4, cudaMemcpyHostToDevice));
                    j_moves_launch(model_rows, na);
                    k_err<<<nblk(int64_t(na) * n), 256>>>(dX, n, F, int64_t(na) * n, cur, dEc + size_t(cc) * na * n, dmapc);
                }
                const int64_t total_rows = int64_t(cn) * na;
                for (int64_t s0 = 0; s0 < total_rows; s0 += RC) {
                    const int64_t rc = std::min<int64_t>(RC, total_rows - s0);
                    if (compute_D(dEc + size_t(s0) * n, rc, dD, T)) return -1;
                    if (dc || grp) k_finish<<<nblk(rc * T), 256>>>(dD, T, rc, dc, Gd, dtok, TO, dmapc + s0, 0);
                    objective(0, rc, dmapc + s0, dOl, dt, dEc + size_t(s0) * n);
                    std::vector<robj> ol(rc);
                    CK(cudaMemcpy(ol.data(), dOl, rc * sizeof(robj), cudaMemcpyDeviceToHost));
                    for (int64_t k = 0; k < rc; ++k) hOc[size_t(s0 + k)] = ol[k];
                }
                CK(cudaGetLastError());
                for (int a = 0; a < na; ++a) {
                    const int k = active[a];
                    if (chosen[k] >= 0) continue;
                    const int r = brk[k];
                    for (int cc = 0; cc < cn; ++cc) {
                        const robj & o = hOc[size_t(cc) * na + a];
                        if (better(o, hB[r])) { hB[r] = o; chosen[k] = c0 + cc; keep.push_back(r); any = true; break; }
                    }
                }
                rep->j_iters += cn;
                rep->j_probe_rows += int64_t(cn) * na;
                rep->j_probe_rows_full += int64_t(cn) * nr;
            }
            if (!keep.empty()) {                     // the state of the winning probes: the same moves with their thresholds
                std::vector<float> fin(nr, 0.0f);
                for (int k = 0; k < nr; ++k) if (chosen[k] >= 0) fin[k] = thr_c[chosen[k]];
                if (load_best()) return -1;
                CK(cudaMemcpy(dthr, fin.data(), nr * 4, cudaMemcpyHostToDevice));
                j_moves_launch();
                if (copy_to_best(keep)) return -1;
            }
            // Rejected proposals are not convergence: preserve their retries.
            // Retire only rows with no positive proposal at all.
            for (int k = 0; k < nr; ++k) if (chosen[k] < 0 && j_maxgain[k] == 0) {
                j_retired[brk[k]] = 1;
                ++rep->j_retired_rows;
            }
            dfree(dEc); dfree(dmapc); dfree(dactive);
        }
        dfree(dGJ); dfree(dHJ); dfree(dW1); dfree(dW2); dfree(dlo);
        if (dug) dfree(dug);
        if (duc) dfree(duc);
        if (dHB) dfree(dHB);
        if (dsc) dfree(dsc);
        if (dacc) dfree(dacc);
        if (dHS) dfree(dHS);
        if (dPS) dfree(dPS);
        if (dje) dfree(dje);
        if (dugs) dfree(dugs);
        if (duls) dfree(duls);
        if (!any) break;
    }

    tail_progress.finish();
    if (verbose) {
        int64_t b = 0;
        for (int64_t r = 0; r < R; ++r) b += broken(hB[r]);
        fprintf(stderr, "optiq-engine: phase 1 %.3f s, %d batches, broken rows %lld\n", since(t_p1), rep->j_iters, (long long) b);
        fprintf(stderr, "optiq-engine: J probe rows %lld / %lld without compaction\n", (long long) rep->j_probe_rows, (long long) rep->j_probe_rows_full);
        fprintf(stderr, "optiq-engine: J model rows %lld, retired unchanged rows %lld\n", (long long) rep->j_model_rows, (long long) rep->j_retired_rows);
    }
    auto t_p2 = clk();

    // The tail has been searched: the tokens it left beyond its bound leave the pull too, and the energy of every row is taken again with it
    if (has_delta || sl->S) {
        if (load_best()) return -1;
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        if (build_pull(true)) return -1;
        if (eval()) return -1;
        hB = hO;

        // The final pull is now encoded in dV and dU2. Its inputs and clipping workspace
        // are no longer read by eval or kappa2 descent; release them before phase 2 allocates.
        dfree(dAd); dfree(dMask); dfree(dFirst); dfree(dS); dfree(dCount);
        dAd = nullptr; dMask = nullptr; dFirst = nullptr; dS = nullptr; dCount = nullptr;
        if (tiles_delta) {
            tiles_delta.reset();                         // drains copies and frees the bf16 slots and widening buffer
            allocations.external -= 2 * std::min(tile_bytes, activation_bytes);
        }
    }

    // ---- phase 2: rows are independent and G, V and the group rest stay fixed.
    // A rejected row keeps its old state: retrying that same descent cannot help.
    // Only accepted rows can have a new candidate on the next pass.
    std::vector<int> active(R);
    for (int64_t r = 0; r < R; ++r) active[r] = (int) r;
    // up to 4096 weights a row goes to the register kernel (g, w_d and w_m in shared memory), wider rows to the plain one
    // the shared memory of the device bounds what a kernel may ask for: the static part of the kernel and the dynamic request together
    int smem_optin = 0, dev_now = 0;
    CK(cudaGetDevice(&dev_now));
    CK(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_now));
    auto fits = [&](const void * fn, size_t dyn) {
        cudaFuncAttributes fa;
        return cudaFuncGetAttributes(&fa, fn) == cudaSuccess && fa.sharedSizeBytes + dyn <= (size_t) smem_optin;
    };
    bool reg_kernel = (n == 512 || n == 1024 || n == 2048 || n == 4096) && !getenv("OPTIQ_PLAIN_KERNEL") && !F.grid;     // (the grid types have the plain kernel only)
    const size_t smem_reg = (size_t) ((F.has_min ? 4 : 3) * n + n / F.SB + 4) * 4;
    if (reg_kernel) {                                   // (a device with less shared memory takes the plain kernel for the rows the register kernel does not fit)
        const size_t zsm = (size_t) (((n == 512 ? (1 + (F.has_min ? 2 : 1) * nb + 1) * n : 0) + n / F.SB + 4) * 4);
        reg_kernel = n == 512  ? fits((const void *) k_k2_reg<128, 4, 4, false>, smem_reg) && fits((const void *) k_k2_reg<128, 4, 4, true>, zsm)
                   : n == 1024 ? fits((const void *) k_k2_reg<128, 8, 3, false>, smem_reg)
                   : n == 2048 ? fits((const void *) k_k2_reg<256, 8, 2, false>, smem_reg)
                               : fits((const void *) k_k2_reg<256, 16, 1, false>, smem_reg);
    }
    const size_t smem = reg_kernel ? smem_reg : (size_t) 2 * n * 4;                // plain: g and e (and for n <= 4096 w_d, w_m below)
    // a row of a few hundred weights gives a thread only a couple of elements per move and the move is a chain of barriers:
    // half the threads per row means twice the rows in flight on an SM
    const bool small_rows = n <= 1024;
    const void * plain_fn = small_rows ? (const void *) k_k2_descent<128> : (const void *) k_k2_descent<256>;
    const size_t smem_w = (size_t) (F.has_min ? 4 : 3) * n * 4;                    // mode 0: g, e, w_d (and w_m)
    int plain_mode = n > 8192 ? 2 : (n <= 4096 && fits(plain_fn, smem_w)) ? 0 : fits(plain_fn, (size_t) 2 * n * 4) ? 1 : 2;
    if (const char * pm = getenv("OPTIQ_PLAIN_MODE")) plain_mode = std::max(0, std::min(2, atoi(pm)));       // for the comparison of the modes
    const size_t smem_plain = (size_t) (plain_mode == 0 ? (F.has_min ? 4 : 3) : plain_mode == 1 ? 2 : 1) * n * 4;
    // 512 weights: the z vectors (z_d, z_m: nsp x n each) instead of w_d, w_m
    const bool zmode = reg_kernel && n == 512;
    const size_t smem_z = (size_t) ((zmode ? (1 + (F.has_min ? 2 : 1) * nb + 1) * n : 0) + n / F.SB + 4) * 4;
    CK(max_dyn_smem(k_k2_descent<256>));
    CK(max_dyn_smem(k_k2_descent<128>));
    if (reg_kernel) {                                   // (a wide row has the plain kernel only: its shared memory request would be refused)
        #define OQ_ATTR(NT_, EPT_, MINB_, ZV_, SM_) CK(max_dyn_smem(k_k2_reg<NT_, EPT_, MINB_, ZV_>))
        OQ_ATTR(128, 4, 4, true, smem_z); OQ_ATTR(128, 4, 4, false, smem); OQ_ATTR(128, 8, 3, false, smem); OQ_ATTR(256, 8, 2, false, smem); OQ_ATTR(256, 16, 1, false, smem);
        #undef OQ_ATTR
    }
    float *dGs, *dGb, *dG0;
    unsigned long long * dstats;
    DA(dGs, (size_t) nsb * F.SB * F.SB * 4); DA(dGb, (size_t) nb * QK * QK * 4); DA(dG0, nel * 4); DA(dstats, 64);
    float *dZd = nullptr, *dZm = nullptr, *dUd = nullptr, *dUm = nullptr;
    if (zmode) {
        DA(dZd, (size_t) R * nb * n * 4); DA(dUd, nel * 4);
        if (F.has_min) { DA(dZm, (size_t) R * nb * n * 4); DA(dUm, nel * 4); }
    }
    unsigned long long * dprof = nullptr;
    const bool prof_on = getenv("OPTIQ_PROF") != nullptr;
    if (prof_on) { DA(dprof, 64); }
    {
        const int64_t tot = (int64_t) nsb * F.SB * F.SB + (int64_t) nb * QK * QK;
        k_diag_blocks<<<nblk(tot), 256>>>(dG, n, F.SB, QK, dGs, dGb);
    }
    rep->passes = 0;
    const int max_moves = getenv("OPTIQ_MAXMOVES") ? atoi(getenv("OPTIQ_MAXMOVES")) : 1 << 22;
    optiq_progress descent_progress(progress_prefix + "kappa2 search", 0, show_progress);
    for (int pass = 0; pass < 8; ++pass) {
        const unsigned nr = (unsigned) active.size();
        CK(cudaMemcpy(drows, active.data(), size_t(nr) * sizeof(int), cudaMemcpyHostToDevice));
        descent_progress.set(pass + 1);
        if (show_progress) fprintf(stderr, "progress [%skappa2] pass %d/8 max\n", progress_prefix.c_str(), pass + 1);
        if (load_best()) return -1;
        CK(cudaMemset(dstats, 0, 64));
        if (prof_on) CK(cudaMemset(dprof, 0, 64));
        auto tk = clk();
        // g0 = E G + V for all rows (G symmetric)
        k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
        CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) R, n, &one, dG, n, dE, n, &zero, dG0, n));
        if (dV) CB(cublasSaxpy(blas(), (int) nel, &one, dV, 1, dG0, 1));
        if (zmode) {                                   // z_d[sp] = u_d(block sp) G, z_m[sp] likewise, for all rows: R x 256 times 256 x n
            k_build_u<<<nblk((int64_t) nel), 256>>>(n, F, (int64_t) nel, cur, dUd, dUm);
            for (int sp = 0; sp < nb; ++sp) {
                CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) R, QK, &one, dG + (size_t) sp * QK * n, n, dUd + sp * QK, n, &zero, dZd + (size_t) sp * n, nb * n));
                if (F.has_min) CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) R, QK, &one, dG + (size_t) sp * QK * n, n, dUm + sp * QK, n, &zero, dZm + (size_t) sp * n, nb * n));
            }
        }
        if (F.grid) {                                  // the moves of the units (entries of the codebook, signs), then g0 of the new state for the multipliers and d
            const size_t ngrid = F.type == OQ_IQ2_XXS ? 256 : F.type == OQ_IQ2_XS ? 512 : F.type == OQ_IQ2_S ? 1024 : F.type == OQ_IQ3_XXS ? 256 : 512;
            const size_t sm_grid = ngrid * 8 + (size_t) n * 4;
            #define OQ_SWEEP(T_) k_grid_sweep<T_, 128><<<nr, 128, sm_grid>>>(dX, n, F, dG, dG0, dV, drows, cur, 1, dstats)
            switch (F.type) {
                case OQ_IQ2_XXS: OQ_SWEEP(OQ_IQ2_XXS); break;
                case OQ_IQ2_XS:  OQ_SWEEP(OQ_IQ2_XS);  break;
                case OQ_IQ2_S:   OQ_SWEEP(OQ_IQ2_S);   break;
                case OQ_IQ3_XXS: OQ_SWEEP(OQ_IQ3_XXS); break;
                default:         OQ_SWEEP(OQ_IQ3_S);   break;
            }
            #undef OQ_SWEEP
            CK(cudaGetLastError());
            k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
            CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) R, n, &one, dG, n, dE, n, &zero, dG0, n));
            if (dV) CB(cublasSaxpy(blas(), (int) nel, &one, dV, 1, dG0, 1));
            {                                          // the multiplier of a sub-block and its entries together, on the g0 of the state the sweep left
                #define OQ_JOINT(T_) k_grid_joint<T_, 128><<<nr, 128, sm_grid>>>(dX, n, F, dG, dG0, dV, drows, cur, dstats)
                switch (F.type) {
                    case OQ_IQ2_XXS: OQ_JOINT(OQ_IQ2_XXS); break;
                    case OQ_IQ2_XS:  OQ_JOINT(OQ_IQ2_XS);  break;
                    case OQ_IQ2_S:   OQ_JOINT(OQ_IQ2_S);   break;
                    case OQ_IQ3_XXS: OQ_JOINT(OQ_IQ3_XXS); break;
                    default:         OQ_JOINT(OQ_IQ3_S);   break;
                }
                #undef OQ_JOINT
                CK(cudaGetLastError());
                k_err<<<nblk((int64_t) nel), 256>>>(dX, n, F, (int64_t) nel, cur, dE);
                CB(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, (int) R, n, &one, dG, n, dE, n, &zero, dG0, n));
                if (dV) CB(cublasSaxpy(blas(), (int) nel, &one, dV, 1, dG0, 1));
            }
        }
        if (verbose && pass == 0) {
            fprintf(stderr, "optiq-engine: descent n %d type %d has_min %d: %s kernel, dynamic shared memory %zu bytes (device opt-in %d)\n",
                    n, (int) F.type, (int) F.has_min, reg_kernel ? "register" : small_rows ? "plain x128" : "plain x256", reg_kernel ? smem : smem_plain, smem_optin);
            if (!reg_kernel) fprintf(stderr, "optiq-engine: plain kernel mode %d (0: g, e, w in shared memory; 1: g, e; 2: g only)\n", plain_mode);
        }
        if (reg_kernel) {
            #define OQ_REG(NT_, EPT_, MINB_, ZV_, SM_) k_k2_reg<NT_, EPT_, MINB_, ZV_><<<nr, NT_, (SM_)>>>(dX, n, F, dG, dGs, dGb, dG0, dZd, dZm, dV, drows, cur, max_moves, dstats, dprof)
            if      (n == 512)  { if (zmode) { OQ_REG(128, 4, 4, true, smem_z); } else { OQ_REG(128, 4, 4, false, smem); } }
            else if (n == 1024) { OQ_REG(128, 8, 3, false, smem); }
            else if (n == 2048) { OQ_REG(256, 8, 2, false, smem); }
            else                { OQ_REG(256, 16, 1, false, smem); }
            #undef OQ_REG
        } else if (small_rows) {
            k_k2_descent<128><<<nr, 128, smem_plain>>>(dX, n, F, dG, dGs, dGb, dG0, dV, drows, cur, dE, max_moves, dstats, dprof, plain_mode);
        } else {
            k_k2_descent<256><<<nr, 256, smem_plain>>>(dX, n, F, dG, dGs, dGb, dG0, dV, drows, cur, dE, max_moves, dstats, dprof, plain_mode);
        }
        CK(cudaGetLastError());
        unsigned long long st[8];
        CK(cudaMemcpy(st, dstats, 64, cudaMemcpyDeviceToHost));
        const double tdesc = since(tk);
        if (prof_on) {
            unsigned long long pr[8];
            CK(cudaMemcpy(pr, dprof, 64, cudaMemcpyDeviceToHost));
            const double tot = (double) (pr[0] + pr[1] + pr[2] + pr[3]);
            fprintf(stderr, "optiq-engine: PROF pass %d  %.3f s  moves %llu  cycles per block %.0f (moves loop %.0f): tier-1 scan+argmin %.0f%%  tier 2 %.0f%%  tier 3 %.0f%%  apply %.0f%%  = %.0f cycles per move\n",
                    pass, tdesc, st[0], (double) pr[4] / std::max<double>(pr[5], 1), tot / std::max<double>(pr[5], 1), 100 * pr[0] / std::max(tot, 1.0), 100 * pr[1] / std::max(tot, 1.0),
                    100 * pr[2] / std::max(tot, 1.0), 100 * pr[3] / std::max(tot, 1.0), tot / std::max<double>(st[0], 1));
            fprintf(stderr, "optiq-engine: PROF2 apply = thread-0 section + barrier %.0f%% | g update %.0f%% | tail (rq4, queue) %.0f%% of the moves loop\n",
                    100 * pr[6] / std::max(tot, 1.0), 100 * pr[7] / std::max(tot, 1.0), 100 * (pr[3] - pr[6] - pr[7]) / std::max(tot, 1.0));
        }
        if (st[0] == 0) {                       // nothing moved: the state is the best one, nothing to verify
            if (verbose) fprintf(stderr, "optiq-engine: pass %d descent %.3f s, no moves\n", pass, tdesc);
            break;
        }
        auto te = clk();
        if (eval()) return -1;
        if (verbose) {
            double k2b = 0, k2n = 0;
            int64_t worse = 0;
            for (int64_t r = 0; r < R; ++r) { k2b += hB[r].k2; k2n += hO[r].k2; worse += hO[r].k2 > hB[r].k2; }
            fprintf(stderr, "optiq-engine: pass %d descent %.3f s (moves %llu, max per row %llu; tier 2: %llu evaluations %llu moves, tier 3: %llu evaluations %llu moves), eval %.3f s, mean kappa2 %.6e -> %.6e, rows worse %lld\n",
                    pass, tdesc, st[0], st[1], st[2], st[4], st[3], st[5], since(te), k2b / R, k2n / R, (long long) worse);
        }
        std::vector<int> keep;
        for (int r : active) if (better(hO[r], hB[r])) { hB[r] = hO[r]; keep.push_back(r); }
        if (verbose) fprintf(stderr, "optiq-engine: pass %d active rows %u, accepted %zu, retired %zu\n",
            pass, nr, keep.size(), size_t(nr) - keep.size());
        if (copy_to_best(keep)) return -1;
        ++rep->passes;
        if (keep.empty()) break;
        active = std::move(keep);
    }
    descent_progress.finish();
    if (verbose) fprintf(stderr, "optiq-engine: phase 2 %.3f s, %d passes\n", since(t_p2), rep->passes);

    if (load_best()) return -1;
    k_pack<<<nblk(R * nb, 128), 128>>>(dB, F, R * nb, cur);
    CK(cudaMemcpy(blocks, dB, (size_t) R * nb * F.blk_bytes, cudaMemcpyDeviceToHost));
    if (grp) {
        group_guard.armed = false;                        // from here the group is changed by the final state: no way back
        if (group_add_state(1.0f)) return -1;             // the slice goes back into the group
        if (getenv("OPTIQ_CHECK")) {
            // the group must hold exactly what the engine thinks the output is: kappa2 of the rows against the group
            double * ds;
            float * dm;
            DA(ds, (size_t) R * 8); DA(dm, (size_t) R * 4);
            k_group_stats<256><<<(unsigned) R, 256>>>(Gd, TO, ds, dm);
            std::vector<double> s2(R);
            CK(cudaMemcpy(s2.data(), ds, (size_t) R * 8, cudaMemcpyDeviceToHost));
            double worst = 0;
            for (int64_t r = 0; r < R; ++r) worst = std::max(worst, fabs(s2[r] / (double) TO - hB[r].k2) / std::max(hB[r].k2, 1e-30));
            fprintf(stderr, "optiq-engine: group check, largest relative difference of kappa2 between the group and the engine %.3e\n", worst);
            dfree(ds); dfree(dm);
        }
    }
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    rep->end_broken = 0; rep->k2 = 0; rep->dmax = 0;
    if (const char * dump = getenv("OPTIQ_DUMP_BROKEN")) {            // debug: the rows that end broken, one index per line
        if (FILE * f = fopen(dump, "w")) {
            for (int64_t r = 0; r < R; ++r) if (broken(hB[r])) fprintf(f, "%lld %.6e\n", (long long) r, (double) hB[r].dmax);
            fclose(f);
        }
    }
    for (int64_t r = 0; r < R; ++r) {
        rep->end_broken += broken(hB[r]);
        rep->k2 += hB[r].k2;
        rep->dmax = std::max(rep->dmax, (double) hB[r].dmax);
    }
    dfree(dX); dfree(dE); dfree(dD); dfree(dt); dfree(dc); dfree(dV); dfree(dA2); dfree(dEg); dfree(dOl); dfree(dU2); dfree(dAc_own);
    if (!keepA) { dfree(dA); dfree(dG); }
    else {
        g_sh.id = sl->share_id; g_sh.dev = sl->device; g_sh.T = T; g_sh.n = n;
        g_sh.dA = dA; g_sh.dG = dG; g_sh.streamed = streamed;
        allocations.forget(dA); allocations.forget(dG);
    }
    dfree(dq); dfree(dls); dfree(dlm); dfree(dd); dfree(ddm);
    dfree(bq); dfree(bls); dfree(blm); dfree(bd); dfree(bdm);
    dfree(dB); dfree(dO); dfree(dmask); dfree(drows); dfree(dmaxg); dfree(dthr);
    dfree(dtok); dfree(dinm); dfree(omaxp); dfree(omaxn); dfree(osq);
    dfree(dGs); dfree(dGb); dfree(dG0); dfree(dstats); dfree(dprof); dfree(dZd); dfree(dZm); dfree(dUd); dfree(dUm);
    shared_guard.success = true;
    return 0;
}

// The free memory of a device is measured before a call and can be gone by the time the call asks for it (another worker took
// it, the driver keeps some). A call that fails for that reason runs again with half of the workspace, up to three times:
// the matrix then streams in tiles and the output rows are batched finer, which is slower, but the run goes on.
// A member of an output group is repeated only while it has not touched the group: the allocations are made before the
// member's error goes into the group, and a failure there leaves the group as it was.
extern "C" int optiq_engine_run(const optiq_slice * sl, void * blocks, optiq_report * rep) {
    oq_group_touched = false;
    const int attempts = sl && sl->group ? 3 : 4;
    const char * fake = getenv("OPTIQ_TEST_OOM_ATTEMPTS");      // tests: the first attempts fail as if the device had no memory
    const int fake_attempts = fake ? atoi(fake) : 0;
    double scale = 1.0;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        oq_oom = false;
        oq_vram_scale = scale;
        int rc;
        if (attempt < fake_attempts && attempts > 1) { oq_oom = true; rc = -1; }
        else rc = engine_run_once(sl, blocks, rep);
        oq_vram_scale = 1.0;
        if (rc == 0 || !oq_oom || attempt + 1 == attempts || (sl && sl->group && oq_group_touched)) { oq_oom = false; return rc; }
        scale *= 0.5;
        fprintf(stderr, "optiq-engine: out of device memory, again with %d%% of the workspace\n", int(scale * 100));
        optiq_engine_release();                          // the shared A of this thread
        oq_trim_device(sl->device);
        std::this_thread::sleep_for(std::chrono::milliseconds(200 * (attempt + 1)));
    }
    return -1;
}
