#include "../stage/optiq-engine.h"
#include "../stage/optiq-fmt.h"
#include "../stage/optiq-storage.h"
#include "ggml.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

static void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
static bool near(double a, double b, double rel = 2e-4, double abs = 2e-7) {
    return std::fabs(a - b) <= abs + rel * std::max(std::fabs(a), std::fabs(b));
}
static std::vector<uint8_t> quantize(const std::vector<float> & x, int R, int n, ggml_type qt) {
    ggml_quantize_init(qt);
    std::vector<uint8_t> q(ggml_row_size(qt, n) * R);
    ggml_quantize_chunk(qt, x.data(), q.data(), 0, R, n, nullptr);
    return q;
}
static std::vector<float> error(const std::vector<uint8_t> & q, const std::vector<float> & x, ggml_type qt) {
    std::vector<float> e(x.size());
    ggml_get_type_traits(qt)->to_float(q.data(), e.data(), int64_t(e.size()));
    for (size_t i = 0; i < e.size(); ++i) e[i] -= x[i];
    return e;
}

static void gemm_test(std::mt19937 & rng) {
    const int n = 33, R = 5, T = 19871;
    std::normal_distribution<float> normal(0, 0.2f);
    optiq_buffer<float> A(size_t(T) * n);
    std::vector<float> E(R * n), c(T), D(size_t(R) * T);
    for (auto & v : A) v = normal(rng);
    for (auto & v : E) v = normal(rng);
    for (auto & v : c) v = normal(rng);
    check(optiq_gemm_D(A.data(), T, n, E.data(), R, c.data(), D.data(), 0) == 0, "streamed GEMM failed");
    double worst = 0;
    for (int r = 0; r < R; ++r) for (int t = 0; t < T; ++t) {
        double d = 0; for (int k = 0; k < n; ++k) d += double(A[size_t(t) * n + k]) * E[r * n + k];
        worst = std::max(worst, std::fabs(D[size_t(r) * T + t] - d * c[t]));
    }
    check(worst < 2e-6, "streamed GEMM differs from CPU reference");
    printf("GEMM: nonaligned width, three tiles, partial last tile, weights; max error %.3g\n", worst);
}

static void slice_test(std::mt19937 & rng, int n, int T, ggml_type qt, int oq, bool broken, bool shrink, int R = 4, bool limited = false) {
    std::normal_distribution<float> normal(0, 0.15f);
    optiq_buffer<float> A(size_t(T) * n);
    std::vector<float> x(R * n), c(T), target(R, broken ? 0.008f : 1.0f);
    for (auto & v : A) v = normal(rng);
    for (auto & v : x) v = normal(rng);
    for (int t = 0; t < T; ++t) c[t] = 0.25f + float(t % 13) / 13;
    auto plain = quantize(x, R, n, qt);
    const void * starts[] = {plain.data(), plain.data()};
    optiq_slice sl{};
    sl.A = A.data(); sl.T = T; sl.n = n; sl.nrow = R; sl.x = x.data(); sl.c = c.data();
    sl.type = oq; sl.starts = starts; sl.n_starts = 2; sl.share_id = 71;
    sl.t = broken ? target.data() : nullptr;
    std::vector<uint8_t> q[2]; optiq_report report[2]{};
    setenv("OPTIQ_SHRINK", shrink ? "always" : "never", 1);
    for (int mode = 0; mode < 2; ++mode) {
        setenv("OPTIQ_STREAM", mode ? "1" : "0", 1);
        if (mode && limited) setenv("OPTIQ_VRAM_MB", "40", 1);
        else unsetenv("OPTIQ_VRAM_MB");
        q[mode].resize(plain.size());
        check(optiq_engine_run(&sl, q[mode].data(), &report[mode]) == 0, "engine slice failed");
        // Same source ID deliberately exercises the persistent Gram / A cache.
        check(optiq_engine_run(&sl, q[mode].data(), &report[mode]) == 0, "cached engine slice failed");
        const auto e = error(q[mode], x, qt);
        double k2 = 0, dmax = 0;
        for (int r = 0; r < R; ++r) {
            double y2 = 0, maxerr = 0;
            for (int t = 0; t < T; ++t) {
                double d = 0, y = 0;
                for (int k = 0; k < n; ++k) {
                    const double a = A[size_t(t) * n + k];
                    d += a * e[r * n + k]; y += a * x[r * n + k];
                }
                d *= c[t]; y *= c[t]; k2 += d * d / T; y2 += y * y / T;
                maxerr = std::max(maxerr, std::fabs(d));
            }
            dmax = std::max(dmax, maxerr / (broken ? target[r] : std::sqrt(y2)));
        }
        check(near(report[mode].k2, k2), "kappa2 differs from independent full-sample CPU reference");
        check(near(report[mode].dmax, dmax), "tail maximum differs from full-sample CPU reference");
        optiq_engine_release(); optiq_engine_trim();
    }
    unsetenv("OPTIQ_VRAM_MB");
    check(report[0].end_broken == report[1].end_broken, "streaming changed broken-row count");
    check(near(report[0].k2, report[1].k2, 0.01), "streaming changed reconstruction quality");
    check(near(report[0].dmax, report[1].dmax, 0.02), "streaming changed tail quality");
    size_t differing = 0; for (size_t i = 0; i < q[0].size(); ++i) differing += q[0][i] != q[1][i];
    printf("slice n=%d T=%d type=%s broken=%d shrink=%d: k2 %.9g / %.9g, max %.6g / %.6g, byte differences %zu\n",
           n, T, ggml_type_name(qt), broken, shrink, report[0].k2, report[1].k2, report[0].dmax, report[1].dmax, differing);
}

static void group_test(std::mt19937 & rng) {
    const int n = 256, R = 4, T = 1397, TA = 2309;
    std::normal_distribution<float> normal(0, 0.1f);
    std::vector<float> A(size_t(T) * n), x(R * n), c(T), restA(size_t(TA) * n), restE(R * n), target(R, 0.01f);
    std::vector<int32_t> tok(T);
    for (auto & v : A) v = normal(rng);
    for (auto & v : x) v = normal(rng);
    for (auto & v : restA) v = normal(rng);
    for (auto & v : restE) v = normal(rng) * 0.01f;
    for (int t = 0; t < T; ++t) { c[t] = 0.1f + float(t % 7) / 7; tok[t] = (t * 17) % TA; }
    auto plain = quantize(x, R, n, GGML_TYPE_Q4_K);
    auto e = error(plain, x, GGML_TYPE_Q4_K);
    const void * starts[] = {plain.data()};
    optiq_report reports[2]{};
    for (int mode = 0; mode < 2; ++mode) {
        setenv("OPTIQ_STREAM", mode ? "1" : "0", 1);
        std::unique_ptr<optiq_group, decltype(&optiq_group_free)> g(optiq_group_create(0, R, TA), optiq_group_free);
        check(bool(g), "group allocation failed");
        check(optiq_group_add(g.get(), restA.data(), TA, n, restE.data(), R, nullptr, nullptr, 1) == 0, "group rest init failed");
        check(optiq_group_add(g.get(), A.data(), T, n, e.data(), R, c.data(), tok.data(), 1) == 0, "group routed init failed");
        optiq_slice sl{};
        sl.group = g.get(); sl.tok = tok.data(); sl.A = A.data(); sl.T = T; sl.n = n; sl.nrow = R;
        sl.x = x.data(); sl.c = c.data(); sl.t = target.data(); sl.type = OQ_Q4_K; sl.starts = starts; sl.n_starts = 1;
        std::vector<uint8_t> q(plain.size());
        check(optiq_engine_run(&sl, q.data(), &reports[mode]) == 0, "group optimization failed");
        const auto err = error(q, x, GGML_TYPE_Q4_K);
        double k2 = 0, maxratio = 0;
        for (int r = 0; r < R; ++r) {
            std::vector<double> expected(TA);
            for (int t = 0; t < TA; ++t) for (int k = 0; k < n; ++k)
                expected[t] += double(restA[size_t(t) * n + k]) * restE[r * n + k];
            for (int t = 0; t < T; ++t) for (int k = 0; k < n; ++k)
                expected[tok[t]] += double(A[size_t(t) * n + k]) * err[r * n + k] * c[t];
            for (double d : expected) { k2 += d * d / TA; maxratio = std::max(maxratio, std::fabs(d) / target[r]); }
        }
        check(near(reports[mode].k2, k2), "group full-output error differs from CPU reference");
        check(near(reports[mode].dmax, maxratio), "group full-output tail differs from CPU reference");
        std::vector<double> s2(R), mx(R);
        check(optiq_group_row_stats(g.get(), s2.data(), mx.data()) == 0, "group final stats failed");
        double actual = 0; for (double v : s2) actual += v / TA;
        check(near(actual, k2), "group buffer was not restored correctly");
    }
    check(reports[0].end_broken == reports[1].end_broken, "streaming changed group broken rows");
    check(near(reports[0].k2, reports[1].k2, 0.01), "streaming changed group quality");
    printf("group: noncontiguous routing, missing tokens, fixed rest and group restoration OK; k2 %.9g / %.9g\n", reports[0].k2, reports[1].k2);
}

// The rows of a group do not depend on each other: all rows in one call against two row shards run by two threads at the same
// time on the same device (OPTIQ_GROUP_WORKERS of the MoE stage). Same bytes of the rows, up to the order of the sums.
static void concurrent_test(std::mt19937 & rng, int n = 256, int R = 8, int T = 1397, int TA = 2309, int W = 2, float target_t = 0.01f) {
    std::normal_distribution<float> normal(0, 0.1f);
    std::vector<float> A(size_t(T) * n), x(R * n), c(T), restA(size_t(TA) * n), restE(R * n), target(R, target_t);
    std::vector<int32_t> tok(T);
    for (auto & v : A) v = normal(rng);
    for (auto & v : x) v = normal(rng);
    for (auto & v : restA) v = normal(rng);
    for (auto & v : restE) v = normal(rng) * 0.01f;
    for (int t = 0; t < T; ++t) { c[t] = 0.1f + float(t % 7) / 7; tok[t] = (t * 17) % TA; }
    auto plain = quantize(x, R, n, GGML_TYPE_Q4_K);
    const size_t rb = ggml_row_size(GGML_TYPE_Q4_K, n);
    setenv("OPTIQ_STREAM", "0", 1);
    // rows r0 .. r0 + Rs of the group, one engine call
    auto shard = [&](int r0, int Rs, std::vector<uint8_t> & out, optiq_report & rep) {
        std::unique_ptr<optiq_group, decltype(&optiq_group_free)> g(optiq_group_create(0, Rs, TA), optiq_group_free);
        check(bool(g), "group allocation failed");
        std::vector<float> xs(x.begin() + size_t(r0) * n, x.begin() + size_t(r0 + Rs) * n);
        std::vector<float> re(restE.begin() + size_t(r0) * n, restE.begin() + size_t(r0 + Rs) * n);
        std::vector<float> t(target.begin() + r0, target.begin() + r0 + Rs);
        const auto e = error(std::vector<uint8_t>(plain.begin() + r0 * rb, plain.begin() + (r0 + Rs) * rb), xs, GGML_TYPE_Q4_K);
        check(optiq_group_add(g.get(), restA.data(), TA, n, re.data(), Rs, nullptr, nullptr, 1) == 0, "group rest init failed");
        check(optiq_group_add(g.get(), A.data(), T, n, e.data(), Rs, c.data(), tok.data(), 1) == 0, "group routed init failed");
        const void * starts[] = {plain.data() + r0 * rb};
        optiq_slice sl{};
        sl.group = g.get(); sl.tok = tok.data(); sl.A = A.data(); sl.T = T; sl.n = n; sl.nrow = Rs;
        sl.x = xs.data(); sl.c = c.data(); sl.t = t.data(); sl.type = OQ_Q4_K; sl.starts = starts; sl.n_starts = 1;
        out.resize(rb * Rs);
        check(optiq_engine_run(&sl, out.data(), &rep) == 0, "group optimization failed");
        optiq_engine_release();
    };
    std::vector<uint8_t> whole, part[W];
    optiq_report rw{}, rp[W]{};
    auto clock = [] { return std::chrono::steady_clock::now(); };
    auto secs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const auto t0 = clock();
    shard(0, R, whole, rw);
    const auto t1 = clock();
    optiq_engine_set_device_workers(W);
    std::vector<std::thread> th;
    std::string failure;
    for (int i = 0; i < W; ++i) th.emplace_back([&, i] { try { shard(i * (R / W), R / W, part[i], rp[i]); } catch (const std::exception & e) { failure = e.what(); } });
    for (auto & t : th) t.join();
    const auto t2 = clock();
    optiq_engine_set_device_workers(1);
    check(failure.empty(), failure.c_str());
    std::vector<uint8_t> joined;
    for (int i = 0; i < W; ++i) joined.insert(joined.end(), part[i].begin(), part[i].end());
    size_t differing = 0; for (size_t i = 0; i < whole.size(); ++i) differing += whole[i] != joined[i];
    double k2 = 0; for (int i = 0; i < W; ++i) k2 += rp[i].k2;
    check(near(rw.k2, k2, 0.01), "concurrent shards changed the quality");
    int64_t broken = 0; for (int i = 0; i < W; ++i) broken += rp[i].end_broken;
    check(rw.end_broken == broken, "concurrent shards changed the broken rows");
    check(differing * 100 <= whole.size(), "concurrent shards changed the rows");
    printf("concurrent shards: %d row shards on one device at the same time, k2 %.9g / %.9g, byte differences %zu of %zu, broken rows %lld -> %lld; %.2f s in one call, %.2f s in %d at once\n", W, rw.k2, k2, differing, whole.size(), (long long) rw.start_broken, (long long) rw.end_broken, secs(t0, t1), secs(t1, t2), W);
}

// The line search of phase 1 (rows with broken tokens), the probes one after the other against the probes of a group in one pass
// over A: the same decisions, up to the last digits of J.
static void search_test(std::mt19937 & rng, int n, int T, int R, ggml_type qt, int oq, bool limited, float target_t = 0.008f, int nbroken = -1) {
    std::normal_distribution<float> normal(0, 0.15f);
    optiq_buffer<float> A(size_t(T) * n);
    std::vector<float> x(R * n), c(T), target(R, target_t);
    if (nbroken >= 0) for (int r = nbroken; r < R; ++r) target[r] = 10.0f;      // only the first rows can be broken
    for (auto & v : A) v = normal(rng);
    for (auto & v : x) v = normal(rng);
    for (int t = 0; t < T; ++t) c[t] = 0.25f + float(t % 13) / 13;
    auto plain = quantize(x, R, n, qt);
    const void * starts[] = {plain.data(), plain.data()};
    optiq_slice sl{};
    sl.A = A.data(); sl.T = T; sl.n = n; sl.nrow = R; sl.x = x.data(); sl.c = c.data();
    sl.type = oq; sl.starts = starts; sl.n_starts = 2; sl.t = target.data();
    std::vector<uint8_t> q[2]; optiq_report report[2]{};
    double seconds[2] = {0, 0};
    setenv("OPTIQ_SHRINK", "never", 1);
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) setenv("OPTIQ_SEQ_SEARCH", "1", 1); else unsetenv("OPTIQ_SEQ_SEARCH");
        if (limited) { setenv("OPTIQ_STREAM", "1", 1); setenv("OPTIQ_VRAM_MB", "40", 1); }
        else { setenv("OPTIQ_STREAM", "0", 1); unsetenv("OPTIQ_VRAM_MB"); }
        q[mode].resize(plain.size());
        const auto t0 = std::chrono::steady_clock::now();
        check(optiq_engine_run(&sl, q[mode].data(), &report[mode]) == 0, "engine slice failed");
        seconds[mode] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        optiq_engine_release(); optiq_engine_trim();
    }
    unsetenv("OPTIQ_SEQ_SEARCH"); unsetenv("OPTIQ_VRAM_MB"); unsetenv("OPTIQ_STREAM");
    if (report[0].start_broken == 0) { printf("line search t=%g: no broken rows at the start, nothing to search\n", target_t); return; }
    check(report[1].end_broken <= report[0].end_broken, "the one-pass search leaves more broken rows");
    check(near(report[0].k2, report[1].k2, 0.01), "the one-pass search changed the reconstruction quality");
    size_t differing = 0; for (size_t i = 0; i < q[0].size(); ++i) differing += q[0][i] != q[1][i];
    printf("line search n=%d T=%d rows %d t=%g%s: broken rows %lld -> %lld sequential, %lld -> %lld in one pass; k2 %.9g / %.9g; bytes differing %zu of %zu; %.2fx faster\n",
           n, T, R, target_t, limited ? " (tiled)" : "", (long long) report[0].start_broken, (long long) report[0].end_broken,
           (long long) report[1].start_broken, (long long) report[1].end_broken, report[0].k2, report[1].k2, differing, q[0].size(), seconds[0] / std::max(seconds[1], 1e-9));
}

// A call that fails for want of device memory is run again with half of the workspace; the rows it makes are the same.
static void retry_test(std::mt19937 & rng) {
    setenv("OPTIQ_TEST_OOM_ATTEMPTS", "2", 1);
    slice_test(rng, 512, 2479, GGML_TYPE_Q4_K, OQ_Q4_K, false, false);
    unsetenv("OPTIQ_TEST_OOM_ATTEMPTS");
    printf("retry: two simulated out-of-memory failures, the third attempt ran with a quarter of the workspace, same rows OK\n");
}

static void failure_cleanup_test() {
    setenv("OPTIQ_STREAM", "0", 1);
    std::vector<float> x(512, 1.0f);
    auto plain = quantize(x, 1, 512, GGML_TYPE_Q4_K);
    const void * starts[] = {plain.data()};
    optiq_slice sl{}; sl.A = x.data(); sl.T = INT32_MAX; sl.n = 512; sl.nrow = 1;
    sl.x = x.data(); sl.starts = starts; sl.n_starts = 1; sl.type = OQ_Q4_K;
    optiq_engine_trim(); cudaDeviceSynchronize();
    size_t before = 0, total = 0; cudaMemGetInfo(&before, &total);
    for (int i = 0; i < 3; ++i) {
        optiq_report report{};
        check(optiq_engine_run(&sl, plain.data(), &report) != 0, "impossible resident allocation unexpectedly succeeded");
        cudaGetLastError(); optiq_engine_release(); optiq_engine_trim();
    }
    size_t after = 0; cudaMemGetInfo(&after, &total);
    if (after + (size_t(2) << 20) < before) fprintf(stderr, "free bytes before %zu, after %zu (%.1f MiB lost)\n", before, after, double(before - after) / (1 << 20));
    check(after + (size_t(2) << 20) >= before, "GPU memory leaked on failed allocation");
    printf("failure cleanup: three partial-allocation failures, free bytes %zu -> %zu OK\n", before, after);
}

int main() {
    try {
        setenv("OPTIQ_TILE_MB", "1", 1); setenv("OPTIQ_RAM_MB", "0", 1); setenv("OPTIQ_CHECK", "1", 1);
        std::mt19937 rng(1259);
        gemm_test(rng);
        slice_test(rng, 512, 2479, GGML_TYPE_Q4_K, OQ_Q4_K, false, false);
        slice_test(rng, 512, 2479, GGML_TYPE_Q2_K, OQ_Q2_K, true, false);
        slice_test(rng, 1024, 613, GGML_TYPE_Q4_K, OQ_Q4_K, false, true);
        retry_test(rng);
        search_test(rng, 512, 1500, 24, GGML_TYPE_Q2_K, OQ_Q2_K, false, 0.4f);       // 23 of 24 rows are repaired
        search_test(rng, 512, 1500, 24, GGML_TYPE_Q2_K, OQ_Q2_K, true, 0.4f);        // the same with A in tiles
        search_test(rng, 512, 1500, 24, GGML_TYPE_Q2_K, OQ_Q2_K, false, 0.06f);      // nothing can be repaired: every probe is tried
        search_test(rng, 512, 30000, 4, GGML_TYPE_Q2_K, OQ_Q2_K, false, 0.4f);       // few rows over many tokens, like a member of the MoE group
        if (getenv("OPTIQ_BENCH_SEARCH"))                                           // the size of a member of the MoE group (slow on a small GPU)
            for (float tt : {0.4f, 0.06f}) search_test(rng, 2048, 100000, 256, GGML_TYPE_Q2_K, OQ_Q2_K, false, tt, 3);
        {   // the descent of a row of 8192 weights needs more than 48 KB of shared memory per block (not every GPU has it)
            int dev = 0, optin = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            if (optin >= 64 * 1024) slice_test(rng, 8192, 259, GGML_TYPE_Q8_0, OQ_Q8_0, false, false);
            else printf("slice n=8192: skipped, this GPU has %d KB of shared memory per block\n", optin / 1024);
        }
        slice_test(rng, 256, 10001, GGML_TYPE_Q4_K, OQ_Q4_K, false, false, 64, true);
        group_test(rng);
        concurrent_test(rng);
        if (getenv("OPTIQ_BENCH_SEARCH")) for (int W : {2, 4}) concurrent_test(rng, 512, 64, 6000, 20000, W, 0.0015f);   // the size of a member of the MoE group
        failure_cleanup_test();
        puts("ALL STREAMING CHECKS PASSED"); return 0;
    } catch (const std::exception & e) { fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
