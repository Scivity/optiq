#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

inline std::string optiq_duration(double seconds) {
    if (!(seconds >= 0) || !std::isfinite(seconds)) return "learning";
    const auto s = static_cast<unsigned long long>(std::ceil(seconds));
    char buf[64];
    if (s >= 3600) std::snprintf(buf, sizeof(buf), "%lluh%02llum%02llus", s / 3600, s / 60 % 60, s % 60);
    else std::snprintf(buf, sizeof(buf), "%llum%02llus", s / 60, s % 60);
    return buf;
}

// A heartbeat must keep running while the caller waits on CPU work, DMA, or a
// long kernel. Destruction always stops and joins the reporter, including errors.
class optiq_progress {
    using clock = std::chrono::steady_clock;
    std::string label, unit;
    int64_t total;
    double expected;
    bool enabled;
    clock::time_point started = clock::now();
    std::atomic<int64_t> done{0};
    std::mutex mutex;
    std::condition_variable wake;
    bool stopped = false;
    std::thread reporter;
    void print(bool final = false) const {
        const double elapsed = std::chrono::duration<double>(clock::now() - started).count();
        const auto n = done.load();
        if (total > 0) {
            const double eta = n > 0 ? elapsed * double(std::max<int64_t>(0, total - n)) / double(n) : -1;
            std::fprintf(stderr, "progress [%s] %lld/%lld %s %.1f%% elapsed %s ETA~ %s%s\n",
                         label.c_str(), (long long) n, (long long) total, unit.c_str(), 100.0 * double(n) / double(total),
                         optiq_duration(elapsed).c_str(), optiq_duration(eta).c_str(), final ? " done" : "");
        } else {
            const std::string eta = final ? "0m00s" : expected > elapsed ? optiq_duration(expected - elapsed) : "learning";
            std::fprintf(stderr, "progress [%s] step %lld elapsed %s ETA~ %s%s\n", label.c_str(),
                         (long long) n, optiq_duration(elapsed).c_str(), eta.c_str(), final ? " done" : "");
        }
    }
public:
    explicit optiq_progress(std::string name, int64_t count = 0, bool active = true, std::string units = "items", double estimate = 0)
        : label(std::move(name)), unit(std::move(units)), total(count), expected(estimate),
          enabled(active && !(std::getenv("OPTIQ_PROGRESS") && !std::strcmp(std::getenv("OPTIQ_PROGRESS"), "0"))) {
        if (!enabled) return;
        print();
        reporter = std::thread([this] {
            std::unique_lock<std::mutex> lock(mutex);
            while (!wake.wait_for(lock, std::chrono::seconds(5), [this] { return stopped; })) {
                lock.unlock(); print(); lock.lock();
            }
        });
    }
    optiq_progress(const optiq_progress &) = delete;
    optiq_progress & operator=(const optiq_progress &) = delete;
    ~optiq_progress() { stop(); }
    void set(int64_t n) { done.store(n); }
    void advance(int64_t n = 1) { done.fetch_add(n); }
    void stop() {
        { std::lock_guard<std::mutex> lock(mutex); stopped = true; }
        wake.notify_all();
        if (reporter.joinable()) reporter.join();
    }
    void finish() { stop(); if (total > 0) done.store(total); if (enabled) print(true); }
};
