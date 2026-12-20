// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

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
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include "optiq-log.h"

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
    std::function<std::string()> details;
    clock::time_point started = clock::now();
    std::atomic<int64_t> done{0};
    std::mutex mutex;
    std::condition_variable wake;
    bool stopped = false;
    std::thread reporter;
    void print(bool final = false) const {
        const double elapsed = std::chrono::duration<double>(clock::now() - started).count();
        const auto n = done.load();
        std::string body;
        char value[96];
        if (total > 0) {
            const double fraction = std::max(0.0, std::min(1.0, double(n) / double(total)));
            const int filled = int(fraction * 16);
            const std::string bar = "[" + std::string(filled, '=') + std::string(16 - filled, '.') + "]";
            std::snprintf(value, sizeof(value), "%5.1f%%", 100.0 * fraction);
            body = optiq_log::paint(bar, final ? optiq_log::tone::complete : optiq_log::tone::progress) + " " +
                   optiq_log::paint(value, optiq_log::tone::complete);
            if (!unit.empty()) {
                body += " | " + std::to_string(n) + "/" + std::to_string(total) + " " + unit;
            }
            if (details) body += " | " + details();
            body += " | elapsed " + optiq_duration(elapsed);
            // Mixed MoE build/search work has no meaningful uniform cost per
            // visit. Empty units suppress its aggregate count and linear ETA.
            if (!unit.empty()) {
                const double eta = n > 0 ? elapsed * double(std::max<int64_t>(0, total - n)) / double(n) : -1;
                body += " | ETA " + (n > 0 || final ? optiq_duration(eta) : "pending");
            }
        } else {
            body = final ? "done" : details ? details() : "step " + std::to_string(n);
            body += " | elapsed " + optiq_duration(elapsed);
            if (!final && expected > elapsed) body += " | ETA " + optiq_duration(expected - elapsed);
        }
        if (final && total > 0) body += " | done";
        optiq_log::write(stderr, label, final ? optiq_log::tone::complete : optiq_log::tone::label, "%s", body.c_str());
    }
public:
    explicit optiq_progress(std::string name, int64_t count = 0, bool active = true, std::string units = "items", double estimate = 0,
                            std::function<std::string()> description = {})
        : label(std::move(name)), unit(std::move(units)), total(count), expected(estimate),
          enabled(active && !(std::getenv("OPTIQ_PROGRESS") && !std::strcmp(std::getenv("OPTIQ_PROGRESS"), "0"))), details(std::move(description)) {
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
