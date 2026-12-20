// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

struct optiq_copy_region { void * dst; const void * src; size_t bytes; };

// Shared by the capture writer and both GPU feeders. Never create a thread per
// memcpy or per tile. A batch is fully constructed before publication, so an
// allocation failure cannot leave tasks using pointers whose caller unwound.
class optiq_copy_pool {
    struct completion {
        std::mutex mutex;
        std::condition_variable ready;
        size_t remaining = 0;
    };
    std::mutex mutex;
    std::condition_variable ready;
    std::list<std::function<void()>> jobs;
    std::vector<std::thread> workers;
    bool stopping = false;
    static size_t automatic_threads() {
        size_t n = std::max(1u, std::thread::hardware_concurrency());
#ifdef __linux__
        cpu_set_t cpus; CPU_ZERO(&cpus);
        if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0) n = std::max(1, CPU_COUNT(&cpus));
#endif
        if (const char * s = std::getenv("OPTIQ_COPY_THREADS")) {
            char * end = nullptr; const auto value = std::strtoul(s, &end, 10);
            if (*s == '-' || end == s || *end || value > n) throw std::runtime_error("invalid OPTIQ_COPY_THREADS");
            return size_t(value);
        }
        return std::min<size_t>(8, std::max<size_t>(1, n / 4));
    }
    void stop() noexcept {
        { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
        ready.notify_all();
        for (auto & w : workers) if (w.joinable()) w.join();
    }
public:
    optiq_copy_pool() {
        try {
            const size_t n = automatic_threads();
            for (size_t i = 0; i < n; ++i) workers.emplace_back([this] {
                for (;;) {
                    std::function<void()> job;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        ready.wait(lock, [this] { return stopping || !jobs.empty(); });
                        if (jobs.empty() && stopping) return;
                        job = std::move(jobs.front()); jobs.pop_front();
                    }
                    job();
                }
            });
        } catch (...) { stop(); throw; }
    }
    optiq_copy_pool(const optiq_copy_pool &) = delete;
    optiq_copy_pool & operator=(const optiq_copy_pool &) = delete;
    ~optiq_copy_pool() { stop(); }
    size_t threads() const { return workers.size(); }
    void copy(const std::vector<optiq_copy_region> & regions) {
        if (workers.empty()) {
            for (const auto & r : regions) if (r.bytes) std::memcpy(r.dst, r.src, r.bytes);
            return;
        }
        auto done = std::make_shared<completion>();
        std::list<std::function<void()>> batch;
        constexpr size_t chunk = size_t(4) << 20;
        for (const auto & r : regions) for (size_t off = 0; off < r.bytes; off += std::min(chunk, r.bytes - off)) {
            const size_t bytes = std::min(chunk, r.bytes - off);
            batch.emplace_back([=] {
                std::memcpy(static_cast<char *>(r.dst) + off, static_cast<const char *>(r.src) + off, bytes);
                { std::lock_guard<std::mutex> lock(done->mutex); --done->remaining; }
                done->ready.notify_one();
            });
        }
        if (batch.empty()) return;
        done->remaining = batch.size();
        {
            std::lock_guard<std::mutex> lock(mutex);
            jobs.splice(jobs.end(), batch);
        }
        ready.notify_all();
        std::unique_lock<std::mutex> lock(done->mutex);
        done->ready.wait(lock, [&] { return done->remaining == 0; });
    }
};

inline optiq_copy_pool & optiq_copies() { static optiq_copy_pool pool; return pool; }
inline void optiq_parallel_copy(void * dst, const void * src, size_t bytes) {
    if (bytes < (size_t(1) << 20)) { if (bytes) std::memcpy(dst, src, bytes); }
    else optiq_copies().copy({{dst, src, bytes}});
}

// No value-initialization pass over large staging buffers before their actual copy. Big arrays are recycled: a fresh
// allocation is page-faulted on first touch (1.9 GiB/s on a virtual machine, 35 GB per stage of carried stream), a recycled
// one is already mapped (15 GiB/s). The free list is short, so it holds a few batches at most.
namespace optiq_array_pool_detail {
struct entry { void * p; size_t bytes; };
struct holder {
    std::mutex mutex;
    std::vector<entry> free_list;
    ~holder() { for (auto & e : free_list) ::operator delete(e.p); }
};
inline holder & pool() { static holder h; return h; }
constexpr size_t min_bytes = size_t(1) << 20, max_entries = 12;
}
// Give the recycled arrays back to the system.
inline void optiq_array_pool_trim() {
    auto & h = optiq_array_pool_detail::pool();
    std::lock_guard<std::mutex> lock(h.mutex);
    for (auto & e : h.free_list) ::operator delete(e.p);
    h.free_list.clear();
}
template<class T> class optiq_owned_array {
    static_assert(std::is_trivially_default_constructible<T>::value && std::is_trivially_destructible<T>::value, "raw storage");
    T * p = nullptr;
    size_t n = 0, cap = 0;                  // elements, bytes
    void release() noexcept {
        if (!p) return;
        if (cap >= optiq_array_pool_detail::min_bytes) {
            auto & h = optiq_array_pool_detail::pool();
            std::lock_guard<std::mutex> lock(h.mutex);
            if (h.free_list.size() < optiq_array_pool_detail::max_entries) {
                try { h.free_list.push_back({p, cap}); p = nullptr; } catch (...) {}
            }
        }
        if (p) ::operator delete(p);
        p = nullptr; n = 0; cap = 0;
    }
public:
    optiq_owned_array() = default;
    explicit optiq_owned_array(size_t count) : n(count) {
        if (!count) return;
        if (count > SIZE_MAX / sizeof(T)) throw std::length_error("OptiQ array size overflow");
        const size_t bytes = count * sizeof(T);
        if (bytes >= optiq_array_pool_detail::min_bytes) {
            auto & h = optiq_array_pool_detail::pool();
            std::lock_guard<std::mutex> lock(h.mutex);
            size_t best = SIZE_MAX;
            for (size_t i = 0; i < h.free_list.size(); ++i) {
                const auto & e = h.free_list[i];
                if (e.bytes >= bytes && e.bytes <= bytes + bytes / 4 + optiq_array_pool_detail::min_bytes &&
                    (best == SIZE_MAX || e.bytes < h.free_list[best].bytes)) best = i;
            }
            if (best != SIZE_MAX) {
                p = static_cast<T *>(h.free_list[best].p); cap = h.free_list[best].bytes;
                h.free_list.erase(h.free_list.begin() + best);
                return;
            }
        }
        p = static_cast<T *>(::operator new(bytes)); cap = bytes;
    }
    optiq_owned_array(const optiq_owned_array &) = delete;
    optiq_owned_array & operator=(const optiq_owned_array &) = delete;
    optiq_owned_array(optiq_owned_array && o) noexcept : p(o.p), n(o.n), cap(o.cap) { o.p = nullptr; o.n = o.cap = 0; }
    optiq_owned_array & operator=(optiq_owned_array && o) noexcept {
        if (this != &o) { release(); p = o.p; n = o.n; cap = o.cap; o.p = nullptr; o.n = o.cap = 0; }
        return *this;
    }
    ~optiq_owned_array() { release(); }
    T * data() { return p; }
    const T * data() const { return p; }
    size_t size() const { return n; }
};

// One producer, at most two prepared inputs in the queue. Only CPU-owned data
// belongs here; the producer must never access or mutate the llama context.
template<class T> class optiq_prefetch {
    std::function<T(size_t)> prepare;
    size_t count = 0, position = 0;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<T> items;
    std::exception_ptr error;
    bool stopped = false, asynchronous;
    std::thread producer;
public:
    optiq_prefetch(size_t n, std::function<T(size_t)> fn, bool active = true)
        : prepare(std::move(fn)), count(n), asynchronous(active) {
        if (asynchronous) producer = std::thread([this] {
            try {
                for (size_t i = 0; i < count; ++i) {
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        ready.wait(lock, [this] { return stopped || items.size() < 2; });
                        if (stopped) return;
                    }
                    T item = prepare(i);
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (stopped) return;
                        items.push_back(std::move(item));
                    }
                    ready.notify_all();
                }
            } catch (...) {
                { std::lock_guard<std::mutex> lock(mutex); error = std::current_exception(); }
                ready.notify_all();
            }
        });
    }
    optiq_prefetch(const optiq_prefetch &) = delete;
    optiq_prefetch & operator=(const optiq_prefetch &) = delete;
    ~optiq_prefetch() {
        { std::lock_guard<std::mutex> lock(mutex); stopped = true; }
        ready.notify_all();
        if (producer.joinable()) producer.join();
    }
    T next() {
        if (position >= count) throw std::out_of_range("OptiQ prefetch exhausted");
        if (!asynchronous) return prepare(position++);
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait(lock, [this] { return error || !items.empty(); });
        if (error) std::rethrow_exception(error);
        T result = std::move(items.front()); items.pop_front(); ++position;
        lock.unlock(); ready.notify_all();
        return result;
    }
};
