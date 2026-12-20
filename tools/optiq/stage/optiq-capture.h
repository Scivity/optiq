// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include "optiq-copy.h"
#include "optiq-storage.h"
#include <cuda_runtime.h>
#include <array>
#include <cstdio>

// The decoder synchronously snapshots a live GPU tensor into pinned memory.
// A CPU writer then consumes the snapshot while the decoder advances. Only the
// writer touches the destination storage; drain before inspecting or releasing it.
class optiq_capture_queue {
    enum class status { free, filling, queued, writing };
    struct slot {
        void * host = nullptr;
        size_t capacity = 0;
        status state = status::free;
        std::function<void(const void *)> write;
    };
    std::array<slot, 2> slots;
    std::array<size_t, 2> order{};
    size_t head = 0, tail = 0, count = 0;
    std::mutex mutex;
    std::condition_variable ready;
    std::exception_ptr error;
    bool stopping = false;
    std::thread writer;
    bool idle() const {
        return slots[0].state == status::free && slots[1].state == status::free;
    }
public:
    optiq_capture_queue() : writer([this] {
        for (;;) {
            size_t index;
            std::function<void(const void *)> task;
            {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [this] { return stopping || count; });
                if (!count && stopping) return;
                index = order[head]; head = (head + 1) % slots.size(); --count;
                slots[index].state = status::writing;
                task = std::move(slots[index].write);
            }
            try { task(slots[index].host); }
            catch (...) {
                std::lock_guard<std::mutex> lock(mutex);
                if (!error) error = std::current_exception();
            }
            task = {};
            { std::lock_guard<std::mutex> lock(mutex); slots[index].state = status::free; }
            ready.notify_all();
        }
    }) {}
    optiq_capture_queue(const optiq_capture_queue &) = delete;
    optiq_capture_queue & operator=(const optiq_capture_queue &) = delete;
    ~optiq_capture_queue() {
        { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
        ready.notify_all();
        if (writer.joinable()) writer.join();
        // All reads were synchronous and all accepted writes have joined.
        for (auto & s : slots) release(s);
    }
    // the pinned slots are charged to the RAM budget for as long as they are held, like the engine's staging tiles
    static void release(slot & s) {
        if (!s.host) return;
        if (cudaFreeHost(s.host) == cudaSuccess) optiq_storage_detail::unclaim(s.capacity);
        s.host = nullptr; s.capacity = 0;
    }
    template<class Read, class Write> void snapshot(size_t bytes, Read && read, Write && write) {
        std::function<void(const void *)> task(std::forward<Write>(write));
        size_t index = 0;
        {
            std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock, [this] {
                return error || slots[0].state == status::free || slots[1].state == status::free;
            });
            if (error) std::rethrow_exception(error);
            index = slots[0].state == status::free ? 0 : 1;
            slots[index].state = status::filling;
        }
        auto & s = slots[index];
        try {
            if (bytes > s.capacity) {
                release(s);
                if (!optiq_storage_detail::claim_evicting(bytes))
                    throw std::runtime_error("capture pinned allocation: " + std::to_string(bytes >> 20) + " MiB over the RAM budget");
                void * next = nullptr;
                const auto rc = cudaHostAlloc(&next, bytes, cudaHostAllocPortable);
                optiq_storage_detail::finish_claim(bytes, rc == cudaSuccess);
                if (rc != cudaSuccess) throw std::runtime_error(std::string("capture pinned allocation: ") + cudaGetErrorString(rc));
                s.host = next; s.capacity = bytes;
            }
            read(s.host); // must complete before the graph can reuse the GPU tensor
            {
                std::lock_guard<std::mutex> lock(mutex);
                s.write = std::move(task); s.state = status::queued;
                order[tail] = index; tail = (tail + 1) % slots.size(); ++count;
            }
            ready.notify_all();
        } catch (...) {
            { std::lock_guard<std::mutex> lock(mutex); s.state = status::free; }
            ready.notify_all(); throw;
        }
    }
    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait(lock, [this] { return idle(); });
        if (error) std::rethrow_exception(error);
    }
};
