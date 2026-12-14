#pragma once

// Immutable snapshots share storage. Writers detach before modifying a snapshot.
// Large buffers live in unlinked temporary files: the last owner closes the file,
// and the kernel also reclaims it if the process is killed.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "optiq-copy.h"

namespace optiq_storage_detail {
// Without OPTIQ_RAM_MB: 85% of the memory the kernel reports as available (free plus reclaimable page cache). A tiny budget
// sends every capture to a file mapping, and writing tens of GiB through the page cache of a busy machine is throttled by
// the block layer: the copy workers sat in rq_qos_wait while the GPUs idled. The rest of the memory stays for the page cache
// (the model's CPU tensors), pinned buffers and the other processes. A layer needs its carried stream and the dump of a stage
// in memory at once (32 KiB each per token at 8192 channels): with less, the dump becomes a file mapping, which cannot be
// pinned for the transfers and is read at disk speed.
inline size_t default_ram_limit() {
    size_t kb = 0;
    if (FILE * f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
        std::fclose(f);
    }
    return kb ? kb / 100 * 85 << 10 : size_t(1024) << 20;
}
inline std::atomic<size_t> & ram_used() { static std::atomic<size_t> n{0}; return n; }
inline size_t ram_limit() {
    static const size_t n = [] {
        const char * s = std::getenv("OPTIQ_RAM_MB");
        if (!s) return default_ram_limit();
        char * end = nullptr;
        const auto v = std::strtoull(s, &end, 10);
        if (*s == '-' || end == s || *end || v > (SIZE_MAX >> 20)) throw std::runtime_error("invalid OPTIQ_RAM_MB");
        return size_t(v) << 20;
    }();
    return n;
}
inline bool claim(size_t n) {
    auto & used = ram_used();
    size_t old = used.load();
    do { if (old > ram_limit() || n > ram_limit() - old) return false; }
    while (!used.compare_exchange_weak(old, old + n));
    return true;
}
// Called before a RAM block goes back to the system or to the pool: the driver registration of its pages has to end first.
inline void (*before_free)(void *, size_t) = nullptr;
// Big RAM blocks are kept for the next buffer of about their size instead of going back to the system: a fresh block is
// page-faulted on first touch, and the dump of every stage is 10-70 GiB. A pooled block is unpinned and marked MADV_FREE: the
// kernel may take its pages back when the memory is wanted (the page cache of the table of the PLE layer was starved by
// pooled blocks that could not be reclaimed), and when nobody wants it the block comes back with its pages mapped. Its
// content is garbage either way. It still counts against the budget; it is given back when a claim needs the room (and
// only if that makes the claim succeed).
struct pooled { void * p; size_t bytes; };
inline std::mutex & pool_mutex() { static std::mutex m; return m; }
inline std::vector<pooled> & pool_list() { static std::vector<pooled> v; return v; }
inline std::atomic<size_t> & pool_bytes() { static std::atomic<size_t> n{0}; return n; }
constexpr size_t pool_min = size_t(256) << 20;
inline void release_ram(void * p, size_t bytes) {
    if (before_free) before_free(p, bytes);
    std::free(p);
    ram_used().fetch_sub(bytes);
}
inline void trim_pool() {
    std::lock_guard<std::mutex> lock(pool_mutex());
    for (const auto & e : pool_list()) release_ram(e.p, e.bytes);
    pool_list().clear();
    pool_bytes().store(0);
}
inline void * take_pooled(size_t n, size_t & bytes) {
    if (n < pool_min) return nullptr;
    std::lock_guard<std::mutex> lock(pool_mutex());
    auto & v = pool_list();
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < v.size(); ++i) if (v[i].bytes >= n && v[i].bytes <= 4 * n && (best == SIZE_MAX || v[i].bytes < v[best].bytes)) best = i;
    if (best == SIZE_MAX) return nullptr;
    void * p = v[best].p; bytes = v[best].bytes;
    v.erase(v.begin() + best);
    pool_bytes().fetch_sub(bytes);
    return p;
}
inline bool claim_evicting(size_t n) {
    if (claim(n)) return true;
    const size_t pooled_now = pool_bytes().load(), used = ram_used().load();
    if (!pooled_now || pooled_now > used || n > ram_limit() || used - pooled_now > ram_limit() - n) return false;
    trim_pool();
    return claim(n);
}
// With 4 KiB pages the first touch of every page of a big block is a fault: 1.9 GiB/s on a virtual machine, so the dump of a
// stage (50 GiB) takes 25 s to write. 2 MiB pages touch at 10 GiB/s on an idle machine, but when the memory is full of page
// cache (as it is during a run: the model's file) every such fault compacts memory synchronously with the default
// defrag=madvise, and the capture slowed down more than tenfold. So it is opt-in: OPTIQ_HUGEPAGES=1, for a machine with
// /sys/kernel/mm/transparent_hugepage/defrag set to defer+madvise or with free memory to spare.
inline void * alloc_ram(size_t n) {
    constexpr size_t huge = size_t(2) << 20;
    static const bool want = [] { const char * s = std::getenv("OPTIQ_HUGEPAGES"); return s && std::strcmp(s, "0"); }();
    if (!want || n < 8 * huge) return std::malloc(n);
    void * p = nullptr;
    if (posix_memalign(&p, huge, n)) return nullptr;
#ifdef MADV_HUGEPAGE
    madvise(p, n, MADV_HUGEPAGE);
#endif
    return p;
}
struct block {
    void * p = nullptr;
    size_t bytes = 0;
    int fd = -1;
    bool mapped = false;
    ~block() {
        if (mapped) { if (p) munmap(p, bytes); }
        else if (p) {
            if (bytes >= pool_min) {
                try {
                    if (before_free) before_free(p, bytes);       // pinned pages cannot be reclaimed
#ifdef MADV_FREE
                    madvise(p, bytes, MADV_FREE);
#endif
                    std::lock_guard<std::mutex> lock(pool_mutex());
                    pool_list().push_back({p, bytes});
                    pool_bytes().fetch_add(bytes);
                    p = nullptr;
                } catch (...) {}
            }
            if (p) release_ram(p, bytes);
        }
        if (fd >= 0) close(fd);
    }
    explicit block(size_t n, bool file = false) : bytes(n) {
        if (!file) {
            size_t pooled_bytes = 0;
            if (void * q = take_pooled(n, pooled_bytes)) { p = q; bytes = pooled_bytes; return; }
            if (claim_evicting(n)) {
                p = alloc_ram(n);
                if (p) return;
                ram_used().fetch_sub(n);
                throw std::bad_alloc();
            }
        }
        const char * env = std::getenv("OPTIQ_OFFLOAD_DIR");
        const auto dir = env && *env ? std::filesystem::path(env) : std::filesystem::temp_directory_path();
        std::filesystem::create_directories(dir);
        std::string path = (dir / "optiq-XXXXXX").string();
        std::vector<char> name(path.begin(), path.end()); name.push_back(0);
        fd = mkstemp(name.data());
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "create OptiQ scratch file");
        unlink(name.data());
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        if (n > size_t(std::numeric_limits<off_t>::max())) { close(fd); fd = -1; throw std::length_error("OptiQ scratch file too large"); }
        // Reserve real space before touching the mapping; ENOSPC must not become SIGBUS.
        int err = posix_fallocate(fd, 0, off_t(n));
        if (err) { close(fd); fd = -1; throw std::system_error(err, std::generic_category(), "reserve OptiQ scratch space"); }
        p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { p = nullptr; const int e = errno; close(fd); fd = -1; throw std::system_error(e, std::generic_category(), "map OptiQ scratch file"); }
        mapped = true;
        // The mapping keeps the unlinked inode alive; no descriptor per sequence.
        close(fd); fd = -1;
    }
};
}

template<class T> class optiq_buffer {
    static_assert(std::is_trivially_copyable<T>::value, "OptiQ storage holds scalar data");
    std::shared_ptr<optiq_storage_detail::block> b;
    size_t len = 0;
    void writable(size_t capacity) {
        if (capacity > SIZE_MAX / sizeof(T)) throw std::length_error("OptiQ buffer size overflow");
        const size_t bytes = capacity * sizeof(T);
        if (b && b.unique() && bytes <= b->bytes) return;
        if (!bytes) return;
        auto next = std::make_shared<optiq_storage_detail::block>(bytes, b && b->mapped);
        if (len) optiq_parallel_copy(next->p, b->p, len * sizeof(T));
        b = std::move(next);
    }
public:
    using value_type = T;
    using iterator = T *;
    using const_iterator = const T *;
    optiq_buffer() = default;
    optiq_buffer(const optiq_buffer &) = default;
    optiq_buffer & operator=(const optiq_buffer &) = default;
    optiq_buffer(optiq_buffer && other) noexcept : b(std::move(other.b)), len(other.len) { other.len = 0; }
    optiq_buffer & operator=(optiq_buffer && other) noexcept {
        if (this != &other) { b = std::move(other.b); len = other.len; other.len = 0; }
        return *this;
    }
    explicit optiq_buffer(size_t n, T value = T{}) { resize(n, value); }
    size_t size() const { return len; }
    size_t capacity() const { return b ? b->bytes / sizeof(T) : 0; }
    bool empty() const { return len == 0; }
    bool file_backed() const { return b && b->mapped; }
    const T * data() const { return b ? static_cast<const T *>(b->p) : nullptr; }
    T * data() { writable(capacity()); return b ? static_cast<T *>(b->p) : nullptr; }
    const T * begin() const { return data(); }
    const T * end() const { return len ? data() + len : data(); }
    T * begin() { return data(); }
    T * end() { return len ? data() + len : data(); }
    const T & operator[](size_t n) const { return data()[n]; }
    T & operator[](size_t n) { return data()[n]; }
    void reserve(size_t n) { if (n > capacity()) writable(n); }
    void resize_uninitialized(size_t n) { writable(std::max(n, capacity())); len = n; }
    void resize(size_t n, T value = T{}) {
        const size_t old = len; resize_uninitialized(n);
        if (n > old) std::fill(data() + old, data() + n, value);
    }
    void clear() { b.reset(); len = 0; }
    void assign(size_t n, T value) { clear(); resize(n, value); }
    template<class It> void assign(It first, It last) {
        const size_t n = size_t(std::distance(first, last));
        clear(); resize_uninitialized(n); if (n) std::copy(first, last, data());
    }
    template<class It> void insert(T * where, It first, It last) {
        if (where != end()) throw std::logic_error("OptiQ storage only supports append");
        const size_t n = size_t(std::distance(first, last)), old = len;
        if (n > SIZE_MAX - old) throw std::length_error("OptiQ append size overflow");
        resize_uninitialized(old + n); if (n) std::copy(first, last, data() + old);
    }
    void swap(optiq_buffer & other) noexcept { b.swap(other.b); std::swap(len, other.len); }
};
