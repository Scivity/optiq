#include "../stage/optiq-storage.h"
#include <filesystem>
#include <cstdio>
#include <thread>

static void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char ** argv) {
    try {
        const bool disk = argc > 1 && std::string(argv[1]) == "disk";
        const bool pool = argc > 1 && std::string(argv[1]) == "pool";    // a budget that holds big blocks: they are recycled
        setenv("OPTIQ_RAM_MB", disk ? "0" : pool ? "1024" : "4", 1);
        const auto descriptors = [] {
            return std::distance(std::filesystem::directory_iterator("/proc/self/fd"), std::filesystem::directory_iterator{});
        };
        const auto before = descriptors();
        {
            optiq_buffer<float> a;
            a.reserve(1024); a.resize(513, 2.0f);
            check(a.file_backed() == disk, "wrong storage backend");
            auto snapshot = a;
            a[7] = 9;
            check(snapshot[7] == 2 && a[7] == 9, "snapshot modified by writer");
            a.resize(2000, 3.0f);
            check(a[7] == 9 && a[512] == 2 && a[513] == 3 && a[1999] == 3, "growth corrupted data");
            auto moved = std::move(a);
            check(a.empty() && moved.size() == 2000, "invalid moved-from buffer");
            a.resize(5, 11);
            check(a[4] == 11 && moved[7] == 9, "move reuse corrupted data");
            const float tail[] = { 4, 5, 6 };
            moved.insert(moved.end(), tail, tail + 3);
            check(moved.size() == 2003 && moved[2002] == 6, "append corrupted data");
            std::vector<optiq_buffer<float>> streams;
            for (int i = 0; i < 1500; ++i) streams.emplace_back(128, float(i));
            check(descriptors() <= before + 2, "scratch mappings leaked descriptors");
            for (int i = 0; i < 1500; ++i) check(streams[i][127] == i, "stream data corrupted");
            try {
                optiq_buffer<float> fail;
                fail.reserve(SIZE_MAX);
                check(false, "overflow was accepted");
            } catch (const std::length_error &) {}
            // Exercise concurrent claims and destruction of the aggregate RAM budget.
            std::vector<std::thread> workers;
            for (int i = 0; i < 4; ++i) workers.emplace_back([] {
                for (int j = 0; j < 8; ++j) {
                    optiq_buffer<float> b(65536, 17);
                    check(b[65535] == 17, "concurrent buffer corrupted");
                }
            });
            for (auto & w : workers) w.join();
        }
        {   // a big block is kept for the next buffer of its size, and given back on demand
            optiq_buffer<unsigned char> first(size_t(300) << 20, 1);
            const void * where = first.data();
            first.clear();
            optiq_buffer<unsigned char> second(size_t(280) << 20, 2);
            check(!pool || second.data() == where, "a freed big block was not reused");
            check(second[0] == 2 && second[(size_t(280) << 20) - 1] == 2, "reused block corrupted");
        }
        optiq_storage_detail::trim_pool();
        check(optiq_storage_detail::ram_used() == 0, "RAM reservation leaked");
        check(descriptors() == before, "descriptor leaked after destruction");
        printf("storage %s: snapshots, growth, move, 1500 mappings, concurrent allocation, block reuse and cleanup OK\n", disk ? "disk" : pool ? "pool" : "RAM");
        return 0;
    } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
