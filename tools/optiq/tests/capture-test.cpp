#include "../stage/optiq-capture.h"
#include "../stage/optiq-storage.h"
#include <cstdio>

static void check(bool v, const char * s) { if (!v) throw std::runtime_error(s); }
static void cuda_check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
int main(int argc, char ** argv) {
    try {
        setenv("OPTIQ_RAM_MB", "0", 1);
        cuda_check(cudaSetDevice(0));
        const size_t largest = (size_t(16) << 20) + 17;
        void * device = nullptr; cuda_check(cudaMalloc(&device, largest));
        struct gpu_cleanup { void * p; ~gpu_cleanup() { cudaFree(p); } } gpu{device};
        optiq_buffer<unsigned char> data;
        std::vector<size_t> offsets{0}, sizes;
        for (int i = 0; i < 9; ++i) {
            sizes.push_back((size_t(i % 3 + 1) << 22) + size_t(i + 1));
            offsets.push_back(offsets.back() + sizes.back());
        }
        {
            optiq_capture_queue capture;
            for (int i = 0; i < 9; ++i) {
                cuda_check(cudaMemset(device, 23 + i, sizes[i]));
                capture.snapshot(sizes[i], [&](void * host) { cuda_check(cudaMemcpy(host, device, sizes[i], cudaMemcpyDeviceToHost)); },
                    [&, i](const void * host) {
                        if (!i) data.reserve(offsets.back());
                        data.resize_uninitialized(offsets[i + 1]);
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        optiq_parallel_copy(data.data() + offsets[i], host, sizes[i]);
                    });
            }
            capture.drain();
        }
        check(data.size() == offsets.back(), "capture writes were reordered");
        for (int i = 0; i < 9; ++i) for (size_t k = offsets[i]; k < offsets[i + 1]; ++k)
            check(data[k] == 23 + i, "GPU snapshot overwritten before writer completed");
        bool threw = false;
        try {
            optiq_capture_queue capture;
            capture.snapshot(4096, [&](void * host) { cuda_check(cudaMemcpy(host, device, 4096, cudaMemcpyDeviceToHost)); },
                             [](const void *) { throw std::runtime_error("injected writer failure"); });
            capture.drain();
        } catch (const std::runtime_error &) { threw = true; }
        check(threw, "writer exception was lost");
        threw = false;
        try {
            optiq_capture_queue capture;
            capture.snapshot(4096, [](void *) { throw std::runtime_error("injected read failure"); }, [](const void *) {});
        } catch (const std::runtime_error &) { threw = true; }
        check(threw, "snapshot read exception was lost");
        if (argc > 1 && std::string(argv[1]) == "--bench") {
            constexpr size_t frame = size_t(64) << 20;
            constexpr int batches = 16;
            void * large = nullptr; cuda_check(cudaMalloc(&large, frame));
            gpu_cleanup large_gpu{large};
            cuda_check(cudaMemset(large, 0x5A, frame));
            for (int mode = 0; mode < 2; ++mode) {
                optiq_buffer<unsigned char> output;
                output.reserve(frame * batches); output.resize_uninitialized(frame * batches);
                const auto start = std::chrono::steady_clock::now();
                if (!mode) {
                    for (int i = 0; i < batches; ++i)
                        cuda_check(cudaMemcpy(output.data() + size_t(i) * frame, large, frame, cudaMemcpyDeviceToHost));
                } else {
                    optiq_capture_queue capture;
                    for (int i = 0; i < batches; ++i)
                        capture.snapshot(frame, [&](void * host) { cuda_check(cudaMemcpy(host, large, frame, cudaMemcpyDeviceToHost)); },
                            [&, i](const void * host) { optiq_parallel_copy(output.data() + size_t(i) * frame, host, frame); });
                    capture.drain();
                }
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                for (int i = 0; i < batches; ++i) check(output[size_t(i) * frame] == 0x5A && output[(size_t(i) + 1) * frame - 1] == 0x5A, "capture benchmark corruption");
                printf("capture benchmark %s: %.3f s, %.3f GiB/s, CPU workers %zu\n", mode ? "pinned pipeline" : "synchronous mmap", seconds,
                       double(frame * batches) / (1ULL << 30) / seconds, optiq_copies().threads());
            }
        }
        puts("Capture pipeline: FIFO append, nine changing GPU snapshots, partial slots, file-backed writes, read/write failures and cleanup OK");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
