// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/optiq-copy.h"
#include <atomic>
#include <cstdio>

static void check(bool v, const char * s) { if (!v) throw std::runtime_error(s); }
int main() {
    try {
        constexpr size_t n = (size_t(17) << 20) + 37;
        std::vector<unsigned char> src(n), a(n + 32, 0xBE), b(n + 32, 0xBE);
        for (size_t i = 0; i < n; ++i) src[i] = static_cast<unsigned char>((i * 31) ^ (i >> 9));
        std::thread first([&] { for (int i = 0; i < 5; ++i) optiq_parallel_copy(a.data() + 16, src.data(), n); });
        std::thread second([&] { for (int i = 0; i < 5; ++i) optiq_parallel_copy(b.data() + 16, src.data(), n); });
        first.join(); second.join();
        check(!std::memcmp(a.data() + 16, src.data(), n) && !std::memcmp(b.data() + 16, src.data(), n), "parallel copy corruption");
        for (size_t i = 0; i < 16; ++i) check(a[i] == 0xBE && b[i] == 0xBE && a[n + 16 + i] == 0xBE && b[n + 16 + i] == 0xBE, "copy wrote beyond destination");
        {
            optiq_prefetch<optiq_owned_array<int>> input(9, [](size_t i) {
                optiq_owned_array<int> p(1001); for (size_t k = 0; k < p.size(); ++k) p.data()[k] = int(i * 10000 + k); return p;
            });
            for (int i = 0; i < 9; ++i) { auto p = input.next(); check(p.data()[0] == i * 10000 && p.data()[1000] == i * 10000 + 1000, "prefetch order corrupted"); }
        }
        {
            optiq_prefetch<int> early_exit(1000000, [](size_t i) { return int(i); });
            check(early_exit.next() == 0, "first prefetched item invalid");
        } // producer blocked on the bounded queue must join without a hang
        bool threw = false;
        try {
            optiq_prefetch<int> broken(10, [](size_t i) { if (i == 2) throw std::runtime_error("injected producer failure"); return int(i); });
            for (int i = 0; i < 10; ++i) (void) broken.next();
        } catch (const std::runtime_error &) { threw = true; }
        check(threw, "producer exception was lost");
        puts("CPU copies: concurrent odd-sized buffers and guards, ordered bounded prefetch, early exit and exceptions OK");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
