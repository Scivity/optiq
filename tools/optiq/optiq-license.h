// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <cstdio>
#include <cstring>

extern const char * LICENSES[];

inline bool optiq_print_licenses(int argc, char ** argv) {
    if (argc != 2 || std::strcmp(argv[1], "--license") != 0) {
        return false;
    }

    for (const char * const * license = LICENSES; *license; ++license) {
        std::puts(*license);
    }
    return true;
}
