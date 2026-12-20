# SPDX-FileCopyrightText: 2026 Ivan K
# SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
# See the repository LICENSING.md for mathematical and third-party material.

# OptiQ tools; layer-sweep, layer-sens, err-dump and optiq-layer need the QS_START / QS_STOP graph cut in
# the graph builders of src/models (optiq-cut.h) and the unallocated-input guards in src/llama-graph.cpp and ggml/src/ggml-backend.cpp

add_library(optiq-licenses STATIC)
license_generate(optiq-licenses)

add_subdirectory(act-stats)
add_subdirectory(err-dump)
add_subdirectory(layer-sens)
add_subdirectory(layer-sweep)
add_subdirectory(quality)
add_subdirectory(stage)
