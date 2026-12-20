# OptiQ fork modifications by Ivan K, copyright 2026.
# Ivan K's modifications are licensed under LicenseRef-MITNC-1.0.
# Upstream material retains its existing license. See the repository LICENSING.md.

# dependencies

find_package(Threads REQUIRED)

# flags

llama_add_compile_flags()

# tools: quantization, imatrix, perplexity and KL divergence, gguf split/merge, and the OptiQ analysis tools

add_subdirectory(gguf-split)
add_subdirectory(imatrix)
add_subdirectory(llama-bench)
add_subdirectory(mtmd)
add_subdirectory(perplexity)
add_subdirectory(quantize)
if (LLAMA_BUILD_SERVER)
    # the chat UI lives in ui/apps/chat, outside tools/
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ui/apps/chat ${CMAKE_BINARY_DIR}/ui/apps/chat)
    add_subdirectory(server)
endif()
add_subdirectory(optiq)
