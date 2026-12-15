set(TARGET optiq-quality)

# prompts.txt is what the tool uses when it is given neither a text (-f) nor prompts (--prompts); it is built into the binary
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/prompts.txt DEFAULT_PROMPTS)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/default-prompts.h "static const char * const DEFAULT_PROMPTS = R\"PROMPTS(${DEFAULT_PROMPTS})PROMPTS\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/prompts.txt)

add_executable(${TARGET} quality.cpp)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
