// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

// OptiQ's logo palette. File/pipe output stays plain unless color is forced.
namespace optiq_log {
enum class tone { label, progress, complete, warning, error };

inline bool color(FILE * stream) {
    if (std::getenv("NO_COLOR")) return false;
    const char * mode = std::getenv("OPTIQ_COLOR");
    if (mode && (!std::strcmp(mode, "never") || !std::strcmp(mode, "0"))) return false;
    if (mode && (!std::strcmp(mode, "always") || !std::strcmp(mode, "1"))) return true;
    const char * term = std::getenv("TERM");
    if (term && !std::strcmp(term, "dumb")) return false;
#ifdef _WIN32
    return _isatty(_fileno(stream)) != 0;
#else
    return isatty(fileno(stream)) != 0;
#endif
}

inline std::string paint(const std::string & text, tone kind, FILE * stream = stderr) {
    if (!color(stream)) return text;
    const char * code = "\033[38;2;157;23;203m"; // purple
    switch (kind) {
        case tone::label: break;
        case tone::progress: code = "\033[38;2;220;24;115m"; break; // pink
        case tone::complete: code = "\033[38;2;255;82;28m"; break;  // orange
        case tone::warning: code = "\033[1;38;2;255;156;55m"; break;
        case tone::error: code = "\033[1;31m"; break;
    }
    return std::string(code) + text + "\033[0m";
}

inline std::string scope(int layer, int stage = 0) {
    return "L" + std::to_string(layer) + (stage > 0 ? "/S" + std::to_string(stage) : "");
}

// Format a whole line before writing: heartbeat and worker lines cannot split
// each other inside a FILE stream. No carriage-return animation in saved logs.
#if defined(__GNUC__)
__attribute__((format(printf, 4, 5)))
#endif
inline void write(FILE * stream, const std::string & scope, tone kind, const char * format, ...) {
    va_list args, copy;
    va_start(args, format); va_copy(copy, args);
    const int count = std::vsnprintf(nullptr, 0, format, copy);
    va_end(copy);
    if (count < 0) { va_end(args); return; }
    std::vector<char> text(size_t(count) + 1);
    std::vsnprintf(text.data(), text.size(), format, args); va_end(args);
    std::string line = paint("[" + scope + "]", kind, stream) + " " + std::string(text.data(), size_t(count));
    if (line.empty() || line.back() != '\n') line += '\n';
    std::fwrite(line.data(), 1, line.size(), stream);
    std::fflush(stream);
}
} // namespace optiq_log
