// DREX release version: the single source of truth.
// The top-level CMakeLists.txt reads these three numbers for project(VERSION), so bump them here only.
#pragma once

#define DREX_VERSION_MAJOR 5
#define DREX_VERSION_MINOR 0
#define DREX_VERSION_PATCH 0

#define DREX_VERSION_STR_(x) #x
#define DREX_VERSION_STR(x) DREX_VERSION_STR_(x)
#define DREX_VERSION_STRING \
    DREX_VERSION_STR(DREX_VERSION_MAJOR) "." DREX_VERSION_STR(DREX_VERSION_MINOR) "." DREX_VERSION_STR(DREX_VERSION_PATCH)

namespace drex {
inline constexpr const char* kVersionString = DREX_VERSION_STRING;
} // namespace drex
