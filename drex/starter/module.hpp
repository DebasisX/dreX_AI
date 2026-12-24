#pragma once

// Loads the engine built for this CPU: drex_engine-<level>.so / .dll, next to the program or library that contains this code.

#include "drex/starter/cpu_level.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <climits>
#  include <dlfcn.h>
#endif

namespace drex::starter {

class Module {
public:
    // The best engine that is there and that this CPU runs; DREX_CPU_LEVEL=<level> asks for one. Prints why when there is none.
    static const Module& get() {
        static const Module m;
        return m;
    }
    bool loaded() const noexcept { return handle_ != nullptr; }
    void* symbol(const char* name) const noexcept {
        if (handle_ == nullptr) return nullptr;
#if defined(_WIN32)
        return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle_), name));
#else
        return dlsym(handle_, name);
#endif
    }

private:
    Module() {
        const CpuBits cpu = read_cpu();
        const char* asked = std::getenv("DREX_CPU_LEVEL");
        if (asked != nullptr && *asked == '\0') asked = nullptr;
        bool known = asked == nullptr, any = false;
        std::string failure;
        for (const char* level : kLevels) {
            if (asked != nullptr && std::strcmp(asked, level) != 0) continue;
            known = true;
            if (!runs(cpu, level)) continue;
            any = true;
            if (open(level, failure)) return;
        }
        std::fprintf(stderr, "drex: ");
        if (!known) {
            std::fprintf(stderr, "DREX_CPU_LEVEL=%s is not a level. Levels:", asked);
            for (const char* level : kLevels) std::fprintf(stderr, " %s", level);
            std::fprintf(stderr, "\n");
        } else if (!any) {
            std::fprintf(stderr, asked != nullptr ? "this CPU cannot run the '%s' engine (DREX_CPU_LEVEL)\n"
                                                  : "this CPU has no AVX2, which every engine needs%s\n", asked != nullptr ? asked : "");
        } else {
            std::fprintf(stderr, "no engine for this CPU next to this program%s%s\n", failure.empty() ? "" : ": ", failure.c_str());
        }
    }

#if defined(_WIN32)
    bool open(const char* level, std::string& failure) {
        HMODULE self = nullptr;
        wchar_t path[32768];
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&Module::get), &self);
        const DWORD n = GetModuleFileNameW(self, path, static_cast<DWORD>(sizeof(path) / sizeof(path[0])));
        std::wstring file(path, n);
        file.resize(file.find_last_of(L"\\/") + 1);
        file += L"drex_engine-";
        for (const char* c = level; *c != '\0'; ++c) file += static_cast<wchar_t>(*c);
        file += L".dll";
        if (GetFileAttributesW(file.c_str()) == INVALID_FILE_ATTRIBUTES) return false; // not part of this build: try the next level
        handle_ = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (handle_ == nullptr) failure = std::string("drex_engine-") + level + ".dll does not load, Windows error " + std::to_string(GetLastError());
        return handle_ != nullptr;
    }
#else
    bool open(const char* level, std::string& failure) {
        Dl_info self{};
        char path[PATH_MAX];
        std::string file;
        if (dladdr(reinterpret_cast<void*>(&Module::get), &self) != 0 && self.dli_fname != nullptr && realpath(self.dli_fname, path) != nullptr) file = path;
#  if defined(DREX_STARTER_PROGRAM)
        // A program found through PATH has no directory in its name
        if (const ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1); n > 0) file.assign(path, static_cast<std::size_t>(n));
#  endif
        file.resize(file.rfind('/') + 1);
        file += std::string("drex_engine-") + level + ".so";
        if (access(file.c_str(), F_OK) != 0) return false; // not part of this build: try the next level
        handle_ = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle_ == nullptr) if (const char* e = dlerror()) failure = e;
        return handle_ != nullptr;
    }
#endif

    void* handle_ = nullptr; // never closed: the engine's threads and its memory live as long as the process
};

} // namespace drex::starter
