// The entry of an engine module: the command line tools, compiled with the same instruction set as the engine around them.
// (Their `int main` is renamed by cmake/DrexPortable.cmake.)
#include "drex/execution/c_api.h"

#include <cstdio>
#include <cstring>

int drex_main_cli(int argc, char** argv);
int drex_main_serve(int argc, char** argv);
int drex_main_probe(int argc, char** argv);
int drex_main_kbench(int argc, char** argv);
int drex_main_servebench(int argc, char** argv);

extern "C" DREX_API int drex_engine_main(const char* tool, int argc, char** argv) {
    const struct { const char* name; int (*run)(int, char**); } tools[] = {
        {"drex_cli", drex_main_cli}, {"drex_serve", drex_main_serve}, {"drex_probe", drex_main_probe},
        {"drex_kbench", drex_main_kbench}, {"drex_servebench", drex_main_servebench}};
    for (const auto& t : tools) if (std::strcmp(tool, t.name) == 0) return t.run(argc, argv);
    std::fprintf(stderr, "drex: this engine has no tool '%s'\n", tool);
    return 1;
}
