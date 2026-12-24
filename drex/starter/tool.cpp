// The whole of drex_cli, drex_serve, ... in an all-CPU build: find the engine for this CPU and run the tool inside it.
#define DREX_STARTER_PROGRAM
#include "drex/starter/module.hpp"

int main(int argc, char** argv) {
    using Main = int (*)(const char* tool, int argc, char** argv);
    const auto run = reinterpret_cast<Main>(drex::starter::Module::get().symbol("drex_engine_main"));
    return run != nullptr ? run(DREX_TOOL, argc, argv) : 1;
}
