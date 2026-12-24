// The profile a machine gets when nobody ran drex_probe: devices found, measured once, read back afterwards.
#include "drex/hal/backend.hpp"
#include "drex/tuner/quick_profile.hpp"
#include "framework/drex_test.hpp"

#include <filesystem>
#include <string>

using namespace drex;

DREX_TEST(a_machine_without_a_profile_is_measured_once, "tuner") {
    auto& reg = hal::BackendRegistry::instance();
    reg.discover_all();
    if (reg.available_backends().empty()) t.skip("no accelerator on this machine");

    const auto root = std::filesystem::temp_directory_path() / "drex_test_quick_profile";
    std::filesystem::remove_all(root);
    const HardwareProfile live = HardwareProfile::probe_live();
    t.expect(live.accelerators.empty(), "a live profile holds no accelerators: that is why complete_profile exists");

    HardwareProfile hw = live;
    t.expect(!tuner::complete_profile(hw, hal::kMaskAll, root, false), "nothing is stored yet and measuring is not allowed");
    t.expect(hw.accelerators.empty(), "a call that adds nothing leaves the profile alone");

    t.expect(tuner::complete_profile(hw, hal::kMaskAll, root, true), "devices exist, so they are measured");
    t.expect(!hw.accelerators.empty(), "measured devices are in the profile");
    t.expect(hw.mem_bw_gbps > 0.0, "the memory was measured too");
    for (const auto& a : hw.accelerators) t.expect(a.mem_bw_gbps > 0.0, std::string(a.caps.name) + ": no memory bandwidth");

    std::size_t files = 0;
    for (const auto& f : std::filesystem::directory_iterator(root)) {
        ++files;
        auto stored = HardwareProfile::load_json(f.path());
        t.expect(stored.has_value(), "the stored profile can be read back");
        if (stored) t.expect(stored->accelerators.size() == hw.accelerators.size(), "every device was stored");
    }
    t.expect(files == 1, "one file per machine, found " + std::to_string(files));

    HardwareProfile again = live;
    t.expect(tuner::complete_profile(again, hal::kMaskAll, root, false), "the second start needs no measurement");
    t.expect(again.accelerators.size() == hw.accelerators.size(), "and finds the same devices");

    HardwareProfile cpu = live;
    t.expect(!tuner::complete_profile(cpu, hal::kMaskCPU, root, false) && cpu.accelerators.empty(), "devices outside the mask stay out");
    std::filesystem::remove_all(root);
}
