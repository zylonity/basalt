// tests/program/doctor_test.cpp - what `basalt doctor` says about a machine it is handed (no GPU, no driver needed).
#include "doctor.hpp"

#include <cstdio>
#include <string>

using namespace basalt::program::cli;

namespace {
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }
}  // namespace

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-70s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };

    {
        const Finding f = check_driver(0, "", 13);
        check(f.problem && has(f.text, "no NVIDIA driver") && has(f.text, "nvidia.com/drivers"), "no driver: a problem with the fix");
    }
    {
        const Finding f = check_driver(12080, "570.86.10", 13);
        check(f.problem && has(f.text, "570.86.10") && has(f.text, "CUDA 12.8") && has(f.text, "580 or newer"),
              "a CUDA 12.8 driver: too old, named with its version and the fix");
    }
    {
        const Finding f = check_driver(13030, "610.57.04", 13);
        check(!f.problem && has(f.text, "610.57.04") && has(f.text, "CUDA 13.3"), "a CUDA 13.3 driver: passes, named");
    }
    check(!check_driver(13000, "", 13).problem, "CUDA 13.0 exactly: passes");

    const DoctorCard ampere{0, "RTX 3090", 8, 6}, ada{1, "RTX 4090", 8, 9}, blackwell{0, "RTX 5090", 12, 0};
    {
        const Finding f = check_gpus({ampere, ada}, true, 86);
        check(!f.problem && has(f.text, "GPU 0 RTX 3090 (8.6)") && has(f.text, "GPU 1 RTX 4090 (8.9)"),
              "an 8.6 card among others: passes, every card listed");
    }
    {
        const Finding f = check_gpus({ada}, true, 86);
        check(f.problem && has(f.text, "compute capability 8.6") && has(f.text, "found GPU 1 RTX 4090 (8.9)"),
              "an Ada card alone: a problem naming what was found");
    }
    check(check_gpus({blackwell}, true, 86).problem, "the build refuses a Blackwell card");
    check(check_gpus({}, true, 86).problem, "no card visible: a problem");
    check(has(check_gpus({}, false, 86).text, "NVML"), "cards not listable: names the management library");
    check(check_gpus({DoctorCard{3, "", 0, 0}}, true, 86).problem, "a card of unknown capability is not taken");

    {
        const Finding f = check_ram(65536, 4096);
        check(!f.problem && f.warn && has(f.text, "64 GiB total") && has(f.text, "4 GiB available"), "low available RAM: a warning");
        check(!check_ram(65536, 40000).warn, "plenty of RAM: no warning");
        check(!check_ram(65536, 0).warn && has(check_ram(65536, 0).text, "unknown"), "RAM unreadable: no warning, says unknown");
    }
    {
        MachineReport r;
        r.driver_cuda = 13030;
        r.driver_name = "610.57.04";
        r.cards_known = true;
        r.cards = {{0, "RTX \"5090\"", 12, 0, 32607}, {1, "", 0, 0}};
        r.cublas_loaded = true;
        r.cublas_path = "C:\\cuda\\cublas64_13.dll";
        r.cublas_version = "13.0.2";
        r.ram_total_mib = 65536;
        r.findings = {check_driver(13030, "610.57.04", 13), check_ram(65536, 1024)};
        r.findings[0].id = "driver";
        r.findings[1].id = "ram";
        const std::string j = machine_json(r);
        check(has(j, "\"driver\":{\"name\":\"610.57.04\",\"cuda\":\"13.3\"}"), "json: the driver");
        check(has(j, "{\"index\":0,\"name\":\"RTX \\\"5090\\\"\",\"arch\":\"12.0\",\"vram_mib\":32607}"), "json: a card, quoted");
        check(has(j, "{\"index\":1,\"name\":null,\"arch\":null,\"vram_mib\":null}"), "json: an unknown card is nulls");
        check(has(j, "\"path\":\"C:\\\\cuda\\\\cublas64_13.dll\",\"version\":\"13.0.2\""), "json: cuBLAS with an escaped path");
        check(has(j, "\"ram\":{\"total_mib\":65536,\"available_mib\":null}"), "json: RAM, unknown as null");
        check(has(j, "{\"id\":\"driver\",\"status\":\"ok\"") && has(j, "{\"id\":\"ram\",\"status\":\"warn\""), "json: statuses");
        MachineReport none;
        none.queried = false;
        const std::string m = machine_json(none);
        check(has(m, "\"driver\":null,\"gpus\":null") && has(m, "\"cublas\":null"), "json: a machine not queried is nulls");
    }
    return failures != 0;
}
