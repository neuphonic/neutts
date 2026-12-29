// cpu_quota_test.cpp - a container's CPU limit, read from cgroup v2 and v1 files.
#include "neurun/backend.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

#include <unistd.h>

namespace fs = std::filesystem;

int main() {
    const std::string v1_quota = "cpu/cpu.cfs_quota_us", v1_period = "cpu/cpu.cfs_period_us";
    const struct {
        std::map<std::string, std::string> files;
        int                                cpus;
    } cases[] = {
        {{}, 0},
        {{{"cpu.max", "max 100000"}}, 0},
        {{{"cpu.max", "400000 100000"}}, 4},
        {{{"cpu.max", "50000 100000"}}, 1},
        {{{"cpu.max", "150000 100000"}}, 2},
        {{{v1_quota, "250000"}, {v1_period, "100000"}}, 3},
        {{{v1_quota, "-1"}, {v1_period, "100000"}}, 0},
        {{{v1_quota, "250000"}}, 0},
    };
    char       name[] = "/tmp/neutts-cpu-quota-XXXXXX";
    const char * made = mkdtemp(name);
    if (!made) return 1;
    const fs::path dir = made;
    int            failures = 0, i = 0;
    for (const auto & c : cases) {
        const fs::path cgroup = dir / std::to_string(i);
        fs::create_directories(cgroup / "cpu");
        for (const auto & [file, text] : c.files) std::ofstream(cgroup / file) << text << "\n";
        const int got = neurun::cpu_quota(cgroup.c_str());
        if (got != c.cpus) {
            std::fprintf(stderr, "FAIL cpu_quota_test.cpp: case %d: %d CPUs, not %d\n", i, got, c.cpus);
            failures++;
        }
        i++;
    }
    fs::remove_all(dir);
    if (failures == 0) std::puts("cpu quota: ok");
    return failures != 0;
}
