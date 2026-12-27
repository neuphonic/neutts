#include "neurun/memory.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace neurun {

#if defined(__APPLE__)
static bool vm_info(task_vm_info_data_t * vi) {
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) vi, &n) == KERN_SUCCESS;
}
const char * memory_metric() { return "phys_footprint"; }
double memory_now_mb() { task_vm_info_data_t vi; return vm_info(&vi) ? vi.phys_footprint / 1048576.0 : -1; }
double memory_peak_mb() { task_vm_info_data_t vi; return vm_info(&vi) ? vi.ledger_phys_footprint_peak / 1048576.0 : -1; }
#else
static double proc_status_mb(const char * key) {
    FILE * f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    double v = -1;
    const size_t n = std::strlen(key);
    while (std::fgets(line, sizeof line, f)) {
        if (!std::strncmp(line, key, n)) { v = std::atof(line + n) / 1024.0; break; }
    }
    std::fclose(f);
    return v;
}
const char * memory_metric() { return "rss"; }
double memory_now_mb() { return proc_status_mb("VmRSS:"); }
double memory_peak_mb() { return proc_status_mb("VmHWM:"); }
#endif

}
