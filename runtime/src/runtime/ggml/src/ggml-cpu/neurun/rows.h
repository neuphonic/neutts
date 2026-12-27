#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

bool neurun_rows_dyn_enabled() {
    static const bool enabled = [] {
        const char * env = ((const char *) 0);
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

template <typename F>
void neurun_rows(const ggml_compute_params * params, int64_t nr, int64_t row_len, F && rows) {
    const int     ith      = params->ith;
    const int     nth      = params->nth;
    const int64_t job_rows = std::max<int64_t>(1, 4096 / std::max<int64_t>(1, row_len));
    const int64_t jobs     = (nr + job_rows - 1) / job_rows;
    if (nth > 1 && jobs >= 4 * (int64_t) nth && neurun_rows_dyn_enabled()) {
        if (ith == 0) {

            ggml_threadpool_chunk_set(params->threadpool, nth);
        }
        ggml_barrier(params->threadpool);
        for (int64_t job = ith; job < jobs; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
            rows(job * job_rows, std::min(nr, (job + 1) * job_rows));
        }
        return;
    }
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = std::min(nr, dr * ith);
    rows(ir0, std::min(ir0 + dr, nr));
}

}
