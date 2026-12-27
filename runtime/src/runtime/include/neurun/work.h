#pragma once

#include "ggml.h"

#include <cstdint>

namespace neurun {

class WorkUnits {
public:
    WorkUnits(ggml_tensor * dst, int nth, int units)
        : ctr_(reinterpret_cast<int32_t *>(reinterpret_cast<char *>(dst->op_params) + GGML_MAX_OP_PARAMS - 8)),
          nth_(nth), units_(units) {}
    ~WorkUnits() {
        if (__atomic_add_fetch(&ctr_[1], 1, __ATOMIC_ACQ_REL) == nth_) {
            __atomic_store_n(&ctr_[0], 0, __ATOMIC_RELAXED);
            __atomic_store_n(&ctr_[1], 0, __ATOMIC_RELAXED);
        }
    }
    WorkUnits(const WorkUnits &) = delete;
    WorkUnits & operator=(const WorkUnits &) = delete;

    bool next(int & u) {
        u = __atomic_fetch_add(&ctr_[0], 1, __ATOMIC_RELAXED);
        return u < units_;
    }

private:
    static_assert(GGML_MAX_OP_PARAMS >= 32, "ggml's custom-op parameters and the counters must fit");
    int32_t * ctr_;
    int nth_, units_;
};

}
