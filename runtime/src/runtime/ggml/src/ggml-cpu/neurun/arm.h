#pragma once

#include <cstdint>

#if NEURUN_Q8_0_SDOT

#include <sys/auxv.h>

#define NEURUN_DOTPROD __attribute__((target("dotprod")))

namespace {

constexpr unsigned long neurun_hwcap_asimddp = 1ul << 20;

}

#else
#define NEURUN_DOTPROD
#endif
