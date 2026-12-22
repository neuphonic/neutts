#include "cpu_variants.h"

#include <string.h>

static const struct {
    const char * name;
    const char * chip;
    const char * arch;
    int          fp16, dotprod;
} k_tiers[NEUTTS_CPU_TIER_COUNT] = {
    { "baseline", "any arm64 chip", "armv8-a", 0, 0 },
    { "a11", "A11", "armv8.2-a+fp16", 1, 0 },
    { "a13", "A13", "armv8.2-a+fp16+dotprod", 1, 1 },
};

int neutts_cpu_tier_supported(int tier, int fp16, int dotprod) {
    if (tier < 0 || tier >= NEUTTS_CPU_TIER_COUNT) return 0;
    return (!k_tiers[tier].fp16 || fp16) && (!k_tiers[tier].dotprod || dotprod);
}

int neutts_cpu_tier_for(int fp16, int dotprod) {
    int best = 0;
    for (int t = 0; t < NEUTTS_CPU_TIER_COUNT; ++t)
        if (neutts_cpu_tier_supported(t, fp16, dotprod)) best = t;
    return best;
}

int neutts_cpu_tier_named(const char * name) {
    if (name == NULL) return -1;
    for (int t = 0; t < NEUTTS_CPU_TIER_COUNT; ++t)
        if (strcmp(name, k_tiers[t].name) == 0) return t;
    return -1;
}

const char * neutts_cpu_tier_name(int tier) {
    return tier >= 0 && tier < NEUTTS_CPU_TIER_COUNT ? k_tiers[tier].name : "?";
}

#ifndef NEUTTS_CPU_VARIANTS_DECISION_ONLY

#include <pthread.h>
#include <stdlib.h>
#if defined(__APPLE__)
#    include <sys/sysctl.h>
#else
#    include <sys/auxv.h>
#endif

#include "ggml-backend.h"
#include "ggml.h"

void ggml_log_internal(enum ggml_log_level level, const char * format, ...);

ggml_backend_reg_t ggml_backend_cpu_reg__baseline(void);
ggml_backend_reg_t ggml_backend_cpu_reg__a11(void);
ggml_backend_reg_t ggml_backend_cpu_reg__a13(void);

static ggml_backend_reg_t (*const k_regs[NEUTTS_CPU_TIER_COUNT])(void) = {
    ggml_backend_cpu_reg__baseline,
    ggml_backend_cpu_reg__a11,
    ggml_backend_cpu_reg__a13,
};

#if defined(__APPLE__)

static int has_feature(const char * key) {
    int    value = 0;
    size_t size  = sizeof value;
    return sysctlbyname(key, &value, &size, NULL, 0) == 0 && value != 0;
}
#else

enum { k_hwcap_fphp = 1 << 9, k_hwcap_asimdhp = 1 << 10, k_hwcap_asimddp = 1 << 20 };
#endif

static int            g_tier = 0;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

static void choose_tier(void) {
#if defined(__APPLE__)
    const int fp16    = has_feature("hw.optional.arm.FEAT_FP16");
    const int dotprod = has_feature("hw.optional.arm.FEAT_DotProd");
#else
    const unsigned long hwcap   = getauxval(AT_HWCAP);
    const int           fp16    = (hwcap & k_hwcap_fphp) && (hwcap & k_hwcap_asimdhp);
    const int           dotprod = (hwcap & k_hwcap_asimddp) != 0;
#endif
    g_tier = neutts_cpu_tier_for(fp16, dotprod);

    const char * forced = getenv("NEUTTS_CPU_TIER");
    if (forced != NULL && *forced != '\0') {
        const int t = neutts_cpu_tier_named(forced);
        if (t >= 0 && neutts_cpu_tier_supported(t, fp16, dotprod)) {
            g_tier = t;
        } else {
            ggml_log_internal(GGML_LOG_LEVEL_WARN, "neutts: NEUTTS_CPU_TIER=%s ignored: %s\n", forced,
                              t < 0 ? "no such tier (baseline, a11, a13)" : "this CPU doesn't support it");
        }
    }
#if defined(__APPLE__)
    ggml_log_internal(GGML_LOG_LEVEL_INFO, "neutts: CPU code for %s (%s and newer); FEAT_FP16=%d FEAT_DotProd=%d\n",
                      k_tiers[g_tier].name, k_tiers[g_tier].chip, fp16, dotprod);
#else
    ggml_log_internal(GGML_LOG_LEVEL_INFO, "neutts: CPU code for %s (%s); fp16=%d dotprod=%d\n", k_tiers[g_tier].name,
                      k_tiers[g_tier].arch, fp16, dotprod);
#endif
}

ggml_backend_reg_t ggml_backend_cpu_reg(void) {
    pthread_once(&g_once, choose_tier);
    return k_regs[g_tier]();
}

int neutts_cpu_tier_active_dotprod(void) {
    pthread_once(&g_once, choose_tier);
    return k_tiers[g_tier].dotprod;
}

int neutts_cpu_tier_current(void) {
    pthread_once(&g_once, choose_tier);
    return g_tier;
}

#endif
