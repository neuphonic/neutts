#ifndef NEUTTS_CPU_VARIANTS_H
#define NEUTTS_CPU_VARIANTS_H

#ifdef __cplusplus
extern "C" {
#endif

#define NEUTTS_CPU_TIER_COUNT 3

int neutts_cpu_tier_supported(int tier, int fp16, int dotprod);

int neutts_cpu_tier_for(int fp16, int dotprod);

int neutts_cpu_tier_named(const char * name);

const char * neutts_cpu_tier_name(int tier);

int neutts_cpu_tier_active_dotprod(void);

int neutts_cpu_tier_current(void);

#ifdef __cplusplus
}
#endif

#endif
