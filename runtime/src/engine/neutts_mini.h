#ifndef NEUTTS_MINI_H
#define NEUTTS_MINI_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#    define MTTS_API
#else
#    define MTTS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MTTS_SAMPLE_RATE 24000

typedef enum {
    MTTS_OK                       = 0,
    MTTS_ERR_INVALID_ARG          = 1,
    MTTS_ERR_MODEL_NOT_FOUND      = 2,
    MTTS_ERR_MODEL_INVALID        = 3,
    MTTS_ERR_VOICE_INVALID        = 4,
    MTTS_ERR_UNSUPPORTED_LANGUAGE = 5,
    MTTS_ERR_OUT_OF_MEMORY        = 6,
    MTTS_ERR_INTERNAL             = 7,
} mtts_status;

typedef struct mtts_engine mtts_engine;
typedef struct mtts_voice mtts_voice;
typedef struct mtts_result mtts_result;

typedef struct {
    int n_threads;
    int decoder_chunk_frames;
    int keep_leading_silence;
    int n_gen_threads;
    int coreml;
    int reserved[4];
} mtts_engine_options;

typedef enum {
    MTTS_COREML_AT_OPEN = 0,
    MTTS_COREML_BACKGROUND = 1,
    MTTS_COREML_OFF = 2,
} mtts_coreml_mode;

typedef struct {
    int frames;
    int frame_cap;
    int ended;
    int words_placed;
    int words;
    int violations;
    double trimmed_s;
    double tokenize_ms, prefill_ms, gen_ms, decode_ms, total_ms;
    double audio_s;
    double mem_mb, peak_mb;
    int coreml;
    int reserved[5];
} mtts_stats;

MTTS_API const char * mtts_version(void);

MTTS_API const char * mtts_status_string(mtts_status status);

MTTS_API const char * mtts_last_error(void);

MTTS_API int mtts_default_threads(void);

MTTS_API double mtts_memory_mb(void);
MTTS_API double mtts_memory_peak_mb(void);
MTTS_API const char * mtts_memory_metric(void);

MTTS_API mtts_engine_options mtts_engine_options_default(void);

MTTS_API mtts_status mtts_engine_open(const char * backbone_path, const char * decoder_path,
                                      const mtts_engine_options * options, mtts_engine ** out_engine);

MTTS_API void mtts_engine_close(mtts_engine * engine);

MTTS_API int mtts_engine_threads(const mtts_engine * engine);
MTTS_API int mtts_engine_gen_threads(const mtts_engine * engine);

MTTS_API int mtts_engine_supports_language(const mtts_engine * engine, const char * language);

#define MTTS_HAS_COREML_MODE 1

typedef enum {
    MTTS_COREML_NONE = 0,
    MTTS_COREML_LOADING = 1,
    MTTS_COREML_IN_USE = 2,
} mtts_coreml_state;

MTTS_API mtts_coreml_state mtts_engine_coreml(const mtts_engine * engine);

MTTS_API mtts_status mtts_engine_prepare(mtts_engine * engine);
MTTS_API mtts_status mtts_engine_set_keep_warm(mtts_engine * engine, int keep_warm_ms);

#define MTTS_HAS_KEEP_WARM 1

MTTS_API mtts_status mtts_voice_open(mtts_engine * engine, const char * mtv_path, const char * transcript,
                                     mtts_voice ** out_voice);

MTTS_API mtts_status mtts_voice_open_ex(mtts_engine * engine, const char * mtv_path, const char * transcript,
                                        mtts_voice ** out_voice, uint32_t * out_warnings);

MTTS_API mtts_status mtts_voice_create(mtts_engine * engine, const char * encoder_path, const float * samples,
                                       size_t n_samples, int sample_rate, const char * transcript,
                                       const char * language, const char * out_path);

#define MTTS_VOICE_SHORT      (1u << 0)
#define MTTS_VOICE_LONG       (1u << 1)
#define MTTS_VOICE_EDGE_NOISE (1u << 2)
#define MTTS_VOICE_TIMING     (1u << 3)
#define MTTS_VOICE_TRANSCRIPT (1u << 4)
#define MTTS_VOICE_NOISY      (1u << 5)
#define MTTS_VOICE_PHONE      (1u << 6)
#define MTTS_VOICE_ECHO       (1u << 7)

MTTS_API mtts_status mtts_voice_create_ex(mtts_engine * engine, const char * encoder_path, const float * samples,
                                          size_t n_samples, int sample_rate, const char * transcript,
                                          const char * language, const char * out_path, uint32_t * out_warnings,
                                          char ** out_transcript);

MTTS_API void mtts_voice_close(mtts_voice * voice);

MTTS_API mtts_status mtts_synthesize(mtts_engine * engine, const mtts_voice * voice, const char * text,
                                     const char * language, uint64_t seed, mtts_result ** out_result);

#define MTTS_HAS_STREAM 1

typedef int (*mtts_audio_fn)(const float * pcm, size_t n_samples, void * user);

typedef struct {
    int first_chunk_frames;
    int chunk_frames;
    int overlap;
    int gen_threads_after_first;
    int sentences;
    int reserved[3];
} mtts_stream_options;

#define MTTS_HAS_STREAM_SENTENCES 1

#define MTTS_HAS_GEN_THREADS_AFTER_FIRST 1

MTTS_API mtts_stream_options mtts_stream_options_default(void);

MTTS_API mtts_status mtts_synthesize_stream(mtts_engine * engine, const mtts_voice * voice, const char * text,
                                            const char * language, uint64_t seed, const mtts_stream_options * options,
                                            mtts_audio_fn on_audio, void * user, mtts_result ** out_result);

#define MTTS_HAS_STREAM_WORDS 1

typedef void (*mtts_word_fn)(int index, const char * text, double start_s, double end_s, void * user);

MTTS_API mtts_status mtts_synthesize_stream_words(mtts_engine * engine, const mtts_voice * voice, const char * text,
                                                  const char * language, uint64_t seed,
                                                  const mtts_stream_options * options, mtts_audio_fn on_audio,
                                                  mtts_word_fn on_word, void * user, mtts_result ** out_result);

typedef void (*mtts_plan_fn)(int n, const char * const * texts, void * user);

MTTS_API mtts_status mtts_synthesize_stream_plan(mtts_engine * engine, const mtts_voice * voice, const char * text,
                                                 const char * language, uint64_t seed,
                                                 const mtts_stream_options * options, mtts_audio_fn on_audio,
                                                 mtts_plan_fn on_plan, mtts_word_fn on_word, void * user,
                                                 mtts_result ** out_result);

MTTS_API const float * mtts_result_samples(const mtts_result * result, size_t * out_n_samples);

MTTS_API int mtts_result_word_count(const mtts_result * result);
MTTS_API mtts_status mtts_result_word(const mtts_result * result, int index, const char ** out_text,
                                      double * out_start_s, double * out_end_s);

MTTS_API mtts_status mtts_result_stats(const mtts_result * result, mtts_stats * out_stats);

MTTS_API const int32_t * mtts_result_stream(const mtts_result * result, size_t * out_n);
MTTS_API const float * mtts_result_frames(const mtts_result * result, int * out_n_frames, int * out_frame_dim);

MTTS_API double mtts_result_ttfa_ms(const mtts_result * result);
MTTS_API mtts_status mtts_result_ttfa_split(const mtts_result * result, double * out_prefill_ms, double * out_word_ms,
                                            double * out_steps_ms, double * out_decode_ms);

MTTS_API int mtts_result_chunks(const mtts_result * result);

MTTS_API void mtts_result_free(mtts_result * result);

#define MTTS_HAS_GENERATE_PAUSE 1

MTTS_API mtts_status mtts_engine_set_generate_pause(mtts_engine * engine, int generate);

#if defined(__APPLE__)

MTTS_API int mtts_engine_decoder_coreml(const mtts_engine * engine);
#endif

#ifdef __cplusplus
}
#endif

#endif
