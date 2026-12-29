/*
 * NeuTTS: on-device text to speech.
 *
 *     neutts_options options = neutts_options_default();
 *     options.data_dir = "neutts-data";   // the text front-end's data, which the build makes
 *     neutts_model * model = NULL;
 *     neutts_voice * voice = NULL;
 *     neutts_model_open("neutts-backbone-q8_0.gguf", "neutts-decoder-q8_0.gguf", &options, &model);
 *     neutts_voice_open(model, "voice.mtv", "What the voice clip says.", "en", &voice);
 *
 *     neutts_audio * audio = NULL;
 *     if (neutts_synthesize(model, voice, "It costs $5 on 3 May.", "en", 0, &audio) == NEUTTS_OK) {
 *         size_t n = 0;
 *         const float * pcm = neutts_audio_samples(audio, &n);   // 24 kHz mono, [-1, 1]
 *         neutts_audio_free(audio);
 *     }
 *     neutts_voice_close(voice);
 *     neutts_model_close(model);
 *
 * Text is plain UTF-8: numbers, dates, symbols and abbreviations are written out for you.
 * Functions that can fail return a neutts_status; neutts_last_error() explains the last failure on the calling thread.
 * Calls on one model run one at a time. Close a model's voices before the model.
 */
#ifndef NEUTTS_H
#define NEUTTS_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(NEUTTS_EXPORTS)
#    define NEUTTS_API __declspec(dllexport)
#elif defined(_WIN32)
#    define NEUTTS_API
#else
#    define NEUTTS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define NEUTTS_SAMPLE_RATE 24000

typedef enum {
    NEUTTS_OK = 0,
    NEUTTS_ERR_INVALID_ARG,
    NEUTTS_ERR_NOT_FOUND,
    NEUTTS_ERR_INVALID_MODEL,
    NEUTTS_ERR_INVALID_VOICE,
    NEUTTS_ERR_UNSUPPORTED_LANGUAGE,
    NEUTTS_ERR_OUT_OF_MEMORY,
    NEUTTS_ERR_INTERNAL,
} neutts_status;

typedef struct neutts_model neutts_model;
typedef struct neutts_voice neutts_voice;
typedef struct neutts_audio neutts_audio;

/* On Apple chips with the int8 matrix instructions (FEAT_I8MM: iPhones since 2021, Macs since 2022), the Neural Engine
 * runs part of the model when the compiled Core ML models sit beside the model files:
 * neutts-backbone-q8_0.prefill.mlmodelc beside neutts-backbone-q8_0.gguf (iOS 18 / macOS 15 or later), and
 * neutts-decoder-q8_0.seanet*.mlmodelc beside neutts-decoder-q8_0.gguf (iOS 17 / macOS 14 or later). On an older system the parts whose models can't load run on the
 * CPU. Their first load on a device compiles them, which takes seconds; later loads are quick. */
typedef enum {
    NEUTTS_NEURAL_ENGINE_BACKGROUND = 0, /* load them in the background: the CPU speaks until they are ready */
    NEUTTS_NEURAL_ENGINE_AT_OPEN,        /* load them in neutts_model_open */
    NEUTTS_NEURAL_ENGINE_OFF,            /* the CPU only */
} neutts_neural_engine;

typedef struct {
    int          n_threads;      /* <= 0: this device's default; a stream on an iPhone or iPad may use one more */
    const char * data_dir;       /* the text front-end's data; NULL: the backbone's folder */
    int          neural_engine;  /* neutts_neural_engine */
    int          telemetry;      /* 1: count this model's use for the usage report; 0: don't (README.md) */
    int          reserved[4];    /* 0: for later options. Start from neutts_options_default(), which sets them. */
} neutts_options;

NEUTTS_API const char *   neutts_version(void);
NEUTTS_API const char *   neutts_last_error(void);
NEUTTS_API neutts_options neutts_options_default(void);

NEUTTS_API neutts_status neutts_model_open(const char * backbone_path, const char * decoder_path,
                                           const neutts_options * options, neutts_model ** out_model);
NEUTTS_API void          neutts_model_close(neutts_model * model);

typedef enum {
    NEUTTS_COMPUTE_CPU = 0,        /* the CPU */
    NEUTTS_COMPUTE_CPU_LOADING,    /* the CPU, while the Neural Engine's models load */
    NEUTTS_COMPUTE_NEURAL_ENGINE,  /* the Neural Engine, with the CPU */
} neutts_compute;

/* What the next synthesis runs on. Safe to call while the model is speaking. */
NEUTTS_API neutts_compute neutts_model_compute(const neutts_model * model);

/* Call it when you expect a synthesis soon, for example as the user starts to talk to an assistant: after an idle spell,
 * its first audio can then come sooner on the Neural Engine. It wakes the Neural Engine's models and keeps the CPU cores
 * of the synthesis busy until one starts, for at most half a second, in the background: the call returns at once. The
 * Neural Engine's models then stay awake for about 20 s, as they do after each synthesis. It changes no audio. Safe to
 * call while the model is speaking, but it then has no use: call it after that synthesis. Without the Neural Engine, and
 * while its models still load (neutts_model_compute), it does nothing and returns NEUTTS_OK. */
NEUTTS_API neutts_status neutts_model_prepare(neutts_model * model);

/* Languages are ISO 639-1 codes ("en", "fr", ...). 1 if this build speaks it. "en-GB" reads numbers, dates and times
   the British way; "en" reads them the American way. The voice's accent does not change. Japanese ("ja") also needs its
   dictionary, the folder `japanese` that comes with the model files: beside them, or in data_dir. */
NEUTTS_API int neutts_supports_language(const neutts_model * model, const char * language);

/* A voice to speak in: its .mtv file and the transcript of the recording it was made from, in that language. */
NEUTTS_API neutts_status neutts_voice_open(neutts_model * model, const char * voice_path, const char * transcript,
                                           const char * language, neutts_voice ** out_voice);
NEUTTS_API void          neutts_voice_close(neutts_voice * voice);

/* Makes a voice from a recording: writes its .mtv file. Open that with the same transcript and language, as often as you
 * like and on any device: only making a voice needs the voice encoder, a file of its own.
 *   encoder_path  neutts-voice-encoder-q8_0.gguf, read for this call only
 *   samples       mono, [-1, 1], at sample_rate Hz (8000 to 192000): one person, little noise, up to 20 s of speech.
 *                 5 to 8 s sound most like them; with about 3 s the first audio comes soonest.
 *   transcript    every word they say in it
 * NEUTTS_ERR_INVALID_ARG: neutts_last_error() says what is wrong with the recording. Only clone a voice you have the
 * right to use. */
NEUTTS_API neutts_status neutts_voice_create(neutts_model * model, const char * encoder_path, const float * samples,
                                             size_t n_samples, int sample_rate, const char * transcript,
                                             const char * language, const char * out_path);

/* What a new voice may come with: bits of neutts_voice_create_ex's *out_warnings. The voice is made either way. */
#define NEUTTS_VOICE_WARN_SHORT      (1u << 0) /* under 3 s of speech: the voice is less like them */
#define NEUTTS_VOICE_WARN_LONG       (1u << 1) /* over 15 s of speech: every request is slower */
#define NEUTTS_VOICE_WARN_EDGE_NOISE (1u << 2) /* maybe a sound just before the first word or after the last */
#define NEUTTS_VOICE_WARN_TIMING     (1u << 3) /* some of the voice's word times may be off */
#define NEUTTS_VOICE_WARN_TRANSCRIPT (1u << 4) /* the transcript doesn't seem to be what they say */
#define NEUTTS_VOICE_WARN_NOISY      (1u << 5) /* steady noise, which the voice will have too */
#define NEUTTS_VOICE_WARN_PHONE      (1u << 6) /* the sound quality of a phone call, which the voice will have too */
#define NEUTTS_VOICE_WARN_ECHO       (1u << 7) /* a lot of echo, which the voice will have too */

/* neutts_voice_create, and what the voice comes with: *out_warnings (may be NULL) gets NEUTTS_VOICE_WARN_* bits, 0 for
 * none. */
NEUTTS_API neutts_status neutts_voice_create_ex(neutts_model * model, const char * encoder_path, const float * samples,
                                                size_t n_samples, int sample_rate, const char * transcript,
                                                const char * language, const char * out_path, uint32_t * out_warnings);

/* neutts_voice_open, and whether the transcript fits the file: *out_warnings (may be NULL) gets
 * NEUTTS_VOICE_WARN_TRANSCRIPT when it has more or fewer words than the one the voice was made with, else 0. */
NEUTTS_API neutts_status neutts_voice_open_ex(neutts_model * model, const char * voice_path, const char * transcript,
                                              const char * language, neutts_voice ** out_voice, uint32_t * out_warnings);

/* text in UTF-8, as written: numbers, dates and symbols are read out. One call speaks at most 30 s: text that would
 * clearly take longer is refused (NEUTTS_ERR_INVALID_ARG), and audio that reaches the limit stops there
 * (neutts_audio_cut_short). Split longer text, at sentences or paragraphs, into several calls.
 * The same seed gives the same audio for the same text and voice on a newly opened model, on the same compute and
 * computer. */
NEUTTS_API neutts_status neutts_synthesize(neutts_model * model, const neutts_voice * voice, const char * text,
                                           const char * language, uint64_t seed, neutts_audio ** out_audio);

/* Audio as it is made, on the calling thread. Return 0 to stop. out_audio may be NULL. */
typedef int (*neutts_audio_callback)(const float * samples, size_t n_samples, void * user);

NEUTTS_API neutts_status neutts_synthesize_stream(neutts_model * model, const neutts_voice * voice,
                                                  const char * text, const char * language, uint64_t seed,
                                                  neutts_audio_callback on_audio, void * user,
                                                  neutts_audio ** out_audio);

/* A word's timings, as soon as they are final: index, text (valid during the call only), start and end exactly as
   neutts_audio_word gives them once the stream has ended. */
typedef void (*neutts_word_callback)(int index, const char * text, double start_s, double end_s, void * user);

/* neutts_synthesize_stream, and on_word (may be NULL) for each word, once, in order, as soon as its timings are final:
   on the calling thread, never during an audio callback, usually before the audio of the word's end. The audio is
   neutts_synthesize_stream's. */
NEUTTS_API neutts_status neutts_synthesize_stream_words(neutts_model * model, const neutts_voice * voice,
                                                        const char * text, const char * language, uint64_t seed,
                                                        neutts_audio_callback on_audio, neutts_word_callback on_word,
                                                        void * user, neutts_audio ** out_audio);

/* Where the words of a stream are in the text as written: n words, word i bytes
   [begins[i], ends[i]) of the text, as neutts_audio_word_source gives them once the stream has ended with all n
   words. The arrays are valid during the call only. */
typedef void (*neutts_sources_callback)(int n, const size_t * begins, const size_t * ends, void * user);

/* neutts_synthesize_stream_words, and on_sources (may be NULL) at most once (not if the stream stops at its first audio
   or fails before it), on the calling thread, before any word: after the first piece of audio (or at the end, if there
   is none), so it adds nothing to the time to the first audio. */
NEUTTS_API neutts_status neutts_synthesize_stream_sources(neutts_model * model, const neutts_voice * voice,
                                                          const char * text, const char * language, uint64_t seed,
                                                          neutts_audio_callback on_audio,
                                                          neutts_sources_callback on_sources,
                                                          neutts_word_callback on_word, void * user,
                                                          neutts_audio ** out_audio);

/* How neutts_synthesize_stream_ex makes the audio. */
typedef struct {
    int sentences;    /* 0: the text as a whole. 1: a text of several sentences, one sentence at a time, each as a call
                         of its own makes it with the same seed (but a Chinese sentence over about 19 s, or a Japanese
                         one over about 26 s, is not made in parts): the audio of a long text starts sooner, and the
                         pauses between sentences are often shorter. A sentence ends at a word that ends in . ! or ?
                         (or their full-width forms), before any closing quotes or brackets. The dot of an initial ("J.
                         Smith") and of some abbreviations ends one too; an ellipsis doesn't. The 30 s limit is then
                         each sentence's: one that would clearly take longer is refused when its turn comes, after the
                         audio of the sentences before it, and the audio stops at one that reaches the limit
                         (neutts_audio_cut_short). The text can have up to 2,000 characters, or 600 without a space. */
    int reserved[7];  /* 0: for later options. Start from neutts_stream_options_default(), which sets them. */
} neutts_stream_options;

NEUTTS_API neutts_stream_options neutts_stream_options_default(void);

/* neutts_synthesize_stream_sources with options (NULL: the defaults, which give its audio). on_sources and on_word may
   be NULL. */
NEUTTS_API neutts_status neutts_synthesize_stream_ex(neutts_model * model, const neutts_voice * voice,
                                                     const char * text, const char * language, uint64_t seed,
                                                     const neutts_stream_options * options,
                                                     neutts_audio_callback on_audio,
                                                     neutts_sources_callback on_sources,
                                                     neutts_word_callback on_word, void * user,
                                                     neutts_audio ** out_audio);

NEUTTS_API const float * neutts_audio_samples(const neutts_audio * audio, size_t * out_n_samples);

/* 1 if the audio stopped at the 30 s limit before the end of the text: split the text into shorter calls. 0 if it
 * was spoken to its end, or a stream's callback stopped it. */
NEUTTS_API int neutts_audio_cut_short(const neutts_audio * audio);

/* What made this audio: NEUTTS_COMPUTE_CPU or NEUTTS_COMPUTE_NEURAL_ENGINE. */
NEUTTS_API neutts_compute neutts_audio_compute(const neutts_audio * audio);

/* Word timings in seconds. Out pointers may be NULL. */
NEUTTS_API int           neutts_audio_word_count(const neutts_audio * audio);
NEUTTS_API neutts_status neutts_audio_word(const neutts_audio * audio, int index, const char ** out_text,
                                           double * out_start_s, double * out_end_s);

/* Where word `index` is in the text as it was written: bytes [*out_begin, *out_end) of the text the audio was made
 * from. The words are as spoken ("$5" is "five", "dollars"), and several can come from one part of the text. Each
 * word's part starts and ends no earlier than the one before's; text outside every word's part isn't read out (spaces,
 * and marks or symbols that aren't spoken). Pass the model that made the audio: like its other calls, one at a time.
 * Out pointers may be NULL. */
NEUTTS_API neutts_status neutts_audio_word_source(neutts_model * model, const neutts_audio * audio, int index,
                                                  size_t * out_begin, size_t * out_end);

NEUTTS_API void neutts_audio_free(neutts_audio * audio);

/* The text the model is given after normalisation (for checking the front-end). Free with neutts_string_free. */
NEUTTS_API neutts_status neutts_normalise(const neutts_model * model, const char * text, const char * language,
                                          char ** out_text);
NEUTTS_API void          neutts_string_free(char * text);

/* Usage reporting (README.md, "Telemetry"): counts, the library version, the platform, the processor type and the
 * app's bundle ID or package name, never the text or the audio. Only the Apple and Android layers and the Python
 * package send reports. neutts_options_default() sets telemetry to the build's default; NEUTTS_TELEMETRY=0 or
 * DO_NOT_TRACK=1 in the environment turns it off for the whole process. Set it before the first model opens: the
 * environment is read once, by the first neutts_model_open with telemetry on or the first neutts_telemetry_enabled. */

/* 1 if the build and the environment allow reporting. */
NEUTTS_API int           neutts_telemetry_enabled(void);

/* The counts since the last call as one JSON object, which this call clears. *out_json is NULL when there is nothing
 * to report. Free with neutts_string_free. */
NEUTTS_API neutts_status neutts_telemetry_report(char ** out_json);

/* 1 while this process is generating speech: a layer that keeps or sends the counts waits until it is 0. */
NEUTTS_API int           neutts_telemetry_busy(void);

/* For a wrapper that sends the reports itself (the Python package): this process's platform layer (Apple's) doesn't
 * start, and the counts stay for neutts_telemetry_report. Call it before opening the first model. */
NEUTTS_API void          neutts_telemetry_caller_sends(void);

/* Where this build sends the reports (NEUTTS_TELEMETRY_URL); "" when nowhere. */
NEUTTS_API const char *  neutts_telemetry_url(void);

/* The fields this build reports (NEUTTS_TELEMETRY_FIELDS): 1 adoption; 2 adoption, speed and errors; 3 all. A wrapper
 * that adds fields of its own adds only those of its level (README.md, "Telemetry"). */
NEUTTS_API int           neutts_telemetry_fields(void);

#ifdef __cplusplus
}
#endif

#endif /* NEUTTS_H */
