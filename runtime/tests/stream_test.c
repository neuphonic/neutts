// stream_test.c - a stream against the one-shot call on the CPU: the same audio, bit for bit, the same word timings,
// callbacks on the calling thread only, and a callback that stops the stream. Then neutts_synthesize_stream_ex: with
// the default options the same stream, sentence by sentence the audio of one call for each sentence. Built with
// -DCMAKE_CXX_FLAGS=-DNEUTTS_DECODER_THREAD=1 it checks the streams whose decoder has a thread (iPhones decoding on the
// Neural Engine).
//
//   neutts-stream-test <backbone.gguf> <decoder.gguf> <stock voice.mtv> <voice transcript .txt> <data dir>
#include "neutts.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, ...)                                           \
    do {                                                           \
        if (!(cond)) {                                             \
            fprintf(stderr, "FAIL stream_test.c:%d: ", __LINE__);  \
            fprintf(stderr, __VA_ARGS__);                          \
            fputc('\n', stderr);                                   \
            failures++;                                            \
        }                                                          \
    } while (0)

enum { MAX_SAMPLES = 24000 * 40, MAX_WORDS = 100 };

typedef struct {
    pthread_t caller;
    float *   samples;
    size_t    n;
    int       chunks, stop_after, words, off_thread;
    double    start[MAX_WORDS], end[MAX_WORDS];
} heard;

static int on_audio(const float * samples, size_t n, void * user) {
    heard * h = user;
    if (!pthread_equal(pthread_self(), h->caller)) h->off_thread++;
    if (h->n + n <= MAX_SAMPLES) memcpy(h->samples + h->n, samples, n * sizeof *samples);
    h->n += n;
    return ++h->chunks != h->stop_after;
}

static void on_word(int index, const char * text, double start_s, double end_s, void * user) {
    heard * h = user;
    (void) text;
    if (!pthread_equal(pthread_self(), h->caller)) h->off_thread++;
    CHECK(index == h->words, "word %d came as number %d", index, h->words);
    if (h->words < MAX_WORDS) {
        h->start[h->words] = start_s;
        h->end[h->words]   = end_s;
    }
    h->words++;
}

static void check(neutts_model * m, neutts_voice * v, const char * text, heard * h) {
    neutts_audio * once = NULL;
    size_t         n    = 0;
    CHECK(neutts_synthesize(m, v, text, "en", 1, &once) == NEUTTS_OK, "%s", neutts_last_error());
    const float * want = neutts_audio_samples(once, &n);

    h->n = 0, h->chunks = h->words = h->stop_after = 0;
    CHECK(neutts_synthesize_stream_words(m, v, text, "en", 1, on_audio, on_word, h, NULL) == NEUTTS_OK, "%s",
          neutts_last_error());
    CHECK(h->n == n && memcmp(h->samples, want, n * sizeof *want) == 0, "the stream's audio isn't the one-shot call's: %s", text);
    CHECK(h->words == neutts_audio_word_count(once), "%d words, not %d", h->words, neutts_audio_word_count(once));
    for (int i = 0; i < h->words && i < MAX_WORDS; i++) {
        const char * word = NULL;
        double       s = 0, e = 0;
        neutts_audio_word(once, i, &word, &s, &e);
        CHECK(h->start[i] == s && h->end[i] == e, "word %d is timed differently", i);
    }

    h->n = 0, h->chunks = h->words = 0, h->stop_after = 2;
    CHECK(neutts_synthesize_stream(m, v, text, "en", 1, on_audio, h, NULL) == NEUTTS_OK, "%s", neutts_last_error());
    CHECK(h->chunks <= 2 && h->n <= n && memcmp(h->samples, want, h->n * sizeof *want) == 0, "a stopped stream went on");
    CHECK(h->off_thread == 0, "%d callbacks were not on the calling thread", h->off_thread);
    neutts_audio_free(once);
}

static void check_options(neutts_model * m, neutts_voice * v, const char * first, const char * second, heard * h) {
    neutts_audio *        once[2] = {NULL, NULL}, *all = NULL;
    char                  text[400];
    const float *         want[2];
    size_t                n[2] = {0, 0};
    neutts_stream_options o    = neutts_stream_options_default();
    CHECK(neutts_model_prepare(m) == NEUTTS_OK, "%s", neutts_last_error());
    CHECK(neutts_synthesize(m, v, first, "en", 1, &once[0]) == NEUTTS_OK, "%s", neutts_last_error());
    CHECK(neutts_synthesize(m, v, second, "en", 1, &once[1]) == NEUTTS_OK, "%s", neutts_last_error());
    for (int i = 0; i < 2; i++) want[i] = neutts_audio_samples(once[i], &n[i]);

    for (int defaults = 0; defaults <= 1; defaults++) {
        h->n = 0, h->chunks = h->words = h->stop_after = 0;
        CHECK(neutts_synthesize_stream_ex(m, v, second, "en", 1, defaults ? &o : NULL, on_audio, NULL, on_word, h, NULL) == NEUTTS_OK,
              "%s", neutts_last_error());
        CHECK(h->n == n[1] && memcmp(h->samples, want[1], n[1] * sizeof *want[1]) == 0, "the default options change the audio");
    }

    o.sentences = 1;
    h->n = 0, h->chunks = h->words = h->stop_after = 0;
    snprintf(text, sizeof text, "%s %s", first, second);
    CHECK(neutts_synthesize_stream_ex(m, v, text, "en", 1, &o, on_audio, NULL, on_word, h, &all) == NEUTTS_OK, "%s", neutts_last_error());
    CHECK(h->n == n[0] + n[1] && memcmp(h->samples, want[0], n[0] * sizeof *want[0]) == 0 &&
              memcmp(h->samples + n[0], want[1], n[1] * sizeof *want[1]) == 0,
          "sentence by sentence, the audio isn't each sentence's own");
    CHECK(h->words == neutts_audio_word_count(once[0]) + neutts_audio_word_count(once[1]), "%d words", h->words);
    for (int i = 1; i < h->words && i < MAX_WORDS; i++) CHECK(h->start[i] >= h->end[i - 1] - 1e-9, "word %d starts too early", i);
    size_t begin = 0, end = 0;
    CHECK(neutts_audio_word_source(m, all, neutts_audio_word_count(once[0]), &begin, &end) == NEUTTS_OK && begin == strlen(first) + 1,
          "the second sentence's first word is at byte %zu", begin);
    CHECK(h->off_thread == 0, "%d callbacks were not on the calling thread", h->off_thread);
    neutts_audio_free(once[0]);
    neutts_audio_free(once[1]);
    neutts_audio_free(all);
}

int main(int argc, char ** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s <backbone.gguf> <decoder.gguf> <voice.mtv> <transcript.txt> <data dir>\n", argv[0]);
        return 2;
    }
    char   transcript[4096] = "";
    FILE * f                = fopen(argv[4], "rb");
    if (f) {
        transcript[fread(transcript, 1, sizeof transcript - 1, f)] = '\0';
        fclose(f);
        transcript[strcspn(transcript, "\r\n")] = '\0';
    }
    heard h   = {0};
    h.caller  = pthread_self();
    h.samples = malloc(MAX_SAMPLES * sizeof *h.samples);
    for (int threads = 0; threads <= 2; threads++) {
        neutts_options o = neutts_options_default();
        o.n_threads      = threads;
        o.data_dir       = argv[5];
        o.telemetry      = 0;
        o.neural_engine  = NEUTTS_NEURAL_ENGINE_OFF;
        neutts_model * m = NULL;
        neutts_voice * v = NULL;
        if (neutts_model_open(argv[1], argv[2], &o, &m) != NEUTTS_OK || neutts_voice_open(m, argv[3], transcript, "en", &v) != NEUTTS_OK) {
            fprintf(stderr, "%s\n", neutts_last_error());
            return 2;
        }
        check(m, v, "Yes.", &h);
        check(m, v, "The meeting moved to half past three, and tickets cost twelve dollars each.", &h);
        check_options(m, v, "Yes, it did.", "The meeting moved to half past three.", &h);
        neutts_voice_close(v);
        neutts_model_close(m);
    }
    CHECK(neutts_model_prepare(NULL) == NEUTTS_ERR_INVALID_ARG, "a NULL model was prepared");
    free(h.samples);
    printf(failures ? "stream test: %d failures\n" : "stream test: ok\n", failures);
    return failures != 0;
}
