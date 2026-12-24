// telemetry_test.c - the usage report (README.md, "Telemetry") against a real model: the build's default, what is
// counted at the build's field level and what is left out, that a model opened with telemetry = 0 isn't counted, that
// a report clears the counts, and that no text or file path gets into it. In a build without reporting
// (NEUTTS_TELEMETRY_DEFAULT -1) it checks that nothing is counted even when the app asks.
//
//   neutts-telemetry-test <backbone.gguf> <decoder.gguf> <stock voice.mtv> <voice transcript .txt> <data dir>
#include "neutts.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "FAIL telemetry_test.c:%d: ", __LINE__);  \
            fprintf(stderr, __VA_ARGS__);                             \
            fputc('\n', stderr);                                      \
            failures++;                                               \
        }                                                             \
    } while (0)

static char * take(void) {
    char * json = NULL;
    CHECK(neutts_telemetry_report(&json) == NEUTTS_OK, "neutts_telemetry_report failed");
    return json;
}

static int has(const char * json, const char * s) { return json && strstr(json, s) != NULL; }

static char * read_text(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) return NULL;
    static char buf[4096];
    size_t      n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) n--;
    buf[n] = '\0';
    return buf;
}

static int on_audio(const float * samples, size_t n, void * user) {
    (void) samples;
    (void) n;
    (void) user;
    return 1;
}

static void on_word(int index, const char * text, double start_s, double end_s, void * user) {
    (void) index;
    (void) text;
    (void) start_s;
    (void) end_s;
    ++*(int *) user;
}

static int speak(neutts_model * m, neutts_voice * v, const char * text, const char * lang, int read_timings) {
    neutts_audio *      a = NULL;
    const neutts_status s = neutts_synthesize(m, v, text, lang, 0, &a);
    if (s == NEUTTS_OK && read_timings) {
        const char * word = NULL;
        CHECK(neutts_audio_word_count(a) > 0, "no word timings");
        CHECK(neutts_audio_word(a, 0, &word, NULL, NULL) == NEUTTS_OK, "neutts_audio_word failed");
    }
    neutts_audio_free(a);
    return s;
}

int main(int argc, char ** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s <backbone.gguf> <decoder.gguf> <voice.mtv> <voice transcript .txt> <data dir>\n",
                argv[0]);
        return 2;
    }
    const char * backbone = argv[1], *decoder = argv[2], *voice = argv[3], *data = argv[5];
    const char * transcript = read_text(argv[4]);
    if (!transcript) {
        fprintf(stderr, "can't read %s\n", argv[4]);
        return 2;
    }
    CHECK(neutts_options_default().telemetry == (NEUTTS_TELEMETRY_DEFAULT > 0), "the default isn't the build's");
    CHECK(neutts_telemetry_fields() == NEUTTS_TELEMETRY_FIELDS, "neutts_telemetry_fields isn't the build's");
    if (NEUTTS_TELEMETRY_DEFAULT < 0) {
        CHECK(!neutts_telemetry_enabled(), "reporting is enabled in a build without it");
        neutts_options o = neutts_options_default();
        o.data_dir       = data;
        o.telemetry      = 1;
        neutts_model * m = NULL;
        neutts_voice * v = NULL;
        CHECK(neutts_model_open(backbone, decoder, &o, &m) == NEUTTS_OK, "model: %s", neutts_last_error());
        CHECK(neutts_voice_open(m, voice, transcript, "en", &v) == NEUTTS_OK, "voice: %s", neutts_last_error());
        CHECK(speak(m, v, "Hello.", "en", 1) == NEUTTS_OK, "synthesis: %s", neutts_last_error());
        CHECK(take() == NULL, "a build without reporting counted");
        neutts_voice_close(v);
        neutts_model_close(m);
        fprintf(stderr, "telemetry_test: %s\n", failures ? "FAILED" : "ok");
        return failures ? 1 : 0;
    }
    if (!neutts_telemetry_enabled()) {
        fprintf(stderr, "reporting is off in this environment (NEUTTS_TELEMETRY, DO_NOT_TRACK or a CI variable)\n");
        return 2;
    }
    CHECK(take() == NULL, "a report before anything was counted");

    // Opened with telemetry = 0: nothing is counted.
    neutts_options off = neutts_options_default();
    off.data_dir       = data;
    off.telemetry      = 0;
    neutts_model * m   = NULL;
    neutts_voice * v   = NULL;
    CHECK(neutts_model_open(backbone, decoder, &off, &m) == NEUTTS_OK, "model: %s", neutts_last_error());
    CHECK(neutts_voice_open(m, voice, transcript, "en", &v) == NEUTTS_OK, "voice: %s", neutts_last_error());
    CHECK(speak(m, v, "Hello.", "en", 1) == NEUTTS_OK, "synthesis: %s", neutts_last_error());
    CHECK(speak(m, v, "Hello.", "sv", 0) == NEUTTS_ERR_UNSUPPORTED_LANGUAGE, "sv should be refused");
    char * json = take();
    CHECK(json == NULL, "a model opened with telemetry = 0 was counted: %s", json);
    neutts_voice_close(v);
    neutts_model_close(m);

    // Counted.
    neutts_options on = neutts_options_default();
    on.data_dir       = data;
    on.telemetry      = 1;
    CHECK(neutts_model_open(backbone, decoder, &on, &m) == NEUTTS_OK, "model: %s", neutts_last_error());
    CHECK(neutts_voice_open(m, voice, transcript, "en", &v) == NEUTTS_OK, "voice: %s", neutts_last_error());
    CHECK(speak(m, v, "Hello there.", "en", 1) == NEUTTS_OK, "synthesis: %s", neutts_last_error());
    neutts_audio * a = NULL;
    CHECK(neutts_synthesize_stream(m, v, "Bonjour \xc3\xa0 tous.", "fr", 0, on_audio, NULL, &a) == NEUTTS_OK,
          "stream: %s", neutts_last_error());
    neutts_audio_free(a);
    CHECK(speak(m, v, "Hello.", "sv", 0) == NEUTTS_ERR_UNSUPPORTED_LANGUAGE, "sv should be refused");
    CHECK(speak(m, v, "Hello.", "english", 0) == NEUTTS_ERR_UNSUPPORTED_LANGUAGE, "\"english\" should be refused");
    neutts_voice * missing = NULL;
    CHECK(neutts_voice_open(m, "/no/such/voice.mtv", transcript, "en", &missing) != NEUTTS_OK, "a missing voice opened");

    json = take();
    CHECK(json != NULL, "no report");
    printf("%s\n", json ? json : "");
    // Each field with the lowest NEUTTS_TELEMETRY_FIELDS level that reports it.
    static const struct {
        int          level;
        const char * text;
    } expected[] = {
        {1, "\"schema\":1"},
        {1, "\"sdk_version\":\""},
        {1, "\"build\":\""},
        {1, "\"wrapper\":\"c\""},
        {1, "\"app_id\":\""},
        {1, "\"platform\":\""},
        {1, "\"model_opens\":1"},
        {1, "\"synth_oneshot\":1"},
        {1, "\"synth_stream\":1"},
        {2, "\"arch\":\""},
        {2, "\"cpu\":\""},
        {3, "\"threads\":"},
        {3, "\"model\":\""},
        {3, "\"model_quant\":\""},
        {3, "\"synth_neural_engine\":"},
        {2, "\"languages\":{\"en\":1,\"fr\":1}"},
        {2, "\"first_audio_ms\":["},
        {2, "\"rtf\":["},
        {2, "\"total_ms\":["},
        {3, "\"model_open_ms\":["},
        {2, "\"synthesize:UNSUPPORTED_LANGUAGE\":2"},
        {2, "\"voice_open:"},
        {3, "\"commit\":\""},
        {3, "\"backbone_hash\":\""},
        {3, "\"decoder_hash\":\""},
        {3, "\"voices_created\":0"},
        {3, "\"voices\":{\"stock:"},  // run it with a stock voice
        {3, "\"word_timings\":1"},
        {3, "\"chars_total\":27"},  // "Hello there." and "Bonjour à tous.", in characters, not bytes
        {3, "\"text_length\":[2,0,0,0,0]"},
        {3, "\"unsupported_languages\":{\"other\":1,\"sv\":1}"},
    };
    for (size_t i = 0; i < sizeof expected / sizeof expected[0]; ++i) {
        if (expected[i].level <= NEUTTS_TELEMETRY_FIELDS) {
            CHECK(has(json, expected[i].text), "the report has no %s", expected[i].text);
        } else {
            CHECK(!has(json, expected[i].text), "level %d reports %s", NEUTTS_TELEMETRY_FIELDS, expected[i].text);
        }
    }
    CHECK(!has(json, "Hello") && !has(json, "Bonjour") && !has(json, transcript), "text in the report");
    CHECK(!has(json, "memory_mb"), "the report has a memory field");
    CHECK(!has(json, "cpu_path"), "the report has cpu_path");
    if (NEUTTS_TELEMETRY_FIELDS >= 2) {
        const char * t = strstr(json ? json : "", "\"total_ms\":[");
        long         sum = 0;
        for (const char * p = t ? t + 12 : NULL; p && *p && *p != ']'; ++p) sum += *p >= '1' && *p <= '9' ? *p - '0' : 0;
        CHECK(sum == 1, "total_ms doesn't count the one one-shot call: %ld", sum);
#if defined(__x86_64__) || defined(_M_X64)
        CHECK(has(json, "\"cpu\":\"avx2\"") || has(json, "\"cpu\":\"avx-vnni\"") || has(json, "\"cpu\":\"avx512\""),
              "the cpu field isn't the x86 kernels picked");
#endif
    }
    if (NEUTTS_TELEMETRY_FIELDS < 3) {
        CHECK(!has(json, "\"os_version\"") && !has(json, "\"ram_gb\"") && !has(json, "\"device_model\""),
              "level %d reports the device", NEUTTS_TELEMETRY_FIELDS);
    }
    CHECK(!has(json, backbone) && !has(json, voice) && !has(json, "/no/such"), "a file path in the report");
    for (const char * p = json; p && *p; ++p) CHECK((unsigned char) *p < 0x80, "the report isn't ASCII");
    free(json);

    json = take();
    CHECK(json == NULL, "the counts weren't cleared by the report: %s", json);

    // Words read through the stream's callback are word timings read, once per result; its errors are counted.
    int heard = 0;
    CHECK(neutts_synthesize_stream_words(m, v, "Hello.", "en", 0, on_audio, on_word, &heard, NULL) == NEUTTS_OK,
          "stream with words: %s", neutts_last_error());
    CHECK(heard > 0, "no word through the callback");
    CHECK(neutts_synthesize_stream_words(m, v, "Hello there.", "en", 0, on_audio, on_word, &heard, &a) == NEUTTS_OK,
          "stream with words: %s", neutts_last_error());
    const char * word = NULL;
    CHECK(neutts_audio_word(a, 0, &word, NULL, NULL) == NEUTTS_OK, "neutts_audio_word failed");
    neutts_audio_free(a);
    CHECK(neutts_synthesize_stream_words(m, v, "Hello.", "en", 0, NULL, on_word, &heard, NULL) ==
              NEUTTS_ERR_INVALID_ARG,
          "a NULL audio callback was accepted");
    json = take();
    CHECK(json != NULL, "no report");
    if (NEUTTS_TELEMETRY_FIELDS >= 2) {
        CHECK(has(json, "\"synthesize_stream_words:INVALID_ARG\":1"), "the error wasn't counted");
    }
    if (NEUTTS_TELEMETRY_FIELDS >= 3) {
        CHECK(has(json, "\"word_timings\":2"), "the word timings weren't counted once per result");
    }
    free(json);
    neutts_voice_close(v);
    neutts_model_close(m);

    fprintf(stderr, "telemetry_test: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
