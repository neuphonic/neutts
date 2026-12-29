// telemetry_size_test.cpp - the report's size bound (kMaxReport) on every key at once with the largest counts, and a
// normal report left whole.
#include "../src/telemetry.cpp"

#include <climits>
#include <cstdio>

static int failures = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "FAIL telemetry_size_test.cpp:%d: ", __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                             \
            std::fputc('\n', stderr);                                      \
            failures++;                                                    \
        }                                                                  \
    } while (0)

static bool has(const std::string & json, const std::string & s) { return json.find(s) != std::string::npos; }

int main() {
    static const char * const kFunctions[] = {"audio_word",        "audio_word_source",
                                              "model_open",        "model_prepare",
                                              "normalise",         "synthesize",
                                              "synthesize_stream", "synthesize_stream_words",
                                              "synthesize_stream_sources", "synthesize_stream_ex",
                                              "voice_create",      "voice_open"};
    static const neutts_status kStatuses[] = {NEUTTS_ERR_INVALID_ARG,     NEUTTS_ERR_NOT_FOUND,
                                              NEUTTS_ERR_INVALID_MODEL,   NEUTTS_ERR_INVALID_VOICE,
                                              NEUTTS_ERR_UNSUPPORTED_LANGUAGE, NEUTTS_ERR_OUT_OF_MEMORY,
                                              (neutts_status) 99};
    static const char * const kLanguages[] = {"en", "fr", "de", "es", "pt", "ko", "it", "zh", "ja"};

    // The largest report: every key at once, every count as large as the sum of the largest map (the errors) allows.
    const long long error_keys = (long long) (sizeof kFunctions / sizeof *kFunctions) *
                                 (long long) (sizeof kStatuses / sizeof *kStatuses);
    const long long big = LLONG_MAX / error_keys;
    Taken           t;
    Counts &        c = t.c;
    c.model_opens = c.synth_oneshot = c.synth_stream = c.word_timings = c.chars_total = big;
    c.synth_neural_engine = c.voices_created = big;
    for (long long & v : c.text_length) v = big;
    for (long long & v : c.first_audio_ms) v = big;
    for (long long & v : c.rtf) v = big;
    for (long long & v : c.model_open_ms) v = big;
    for (long long & v : c.total_ms) v = big;
    long long errors = 0, languages = 0, unsupported = 0;
    for (const char * f : kFunctions) {
        for (neutts_status s : kStatuses) {
            c.errors[std::string(f) + ":" + status_name(s)] = big;
            errors += big;
        }
    }
    for (const char * l : kLanguages) {
        c.languages[l] = big;
        languages += big;
    }
    for (int i = 0; i < (int) kMaxUnsupported; ++i) {
        c.unsupported[std::string("x") + (char) ('a' + i) + "z"] = big;
        unsupported += big;
    }
    c.unsupported["other"] = big;
    unsupported += big;
    t.cpu      = "fp16+dotprod+i8mm+bf16+sve+sve2+sme";
    t.threads  = 512;
    std::string app;
    while (app.size() + 4 <= 128) app += "\xf0\x9f\x98\x80";  // 4 bytes, 12 in JSON
    const std::string json = report_json(t, app);
    std::printf("largest: %zu bytes (bound %zu)\n%s\n", json.size(), kMaxReport, json.c_str());
    CHECK(json.size() <= kMaxReport, "the largest report is %zu bytes", json.size());
    if (kFields >= 2) {
        CHECK(has(json, "\"errors\":{\"other\":" + std::to_string(errors) + "}"), "the errors' total wasn't kept");
        CHECK(has(json, "\"cpu\":\"fp16+dotprod+i8mm+bf16+sve+sve2+sme\""), "no cpu field");
        CHECK(has(json, "\"total_ms\":["), "no total_ms field");
        CHECK(!has(json, "cpu_path"), "the report has cpu_path");
        const bool lang_folded = has(json, "\"languages\":{\"other\":" + std::to_string(languages) + "}");
        CHECK(lang_folded || has(json, "\"languages\":{\"de\":"), "the languages' total wasn't kept");
    }
    if (kFields >= 3) {
        CHECK(has(json, "\"unsupported_languages\":{\"other\":" + std::to_string(unsupported) + "}"),
              "the unsupported languages' total wasn't kept");
    }
    for (unsigned char ch : json) CHECK(ch < 0x80, "the report isn't ASCII");

    // A normal day's report: nothing folded, the app's name whole.
    Taken n;
    n.c.model_opens   = 3;
    n.c.synth_oneshot = 40;
    n.c.total_ms[3]   = 40;
    n.c.languages["en"] = 30;
    n.c.languages["fr"] = 10;
    n.c.errors["synthesize:UNSUPPORTED_LANGUAGE"] = 2;
    n.cpu                    = "avx2";
    const std::string normal = report_json(n, "python3.12");
    std::printf("normal: %zu bytes\n%s\n", normal.size(), normal.c_str());
    CHECK(has(normal, "\"app_id\":\"python3.12\""), "the app's name was cut");
    if (kFields >= 2) {
        CHECK(has(normal, "\"languages\":{\"en\":30,\"fr\":10}"), "a normal report was folded");
        CHECK(has(normal, "\"errors\":{\"synthesize:UNSUPPORTED_LANGUAGE\":2}"), "a normal report was folded");
        CHECK(has(normal, "\"cpu\":\"avx2\""), "no cpu field");
        CHECK(has(normal, "\"total_ms\":[0,0,0,40,0,0,0,0]"), "total_ms isn't the one-shot buckets");
    }

    // Bucket edges for one-shot total time.
    CHECK(bucket_from(99.9, kTotalMs) == 0 && bucket_from(100, kTotalMs) == 1 && bucket_from(10000, kTotalMs) == 7,
          "total_ms bucket edges");

    std::fprintf(stderr, "telemetry_size_test: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
