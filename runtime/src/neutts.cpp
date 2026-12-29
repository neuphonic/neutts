#include "neutts.h"

#include "neutts_mini.h"
#include "data_dir.h"
#include "telemetry.h"
#include "written_text.h"
#include "word_source.h"
#include "ggml.h"

#include "normaliser/english/EnglishNormaliser.h"
#include "normaliser/french/normalise.h"
#include "normaliser/german/normalise.h"
#include "normaliser/korean/normalise.h"
#include "normaliser/light/Registry.h"
#include "normaliser/portuguese/normalise.h"
#include "normaliser/spanish/normalise.h"
#ifdef NEUTTS_HAVE_CHINESE
#include "normaliser/chinese/normalise.h"
#endif
#ifdef NEUTTS_HAVE_JAPANESE
#include "normaliser/frontend/JaFrontend.h"
#include "normaliser/japanese/normalise.h"
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <vector>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <clocale>
#endif
#if defined(NEUTTS_NEEDS_DOTPROD)
#include <sys/auxv.h>
#endif

// A stream's audio decoder on a thread of its own: -1, on iPhones and iPads, where all of the decoder's Core ML model
// runs on the Neural Engine when the stream starts (iOS 17.4 or later can tell; a stream that starts while the models
// still load decodes without the thread); 1, always (tests/stream_test.c builds it); 0, never.
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif
#ifndef NEUTTS_DECODER_THREAD
#if defined(__APPLE__) && TARGET_OS_IPHONE
#define NEUTTS_DECODER_THREAD -1
#else
#define NEUTTS_DECODER_THREAD 0
#endif
#endif

#ifndef NEUTTS_TELEMETRY_URL
#define NEUTTS_TELEMETRY_URL ""
#endif

namespace {

thread_local std::string g_error;

std::mutex  g_data_mu;
std::string g_data_dir = ".";
std::string g_japanese_dir;   // set once: the dictionary is loaded once, for every model

void log_warnings(enum ggml_log_level level, const char * text, void *) {
    static thread_local enum ggml_log_level last = GGML_LOG_LEVEL_INFO;
    if (level != GGML_LOG_LEVEL_CONT) last = level;
    if (last >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

neutts_status fail(neutts_status s, std::string msg) {
    g_error = std::move(msg);
    return s;
}

neutts_status from_engine(mtts_status s) {
    switch (s) {
        case MTTS_OK: return NEUTTS_OK;
        case MTTS_ERR_INVALID_ARG: return fail(NEUTTS_ERR_INVALID_ARG, mtts_last_error());
        case MTTS_ERR_MODEL_NOT_FOUND: return fail(NEUTTS_ERR_NOT_FOUND, mtts_last_error());
        case MTTS_ERR_MODEL_INVALID: return fail(NEUTTS_ERR_INVALID_MODEL, mtts_last_error());
        case MTTS_ERR_VOICE_INVALID: return fail(NEUTTS_ERR_INVALID_VOICE, mtts_last_error());
        case MTTS_ERR_UNSUPPORTED_LANGUAGE: return fail(NEUTTS_ERR_UNSUPPORTED_LANGUAGE, mtts_last_error());
        case MTTS_ERR_OUT_OF_MEMORY: return fail(NEUTTS_ERR_OUT_OF_MEMORY, mtts_last_error());
        default: return fail(NEUTTS_ERR_INTERNAL, mtts_last_error());
    }
}

std::string base_language(const char * language) {
    std::string iso;
    for (const char * p = language; p && *p && *p != '-' && *p != '_'; ++p) {
        iso += (char) (*p >= 'A' && *p <= 'Z' ? *p - 'A' + 'a' : *p);
    }
    return iso;
}

bool is_british(const char * language) {
    std::string l;
    for (const char * p = language; p && *p; ++p) {
        l += *p == '_' ? '-' : (char) (*p >= 'A' && *p <= 'Z' ? *p - 'A' + 'a' : *p);
    }
    return l == "en-gb";
}

std::unique_ptr<normaliser::Normaliser> make_normaliser(const std::string & iso, bool british) {
    using namespace normaliser;
    if (iso == "en") return std::make_unique<english::EnglishNormaliser>(british ? "en-GB" : "en-US");
    if (iso == "fr") return std::make_unique<french::FrenchNormaliser>();
    if (iso == "de") return std::make_unique<german::GermanNormaliser>();
    if (iso == "es") return std::make_unique<spanish::SpanishNormaliser>();
    if (iso == "pt") return std::make_unique<portuguese::PortugueseNormaliser>();
    if (iso == "ko") return std::make_unique<korean::KoreanNormaliser>();
    if (iso == "it") return light::MakeNormaliser("it");
#ifdef NEUTTS_HAVE_CHINESE
    if (iso == "zh") return std::make_unique<chinese::ChineseNormaliser>();
#endif
#ifdef NEUTTS_HAVE_JAPANESE
    if (iso == "ja") return std::make_unique<japanese::JapaneseNormaliser>();
#endif
    return nullptr;
}

bool front_end_has(const std::string & iso) {
    static const char * const langs[] = {"en", "fr", "de", "es", "pt", "ko", "it",
#ifdef NEUTTS_HAVE_CHINESE
                                         "zh",
#endif
#ifdef NEUTTS_HAVE_JAPANESE
                                         "ja",
#endif
    };
    for (const char * l : langs) {
        if (iso == l) return true;
    }
    return false;
}

bool is_file(const std::string & path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 && (st.st_mode & S_IFMT) == S_IFREG;
}

}  // namespace

extern "C" const char * neutts_data_dir(void) {
    std::lock_guard<std::mutex> lock(g_data_mu);
    return g_data_dir.c_str();
}

extern "C" const char * neutts_japanese_dir(void) {
    std::lock_guard<std::mutex> lock(g_data_mu);
    return g_japanese_dir.c_str();
}

struct neutts_model {
    mtts_engine * engine = nullptr;
    bool          counted = false;  // telemetry: this model's use goes into the usage report
#if NEUTTS_DECODER_THREAD
    bool          default_threads = false;  // neutts_options.n_threads <= 0
#endif
    mutable std::mutex mu;
    mutable std::map<std::string, std::unique_ptr<normaliser::Normaliser>> normalisers;
    std::string data_dir, files_dir;   // the text front-end's data, the model files

    // Japanese needs a dictionary of 107 MB, which comes separately.
    std::string japanese_dir() const {
        for (const std::string & dir : {data_dir, files_dir}) {
            if (is_file(dir + "/japanese/sys.dic")) return dir + "/japanese";
        }
        return "";
    }

    const normaliser::Normaliser * normaliser_for(const char * language) const {
        std::lock_guard<std::mutex> lock(mu);
        const bool british = is_british(language);
        auto & slot = normalisers[british ? "en-gb" : base_language(language)];
        if (!slot) slot = make_normaliser(base_language(language), british);
        return slot.get();
    }

    neutts_status normalise(const char * text, const char * language, std::string * out) const {
        if (!text || !*text) return fail(NEUTTS_ERR_INVALID_ARG, "empty text");
        if (std::strstr(text, "<phoneme")) {   // the tag would be read out, letter by letter
            return fail(NEUTTS_ERR_INVALID_ARG, "typed pronunciations (<phoneme:...>) aren't supported: write the word as it sounds");
        }
        const std::string iso = base_language(language);
        if (!front_end_has(iso) || !mtts_engine_supports_language(engine, iso.c_str())) {
            if (counted) telemetry::unsupported_language(iso);
            return fail(NEUTTS_ERR_UNSUPPORTED_LANGUAGE, "unsupported language: " + std::string(language ? language : ""));
        }
        if (iso == "ja") {
            const std::string dir = japanese_dir();
            if (dir.empty()) {
                return fail(NEUTTS_ERR_NOT_FOUND, "Japanese needs its dictionary: the folder japanese, in " + data_dir +
                                                      " or beside the model files");
            }
            std::lock_guard<std::mutex> lock(g_data_mu);
            if (g_japanese_dir.empty()) g_japanese_dir = dir;
        }
        try {
            const normaliser::Normaliser * n = normaliser_for(language);
            const std::string written = neutts_written_text(text, iso);
#ifdef NEUTTS_HAVE_JAPANESE
            if (iso == "ja") {   // word by word: the engine's units, and their timings
                for (const std::string & word : normaliser::frontend::JaFrontend().Units(n->Process(written, false))) {
                    *out += (out->empty() ? "" : " ") + word;
                }
            } else
#endif
            *out = n->Process(written, true);
        } catch (const std::exception & e) {
            return fail(NEUTTS_ERR_INTERNAL, std::string("text front-end: ") + e.what());
        }
        if (out->find_first_not_of(" \t\r\n") == std::string::npos) {
            return fail(NEUTTS_ERR_INVALID_ARG, "nothing to say in the text");
        }
        return NEUTTS_OK;
    }
};

struct neutts_voice {
    mtts_voice * voice = nullptr;
    std::string  path;  // telemetry: recognises the stock voices by their file (read only for a report)
};

struct neutts_audio {
    mtts_result * result = nullptr;
    bool          stopped = false;   // the stream's callback stopped it
    bool          counted = false;
    mutable bool  timings_read = false;
    std::string text, norm, language;   // what it was made from, for neutts_audio_word_source
    mutable std::mutex mu;
    mutable bool mapped = false;
    mutable std::vector<neutts_source::Range> sources;
};

// The bytes of `text` (language `language`, normalised to `norm`) each of `words` reads. Never throws.
static std::vector<neutts_source::Range> sources_for(const neutts_model & model, const std::string & text,
                                                     const std::string & norm, const std::string & language,
                                                     const std::vector<std::string> & words) noexcept {
    try {
        const normaliser::Normaliser * n = nullptr;
        const std::string iso = base_language(language.c_str());
        if (front_end_has(iso)) {
            try {
                n = model.normaliser_for(language.c_str());
            } catch (...) {
                n = nullptr;
            }
        }
        return neutts_source::word_sources(text, norm, iso, n, words);
    } catch (...) {
        return {};
    }
}

namespace {
// the caller's callback, and whether it asked to stop
struct Listener {
    neutts_audio_callback on_audio;
    void * user;
    neutts_word_callback on_word = nullptr;
    neutts_sources_callback on_sources = nullptr;
    const neutts_model * model = nullptr;
    const char * text = nullptr;
    const std::string * norm = nullptr;
    const char * language = nullptr;
    bool stopped = false;
    bool words_given = false;   // telemetry: the caller read word timings
    static int call(const float * samples, size_t n, void * self) {
        Listener & l = *static_cast<Listener *>(self);
        if (l.stopped) return 0;
        l.stopped = l.on_audio(samples, n, l.user) == 0;
        return l.stopped ? 0 : 1;
    }
    static void word(int index, const char * text, double start_s, double end_s, void * self) {
        Listener & l = *static_cast<Listener *>(self);
        if (!l.stopped && l.on_word) {
            l.words_given = true;
            l.on_word(index, text, start_s, end_s, l.user);
        }
    }
    // With on_sources: the planned words are kept, and their sources are worked out once the first audio has gone out
    // (or at the end, if there is none), so they add nothing to the time to the first audio. Words before then wait.
    std::vector<std::string> planned;
    std::vector<std::tuple<int, std::string, double, double>> held;
    bool sourced = false;
    static void plan(int n, const char * const * texts, void * self) {
        Listener & l = *static_cast<Listener *>(self);
        try {
            l.planned.assign(texts, texts + n);
        } catch (...) {
            l.planned.clear();
        }
    }
    static int call_sourced(const float * samples, size_t n, void * self) {
        const int go = call(samples, n, self);
        static_cast<Listener *>(self)->give_sources();
        return go;
    }
    static void word_held(int index, const char * text, double start_s, double end_s, void * self) {
        Listener & l = *static_cast<Listener *>(self);
        if (l.stopped || !l.on_word) return;
        if (l.sourced) {
            l.words_given = true;
            return l.on_word(index, text, start_s, end_s, l.user);
        }
        try {
            l.held.emplace_back(index, text, start_s, end_s);
        } catch (...) {
        }
    }
    void give_sources() noexcept {
        if (sourced) return;
        sourced = true;
        if (stopped) return;
        std::vector<size_t> begins, ends;
        try {
            const size_t n = planned.size();
            const std::vector<neutts_source::Range> r = sources_for(*model, text, *norm, language ? language : "", planned);
            begins.assign(n, 0);
            ends.assign(n, 0);
            for (size_t i = 0; i < r.size() && i < n; ++i) {
                begins[i] = r[i].first;
                ends[i] = r[i].second;
            }
        } catch (...) {   // out of memory: no word has a source
            begins.clear();
            ends.clear();
        }
        on_sources((int) begins.size(), begins.data(), ends.data(), user);
        for (const auto & [i, t, a, b] : held)
            if (!stopped && on_word) {
                words_given = true;
                on_word(i, t.c_str(), a, b, user);
            }
        held.clear();
    }
};

// Text past these lengths is refused before the front-end reads it: it takes far more than one request speaks.
constexpr size_t MAX_TEXT_CHARS = 2000, MAX_RUN_CHARS = 600;

enum class TooLong { no, text, run };

TooLong too_long(const char * text) {
    size_t chars = 0, run = 0;
    for (const unsigned char * p = (const unsigned char *) text; p && *p; ++p) {
        if ((*p & 0xC0) == 0x80) continue;   // inside a UTF-8 character
        const bool space = *p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '\v' || *p == '\f';
        run = space ? 0 : run + 1;
        if (run > MAX_RUN_CHARS) return TooLong::run;
        if (++chars > MAX_TEXT_CHARS) return TooLong::text;
    }
    return TooLong::no;
}

// The engine's message for such a transcript: a long run is one word of many pieces, except in Chinese and Japanese,
// where the front-end cuts it into words; other long text is many words.
const char * transcript_too_long(const char * transcript, const char * language) {
    const TooLong t = too_long(transcript);
    if (t == TooLong::no) return nullptr;
    const std::string iso = base_language(language);
    if (t == TooLong::run && iso != "zh" && iso != "ja") return "the transcript is too long for the recording's length";
    return "too many words for the recording's length";
}

// Counts a failed call of a counted model into the usage report.
neutts_status count_error(bool on, const char * function, neutts_status s) {
    if (on && s != NEUTTS_OK) telemetry::error(function, s);
    return s;
}

void timings_read(const neutts_audio * audio) {
    if (audio && audio->counted && !audio->timings_read) {
        audio->timings_read = true;
        telemetry::word_timings_read();
    }
}

}  // namespace

extern "C" {

const char * neutts_version(void) { return NEUTTS_VERSION; }

const char * neutts_last_error(void) { return g_error.c_str(); }

neutts_options neutts_options_default(void) {
    neutts_options o = {};
    o.neural_engine = NEUTTS_NEURAL_ENGINE_BACKGROUND;
    o.telemetry = NEUTTS_TELEMETRY_DEFAULT > 0;
    return o;
}

static neutts_status model_open(const char * backbone_path, const char * decoder_path, const neutts_options & o,
                                neutts_model ** out_model) {
    if (!backbone_path || !decoder_path || !out_model) return fail(NEUTTS_ERR_INVALID_ARG, "NULL argument");
    *out_model = nullptr;
#if defined(_WIN32) && defined(NEUTTS_EXPORTS)
    // Paths are UTF-8. The shared library has a C runtime of its own, so this changes nothing in the app.
    static const bool utf8 = std::setlocale(LC_CTYPE, ".UTF-8") != nullptr;
    (void) utf8;
#endif
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_WIN32)
    const bool avx2 = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != 0;
#else
    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    if (!avx2) {
        return fail(NEUTTS_ERR_INTERNAL, "this processor has no AVX2, which the engine needs");
    }
#endif
#if defined(NEUTTS_NEEDS_DOTPROD)
    constexpr unsigned long needed = 1ul << 10 | 1ul << 20;   // HWCAP_ASIMDHP, HWCAP_ASIMDDP
    if ((getauxval(AT_HWCAP) & needed) != needed) {
        return fail(NEUTTS_ERR_INTERNAL, "this processor has no Armv8.2 dot product and fp16, which this build needs");
    }
#endif

    const std::string b = backbone_path;
#if defined(_WIN32)
    const size_t slash = b.find_last_of("/\\");
#else
    const size_t slash = b.find_last_of('/');
#endif
    const std::string files_dir = slash == std::string::npos ? "." : b.substr(0, slash);
    const std::string dir = o.data_dir && *o.data_dir ? std::string(o.data_dir) : files_dir;
    if (!is_file(dir + "/base/acronyms.txt")) {
        return fail(NEUTTS_ERR_NOT_FOUND, "text front-end data not found in " + dir);
    }

    ggml_log_set(log_warnings, nullptr);
    mtts_engine_options eo = mtts_engine_options_default();
    eo.n_threads = o.n_threads;
    switch (o.neural_engine) {
        case NEUTTS_NEURAL_ENGINE_BACKGROUND: eo.coreml = MTTS_COREML_BACKGROUND; break;
        case NEUTTS_NEURAL_ENGINE_AT_OPEN: eo.coreml = MTTS_COREML_AT_OPEN; break;
        case NEUTTS_NEURAL_ENGINE_OFF: eo.coreml = MTTS_COREML_OFF; break;
        default: return fail(NEUTTS_ERR_INVALID_ARG, "unknown neural_engine option");
    }
    std::unique_ptr<neutts_model> m(new (std::nothrow) neutts_model);
    if (!m) return fail(NEUTTS_ERR_OUT_OF_MEMORY, "out of memory");
    const auto        start = std::chrono::steady_clock::now();
    const mtts_status s = mtts_engine_open(backbone_path, decoder_path, &eo, &m->engine);
    if (s != MTTS_OK) return from_engine(s);
    m->data_dir = dir;
    m->files_dir = files_dir;
    const double open_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    {
        std::lock_guard<std::mutex> lock(g_data_mu);
        g_data_dir = dir;
    }
    m->counted = o.telemetry != 0 && telemetry::allowed();
#if NEUTTS_DECODER_THREAD
    m->default_threads = o.n_threads <= 0;
#endif
    if (m->counted) telemetry::model_opened(backbone_path, decoder_path, o.n_threads, open_ms);
    *out_model = m.release();
    return NEUTTS_OK;
}

neutts_status neutts_model_open(const char * backbone_path, const char * decoder_path, const neutts_options * options,
                                neutts_model ** out_model) {
    const neutts_options o = options ? *options : neutts_options_default();
    return count_error(o.telemetry != 0 && telemetry::allowed(), "model_open",
                   model_open(backbone_path, decoder_path, o, out_model));
}

void neutts_model_close(neutts_model * model) {
    if (!model) return;
    mtts_engine_close(model->engine);
    delete model;
}

neutts_compute neutts_model_compute(const neutts_model * model) {
    switch (model ? mtts_engine_coreml(model->engine) : MTTS_COREML_NONE) {
        case MTTS_COREML_LOADING: return NEUTTS_COMPUTE_CPU_LOADING;
        case MTTS_COREML_IN_USE: return NEUTTS_COMPUTE_NEURAL_ENGINE;
        default: return NEUTTS_COMPUTE_CPU;
    }
}

neutts_status neutts_model_prepare(neutts_model * model) {
    if (!model) return fail(NEUTTS_ERR_INVALID_ARG, "NULL argument");
    // Until the state is "in use", the loading thread may still be attaching the models that the engine's call reads.
    if (mtts_engine_coreml(model->engine) != MTTS_COREML_IN_USE) return NEUTTS_OK;
    return count_error(model->counted, "model_prepare", from_engine(mtts_engine_prepare(model->engine)));
}

int neutts_supports_language(const neutts_model * model, const char * language) {
    if (!model || !language) return 0;
    const std::string iso = base_language(language);
    return front_end_has(iso) && mtts_engine_supports_language(model->engine, iso.c_str()) &&
           (iso != "ja" || !model->japanese_dir().empty());
}

static neutts_status voice_open(neutts_model * model, const char * voice_path, const char * transcript,
                                const char * language, neutts_voice ** out_voice, uint32_t * out_warnings) {
    if (out_warnings) *out_warnings = 0;
    if (!model || !voice_path || !out_voice) return fail(NEUTTS_ERR_INVALID_ARG, "NULL argument");
    *out_voice = nullptr;
    if (const char * why = transcript_too_long(transcript, language)) return fail(NEUTTS_ERR_INVALID_ARG, why);
    std::string norm;
    if (neutts_status s = model->normalise(transcript, language, &norm)) return s;
    std::unique_ptr<neutts_voice> v(new (std::nothrow) neutts_voice);
    if (!v) return fail(NEUTTS_ERR_OUT_OF_MEMORY, "out of memory");
    const mtts_status s = mtts_voice_open_ex(model->engine, voice_path, norm.c_str(), &v->voice, out_warnings);
    if (s != MTTS_OK) return from_engine(s);
    if (model->counted) v->path = voice_path;
    *out_voice = v.release();
    return NEUTTS_OK;
}

neutts_status neutts_voice_open(neutts_model * model, const char * voice_path, const char * transcript,
                                const char * language, neutts_voice ** out_voice) {
    return neutts_voice_open_ex(model, voice_path, transcript, language, out_voice, nullptr);
}

neutts_status neutts_voice_open_ex(neutts_model * model, const char * voice_path, const char * transcript,
                                   const char * language, neutts_voice ** out_voice, uint32_t * out_warnings) {
    return count_error(model && model->counted, "voice_open",
                   voice_open(model, voice_path, transcript, language, out_voice, out_warnings));
}

static_assert(NEUTTS_VOICE_WARN_SHORT == MTTS_VOICE_SHORT && NEUTTS_VOICE_WARN_LONG == MTTS_VOICE_LONG &&
                  NEUTTS_VOICE_WARN_EDGE_NOISE == MTTS_VOICE_EDGE_NOISE && NEUTTS_VOICE_WARN_TIMING == MTTS_VOICE_TIMING &&
                  NEUTTS_VOICE_WARN_TRANSCRIPT == MTTS_VOICE_TRANSCRIPT && NEUTTS_VOICE_WARN_NOISY == MTTS_VOICE_NOISY &&
                  NEUTTS_VOICE_WARN_PHONE == MTTS_VOICE_PHONE && NEUTTS_VOICE_WARN_ECHO == MTTS_VOICE_ECHO,
              "the warnings' bits");

static neutts_status voice_create(neutts_model * model, const char * encoder_path, const float * samples, size_t n_samples,
                                 int sample_rate, const char * transcript, const char * language, const char * out_path,
                                 uint32_t * out_warnings) {
    if (out_warnings) *out_warnings = 0;
    if (!model || !encoder_path || !samples || !out_path) return fail(NEUTTS_ERR_INVALID_ARG, "NULL argument");
    if (const char * why = transcript_too_long(transcript, language)) return fail(NEUTTS_ERR_INVALID_ARG, why);
    std::string norm;
    if (neutts_status s = model->normalise(transcript, language, &norm)) return s;
    return from_engine(mtts_voice_create_ex(model->engine, encoder_path, samples, n_samples, sample_rate, norm.c_str(),
                                            base_language(language).c_str(), out_path, out_warnings, nullptr));
}

neutts_status neutts_voice_create_ex(neutts_model * model, const char * encoder_path, const float * samples,
                                     size_t n_samples, int sample_rate, const char * transcript, const char * language,
                                     const char * out_path, uint32_t * out_warnings) {
    const bool on = model && model->counted;
    const neutts_status s =
        voice_create(model, encoder_path, samples, n_samples, sample_rate, transcript, language, out_path, out_warnings);
    if (on && s == NEUTTS_OK) telemetry::voice_created();
    return count_error(on, "voice_create", s);
}

neutts_status neutts_voice_create(neutts_model * model, const char * encoder_path, const float * samples, size_t n_samples,
                                  int sample_rate, const char * transcript, const char * language, const char * out_path) {
    return neutts_voice_create_ex(model, encoder_path, samples, n_samples, sample_rate, transcript, language, out_path,
                                  nullptr);
}

void neutts_voice_close(neutts_voice * voice) {
    if (!voice) return;
    mtts_voice_close(voice->voice);
    delete voice;
}

static neutts_status speak(neutts_model * model, const neutts_voice * voice, const char * text, const char * language,
                           uint64_t seed, neutts_audio_callback on_audio, void * user, neutts_audio ** out_audio,
                           neutts_word_callback on_word = nullptr, neutts_sources_callback on_sources = nullptr,
                           const neutts_stream_options * options = nullptr) {
    if (!model || !voice) return fail(NEUTTS_ERR_INVALID_ARG, "NULL argument");
    if (out_audio) *out_audio = nullptr;
    const telemetry::Speaking speaking;
    if (too_long(text) != TooLong::no) {
        return fail(NEUTTS_ERR_INVALID_ARG,
                    options && options->sentences
                        ? "the text is too long: at most 2,000 characters, or 600 without a space: split it"
                        : "the text is too long: one request speaks at most 30 s: split it");
    }
    std::string norm;
    if (neutts_status s = model->normalise(text, language, &norm)) return s;
    const std::string iso = base_language(language);
    mtts_result * r = nullptr;
    Listener listener{on_audio, user, on_word, on_sources, model, text, &norm, language};
    mtts_stream_options stream = mtts_stream_options_default();
    const mtts_stream_options * how = nullptr;
    if (options && options->sentences) {
        stream.sentences = 1;
        how = &stream;
    }
#if NEUTTS_DECODER_THREAD
    // With the decoder's thread, one thread for the generation steps after the first chunk where they run on the
    // matrix unit (the engine's -1). Without the thread, the engine's defaults. An app that sets n_threads gets no more
    // threads than it asked for.
#if NEUTTS_DECODER_THREAD < 0
    const bool decoder_thread = mtts_engine_decoder_coreml(model->engine) != 0;
#else
    const bool decoder_thread = true;
#endif
    if (model->default_threads && decoder_thread) {
        stream.overlap = 1;
        stream.gen_threads_after_first = -1;
        how = &stream;
    }
#endif
    const mtts_status s =
        !on_audio  ? mtts_synthesize(model->engine, voice->voice, norm.c_str(), iso.c_str(), seed, &r)
        : on_sources ? mtts_synthesize_stream_plan(model->engine, voice->voice, norm.c_str(), iso.c_str(), seed, how,
                                                   Listener::call_sourced, Listener::plan, Listener::word_held,
                                                   &listener, &r)
                     : mtts_synthesize_stream_plan(model->engine, voice->voice, norm.c_str(), iso.c_str(), seed, how,
                                                   Listener::call, nullptr, on_word ? Listener::word : nullptr,
                                                   &listener, &r);
    if (s != MTTS_OK) return from_engine(s);
    if (on_sources) listener.give_sources();
    if (model->counted) {
        telemetry::synthesized(on_audio != nullptr, iso, text, voice->path, r);
        if (listener.words_given) telemetry::word_timings_read();
    }
    if (!out_audio) {
        mtts_result_free(r);
        return NEUTTS_OK;
    }
    neutts_audio * a = new (std::nothrow) neutts_audio;
    if (!a) {
        mtts_result_free(r);
        return fail(NEUTTS_ERR_OUT_OF_MEMORY, "out of memory");
    }
    a->result = r;
    a->stopped = listener.stopped;
    a->counted = model->counted;
    a->timings_read = listener.words_given;
    try {
        a->text = text;
        a->norm = std::move(norm);
        a->language = language ? language : "";
    } catch (...) {   // its words then have no source
        a->text.clear();
    }
    *out_audio = a;
    return NEUTTS_OK;
}

neutts_status neutts_synthesize(neutts_model * model, const neutts_voice * voice, const char * text,
                                const char * language, uint64_t seed, neutts_audio ** out_audio) {
    const bool on = model && model->counted;
    if (!out_audio) return count_error(on, "synthesize", fail(NEUTTS_ERR_INVALID_ARG, "NULL argument"));
    return count_error(on, "synthesize", speak(model, voice, text, language, seed, nullptr, nullptr, out_audio));
}

neutts_status neutts_synthesize_stream(neutts_model * model, const neutts_voice * voice, const char * text,
                                       const char * language, uint64_t seed, neutts_audio_callback on_audio,
                                       void * user, neutts_audio ** out_audio) {
    const bool on = model && model->counted;
    if (!on_audio) return count_error(on, "synthesize_stream", fail(NEUTTS_ERR_INVALID_ARG, "NULL callback"));
    return count_error(on, "synthesize_stream", speak(model, voice, text, language, seed, on_audio, user, out_audio));
}

neutts_status neutts_synthesize_stream_words(neutts_model * model, const neutts_voice * voice, const char * text,
                                             const char * language, uint64_t seed, neutts_audio_callback on_audio,
                                             neutts_word_callback on_word, void * user, neutts_audio ** out_audio) {
    const bool on = model && model->counted;
    if (!on_audio) return count_error(on, "synthesize_stream_words", fail(NEUTTS_ERR_INVALID_ARG, "NULL callback"));
    return count_error(on, "synthesize_stream_words",
                       speak(model, voice, text, language, seed, on_audio, user, out_audio, on_word));
}

neutts_status neutts_synthesize_stream_sources(neutts_model * model, const neutts_voice * voice, const char * text,
                                               const char * language, uint64_t seed, neutts_audio_callback on_audio,
                                               neutts_sources_callback on_sources, neutts_word_callback on_word,
                                               void * user, neutts_audio ** out_audio) {
    const bool on = model && model->counted;
    if (!on_audio) return count_error(on, "synthesize_stream_sources", fail(NEUTTS_ERR_INVALID_ARG, "NULL callback"));
    return count_error(on, "synthesize_stream_sources",
                       speak(model, voice, text, language, seed, on_audio, user, out_audio, on_word, on_sources));
}

neutts_stream_options neutts_stream_options_default(void) { return {}; }

neutts_status neutts_synthesize_stream_ex(neutts_model * model, const neutts_voice * voice, const char * text,
                                          const char * language, uint64_t seed, const neutts_stream_options * options,
                                          neutts_audio_callback on_audio, neutts_sources_callback on_sources,
                                          neutts_word_callback on_word, void * user, neutts_audio ** out_audio) {
    const bool on = model && model->counted;
    if (!on_audio) return count_error(on, "synthesize_stream_ex", fail(NEUTTS_ERR_INVALID_ARG, "NULL callback"));
    return count_error(on, "synthesize_stream_ex",
                       speak(model, voice, text, language, seed, on_audio, user, out_audio, on_word, on_sources, options));
}

const float * neutts_audio_samples(const neutts_audio * audio, size_t * out_n_samples) {
    if (!audio) {
        if (out_n_samples) *out_n_samples = 0;
        return nullptr;
    }
    return mtts_result_samples(audio->result, out_n_samples);
}

neutts_compute neutts_audio_compute(const neutts_audio * audio) {
    mtts_stats s;
    if (!audio || mtts_result_stats(audio->result, &s) != MTTS_OK) return NEUTTS_COMPUTE_CPU;
    return s.coreml ? NEUTTS_COMPUTE_NEURAL_ENGINE : NEUTTS_COMPUTE_CPU;
}

int neutts_audio_cut_short(const neutts_audio * audio) {
    mtts_stats s;
    if (!audio || audio->stopped || mtts_result_stats(audio->result, &s) != MTTS_OK) return 0;
    return s.ended ? 0 : 1;
}

int neutts_audio_word_count(const neutts_audio * audio) {
    timings_read(audio);
    return audio ? mtts_result_word_count(audio->result) : 0;
}

neutts_status neutts_audio_word(const neutts_audio * audio, int index, const char ** out_text, double * out_start_s,
                                double * out_end_s) {
    if (!audio) return fail(NEUTTS_ERR_INVALID_ARG, "NULL argument");
    timings_read(audio);
    return count_error(audio->counted, "audio_word",
                   from_engine(mtts_result_word(audio->result, index, out_text, out_start_s, out_end_s)));
}

neutts_status neutts_audio_word_source(neutts_model * model, const neutts_audio * audio, int index, size_t * out_begin,
                                       size_t * out_end) {
    if (out_begin) *out_begin = 0;
    if (out_end) *out_end = 0;
    if (!model || !audio) return fail(NEUTTS_ERR_INVALID_ARG, "NULL argument");
    const int n = mtts_result_word_count(audio->result);
    if (index < 0 || index >= n)
        return count_error(audio->counted, "audio_word_source", fail(NEUTTS_ERR_INVALID_ARG, "no such word"));
    std::lock_guard<std::mutex> lock(audio->mu);
    if (!audio->mapped) {
        try {
            std::vector<std::string> words;
            for (int i = 0; i < n; ++i) {
                const char * t = nullptr;
                mtts_result_word(audio->result, i, &t, nullptr, nullptr);
                words.emplace_back(t ? t : "");
            }
            audio->sources = sources_for(*model, audio->text, audio->norm, audio->language, words);
        } catch (...) {
            audio->sources.clear();
        }
        audio->mapped = true;
    }
    if ((size_t) index < audio->sources.size()) {
        if (out_begin) *out_begin = audio->sources[(size_t) index].first;
        if (out_end) *out_end = audio->sources[(size_t) index].second;
    }
    return NEUTTS_OK;
}

void neutts_audio_free(neutts_audio * audio) {
    if (!audio) return;
    mtts_result_free(audio->result);
    delete audio;
}

neutts_status neutts_normalise(const neutts_model * model, const char * text, const char * language, char ** out_text) {
    if (!model || !out_text) return fail(NEUTTS_ERR_INVALID_ARG, "NULL argument");
    *out_text = nullptr;
    std::string norm;
    if (neutts_status s = model->normalise(text, language, &norm)) return count_error(model->counted, "normalise", s);
    char * copy = static_cast<char *>(std::malloc(norm.size() + 1));
    if (!copy) return fail(NEUTTS_ERR_OUT_OF_MEMORY, "out of memory");
    std::memcpy(copy, norm.c_str(), norm.size() + 1);
    *out_text = copy;
    return NEUTTS_OK;
}

void neutts_string_free(char * text) { std::free(text); }

int neutts_telemetry_enabled(void) { return telemetry::allowed() ? 1 : 0; }

int neutts_telemetry_busy(void) { return telemetry::speaking() ? 1 : 0; }

void neutts_telemetry_caller_sends(void) { telemetry::caller_sends(); }

const char * neutts_telemetry_url(void) { return NEUTTS_TELEMETRY_URL; }

int neutts_telemetry_fields(void) { return NEUTTS_TELEMETRY_FIELDS; }

neutts_status neutts_telemetry_report(char ** out_json) {
    if (!out_json) return fail(NEUTTS_ERR_INVALID_ARG, "NULL argument");
    *out_json = nullptr;
    const std::string json = telemetry::take_report();
    if (json.empty()) return NEUTTS_OK;
    char * copy = static_cast<char *>(std::malloc(json.size() + 1));
    if (!copy) return fail(NEUTTS_ERR_OUT_OF_MEMORY, "out of memory");
    std::memcpy(copy, json.c_str(), json.size() + 1);
    *out_json = copy;
    return NEUTTS_OK;
}

}  // extern "C"
