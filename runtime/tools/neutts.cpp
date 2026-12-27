#include "neutts.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace {

const char * kUsage =
    "usage: neutts --backbone FILE --decoder FILE --voice FILE --voice-text TEXT [--voice-lang LANG]\n"
    "              --text TEXT [--lang LANG] [--out FILE.wav] [--seed N] [--threads N] [--data DIR]\n"
    "              [--stream] [--show-text] [--neural-engine wait|background|off] [--show-telemetry]\n"
    "       neutts --backbone FILE --decoder FILE --encoder FILE --clone CLIP.wav --voice NEW.mtv --voice-text TEXT\n"
    "              [--voice-lang LANG] [--text TEXT ...]\n"
    "  TEXT may be @file to read it from a file. LANG defaults to en.\n"
    "  --clone: make the voice file NEW.mtv from a recording (5 to 8 s of one person; TEXT: every word they say)\n"
    "  --neural-engine: with the Core ML models beside the model files (Apple, neutts.h), wait for them\n"
    "  (default: the first run on a device compiles them, which takes seconds), load them in the background while\n"
    "  the CPU speaks, as apps do by default, or leave them out.\n"
    "  --show-telemetry counts this run and prints the usage report it would add (README.md, Telemetry); the tool\n"
    "  sends nothing.\n";

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

std::string arg_text(const std::string & v) {
    if (v.empty() || v[0] != '@') return v;
    std::ifstream f(v.substr(1));
    if (!f) {
        std::fprintf(stderr, "neutts: can't read %s\n", v.c_str() + 1);
        std::exit(2);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

void put_u32(std::FILE * f, uint32_t v) { std::fwrite(&v, 4, 1, f); }

void put_u16(std::FILE * f, uint16_t v) { std::fwrite(&v, 2, 1, f); }

bool write_wav(const char * path, const float * pcm, size_t n) {
    std::FILE * f = std::fopen(path, "wb");
    if (!f) return false;
    const uint32_t data = (uint32_t) (n * 4);
    std::fwrite("RIFF", 1, 4, f);
    put_u32(f, 4 + 26 + 12 + 8 + data);
    std::fwrite("WAVEfmt ", 1, 8, f);
    put_u32(f, 18);
    put_u16(f, 3);
    put_u16(f, 1);
    put_u32(f, NEUTTS_SAMPLE_RATE);
    put_u32(f, NEUTTS_SAMPLE_RATE * 4);
    put_u16(f, 4);
    put_u16(f, 32);
    put_u16(f, 0);
    std::fwrite("fact", 1, 4, f);
    put_u32(f, 4);
    put_u32(f, (uint32_t) n);
    std::fwrite("data", 1, 4, f);
    put_u32(f, data);
    std::fwrite(pcm, 4, n, f);
    return std::fclose(f) == 0;
}

uint32_t get(const unsigned char * p, int n) {
    uint32_t v = 0;
    for (int i = n; i-- > 0;) v = v << 8 | p[i];
    return v;
}

// A WAV file's samples, its channels averaged: 16, 24 or 32-bit integers, or 32-bit floats.
bool read_wav(const std::string & path, std::vector<float> * out, int * rate) {
    std::ifstream f(path, std::ios::binary);
    const std::vector<unsigned char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() < 12 || std::memcmp(&b[0], "RIFF", 4) || std::memcmp(&b[8], "WAVE", 4)) return false;
    uint32_t format = 0, channels = 0, bits = 0;
    for (size_t at = 12; at + 8 <= b.size();) {
        const size_t size = get(&b[at + 4], 4), body = at + 8, left = b.size() - body;
        if (!std::memcmp(&b[at], "fmt ", 4) && size >= 16 && left >= 16) {
            format = get(&b[body], 2);
            channels = get(&b[body + 2], 2);
            *rate = (int) get(&b[body + 4], 4);
            bits = get(&b[body + 14], 2);
            if (format == 0xFFFE && size >= 26 && left >= 26) format = get(&b[body + 24], 2);
        } else if (!std::memcmp(&b[at], "data", 4)) {
            const bool real = format == 3 && bits == 32;
            if (!channels || (!real && (format != 1 || (bits != 16 && bits != 24 && bits != 32)))) return false;
            const size_t w = bits / 8, n = (size < left ? size : left) / (w * channels);
            out->assign(n, 0.0f);
            for (size_t i = 0; i < n * channels; ++i) {
                const uint32_t v = get(&b[body + i * w], (int) w);
                float x;
                if (real) std::memcpy(&x, &v, 4);
                else x = (float) ((double) (int32_t) (v << (32 - bits)) / 2147483648.0);
                (*out)[i / channels] += x / (float) channels;
            }
            return true;
        }
        if (size > left) break;
        at = body + size + (size & 1);
    }
    return false;
}

struct Stream {
    clk::time_point start;
    double first_ms = -1;
};

int on_audio(const float *, size_t, void * user) {
    Stream * s = static_cast<Stream *>(user);
    if (s->first_ms < 0) s->first_ms = ms_since(s->start);
    return 1;
}

int die(const char * what) {
    std::fprintf(stderr, "neutts: %s: %s\n", what, neutts_last_error());
    return 1;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string backbone, decoder, voice, voice_text, voice_lang = "en", text, lang = "en", out = "out.wav", data;
    std::string encoder, clone;
    uint64_t seed = 0;
    int threads = 0;
    bool stream = false, show = false, show_telemetry = false;
    int neural_engine = NEUTTS_NEURAL_ENGINE_AT_OPEN;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "neutts: %s needs a value\n%s", a.c_str(), kUsage);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--backbone") backbone = next();
        else if (a == "--decoder") decoder = next();
        else if (a == "--voice") voice = next();
        else if (a == "--voice-text") voice_text = arg_text(next());
        else if (a == "--voice-lang") voice_lang = next();
        else if (a == "--encoder") encoder = next();
        else if (a == "--clone") clone = next();
        else if (a == "--text") text = arg_text(next());
        else if (a == "--lang") lang = next();
        else if (a == "--out") out = next();
        else if (a == "--seed") seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--data") data = next();
        else if (a == "--stream") stream = true;
        else if (a == "--show-text") show = true;
        else if (a == "--neural-engine") {
            const std::string m = next();
            if (m == "wait") neural_engine = NEUTTS_NEURAL_ENGINE_AT_OPEN;
            else if (m == "background") neural_engine = NEUTTS_NEURAL_ENGINE_BACKGROUND;
            else if (m == "off") neural_engine = NEUTTS_NEURAL_ENGINE_OFF;
            else {
                std::fprintf(stderr, "neutts: --neural-engine takes wait, background or off\n");
                return 2;
            }
        }
        else if (a == "--show-telemetry") show_telemetry = true;
        else if (a == "--version") {
            std::printf("neutts %s\n", neutts_version());
            return 0;
        } else {
            std::fprintf(stderr, "%s", kUsage);
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }
    if (backbone.empty() || decoder.empty() || voice.empty() || voice_text.empty() ||
        (clone.empty() ? text.empty() : encoder.empty())) {
        std::fprintf(stderr, "%s", kUsage);
        return 2;
    }

    neutts_options o = neutts_options_default();
    o.n_threads = threads;
    o.data_dir = data.empty() ? nullptr : data.c_str();
    o.neural_engine = neural_engine;
    if (show_telemetry) o.telemetry = 1;
    neutts_model * model = nullptr;
    if (neutts_model_open(backbone.c_str(), decoder.c_str(), &o, &model) != NEUTTS_OK) return die("model");
    if (show) {
        char * t = nullptr;
        if (neutts_normalise(model, voice_text.c_str(), voice_lang.c_str(), &t) == NEUTTS_OK) {
            std::fprintf(stderr, "voice text: %s\n", t);
            neutts_string_free(t);
        }
        if (neutts_normalise(model, text.c_str(), lang.c_str(), &t) == NEUTTS_OK) {
            std::fprintf(stderr, "text: %s\n", t);
            neutts_string_free(t);
        }
    }
    if (!clone.empty()) {
        std::vector<float> clip;
        int rate = 0;
        if (!read_wav(clone, &clip, &rate)) {
            std::fprintf(stderr, "neutts: %s isn't a WAV file this tool reads (16, 24 or 32-bit)\n", clone.c_str());
            return 1;
        }
        const clk::time_point t = clk::now();
        if (neutts_voice_create(model, encoder.c_str(), clip.data(), clip.size(), rate, voice_text.c_str(),
                                voice_lang.c_str(), voice.c_str()) != NEUTTS_OK) {
            return die("clone");
        }
        std::fprintf(stderr, "%s: made in %.0f ms\n", voice.c_str(), ms_since(t));
        if (text.empty()) {
            neutts_model_close(model);
            return 0;
        }
    }
    neutts_voice * v = nullptr;
    if (neutts_voice_open(model, voice.c_str(), voice_text.c_str(), voice_lang.c_str(), &v) != NEUTTS_OK) {
        return die("voice");
    }

    neutts_audio * audio = nullptr;
    Stream st;
    st.start = clk::now();
    const neutts_status s =
        stream ? neutts_synthesize_stream(model, v, text.c_str(), lang.c_str(), seed, on_audio, &st, &audio)
               : neutts_synthesize(model, v, text.c_str(), lang.c_str(), seed, &audio);
    const double ms = ms_since(st.start);
    if (s != NEUTTS_OK) return die("synthesis");

    size_t n = 0;
    const float * pcm = neutts_audio_samples(audio, &n);
    if (!write_wav(out.c_str(), pcm, n)) {
        std::fprintf(stderr, "neutts: can't write %s\n", out.c_str());
        return 1;
    }
    const double secs = (double) n / NEUTTS_SAMPLE_RATE;
    std::fprintf(stderr, "%s: %.2f s of audio in %.0f ms (RTF %.3f)", out.c_str(), secs, ms, secs > 0 ? ms / 1000 / secs : 0);
    if (stream) std::fprintf(stderr, ", first audio %.1f ms", st.first_ms);
    std::fprintf(stderr, ", %s\n", neutts_audio_compute(audio) == NEUTTS_COMPUTE_NEURAL_ENGINE ? "Neural Engine" : "CPU");
    if (neutts_audio_cut_short(audio)) {
        std::fprintf(stderr, "neutts: warning: the audio stopped at the 30 s limit before the end of the text: split it\n");
    }

    neutts_audio_free(audio);
    neutts_voice_close(v);
    neutts_model_close(model);
    if (show_telemetry) {
        char * report = nullptr;
        neutts_telemetry_report(&report);
        std::printf("%s\n", report ? report : "(nothing: reporting is off)");
        neutts_string_free(report);
    }
    return 0;
}
