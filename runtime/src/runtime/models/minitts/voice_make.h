#pragma once

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace minitts {

struct Voice;
class Model;
class Generator;
class VoiceEncoder;

using Spans = std::vector<std::pair<double, double>>;

std::vector<float> resample(const float * x, size_t n, int from, int to);

bool find_speech(const float * x, size_t n, int sr, double * start, double * end);

Spans letter_spans(const std::vector<std::string> & speech_units, double start, double end);

Spans attention_spans(const Model & m, Generator & gen, const std::string & iso, const std::vector<std::string> & words,
                      const float * x, int frames, double duration,
                      const std::pair<double, double> * within = nullptr, double * match = nullptr);

std::vector<double> word_probs(const std::vector<float> & A, int frames, const std::vector<int> & word, int n_words);

void word_path(const std::vector<double> & P, int frames, int n_words, std::vector<int> & first, std::vector<int> & last);

std::vector<int32_t> timing_stream(const Spans & spans, int frames);

void save_voice(const Voice & v, const std::string & path);

enum : uint32_t {
    VOICE_SHORT = 1u << 0,
    VOICE_LONG = 1u << 1,
    VOICE_EDGE_NOISE = 1u << 2,
    VOICE_TIMING = 1u << 3,
    VOICE_TRANSCRIPT = 1u << 4,
    VOICE_NOISY = 1u << 5,
    VOICE_PHONE = 1u << 6,
    VOICE_ECHO = 1u << 7,
};

struct Refusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct MadeVoice {
    std::vector<float> y;
    int frames = 0;
    std::vector<int32_t> stream;
    uint32_t warnings = 0;
};

MadeVoice make_voice(const Model & m, Generator & gen, const VoiceEncoder & enc, std::mutex & mu,
                     const std::string & iso, const std::vector<std::string> & words, const float * x, size_t n, int sr);

}
