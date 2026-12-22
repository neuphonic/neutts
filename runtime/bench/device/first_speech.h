// first_speech.h: when a person first hears speech, from a streaming engine's chunks. Both TTSBench programs
// (android/ttsbench.cpp, ios/TTSBench/main.mm) use this one file, for every engine alike. No dependencies: copy it.
//
// Time to first audio (the request to the first chunk) rewards an engine for handing over silence: one whose audio
// opens with 150 ms of nothing looks as quick as one that speaks at once. So each synthesis also gets:
//
//   lead_ms          the quiet before the speech in the audio itself, by speech_onset() below
//   first_speech_ms  the request to the first speech HEARD by an app that plays every sample from the moment the
//                    first chunk arrives (waiting whenever a later chunk isn't there yet). The headline number.
//   speech_ready_ms  the request to the arrival of the chunk that holds the first speech: the soonest any app could
//                    play speech, if it threw the silence away. Never later than first_speech_ms.
//   stall_ms         how long that player waits for late chunks after it has started (0: gapless)
//
// An engine that returns the whole sentence at once has speech_ready_ms = its time to first audio.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ttsbench {

struct Chunk {
    double ms;  // when it arrived, from the request
    size_t n;   // its samples
};

struct Speech {
    double lead_ms = -1, first_speech_ms = -1, speech_ready_ms = -1, stall_ms = 0;
};

// The first sample of speech (-1: none found). The rule, fixed for benchmark version 1: the level (RMS) of each whole
// 5 ms window; the clip's speech level is the 95th percentile of those; speech starts at the first window within 30 dB
// of it where at least 3 of the 4 windows from there on are (one click isn't speech).
inline long speech_onset(const float * x, size_t n, int sample_rate) {
    const size_t        w = (size_t) sample_rate / 200;
    std::vector<double> e;
    for (size_t i = 0; i + w <= n; i += w) {
        double s = 0;
        for (size_t k = i; k < i + w; ++k) s += (double) x[k] * x[k];
        e.push_back(std::sqrt(s / (double) w));
    }
    if (e.size() < 4) return -1;
    std::vector<double> v = e;
    std::sort(v.begin(), v.end());
    const double at = v[(size_t) (0.95 * (double) v.size())] * std::pow(10.0, -30.0 / 20.0);
    if (!(at > 0)) return -1;
    for (size_t i = 0; i + 4 <= e.size(); ++i) {
        if (e[i] >= at && (e[i] >= at) + (e[i + 1] >= at) + (e[i + 2] >= at) + (e[i + 3] >= at) >= 3) return (long) (i * w);
    }
    return -1;
}

inline Speech first_speech(const float * pcm, size_t n, const std::vector<Chunk> & chunks, int sample_rate) {
    Speech     r;
    const long on     = speech_onset(pcm, n, sample_rate);
    const double ms1  = 1000.0 / sample_rate;
    if (on >= 0) r.lead_ms = (double) on * ms1;
    double at = -1;   // the player's clock: when the audio received so far ends
    size_t k  = 0;    // samples received so far
    for (const Chunk & c : chunks) {
        if (!c.n) continue;
        if (at < 0) at = c.ms;
        if (c.ms > at) {
            r.stall_ms += c.ms - at;
            at = c.ms;
        }
        if (on >= 0 && (size_t) on >= k && (size_t) on < k + c.n) {
            r.speech_ready_ms = c.ms;
            r.first_speech_ms = at + (double) ((size_t) on - k) * ms1;
        }
        at += (double) c.n * ms1;
        k += c.n;
    }
    return r;
}

}  // namespace ttsbench
