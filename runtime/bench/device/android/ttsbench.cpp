// ttsbench: the device benchmark's Android program (README.md): NeuTTS, Phonon and Kokoro on the same phone in the same
// session. The iPhone app's ios/TTSBench/main.mm in plain C++: the same cases, arguments, timing and row (schema
// ttsbench/2), so the two platforms' rows read alike.
//
// One run is one case: one engine with one model and setting, over the sentences in <data>/sentences.txt, one warm-up
// pass, then --runs timed passes, back to back. The app's instrumentation test (TTSBench/) runs it as
// lib/arm64-v8a/libttsbench.so, in the folder its assets were copied to, and reads the row off stdout.
//
//   --engine neutts   --backbone FILE --decoder FILE [--threads N] [--voice NAME]
//       NeuTTS through its public C API (neutts.h, libneutts.so as runtime/scripts/build_android.sh builds it), as an
//       app calls it: text in, streamed audio out, the text front-end included. --threads 0 (the default): the
//       library's own choice for the phone.
//   --engine phonon   --model NAME [--threads N] [--voice NAME]
//       Gradium's Phonon through its own C API (ptts.h, libptts_ffi.so built from their source): on Android the CPU
//       engine, on a checkpoint folder. It always streams. Its CPU engine prepares a voice at the voice's first
//       ptts_speak, not at load (their source), so the warm-up pass takes that and the timed passes' first audio
//       leaves it out. --threads N > 0 sets RAYON_NUM_THREADS before loading; 0 (the default) leaves their default
//       (one thread per core).
//   --engine kokoro   --model int8|fp32 --threads N [--sid N]
//       Kokoro-82M v1.0 through sherpa-onnx's C API (ONNX Runtime, CPU), as on the iPhone. No streaming.
//   Every engine: --label NAME  --runs N (3)  --seed N (0)  --lang xx (en)  --env NAME=VALUE (repeatable: set in the
//       environment before the engine starts; the row lists them)
//
// Every engine's audio goes through one callback (Sink): it notes the time and keeps the samples. The hash and the
// first-speech rule (../first_speech.h) run after the call, off the clock.
//
// Environment: TTSBENCH_DATA (default: the working folder) holds the data; TTSBENCH_TOKEN names the run in the row
// (run_id). The row is printed after "TTSBENCH_ROW_JSON ". Memory is the process's peak resident set (VmHWM), not the
// iPhone's physical footprint: the row says so in memory_metric; device.cpu_features is what the CPU reports.
#include "neutts.h"
#ifndef TTSBENCH_NO_PHONON  // -DTTSBENCH_NO_PHONON: a build without Phonon's library (its cases then fail, saying so)
extern "C" {
#include "ptts.h"  // no extern "C" of its own
}
#endif
#include "sherpa-onnx/c-api/c-api.h"
#include "../first_speech.h"

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/system_properties.h>
#include <time.h>
#include <unistd.h>

#ifndef PR_SME_GET_VL
#define PR_SME_GET_VL 64
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;

// ---- shared -----------------------------------------------------------------------------------------------------

static double now_ms() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static double cpu_ms() {
    rusage u;
    getrusage(RUSAGE_SELF, &u);
    return (u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1e3 + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e3;
}

// The process's peak resident set: /proc/self/status's VmHWM, this program's own. Not getrusage's ru_maxrss: Linux
// carries the peak of the process before exec over into it, and the app starts this program from its own process
// (BenchTest), which has touched the whole APK's assets: ru_maxrss read 385 MB for every engine on the Galaxy A25.
static double peak_mb() {
    std::ifstream f("/proc/self/status");
    for (std::string line; std::getline(f, line);) {
        if (line.rfind("VmHWM:", 0) == 0) return atof(line.c_str() + 6) / 1024.0;  // kB
    }
    return -1;
}

static double r2(double v) { return std::round(v * 100) / 100; }
static double r5(double v) { return std::round(v * 1e5) / 1e5; }

static std::string prop(const char * name) {
    char v[PROP_VALUE_MAX] = "";
    __system_property_get(name, v);
    return v;
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

static double file_mb(const std::string & path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 ? r2(st.st_size / 1048576.0) : -1;
}

// SHA-256 (FIPS 180-4), for the audio hashes: the first 8 bytes in hex, as on the iPhone.
struct Sha256 {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t  buf[64];
    size_t   n = 0;
    uint64_t bits = 0;

    static uint32_t rotr(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }

    void block(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
            0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
            0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
            0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
            0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
            0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
            0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
    }

    void update(const void * data, size_t len) {
        const uint8_t * p = (const uint8_t *) data;
        bits += (uint64_t) len * 8;
        while (len) {
            const size_t k = std::min(len, (size_t) 64 - n);
            memcpy(buf + n, p, k);
            n += k, p += k, len -= k;
            if (n == 64) block(buf), n = 0;
        }
    }

    std::string hex16() {  // finishes; the first 8 bytes of the digest in hex
        const uint64_t b = bits;
        const uint8_t  one = 0x80, zero = 0;
        update(&one, 1);
        while (n != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = (uint8_t) (b >> (56 - 8 * i));
        update(len, 8);
        char s[17];
        for (int i = 0; i < 2; ++i) snprintf(s + 8 * i, 9, "%08x", h[i]);
        return s;
    }
};

static std::vector<std::string> g_args;

static std::string arg(const char * name, const std::string & dflt) {
    for (size_t i = 0; i + 1 < g_args.size(); ++i)
        if (g_args[i] == name) return g_args[i + 1];
    return dflt;
}

static std::string g_data;

// --lang xx: the language of the text, for NeuTTS and Phonon; its sentences are <data>/sentences-xx.txt (en:
// sentences.txt)
static std::string lang() { return arg("--lang", "en"); }

static std::vector<std::string> sentences() {
    std::vector<std::string> s;
    std::istringstream       in(read_file(g_data + (lang() == "en" ? "/sentences.txt" : "/sentences-" + lang() + ".txt")));
    for (std::string l; std::getline(in, l);) {
        const size_t a = l.find_first_not_of(" \t\r"), b = l.find_last_not_of(" \t\r");
        if (a != std::string::npos) s.push_back(l.substr(a, b - a + 1));
    }
    if (!s.empty() || lang() != "en") return s;
    return {"Get the trust fund to the bank early.", "The stained glass offered a hypnotic atmosphere.",
            "When it comes to the crunch, our company will become insolvent.",
            "I thought about the difficulties in translation that might arise.",
            "History teaches us that humans do not learn from history."};
}

// The CPU's features as the kernel reports them (getauxval), the SME streaming vector length (prctl; -1: no SME) and
// each core's MIDR (implementer, part): which kernels a phone's rows could have used.
static json cpu_features() {
    const unsigned long h = getauxval(AT_HWCAP), h2 = getauxval(AT_HWCAP2);
    char hx[64];
    snprintf(hx, sizeof hx, "%lx/%lx", h, h2);
    const int vl = prctl(PR_SME_GET_VL, 0, 0, 0, 0);
    std::vector<std::string> midr;
    for (int i = 0; i < (int) sysconf(_SC_NPROCESSORS_CONF); ++i) {
        std::string m = read_file("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/regs/identification/midr_el1");
        while (!m.empty() && (m.back() == '\n' || m.back() == '\r')) m.pop_back();
        midr.push_back(m);
    }
    return {
        {"hwcap", hx},
        {"asimddp", (h >> 20) & 1}, {"asimdhp", (h >> 10) & 1}, {"sve", (h >> 22) & 1},
        {"i8mm", (h2 >> 13) & 1}, {"bf16", (h2 >> 14) & 1}, {"sve2", (h2 >> 1) & 1},
        {"sme", (h2 >> 23) & 1}, {"sme2", (h2 >> 37) & 1},
        {"sme_vl_bytes", vl < 0 ? -1 : (vl & 0xffff)},
        {"midr", midr},
    };
}

// The CPU's clusters, from each core's highest frequency: perf_cores are the cores above the slowest cluster.
static json device_info() {
    const int        n = (int) sysconf(_SC_NPROCESSORS_CONF);
    std::map<long, int> by_khz;
    for (int i = 0; i < n; ++i) {
        const std::string f = read_file("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq");
        if (!f.empty()) by_khz[atol(f.c_str())]++;
    }
    std::string clusters;
    for (auto & [khz, cnt] : by_khz)
        clusters += (clusters.empty() ? "" : "+") + std::to_string(cnt) + "x" + std::to_string(khz / 1000) + "MHz";
    const int eff = by_khz.size() > 1 ? by_khz.begin()->second : 0;
    std::string soc = prop("ro.soc.manufacturer");
    soc += (soc.empty() ? "" : " ") + prop("ro.soc.model");
    return {
        {"platform", "android"},
        {"machine", prop("ro.product.manufacturer") + " " + prop("ro.product.model")},
        {"device", prop("ro.product.device")},
        {"soc", soc.empty() ? prop("ro.hardware") : soc},
        {"os", prop("ro.build.version.release")},
        {"sdk", atoi(prop("ro.build.version.sdk").c_str())},
        {"cores", n},
        {"clusters", clusters},
        {"perf_cores", n - eff},
        {"eff_cores", eff},
        {"cpu_features", cpu_features()},
    };
}

// One synthesis: its wall time, its audio, its time to first audio (< 0: none) and that time's parts as the engine
// reports them, its audio's hash, or an error.
struct Take {
    double      ms = 0, audio_s = 0, ttfa_ms = -1;
    json        parts = json::object();
    std::string sha, error;
    std::vector<ttsbench::Chunk> chunks;  // each chunk's arrival and samples
    ttsbench::Speech             speech;  // first_speech.h, the same for every engine
};

static double median(std::vector<double> v) {
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
}

// The row's per-sentence entries and totals from takes[pass][sentence] (pass 0: the warm-up).
static void summarize(json & row, const std::vector<std::string> & text, const std::vector<Take> & takes, int passes, double cpu) {
    const int ns = (int) text.size();
    json      out = json::array(), errors = json::array();
    double    T = 0, A = 0, ttfa_sum = 0;
    int       ttfa_n = 0, bad = 0;
    std::map<std::string, double> part_sum;
    std::map<std::string, std::vector<double>> speech;  // each sentence's median, then averaged, as ttfa_ms is
    double    stall = 0;
    for (int s = 0; s < ns; ++s) {
        std::vector<double>                         ms, tt;
        std::set<std::string>                       shas;
        std::map<std::string, std::vector<double>>  parts, sp;
        const Take *                                last  = nullptr;
        double                                      audio = -1;
        for (int p = 0; p < passes; ++p) {
            const Take & t = takes[p * ns + s];
            if (!t.error.empty()) {
                errors.push_back("pass " + std::to_string(p) + " s" + std::to_string(s + 1) + ": " + t.error);
                ++bad;
                continue;
            }
            if (!t.sha.empty()) shas.insert(t.sha);
            if (p == 0) continue;  // the warm-up: reported, not counted
            ms.push_back(t.ms);
            if (t.ttfa_ms >= 0) tt.push_back(t.ttfa_ms);
            for (auto & [k, v] : t.parts.items()) parts[k].push_back(v.get<double>());
            if (t.speech.first_speech_ms >= 0) {
                sp["lead_ms"].push_back(t.speech.lead_ms);
                sp["first_speech_ms"].push_back(t.speech.first_speech_ms);
                sp["speech_ready_ms"].push_back(t.speech.speech_ready_ms);
            }
            stall = std::max(stall, t.speech.stall_ms);
            last  = &t;
            T += t.ms;
            A += t.audio_s;
            audio = t.audio_s;
        }
        json e = {
            {"s", s + 1},
            {"chars", text[s].size()},
            {"audio_s", std::round(audio * 1000) / 1000},
            {"first_ms", r2(takes[s].ms)},
            {"median_ms", r2(median(ms))},
            {"ms", ms},
            {"same_audio", shas.size() <= 1},
        };
        if (!shas.empty()) e["sha"] = *shas.begin();
        if (!parts.empty()) {
            json m = json::object();
            for (auto & [k, v] : parts) {
                m[k] = r2(median(v));
                part_sum[k] += median(v);
            }
            e["ttfa_parts_ms"] = m;
        }
        if (!tt.empty()) {
            e["ttfa_ms"]       = r2(median(tt));
            e["first_ttfa_ms"] = r2(takes[s].ttfa_ms);
            ttfa_sum += median(tt);
            ++ttfa_n;
        }
        for (auto & [k, v] : sp) {
            e[k] = r2(median(v));
            speech[k].push_back(median(v));
        }
        if (last) {  // the last pass's first chunks, as [arrival ms, samples]: enough to check the numbers above
            json c = json::array();
            for (size_t i = 0; i < last->chunks.size() && i < 8; ++i) c.push_back({r2(last->chunks[i].ms), last->chunks[i].n});
            e["chunks"] = c;
        }
        out.push_back(e);
    }
    row["sentences"]     = out;
    row["timed_audio_s"] = r2(A);
    row["timed_ms"]      = r2(T);
    row["rtf"]           = A > 0 ? json(r5(T / 1000 / A)) : json(nullptr);
    row["x_realtime"]    = (A > 0 && T > 0) ? json(r2(A * 1000 / T)) : json(nullptr);
    if (ttfa_n) row["ttfa_ms"] = r2(ttfa_sum / ttfa_n);
    for (auto & [k, v] : speech) {  // only where every sentence has it: a mean over fewer isn't comparable
        double t = 0;
        for (const double x : v) t += x;
        if ((int) v.size() == ns) row[k] = r2(t / ns);
    }
    row["stall_ms"] = r2(stall);  // the worst synthesis
    if (!part_sum.empty()) {
        json m = json::object();
        for (auto & [k, v] : part_sum) m[k] = r2(v / ns);
        row["ttfa_parts_ms"] = m;  // the sentences' medians, averaged
    }
    if (cpu >= 0 && T > 0) row["cpu_per_wall"] = r2(cpu / T);
    row["peak_mb"] = r2(peak_mb());
    if (!errors.empty()) row["errors"] = errors;
    row["status"] = bad ? "failed: " + std::to_string(bad) + " of " + std::to_string(passes * ns) + " syntheses" : "ok";
}

// ---- every engine's callback ----------------------------------------------------------------------------------------

// What an engine's callback does is the same for all of them: note the time, keep the samples. The hash and the
// first-speech rule run after the call, off the clock.
struct Sink {
    double                       t0 = 0;
    std::vector<float>           pcm;
    std::vector<ttsbench::Chunk> chunks;

    void add(const float * p, size_t n) {
        if (!n) return;
        chunks.push_back({now_ms() - t0, n});
        pcm.insert(pcm.end(), p, p + n);
    }
    void fill(Take & t, int sample_rate) const {
        Sha256 h;
        h.update(pcm.data(), pcm.size() * sizeof(float));
        t.sha     = h.hex16();
        t.audio_s = (double) pcm.size() / sample_rate;
        t.ttfa_ms = chunks.empty() ? -1 : chunks[0].ms;  // our clock, from the call to the first callback
        t.chunks  = chunks;
        t.speech  = ttsbench::first_speech(pcm.data(), pcm.size(), chunks, sample_rate);
    }
};

// ---- NeuTTS: its public C API -------------------------------------------------------------------------------------

static int neutts_pcm(const float * pcm, size_t n, void * user) {
    ((Sink *) user)->add(pcm, n);
    return 1;
}

static std::string trim(std::string t) {
    const size_t a = t.find_first_not_of(" \t\r\n"), b = t.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? "" : t.substr(a, b - a + 1);
}

static void run_neutts(json & row, const std::vector<std::string> & text, int runs) {
    const std::string d = g_data + "/neutts", backbone = arg("--backbone", "neutts-backbone-q8_0.gguf");
    const std::string decoder = arg("--decoder", "neutts-decoder-q8_0.gguf"), voice = arg("--voice", "amelia");
    const int         threads = atoi(arg("--threads", "0").c_str());
    const uint64_t    seed    = strtoull(arg("--seed", "0").c_str(), nullptr, 10);
    const std::string bb = d + "/models/" + backbone, dc = d + "/models/" + decoder, front = d + "/neutts-data";
    row["model"]  = {{"backbone", backbone}, {"decoder", decoder}, {"backbone_mb", file_mb(bb)}, {"decoder_mb", file_mb(dc)},
                     {"engine_version", neutts_version()}};
    row["config"] = {{"threads", threads}, {"stream", true}, {"voice", voice}, {"seed", seed}};

    neutts_options o = neutts_options_default();
    o.n_threads      = threads;
    o.data_dir       = front.c_str();  // the text front-end's data, from the library's build (neutts-data/)
    neutts_model * m = nullptr;
    neutts_voice * v = nullptr;
    const double   t0 = now_ms();
    if (neutts_model_open(bb.c_str(), dc.c_str(), &o, &m) != NEUTTS_OK) {
        row["status"] = std::string("failed: load: ") + neutts_last_error();
        return;
    }
    const std::string transcript = trim(read_file(d + "/voice/" + voice + ".txt"));
    if (neutts_voice_open(m, (d + "/voice/" + voice + ".mtv").c_str(), transcript.c_str(), lang().c_str(), &v) != NEUTTS_OK) {
        row["status"] = std::string("failed: voice: ") + neutts_last_error();
        neutts_model_close(m);
        return;
    }
    row["load"] = {{"ms", r2(now_ms() - t0)}, {"peak_mb", r2(peak_mb())}};

    const int         ns = (int) text.size(), passes = runs + 1;
    std::vector<Take> takes((size_t) passes * ns);
    std::set<std::string> computes;
    double            cpu0 = 0;
    for (int p = 0; p < passes; ++p) {
        if (p == 1) cpu0 = cpu_ms();
        for (int s = 0; s < ns; ++s) {
            Take &         t  = takes[p * ns + s];
            Sink           k;
            neutts_audio * au = nullptr;
            k.t0              = now_ms();
            const neutts_status st = neutts_synthesize_stream(m, v, text[s].c_str(), lang().c_str(), seed, neutts_pcm, &k, &au);
            t.ms              = now_ms() - k.t0;
            if (st != NEUTTS_OK || !au) {
                t.error = std::string("neutts: ") + neutts_last_error();
                if (au) neutts_audio_free(au);
                continue;
            }
            size_t n = 0;
            neutts_audio_samples(au, &n);
            const neutts_compute c = neutts_audio_compute(au);
            computes.insert(c == NEUTTS_COMPUTE_NEURAL_ENGINE ? "neural_engine" : "cpu");
            neutts_audio_free(au);
            if (n != k.pcm.size()) {
                t.error = "the streamed samples aren't the result's";
                continue;
            }
            k.fill(t, NEUTTS_SAMPLE_RATE);
        }
    }
    const double cpu = cpu_ms() - cpu0;
    row["config"]["compute"] = std::vector<std::string>(computes.begin(), computes.end());
    summarize(row, text, takes, passes, cpu);

    // The text front-end alone: neutts_normalise, the step each request runs before the model, already inside the
    // times above. Measured after them, so it can't change them: each sentence 20 times, the median.
    std::vector<double> each;
    for (int s = 0; s < ns; ++s) {
        std::vector<double> v;
        for (int i = 0; i < 20; ++i) {
            char *       out = nullptr;
            const double t0  = now_ms();
            const neutts_status st = neutts_normalise(m, text[s].c_str(), lang().c_str(), &out);
            v.push_back(now_ms() - t0);
            neutts_string_free(out);
            if (st != NEUTTS_OK) break;
        }
        each.push_back(r2(median(v)));
    }
    double sum = 0;
    for (double x : each) sum += x;
    row["text_ms"]      = r2(sum / (double) each.size());
    row["text_ms_each"] = each;
    neutts_voice_close(v);
    neutts_model_close(m);
}

// ---- Phonon: Gradium's C API, CPU ---------------------------------------------------------------------------------

#ifndef TTSBENCH_NO_PHONON
static bool phonon_pcm(const float * pcm, size_t n, void * user) {
    ((Sink *) user)->add(pcm, n);
    return true;
}

static void run_phonon(json & row, const std::vector<std::string> & text, int runs) {
    const std::string model   = arg("--model", "phonon-31m-en");
    const int         threads = atoi(arg("--threads", "0").c_str());
    const std::string voice   = arg("--voice", "");
    const uint64_t    seed    = strtoull(arg("--seed", "0").c_str(), nullptr, 10);
    const std::string dir     = g_data + "/phonon/" + model;
    if (threads > 0) setenv("RAYON_NUM_THREADS", std::to_string(threads).c_str(), 1);
    row["model"]  = {{"name", model}, {"sdk", "ptts_ffi 0.9.0 (C API, CPU), built from Gradium's source (cdb528c)"}};
    row["config"] = {{"unit", "cpu"}, {"threads", threads}, {"stream", true}, {"seed", seed}};

    const double t0 = now_ms();
    PttsHandle * h  = ptts_new(dir.c_str(), PTTS_UNIT_CPU, lang().c_str());
    if (!h) {
        const char * e = ptts_last_error(nullptr);
        row["status"]  = std::string("failed: load: ") + (e ? e : "?");
        return;
    }
    const double load_ms = now_ms() - t0;
    const char * vs      = ptts_voices(h);
    std::string  v       = !voice.empty() ? voice : (vs && *vs ? std::string(vs) : std::string());
    if (!v.empty() && !ptts_set_voice(h, v.c_str())) {
        row["status"] = "failed: voice " + v;
        ptts_free(h);
        return;
    }
    row["load"]            = {{"ms", r2(load_ms)}, {"peak_mb", r2(peak_mb())}};
    row["config"]["voice"] = v;

    const int         ns = (int) text.size(), passes = runs + 1;
    std::vector<Take> takes((size_t) passes * ns);
    double            cpu0 = 0;
    for (int p = 0; p < passes; ++p) {
        if (p == 1) cpu0 = cpu_ms();
        for (int s = 0; s < ns; ++s) {
            Take &     t = takes[p * ns + s];
            Sink       k;
            PttsResult r = {0, 0, 0, 0};
            // Seeded before every call, so every pass speaks the same audio: seeded once, the CPU engine's sampler
            // carries on between calls (the Galaxy A25 gave different audio each pass); the iPhone's Core ML engine
            // gave the same audio every pass either way.
            ptts_set_seed(h, seed);
            k.t0          = now_ms();
            const bool ok = ptts_speak(h, text[s].c_str(), phonon_pcm, &k, &r);
            t.ms          = now_ms() - k.t0;
            if (!ok) {
                const char * e = ptts_last_error(h);
                t.error        = e ? e : "?";
                continue;
            }
            k.fill(t, 24000);
            t.parts = {{"sdk_ttfa", r.ttfa_ms}, {"sdk_total", r.total_ms}};  // the SDK's own clock, beside ours
        }
    }
    const double cpu = cpu_ms() - cpu0;
    summarize(row, text, takes, passes, cpu);
    ptts_free(h);
}
#else
static void run_phonon(json & row, const std::vector<std::string> &, int) { row["status"] = "failed: built without Phonon"; }
#endif

// ---- Kokoro: sherpa-onnx ------------------------------------------------------------------------------------------

static int32_t kokoro_pcm(const float * pcm, int32_t n, float progress, void * user) {
    (void) progress;
    ((Sink *) user)->add(pcm, n > 0 ? (size_t) n : 0);
    return 1;
}

static void run_kokoro(json & row, const std::vector<std::string> & text, int runs) {
    const std::string which   = arg("--model", "int8");
    const int         threads = atoi(arg("--threads", "2").c_str());
    const int         sid     = atoi(arg("--sid", "3").c_str());
    const std::string d       = g_data + "/kokoro";
    const std::string file    = which == "fp32" ? "model.onnx" : "model.int8.onnx";
    const std::string model = d + "/" + file, voices = d + "/voices.bin", tokens = d + "/tokens.txt";
    const std::string lexicon = d + "/lexicon-us-en.txt," + d + "/lexicon-extra.txt";
    row["model"]  = {{"name", "kokoro-82m-v1.0-" + which}, {"file", file}, {"file_mb", file_mb(model)},
                     {"runtime", "sherpa-onnx 2.0.3 (its Android release), ONNX Runtime (CPU)"}};
    row["config"] = {{"threads", threads}, {"sid", sid}, {"voice", sid == 3 ? "af_heart" : ""}, {"stream", false}};

    SherpaOnnxOfflineTtsConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.model.kokoro.model        = model.c_str();
    cfg.model.kokoro.voices       = voices.c_str();
    cfg.model.kokoro.tokens       = tokens.c_str();
    cfg.model.kokoro.lexicon      = lexicon.c_str();
    cfg.model.kokoro.length_scale = 1.0f;
    cfg.model.num_threads         = threads;
    cfg.model.provider            = "cpu";
    cfg.max_num_sentences         = 1;
    const double                     t0  = now_ms();
    const SherpaOnnxOfflineTts *     tts = SherpaOnnxCreateOfflineTts(&cfg);
    if (!tts) {
        row["status"] = "failed: SherpaOnnxCreateOfflineTts";
        return;
    }
    row["load"] = {{"ms", r2(now_ms() - t0)}, {"peak_mb", r2(peak_mb())}};

    SherpaOnnxGenerationConfig g;
    memset(&g, 0, sizeof g);
    g.sid           = sid;
    g.speed         = 1.0f;
    g.silence_scale = 0.2f;
    const int         ns = (int) text.size(), passes = runs + 1;
    std::vector<Take> takes((size_t) passes * ns);
    double            cpu0 = 0;
    for (int p = 0; p < passes; ++p) {
        if (p == 1) cpu0 = cpu_ms();
        for (int s = 0; s < ns; ++s) {
            Take & t = takes[p * ns + s];
            Sink   k;
            k.t0                                = now_ms();
            const SherpaOnnxGeneratedAudio * au = SherpaOnnxOfflineTtsGenerateWithConfig(tts, text[s].c_str(), &g, kokoro_pcm, &k);
            t.ms                                = now_ms() - k.t0;
            if (!au || au->n <= 0) {
                t.error = "no audio";
                if (au) SherpaOnnxDestroyOfflineTtsGeneratedAudio(au);
                continue;
            }
            if (k.pcm.size() != (size_t) au->n) {
                t.error = "the callback's samples aren't the result's";
                SherpaOnnxDestroyOfflineTtsGeneratedAudio(au);
                continue;
            }
            k.fill(t, au->sample_rate);  // one sentence per call: its whole audio comes in one piece
            SherpaOnnxDestroyOfflineTtsGeneratedAudio(au);
        }
    }
    const double cpu = cpu_ms() - cpu0;
    summarize(row, text, takes, passes, cpu);
    SherpaOnnxDestroyOfflineTts(tts);
}

// ---- the case ----------------------------------------------------------------------------------------------------

int main(int argc, char ** argv) {
    g_args.assign(argv, argv + argc);
    char cwd[4096] = ".";
    if (!getcwd(cwd, sizeof cwd)) strcpy(cwd, ".");
    g_data = getenv("TTSBENCH_DATA") ? getenv("TTSBENCH_DATA") : cwd;

    std::vector<std::string> envs;   // --env NAME=VALUE (any number): set before the engine starts
    for (size_t i = 1; i + 1 < g_args.size(); ++i) {
        if (g_args[i] != "--env") continue;
        const std::string & kv = g_args[i + 1];
        const size_t        eq = kv.find('=');
        if (eq != std::string::npos && eq > 0) setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
        envs.push_back(kv);
    }
    const std::string              engine = arg("--engine", "");
    const std::string              label  = arg("--label", engine);
    const int                      runs   = std::max(1, atoi(arg("--runs", "3").c_str()));
    const std::vector<std::string> text   = sentences();
    if (text.empty()) {
        fprintf(stderr, "no sentences for --lang %s\n", lang().c_str());
        return 2;
    }
    json row = {
        {"schema", "ttsbench/2"},
        {"run_id", getenv("TTSBENCH_TOKEN") ? getenv("TTSBENCH_TOKEN") : "-"},
        {"case", label},
        {"engine", engine},
        {"lang", lang()},
        {"runs", runs},
        {"n_sentences", text.size()},
        {"device", device_info()},
        {"memory_metric", "rss_hwm"},
        {"build", std::string("neutts ") + neutts_version()},
        {"env", envs},
        {"args", std::vector<std::string>(g_args.begin() + 1, g_args.end())},
    };
    if (engine == "neutts") run_neutts(row, text, runs);
    else if (engine == "phonon") run_phonon(row, text, runs);
    else if (engine == "kokoro") run_kokoro(row, text, runs);
    else row["status"] = "failed: unknown --engine " + engine;
    printf("TTSBENCH_ROW_JSON %s\n", row.dump().c_str());
    fflush(stdout);
    return 0;
}
