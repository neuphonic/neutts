// TTSBench: the device benchmark's iPhone app (../../README.md): NeuTTS, Phonon and Kokoro in one app, so every engine
// runs on the same phone.
//
// One launch runs one case: one engine with one model and setting, over the same sentences (ttsbench-data/
// sentences.txt), one warm-up pass, then --runs timed passes, back to back.
//
//   --engine neutts   --backbone FILE --decoder FILE [--threads N] [--neural-engine at_open|off|background] [--voice NAME]
//       NeuTTS through its public C API (neutts.h, NeuTTS.xcframework as runtime/scripts/build_apple.sh builds it), as
//       an app calls it: text in, streamed audio out, the text front-end included. --threads 0 (the default): the
//       library's own choice. --neural-engine at_open (the default here): the Neural Engine's models load before the
//       first pass, so the timed passes don't catch them loading; the row says what made the audio (config.compute).
//   --engine phonon   --model NAME --unit ane|cpu [--voice NAME]
//       Gradium's Phonon through its own SDK (PhononCore, ptts.h): a Core ML bundle. It always streams; its time to
//       first audio leaves out the voice's preparation (done at load). No thread setting on Apple.
//   --engine kokoro   --model int8|fp32 --threads N [--sid N]
//       Kokoro-82M v1.0 through sherpa-onnx's C API (ONNX Runtime, CPU). English goes through its lexicon
//       (lexicon-us-en.txt, plus lexicon-extra.txt for words it lacks: sherpa-onnx skips unknown words). No streaming:
//       its first audio is the whole sentence. --sid 3 (the default) is af_heart.
//   Every engine: --label NAME  --runs N (3)  --seed N (0)  --lang xx (en)  --env NAME=VALUE (repeatable: set in the
//       environment before the engine starts; the row lists them)
//
// Every engine's audio goes through one callback (Sink): it notes the time and keeps the samples. The hash and the
// first-speech rule (../../first_speech.h) run after the call, off the clock.
//
// The case's row (schema ttsbench/2) is printed after "TTSBENCH_ROW_JSON " and logged in numbered pieces,
// "TTSBENCH_ROW <run> <label> <i>/<n> <piece>|", which ../../collect.py puts back together from any log. With
// TTSBENCH_HOLD=1 (set by the XCUITest runner, ../TTSBenchUITests) the app then shows the row in the element
// "ttsbench.result" and waits to be terminated; otherwise it exits.
#import <CommonCrypto/CommonDigest.h>
#import <UIKit/UIKit.h>

#include <fcntl.h>
#include <mach/mach.h>
#include <stdio.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include <vector>

#include <NeuTTS/neutts.h>
extern "C" {
#include "ptts.h"  // no extern "C" of its own
}
#include "sherpa-onnx/c-api/c-api.h"
#include "../../first_speech.h"

// ---- shared -----------------------------------------------------------------------------------------------------

static double now_ms(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }

static double cpu_ms(void) {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return (u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1e3 + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e3;
}

static void memory_mb(double * cur, double * peak) {
    task_vm_info_data_t    vi;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &vi, &n) == KERN_SUCCESS) {
        *cur  = vi.phys_footprint / 1048576.0;
        *peak = vi.ledger_phys_footprint_peak / 1048576.0;
    } else {
        *cur = *peak = -1;
    }
}

static int sysctl_int(const char * name) {
    int    v = -1;
    size_t n = sizeof v;
    return sysctlbyname(name, &v, &n, NULL, 0) == 0 ? v : -1;
}

static NSString * thermal(void) {
    switch (NSProcessInfo.processInfo.thermalState) {
        case NSProcessInfoThermalStateNominal: return @"nominal";
        case NSProcessInfoThermalStateFair: return @"fair";
        case NSProcessInfoThermalStateSerious: return @"serious";
        case NSProcessInfoThermalStateCritical: return @"critical";
    }
    return @"unknown";
}

static NSNumber * r2(double v) { return @(round(v * 100) / 100); }
static NSNumber * r5(double v) { return @(round(v * 1e5) / 1e5); }

static NSString * json(id obj) {
    NSData * d = [NSJSONSerialization dataWithJSONObject:obj options:NSJSONWritingSortedKeys error:nil];
    return d ? [[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding] : @"{}";
}

static NSString * hex16(const unsigned char * h) {
    NSMutableString * s = [NSMutableString string];
    for (int i = 0; i < 8; ++i) [s appendFormat:@"%02x", h[i]];
    return s;
}

static NSString * arg(NSArray<NSString *> * a, NSString * name, NSString * dflt) {
    NSUInteger i = [a indexOfObject:name];
    return (i != NSNotFound && i + 1 < a.count) ? a[i + 1] : dflt;
}

static NSString * data_dir(void) {
    return [NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:@"ttsbench-data"];
}

static NSString * work_dir(NSString * sub) {  // writable: the app's Caches
    NSString * caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
    NSString * d      = [[caches stringByAppendingPathComponent:@"ttsbench"] stringByAppendingPathComponent:sub];
    [NSFileManager.defaultManager createDirectoryAtPath:d withIntermediateDirectories:YES attributes:nil error:nil];
    return d;
}

// --lang xx: the language of the text, for NeuTTS and Phonon; its sentences are ttsbench-data/sentences-xx.txt (en:
// sentences.txt)
static NSArray<NSString *> * sentences(NSString * lang) {
    NSString * f = [lang isEqualToString:@"en"] ? @"sentences.txt" : [NSString stringWithFormat:@"sentences-%@.txt", lang];
    NSString * t = [NSString stringWithContentsOfFile:[data_dir() stringByAppendingPathComponent:f]
                                             encoding:NSUTF8StringEncoding
                                                error:nil];
    NSMutableArray * s = [NSMutableArray array];
    for (NSString * l in [t componentsSeparatedByString:@"\n"]) {
        NSString * x = [l stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        if (x.length) [s addObject:x];
    }
    if (s.count || ![lang isEqualToString:@"en"]) return s;
    return @[
        @"Get the trust fund to the bank early.",
        @"The stained glass offered a hypnotic atmosphere.",
        @"When it comes to the crunch, our company will become insolvent.",
        @"I thought about the difficulties in translation that might arise.",
        @"History teaches us that humans do not learn from history.",
    ];
}

static NSMutableDictionary * device_info(void) {
    char   machine[64] = "";
    size_t n           = sizeof machine;
    sysctlbyname("hw.machine", machine, &n, NULL, 0);
    return [@{
        @"platform" : @"ios",
        @"machine" : @(machine),
        @"os" : UIDevice.currentDevice.systemVersion,
        @"cores" : @(NSProcessInfo.processInfo.activeProcessorCount),
        @"perf_cores" : @(sysctl_int("hw.perflevel0.physicalcpu")),
        @"eff_cores" : @(sysctl_int("hw.perflevel1.physicalcpu")),
        @"low_power" : @(NSProcessInfo.processInfo.lowPowerModeEnabled),
        @"thermal_start" : thermal(),
    } mutableCopy];
}

// One synthesis: its wall time, its audio, its time to first audio (< 0: none) and that time's parts as the engine
// reports them (ours: prefill, word, steps, decode; Phonon: its own clock), its audio's hash, or an error.
struct Take {
    double         ms = 0, audio_s = 0, ttfa_ms = -1;
    NSDictionary * parts = nil;
    NSString *     sha = nil;
    NSString *     error = nil;
    std::vector<ttsbench::Chunk> chunks;  // each chunk's arrival and samples
    ttsbench::Speech             speech;  // first_speech.h, the same for every engine
};

static double median(NSArray<NSNumber *> * v) {
    if (!v.count) return -1;
    NSArray * s = [v sortedArrayUsingSelector:@selector(compare:)];
    return s.count % 2 ? [s[s.count / 2] doubleValue] : ([s[s.count / 2 - 1] doubleValue] + [s[s.count / 2] doubleValue]) / 2;
}

// The row's per-sentence entries and totals from takes[pass][sentence] (pass 0: the warm-up).
static void summarize(NSMutableDictionary * row, NSArray<NSString *> * text, std::vector<Take> & takes, int passes, double cpu) {
    const int        ns  = (int) text.count;
    NSMutableArray * out = [NSMutableArray array];
    double           T = 0, A = 0, ttfa_sum = 0;
    int              ttfa_n = 0, bad = 0;
    NSMutableArray * errors = [NSMutableArray array];
    NSMutableDictionary<NSString *, NSNumber *> * part_sum = [NSMutableDictionary dictionary];
    NSMutableDictionary<NSString *, NSMutableArray *> * speech = [NSMutableDictionary dictionary];  // each sentence's median
    double           stall = 0;
    for (int s = 0; s < ns; ++s) {
        NSMutableArray * ms = [NSMutableArray array], * tt = [NSMutableArray array];
        NSMutableSet *   shas = [NSMutableSet set];
        NSMutableDictionary<NSString *, NSMutableArray *> * parts = [NSMutableDictionary dictionary];
        NSMutableDictionary<NSString *, NSMutableArray *> * sp = [NSMutableDictionary dictionary];
        Take *           last  = nullptr;
        double           audio = -1;
        for (int p = 0; p < passes; ++p) {
            Take * t = &takes[p * ns + s];
            if (t->error) {
                [errors addObject:[NSString stringWithFormat:@"pass %d s%d: %@", p, s + 1, t->error]];
                ++bad;
                continue;
            }
            if (t->sha) [shas addObject:t->sha];
            if (p == 0) continue;  // the warm-up: reported, not counted
            [ms addObject:@(t->ms)];
            if (t->ttfa_ms >= 0) [tt addObject:@(t->ttfa_ms)];
            for (NSString * k in t->parts) {
                if (!parts[k]) parts[k] = [NSMutableArray array];
                [parts[k] addObject:t->parts[k]];
            }
            if (t->speech.first_speech_ms >= 0) {
                NSDictionary * v = @{@"lead_ms" : @(t->speech.lead_ms), @"first_speech_ms" : @(t->speech.first_speech_ms),
                                     @"speech_ready_ms" : @(t->speech.speech_ready_ms)};
                for (NSString * k in v) {
                    if (!sp[k]) sp[k] = [NSMutableArray array];
                    [sp[k] addObject:v[k]];
                }
            }
            stall = std::max(stall, t->speech.stall_ms);
            last  = t;
            T += t->ms;
            A += t->audio_s;
            audio = t->audio_s;
        }
        NSMutableDictionary * e = [@{
            @"s" : @(s + 1),
            @"chars" : @(text[s].length),
            @"audio_s" : @(round(audio * 1000) / 1000),
            @"first_ms" : r2(takes[s].ms),
            @"median_ms" : r2(median(ms)),
            @"ms" : ms,
            @"same_audio" : @(shas.count <= 1),
        } mutableCopy];
        if (shas.count) e[@"sha"] = [[shas allObjects] firstObject];
        if (parts.count) {
            NSMutableDictionary * m = [NSMutableDictionary dictionary];
            for (NSString * k in parts) {
                m[k] = r2(median(parts[k]));
                part_sum[k] = @([part_sum[k] doubleValue] + median(parts[k]));
            }
            e[@"ttfa_parts_ms"] = m;
        }
        if (tt.count) {
            e[@"ttfa_ms"]       = r2(median(tt));
            e[@"first_ttfa_ms"] = r2(takes[s].ttfa_ms);
            ttfa_sum += median(tt);
            ++ttfa_n;
        }
        for (NSString * k in sp) {
            e[k] = r2(median(sp[k]));
            if (!speech[k]) speech[k] = [NSMutableArray array];
            [speech[k] addObject:@(median(sp[k]))];
        }
        if (last) {  // the last pass's first chunks, as [arrival ms, samples]: enough to check the numbers above
            NSMutableArray * c = [NSMutableArray array];
            for (size_t i = 0; i < last->chunks.size() && i < 8; ++i) [c addObject:@[ r2(last->chunks[i].ms), @(last->chunks[i].n) ]];
            e[@"chunks"] = c;
        }
        [out addObject:e];
    }
    double cur, peak;
    memory_mb(&cur, &peak);
    row[@"sentences"] = out;
    row[@"timed_audio_s"] = r2(A);
    row[@"timed_ms"]      = r2(T);
    row[@"rtf"]           = A > 0 ? r5(T / 1000 / A) : [NSNull null];
    row[@"x_realtime"]    = (A > 0 && T > 0) ? r2(A * 1000 / T) : [NSNull null];
    if (ttfa_n) row[@"ttfa_ms"] = r2(ttfa_sum / ttfa_n);
    for (NSString * k in speech)  // only where every sentence has it: a mean over fewer isn't comparable
        if ((int) speech[k].count == ns) row[k] = r2([[speech[k] valueForKeyPath:@"@avg.self"] doubleValue]);
    row[@"stall_ms"] = r2(stall);  // the worst synthesis
    if (part_sum.count) {
        NSMutableDictionary * m = [NSMutableDictionary dictionary];
        for (NSString * k in part_sum) m[k] = r2([part_sum[k] doubleValue] / ns);
        row[@"ttfa_parts_ms"] = m;  // the sentences' medians, averaged
    }
    if (cpu >= 0 && T > 0) row[@"cpu_per_wall"] = r2(cpu / T);
    row[@"peak_mb"] = r2(peak);
    if (errors.count) row[@"errors"] = errors;
    row[@"status"] = bad ? [NSString stringWithFormat:@"failed: %d of %d syntheses", bad, passes * ns] : @"ok";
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
    void fill(Take * t, int sample_rate) const {
        unsigned char d[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(pcm.data(), (CC_LONG) (pcm.size() * sizeof(float)), d);
        t->sha     = hex16(d);
        t->audio_s = (double) pcm.size() / sample_rate;
        t->ttfa_ms = chunks.empty() ? -1 : chunks[0].ms;  // our clock, from the call to the first callback
        t->chunks  = chunks;
        t->speech  = ttsbench::first_speech(pcm.data(), pcm.size(), chunks, sample_rate);
    }
};

// ---- NeuTTS: its public C API -------------------------------------------------------------------------------------

static int neutts_pcm(const float * pcm, size_t n, void * user) {
    ((Sink *) user)->add(pcm, n);
    return 1;
}

static void run_neutts(NSArray<NSString *> * a, NSMutableDictionary * row, NSArray<NSString *> * text, int runs) {
    NSString *     d        = [data_dir() stringByAppendingPathComponent:@"neutts"];
    NSString *     backbone = arg(a, @"--backbone", @"neutts-backbone-q8_0.gguf");
    NSString *     decoder  = arg(a, @"--decoder", @"neutts-decoder-q8_0.gguf");
    NSString *     voice    = arg(a, @"--voice", @"amelia");
    NSString *     ne       = arg(a, @"--neural-engine", @"at_open");
    NSString *     lang     = arg(a, @"--lang", @"en");
    const int      threads  = arg(a, @"--threads", @"0").intValue;
    const uint64_t seed     = (uint64_t) arg(a, @"--seed", @"0").longLongValue;
    NSString *     bb = [[d stringByAppendingPathComponent:@"models"] stringByAppendingPathComponent:backbone];
    NSString *     dc = [[d stringByAppendingPathComponent:@"models"] stringByAppendingPathComponent:decoder];
    NSString *     vm = [[d stringByAppendingPathComponent:@"voice"] stringByAppendingPathComponent:[voice stringByAppendingString:@".mtv"]];
    NSString *     vt = [[d stringByAppendingPathComponent:@"voice"] stringByAppendingPathComponent:[voice stringByAppendingString:@".txt"]];
    // The text front-end's data comes inside the framework (build_apple.sh)
    NSString * front = [[NSBundle bundleWithIdentifier:@"com.neuphonic.NeuTTS"] pathForResource:@"neutts-data" ofType:nil];
    row[@"model"]  = @{@"backbone" : backbone, @"decoder" : decoder, @"engine_version" : @(neutts_version())};
    row[@"config"] = [@{@"threads" : @(threads), @"neural_engine" : ne, @"stream" : @YES, @"voice" : voice, @"seed" : @(seed)} mutableCopy];

    neutts_options o = neutts_options_default();
    o.n_threads      = threads;
    o.data_dir       = front.fileSystemRepresentation;
    o.neural_engine  = [ne isEqualToString:@"off"]          ? NEUTTS_NEURAL_ENGINE_OFF
                       : [ne isEqualToString:@"background"] ? NEUTTS_NEURAL_ENGINE_BACKGROUND
                                                            : NEUTTS_NEURAL_ENGINE_AT_OPEN;
    neutts_model * m  = NULL;
    neutts_voice * v  = NULL;
    const double   t0 = now_ms();
    if (neutts_model_open(bb.fileSystemRepresentation, dc.fileSystemRepresentation, &o, &m) != NEUTTS_OK) {
        row[@"status"] = [NSString stringWithFormat:@"failed: load: %s", neutts_last_error()];
        return;
    }
    NSString * transcript = [[NSString stringWithContentsOfFile:vt encoding:NSUTF8StringEncoding error:nil]
        stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    if (neutts_voice_open(m, vm.fileSystemRepresentation, transcript.UTF8String ?: "", lang.UTF8String, &v) != NEUTTS_OK) {
        row[@"status"] = [NSString stringWithFormat:@"failed: voice: %s", neutts_last_error()];
        neutts_model_close(m);
        return;
    }
    double cur = 0, peak = 0;
    memory_mb(&cur, &peak);
    row[@"load"] = @{@"ms" : r2(now_ms() - t0), @"peak_mb" : r2(peak)};

    const int         ns = (int) text.count, passes = runs + 1;
    std::vector<Take> takes((size_t) passes * ns);
    NSMutableSet *    computes = [NSMutableSet set];
    double            cpu0     = 0;
    for (int p = 0; p < passes; ++p) {
        if (p == 1) cpu0 = cpu_ms();
        for (int s = 0; s < ns; ++s) {
            Take *         t  = &takes[p * ns + s];
            Sink           k;
            neutts_audio * au = NULL;
            k.t0              = now_ms();
            const neutts_status st =
                neutts_synthesize_stream(m, v, text[s].UTF8String, lang.UTF8String, seed, neutts_pcm, &k, &au);
            t->ms = now_ms() - k.t0;
            if (st != NEUTTS_OK || !au) {
                t->error = [NSString stringWithFormat:@"neutts: %s", neutts_last_error()];
                if (au) neutts_audio_free(au);
                continue;
            }
            size_t n = 0;
            neutts_audio_samples(au, &n);
            [computes addObject:neutts_audio_compute(au) == NEUTTS_COMPUTE_NEURAL_ENGINE ? @"neural_engine" : @"cpu"];
            neutts_audio_free(au);
            if (n != k.pcm.size()) {
                t->error = @"the streamed samples aren't the result's";
                continue;
            }
            k.fill(t, NEUTTS_SAMPLE_RATE);
        }
    }
    const double cpu = cpu_ms() - cpu0;
    row[@"config"][@"compute"] = [computes.allObjects sortedArrayUsingSelector:@selector(compare:)];
    summarize(row, text, takes, passes, cpu);

    // The text front-end alone: neutts_normalise, the step each request runs before the model, already inside the
    // times above. Measured after them, so it can't change them: each sentence 20 times, the median.
    NSMutableArray<NSNumber *> * each = [NSMutableArray array];
    double                       sum  = 0;
    for (int s = 0; s < ns; ++s) {
        NSMutableArray<NSNumber *> * v = [NSMutableArray array];
        for (int i = 0; i < 20; ++i) {
            char *       out = NULL;
            const double t0  = now_ms();
            const neutts_status st = neutts_normalise(m, text[s].UTF8String, lang.UTF8String, &out);
            [v addObject:@(now_ms() - t0)];
            neutts_string_free(out);
            if (st != NEUTTS_OK) break;
        }
        const double med = median(v);
        sum += med;
        [each addObject:r2(med)];
    }
    row[@"text_ms"]      = r2(sum / ns);
    row[@"text_ms_each"] = each;
    neutts_voice_close(v);
    neutts_model_close(m);
}

// ---- Phonon: Gradium's SDK -----------------------------------------------------------------------------------------

static bool phonon_pcm(const float * pcm, size_t n, void * user) {
    ((Sink *) user)->add(pcm, n);
    return true;
}

static void run_phonon(NSArray<NSString *> * a, NSMutableDictionary * row, NSArray<NSString *> * text, int runs) {
    NSString *      model = arg(a, @"--model", @"phonon-31m-en");
    NSString *      unit  = arg(a, @"--unit", @"ane");
    NSString *      voice = arg(a, @"--voice", nil);
    const uint64_t  seed  = (uint64_t) arg(a, @"--seed", @"0").longLongValue;
    NSFileManager * fm    = NSFileManager.defaultManager;
    // Phonon compiles the bundle's Core ML models next to them on first load (once per install): give it a copy in
    // a writable folder. The copy is not timed; the first load after install includes the compile, as in an app.
    NSString * src = [[data_dir() stringByAppendingPathComponent:@"phonon"] stringByAppendingPathComponent:model];
    NSString * dir = [work_dir(@"phonon") stringByAppendingPathComponent:model];
    if (![fm fileExistsAtPath:dir] && ![fm copyItemAtPath:src toPath:dir error:nil]) {
        row[@"status"] = [@"failed: no bundle " stringByAppendingString:model];
        return;
    }
    BOOL compiled = NO;
    for (NSString * f in [fm contentsOfDirectoryAtPath:dir error:nil])
        if ([f hasSuffix:@".mlmodelc"]) compiled = YES;
    row[@"model"]  = @{@"name" : model, @"sdk" : @"PhononCore 0.9.0 (C API, Core ML)"};
    row[@"config"] = [@{@"unit" : unit, @"threads" : @"n/a (Core ML)", @"stream" : @YES, @"seed" : @(seed)} mutableCopy];

    const double t0 = now_ms();
    PttsHandle * h  = ptts_new(dir.fileSystemRepresentation, [unit isEqualToString:@"cpu"] ? PTTS_UNIT_CPU : PTTS_UNIT_ANE, arg(a, @"--lang", @"en").UTF8String);
    if (!h) {
        const char * e = ptts_last_error(NULL);
        row[@"status"] = [@"failed: load: " stringByAppendingString:@(e ? e : "?")];
        return;
    }
    const double load_ms = now_ms() - t0;
    const char * vs      = ptts_voices(h);
    NSString *   v       = voice ?: (vs && *vs ? @(vs) : @"");
    if (v.length && !ptts_set_voice(h, v.UTF8String)) {
        row[@"status"] = [@"failed: voice " stringByAppendingString:v];
        ptts_free(h);
        return;
    }
    ptts_set_seed(h, seed);
    double cur, peak;
    memory_mb(&cur, &peak);
    row[@"load"]              = @{@"ms" : r2(load_ms), @"peak_mb" : r2(peak), @"cold" : @(!compiled)};
    row[@"config"][@"voice"] = v;

    const int ns = (int) text.count, passes = runs + 1;
    std::vector<Take> takes((size_t) passes * ns);
    double    cpu0 = 0;
    for (int p = 0; p < passes; ++p) {
        if (p == 1) cpu0 = cpu_ms();
        for (int s = 0; s < ns; ++s) {
            Take *     t = &takes[p * ns + s];
            Sink       k;
            PttsResult r = {0, 0, 0, 0};
            k.t0          = now_ms();
            const bool ok = ptts_speak(h, text[s].UTF8String, phonon_pcm, &k, &r);
            t->ms         = now_ms() - k.t0;
            if (!ok) {
                const char * e = ptts_last_error(h);
                t->error       = @(e ? e : "?");
                continue;
            }
            k.fill(t, 24000);
            t->parts = @{@"sdk_ttfa" : @(r.ttfa_ms), @"sdk_total" : @(r.total_ms)};  // the SDK's own clock, beside ours
        }
    }
    const double cpu = cpu_ms() - cpu0;
    summarize(row, text, takes, passes, cpu);
    ptts_free(h);
}

// ---- Kokoro: sherpa-onnx ------------------------------------------------------------------------------------------

static int32_t kokoro_pcm(const float * pcm, int32_t n, float progress, void * user) {
    (void) progress;
    ((Sink *) user)->add(pcm, n > 0 ? (size_t) n : 0);
    return 1;
}

static void run_kokoro(NSArray<NSString *> * a, NSMutableDictionary * row, NSArray<NSString *> * text, int runs) {
    NSString * which   = arg(a, @"--model", @"int8");
    const int  threads = arg(a, @"--threads", @"2").intValue;
    const int  sid     = arg(a, @"--sid", @"3").intValue;
    NSString * d       = [data_dir() stringByAppendingPathComponent:@"kokoro"];
    NSString * file    = [which isEqualToString:@"fp32"] ? @"model.onnx" : @"model.int8.onnx";
    NSString * model   = [d stringByAppendingPathComponent:file];
    NSString * voices  = [d stringByAppendingPathComponent:@"voices.bin"];
    NSString * tokens  = [d stringByAppendingPathComponent:@"tokens.txt"];
    NSString * lexicon = [NSString stringWithFormat:@"%@,%@", [d stringByAppendingPathComponent:@"lexicon-us-en.txt"],
                                                    [d stringByAppendingPathComponent:@"lexicon-extra.txt"]];
    row[@"model"]  = @{
        @"name" : [@"kokoro-82m-v1.0-" stringByAppendingString:which],
        @"file" : file,
        @"file_mb" : r2([[NSFileManager.defaultManager attributesOfItemAtPath:model error:nil] fileSize] / 1048576.0),
        @"runtime" : @"sherpa-onnx 2.0.3, ONNX Runtime 1.28.2 (CPU)",
    };
    row[@"config"] = [@{@"threads" : @(threads), @"sid" : @(sid), @"voice" : sid == 3 ? @"af_heart" : @"", @"stream" : @NO} mutableCopy];

    SherpaOnnxOfflineTtsConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.model.kokoro.model   = model.UTF8String;
    cfg.model.kokoro.voices  = voices.UTF8String;
    cfg.model.kokoro.tokens  = tokens.UTF8String;
    cfg.model.kokoro.lexicon = lexicon.UTF8String;
    cfg.model.kokoro.length_scale = 1.0f;
    cfg.model.num_threads    = threads;
    cfg.model.provider       = "cpu";
    cfg.max_num_sentences    = 1;
    const double t0          = now_ms();
    const SherpaOnnxOfflineTts * tts = SherpaOnnxCreateOfflineTts(&cfg);
    if (!tts) {
        row[@"status"] = @"failed: SherpaOnnxCreateOfflineTts";
        return;
    }
    const double load_ms = now_ms() - t0;
    double       cur, peak;
    memory_mb(&cur, &peak);
    row[@"load"] = @{@"ms" : r2(load_ms), @"peak_mb" : r2(peak)};

    SherpaOnnxGenerationConfig g;
    memset(&g, 0, sizeof g);
    g.sid           = sid;
    g.speed         = 1.0f;
    g.silence_scale = 0.2f;
    const int ns = (int) text.count, passes = runs + 1;
    std::vector<Take> takes((size_t) passes * ns);
    double    cpu0 = 0;
    for (int p = 0; p < passes; ++p) {
        if (p == 1) cpu0 = cpu_ms();
        for (int s = 0; s < ns; ++s) {
            Take * t = &takes[p * ns + s];
            Sink   k;
            k.t0                                = now_ms();
            const SherpaOnnxGeneratedAudio * au = SherpaOnnxOfflineTtsGenerateWithConfig(tts, text[s].UTF8String, &g, kokoro_pcm, &k);
            t->ms                               = now_ms() - k.t0;
            if (!au || au->n <= 0) {
                t->error = @"no audio";
                if (au) SherpaOnnxDestroyOfflineTtsGeneratedAudio(au);
                continue;
            }
            if (k.pcm.size() != (size_t) au->n) {
                t->error = @"the callback's samples aren't the result's";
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

static NSString * run_case(NSArray<NSString *> * a, NSString * token) {
    NSString *            engine = arg(a, @"--engine", @"");
    NSString *            label  = arg(a, @"--label", engine);
    const int             runs   = MAX(1, arg(a, @"--runs", @"3").intValue);
    NSArray<NSString *> * text   = sentences(arg(a, @"--lang", @"en"));
    NSMutableDictionary * row    = [@{
        @"schema" : @"ttsbench/2",
        @"run_id" : token,
        @"case" : label,
        @"engine" : engine,
        @"lang" : arg(a, @"--lang", @"en"),
        @"runs" : @(runs),
        @"n_sentences" : @(text.count),
        @"device" : device_info(),
        @"args" : a.count > 1 ? [a subarrayWithRange:NSMakeRange(1, a.count - 1)] : @[],
    } mutableCopy];
    NSMutableArray<NSString *> * envs = [NSMutableArray array];
    for (NSUInteger i = 0; i + 1 < a.count; ++i) {
        if (![a[i] isEqualToString:@"--env"]) continue;
        NSString * kv = a[i + 1];
        const NSRange eq = [kv rangeOfString:@"="];
        if (eq.location == NSNotFound || eq.location == 0) continue;
        setenv([kv substringToIndex:eq.location].UTF8String, [kv substringFromIndex:eq.location + 1].UTF8String, 1);
        [envs addObject:kv];
    }
    if (envs.count) row[@"env"] = envs;
    if ([engine isEqualToString:@"neutts"]) run_neutts(a, row, text, runs);
    else if ([engine isEqualToString:@"phonon"]) run_phonon(a, row, text, runs);
    else if ([engine isEqualToString:@"kokoro"]) run_kokoro(a, row, text, runs);
    else row[@"status"] = [@"failed: unknown --engine " stringByAppendingString:engine];
    row[@"device"][@"thermal_end"] = thermal();
    return json(row);
}

// The row in 800-character pieces, one log line each, as ../../collect.py reads them.
static void log_row(NSString * token, NSString * label, NSString * row) {
    printf("TTSBENCH_ROW_JSON %s\n", row.UTF8String);
    fflush(stdout);  // before NSLog's lines, which go to stderr
    const NSUInteger piece = 800, n = (row.length + piece - 1) / piece;
    for (NSUInteger i = 0; i < n; ++i) {
        NSString * p = [row substringWithRange:NSMakeRange(i * piece, MIN(piece, row.length - i * piece))];
        NSString * l = [NSString stringWithFormat:@"TTSBENCH_ROW %@ %@ %lu/%lu %@|", token, label, (unsigned long) i + 1, (unsigned long) n, p];
        printf("%s\n", l.UTF8String);
        fflush(stdout);
        NSLog(@"%@", l);
    }
    fflush(stdout);
}

// While a case runs the screen stays on and black (a background app is throttled), as in NeuASRBench.
@interface BlackViewController : UIViewController
@end
@implementation BlackViewController
- (BOOL)prefersStatusBarHidden { return YES; }
- (BOOL)prefersHomeIndicatorAutoHidden { return YES; }
@end

// The UIScene life cycle: an app built with the iOS 27 SDK must have it to launch on iOS 27. The app delegate only
// names the scene delegate, which sets up the window and starts the case once its scene connects.
@interface SceneDelegate : UIResponder <UIWindowSceneDelegate>
@property (strong, nonatomic) UIWindow * window;
@end

@interface AppDelegate : UIResponder <UIApplicationDelegate>
@end

@implementation AppDelegate
- (BOOL)application:(UIApplication *)app didFinishLaunchingWithOptions:(NSDictionary *)opts {
    (void) app;
    (void) opts;
    return YES;
}
- (UISceneConfiguration *)application:(UIApplication *)app
    configurationForConnectingSceneSession:(UISceneSession *)session
                                   options:(UISceneConnectionOptions *)options {
    (void) app;
    (void) options;
    UISceneConfiguration * c = [[UISceneConfiguration alloc] initWithName:@"Default" sessionRole:session.role];
    c.delegateClass          = [SceneDelegate class];
    return c;
}
@end

@implementation SceneDelegate
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session
      options:(UISceneConnectionOptions *)options {
    (void) session;
    (void) options;
    if (![scene isKindOfClass:[UIWindowScene class]] || self.window) return;
    UIWindowScene *       ws      = (UIWindowScene *) scene;
    UIApplication *       app     = UIApplication.sharedApplication;
    UIScreen *            screen  = ws.screen;
    NSArray<NSString *> * args    = NSProcessInfo.processInfo.arguments;
    const BOOL            running = [args containsObject:@"--engine"];
    self.window                   = [[UIWindow alloc] initWithWindowScene:ws];
    UIViewController * vc         = running ? [BlackViewController new] : [UIViewController new];
    vc.view.backgroundColor       = running ? UIColor.blackColor : UIColor.systemBackgroundColor;
    if (!running) {
        UILabel * l      = [[UILabel alloc] initWithFrame:CGRectInset(vc.view.bounds, 20, 200)];
        l.numberOfLines  = 0;
        l.textAlignment  = NSTextAlignmentCenter;
        l.text           = @"TTSBench\nlaunch with --engine neutts|phonon|kokoro";
        [vc.view addSubview:l];
    }
    self.window.rootViewController = vc;
    [self.window makeKeyAndVisible];
    app.idleTimerDisabled = YES;
    if (!running) return;

    NSDictionary * env   = NSProcessInfo.processInfo.environment;
    const BOOL     hold  = [env[@"TTSBENCH_HOLD"] isEqualToString:@"1"];
    NSString *     token = env[@"TTSBENCH_TOKEN"] ?: @"-";
    NSString *     label = arg(args, @"--label", arg(args, @"--engine", @"-"));
    const CGFloat  brightness      = screen.brightness;
    screen.brightness              = 0.0;
    // Off the main thread at user-initiated QoS, as an app would synthesize.
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSString * row = run_case(args, token);
        log_row(token, label, row);
        dispatch_sync(dispatch_get_main_queue(), ^{
            screen.brightness = brightness;
            if (hold) {
                UILabel * l                 = [[UILabel alloc] initWithFrame:CGRectInset(vc.view.bounds, 20, 60)];
                l.numberOfLines             = 0;
                l.font                      = [UIFont monospacedSystemFontOfSize:8 weight:UIFontWeightRegular];
                l.textColor                 = UIColor.darkGrayColor;
                l.text                      = row;
                l.isAccessibilityElement    = YES;
                l.accessibilityIdentifier   = @"ttsbench.result";
                l.accessibilityLabel        = row;
                [vc.view addSubview:l];
            }
        });
        if (!hold) exit(0);
    });
}
@end

int main(int argc, char * argv[]) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([AppDelegate class]));
    }
}
