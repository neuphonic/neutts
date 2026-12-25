// telemetry.cpp - see telemetry.h.
#include "telemetry.h"

#include "ggml.h"
#include "gguf.h"
#include "neutts_mini.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#    include <CoreFoundation/CoreFoundation.h>
#    include <TargetConditionals.h>
#    include <sys/sysctl.h>
#elif defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    include <windows.h>
#else
#    include <sys/utsname.h>
#    include <unistd.h>
#    if defined(__ANDROID__)
#        include <sys/system_properties.h>
#    endif
#    if defined(__aarch64__)
#        include <sys/auxv.h>
#    endif
#endif

#ifdef NEUTTS_HAVE_CPU_TIERS
extern "C" int          neutts_cpu_tier_current(void);
extern "C" const char * neutts_cpu_tier_name(int tier);
#elif defined(NEUTTS_X86_KERNELS)
extern "C" int neurun_q8_0_x86_isa(void);  // ggml-cpu's neurun/q8_0_x86.cpp, cached at its first call
#endif
#if defined(__APPLE__)
extern "C" void nt_telemetry_platform_start(void);  // telemetry_apple.m
#endif

#ifndef NEUTTS_BUILD_KIND
#    define NEUTTS_BUILD_KIND "source"
#endif
#ifndef NEUTTS_COMMIT
#    define NEUTTS_COMMIT "unknown"
#endif

namespace {

constexpr int kFields = NEUTTS_TELEMETRY_FIELDS;

// The stock voices, by the first 16 hex digits of their files' SHA-256. Any other voice is "custom".
struct StockVoice {
    const char * hash;
    const char * name;
};
const StockVoice kStockVoices[] = {
    {"695b56bd17746bbe", "arthur"},
    {"1e4c43d6a50ba9e9", "nora"},
    {"df9b1f828d97fc0d", "javier"},
    {"cd31af6843e7782e", "valeria"},
    {"20858b7ca7064ee1", "elise"},
    {"3bb79714f5f401de", "luca"},
    {"fb2d3517ef2ab025", "ren"},
    {"9e86ff5e25ab0020", "sofia"},
    {"f28e145a4f805ae2", "lin"},
    {"340f5914012af322", "jun"},
    {"70269ae8443989c5", "amelia"},
    {"f6f6fb0b23b112ea", "oscar"},
    {"d786538fcb55b40f", "jonas"},
    {"c759faa7ace5abb9", "lucia"},
    {"40803ece455a4b12", "camille"},
    {"cc5b07399c4ed3b2", "wei"},
    {"c87c646086f37702", "lena"},
    {"64078d0931cd094d", "felix"},
    {"33d1f50b282d02a3", "carmen"},
    {"a7a21f1b701bf58f", "diego"},
    {"773a9f8a53bd5b15", "chloe"},
    {"695f293111e0cb25", "louis"},
    {"997a2f16a32c73a2", "giulia"},
    {"927665239022a9b0", "marco"},
    {"a36b4389780693d1", "haruka"},
    {"214093dcd5fb4c2a", "kenji"},
    {"1a80ca5b32a7c29d", "minji"},
    {"23be50ea64bec5ad", "junho"},
    {"03527b14499caf0c", "rafael"},
    {"560daf483fb51dee", "beatriz"},
    {"e590e90b33005488", "mei"},
    {"e1fb0ef28716c666", "hao"},
};

// Bucket edges. from: a value at or above edge i is in bucket i + 1. upto: a value above edge i is in bucket i + 1.
const double kFirstAudioMs[] = {10, 20, 50, 100, 250, 500};
const double kRtf[]          = {0.05, 0.1, 0.2, 0.5, 1};
const double kOpenMs[]       = {100, 250, 500, 1000};
const double kTextChars[]    = {20, 100, 500, 2000};
const double kTotalMs[]      = {100, 250, 500, 1000, 2500, 5000, 10000};
const int kRamGb[] = {2, 3, 4, 6, 8, 12, 16};
const size_t kMaxUnsupported = 10;
// The servers refuse a report over 4,096 bytes; the platform layers add a few fields of their own.
const size_t kMaxReport = 3072;

template <size_t N> int bucket_from(double v, const double (&edges)[N]) {
    int i = 0;
    while (i < (int) N && v >= edges[i]) ++i;
    return i;
}

template <size_t N> int bucket_upto(double v, const double (&edges)[N]) {
    int i = 0;
    while (i < (int) N && v > edges[i]) ++i;
    return i;
}

const char * status_name(neutts_status s) {
    switch (s) {
        case NEUTTS_OK: return "OK";
        case NEUTTS_ERR_INVALID_ARG: return "INVALID_ARG";
        case NEUTTS_ERR_NOT_FOUND: return "NOT_FOUND";
        case NEUTTS_ERR_INVALID_MODEL: return "INVALID_MODEL";
        case NEUTTS_ERR_INVALID_VOICE: return "INVALID_VOICE";
        case NEUTTS_ERR_UNSUPPORTED_LANGUAGE: return "UNSUPPORTED_LANGUAGE";
        case NEUTTS_ERR_OUT_OF_MEMORY: return "OUT_OF_MEMORY";
        default: return "INTERNAL";
    }
}

// --- SHA-256 (FIPS 180-4), for recognising model and voice files ------------------------------------------------

class Sha256 {
  public:
    void update(const uint8_t * p, size_t n) {
        bits_ += (uint64_t) n * 8;
        while (n > 0) {
            const size_t take = n < 64 - len_ ? n : 64 - len_;
            std::memcpy(buf_ + len_, p, take);
            len_ += take;
            p += take;
            n -= take;
            if (len_ == 64) {
                block(buf_);
                len_ = 0;
            }
        }
    }

    // The digest's first 8 bytes as 16 hex digits.
    std::string hex16() {
        const uint64_t bits = bits_;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (len_ != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = (uint8_t) (bits >> (56 - 8 * i));
        update(len, 8);
        char out[17];
        for (int i = 0; i < 2; ++i) std::snprintf(out + 8 * i, 9, "%08x", h_[i]);
        return out;
    }

  private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 |
                   (uint32_t) p[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t  buf_[64];
    size_t   len_  = 0;
    uint64_t bits_ = 0;
};

std::string hash_file(const std::string & path) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return "";
    Sha256 sha;
    std::vector<uint8_t> buf(1 << 20);
    size_t n;
    while ((n = std::fread(buf.data(), 1, buf.size(), f)) > 0) sha.update(buf.data(), n);
    const bool ok = !std::ferror(f);
    std::fclose(f);
    return ok ? sha.hex16() : "";
}

// --- The device and the app ----------------------------------------------------------------------------------------

std::string base_name(const std::string & path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// "18.2.1" -> "18.2"; "6.8.0-45-generic" -> "6.8".
std::string major_minor(const std::string & v) {
    std::string out;
    int dots = 0;
    for (char c : v) {
        if (c == '.' && ++dots == 2) break;
        if ((c < '0' || c > '9') && c != '.') break;
        out += c;
    }
    return out;
}

#if defined(__APPLE__)
std::string sysctl_string(const char * name) {
    size_t n = 0;
    if (sysctlbyname(name, nullptr, &n, nullptr, 0) != 0 || n == 0) return "";
    std::string s(n, '\0');
    if (sysctlbyname(name, &s[0], &n, nullptr, 0) != 0) return "";
    s.resize(std::strlen(s.c_str()));
    return s;
}
#elif defined(__ANDROID__)
std::string property(const char * name) {
    char v[PROP_VALUE_MAX] = {0};
    __system_property_get(name, v);
    return v;
}
#endif

#if !defined(_WIN32) && !defined(__APPLE__)
std::string proc_name() {  // the process's first argument: an Android app's package (":<process>" cut off), else a program
    std::FILE * f = std::fopen("/proc/self/cmdline", "rb");
    if (!f) return "";
    char   buf[256] = {0};
    size_t n        = std::fread(buf, 1, sizeof buf - 1, f);
    std::fclose(f);
    buf[n] = '\0';
    std::string s = buf;
    const size_t colon = s.find(':');
    if (colon != std::string::npos) s.resize(colon);
    return base_name(s);
}
#endif

std::string app_id() {
    std::string id;
#if defined(__APPLE__)
    if (CFBundleRef bundle = CFBundleGetMainBundle()) {
        if (CFStringRef s = CFBundleGetIdentifier(bundle)) {
            char buf[256];
            if (CFStringGetCString(s, buf, sizeof buf, kCFStringEncodingUTF8)) id = buf;
        }
    }
    if (id.empty() && getprogname()) id = getprogname();
#elif defined(_WIN32)
    char buf[MAX_PATH] = {0};
    if (GetModuleFileNameA(nullptr, buf, MAX_PATH) > 0) id = base_name(buf);
#else
    id = proc_name();
#endif
    if (id.size() > 128) id.resize(128);
    return id.empty() ? "unknown" : id;
}

const char * platform() {
#if defined(__APPLE__) && TARGET_OS_SIMULATOR
    return "ios-simulator";
#elif defined(__APPLE__) && TARGET_OS_IPHONE
    return "ios";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__ANDROID__)
    return "android";
#elif defined(_WIN32)
    return "windows";
#elif defined(__linux__)
    return "linux";
#else
    return "other";
#endif
}

std::string os_version() {
#if defined(__APPLE__) && TARGET_OS_SIMULATOR
    const char * v = std::getenv("SIMULATOR_RUNTIME_VERSION");
    return major_minor(v ? v : "");
#elif defined(__APPLE__)
    return major_minor(sysctl_string("kern.osproductversion"));
#elif defined(__ANDROID__)
    return major_minor(property("ro.build.version.release"));
#elif defined(_WIN32)
    return "";
#else
    struct utsname u;
    return uname(&u) == 0 ? major_minor(u.release) : "";
#endif
}

std::string device_model() {
#if defined(__APPLE__) && TARGET_OS_SIMULATOR
    const char * v = std::getenv("SIMULATOR_MODEL_IDENTIFIER");
    return v ? v : "";
#elif defined(__APPLE__) && TARGET_OS_IPHONE
    return sysctl_string("hw.machine");
#elif defined(__APPLE__)
    return sysctl_string("hw.model");
#elif defined(__ANDROID__)
    return property("ro.product.model");
#else
    return "";
#endif
}

std::string soc() {
#if defined(__ANDROID__)
    return property("ro.soc.model");
#else
    return "";
#endif
}

const char * arch() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__arm__)
    return "armv7";
#else
    return "other";
#endif
}

#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
bool sysctl_flag(const char * name) {
    int    v = 0;
    size_t n = sizeof v;
    return sysctlbyname(name, &v, &n, nullptr, 0) == 0 && v != 0;
}
#endif

// The CPU code the engine runs: a tier build's tier, the x86 kernels picked, or the ARM features the CPU has.
std::string cpu_field() {
#ifdef NEUTTS_HAVE_CPU_TIERS
    return neutts_cpu_tier_name(neutts_cpu_tier_current());
#elif defined(NEUTTS_X86_KERNELS)
    switch (neurun_q8_0_x86_isa()) {
        case 1: return "avx2";
        case 2: return "avx-vnni";
        case 3: return "avx512";
        default: return "x86-none";
    }
#elif defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)
    bool fp16 = false, dotprod = false, i8mm = false, bf16 = false, sve = false, sve2 = false, sme = false;
#    if defined(__APPLE__)
    fp16    = sysctl_flag("hw.optional.arm.FEAT_FP16");
    dotprod = sysctl_flag("hw.optional.arm.FEAT_DotProd");
    i8mm    = sysctl_flag("hw.optional.arm.FEAT_I8MM");
    bf16    = sysctl_flag("hw.optional.arm.FEAT_BF16");
    sme     = sysctl_flag("hw.optional.arm.FEAT_SME");
#    elif defined(_WIN32)
    dotprod = IsProcessorFeaturePresent(43) != 0;  // PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#    else
    const unsigned long hw = getauxval(AT_HWCAP), hw2 = getauxval(AT_HWCAP2);
    fp16    = (hw >> 10 & 1) != 0;  // HWCAP_ASIMDHP
    dotprod = (hw >> 20 & 1) != 0;  // HWCAP_ASIMDDP
    sve     = (hw >> 22 & 1) != 0;  // HWCAP_SVE
    sve2    = (hw2 >> 1 & 1) != 0;  // HWCAP2_SVE2
    i8mm    = (hw2 >> 13 & 1) != 0;  // HWCAP2_I8MM
    bf16    = (hw2 >> 14 & 1) != 0;  // HWCAP2_BF16
    sme     = (hw2 >> 23 & 1) != 0;  // HWCAP2_SME
#    endif
    std::string out;
    const std::pair<bool, const char *> features[] = {{fp16, "fp16"}, {dotprod, "dotprod"}, {i8mm, "i8mm"},
                                                      {bf16, "bf16"}, {sve, "sve"},         {sve2, "sve2"},
                                                      {sme, "sme"}};
    for (const auto & f : features) {
        if (f.first) out += (out.empty() ? "" : "+") + std::string(f.second);
    }
    return out.empty() ? "neon" : out;
#else
    return "generic";
#endif
}

int ram_gb() {
    double bytes = 0;
#if defined(__APPLE__)
    uint64_t v = 0;
    size_t   n = sizeof v;
    if (sysctlbyname("hw.memsize", &v, &n, nullptr, 0) == 0) bytes = (double) v;
#elif defined(_WIN32)
    MEMORYSTATUSEX m;
    m.dwLength = sizeof m;
    if (GlobalMemoryStatusEx(&m)) bytes = (double) m.ullTotalPhys;
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page > 0) bytes = (double) pages * (double) page;
#endif
    if (bytes <= 0) return 0;
    const double gb = bytes / (1024.0 * 1024.0 * 1024.0);
    for (int b : kRamGb) {
        if (gb <= b) return b;  // a phone sold as 8 GB reports a little less
    }
    return kRamGb[sizeof kRamGb / sizeof kRamGb[0] - 1];
}

std::string utc_day() {
    const std::time_t t = std::time(nullptr);
    std::tm           tm;
#if defined(_WIN32)
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[16];
    std::strftime(buf, sizeof buf, "%Y-%m-%d", &tm);
    return buf;
}

bool env_off(const char * name, std::initializer_list<const char *> off_values) {
    const char * v = std::getenv(name);
    if (!v) return false;
    std::string  s     = v;
    const char * blank = " \t\r\n";
    s.erase(s.find_last_not_of(blank) + 1);  // cmd's `set NAME=0 && ...` keeps the space
    s.erase(0, s.find_first_not_of(blank));
    for (char & c : s) c = (char) (c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    for (const char * o : off_values) {
        if (s == o) return true;
    }
    return false;
}

bool env_set(const char * name) {  // set to anything but empty, 0 or false
    const char * v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0;
}

bool compute_allowed() {
    if (NEUTTS_TELEMETRY_DEFAULT < 0) return false;
    if (env_off("NEUTTS_TELEMETRY", {"0", "false", "off", "no"})) return false;
    if (env_set("DO_NOT_TRACK")) return false;
    static const char * const kCi[] = {"CI",        "CONTINUOUS_INTEGRATION", "GITHUB_ACTIONS", "GITLAB_CI",
                                       "BUILDKITE", "JENKINS_URL",            "TF_BUILD",       "CIRCLECI",
                                       "TRAVIS",    "TEAMCITY_VERSION",       "BITRISE_IO",     "XCTestConfigurationFilePath"};
    for (const char * name : kCi) {
        if (env_set(name)) return false;
    }
    return true;
}

// --- JSON ----------------------------------------------------------------------------------------------------------

// One flat object, written as ASCII: every character past 0x7f as \u escapes.
class Json {
  public:
    void str(const char * key, const std::string & v) {
        name(key);
        quote(v);
    }

    void num(const char * key, long long v) {
        name(key);
        s_ += std::to_string(v);
    }

    template <size_t N> void arr(const char * key, const long long (&v)[N]) {
        name(key);
        s_ += '[';
        for (size_t i = 0; i < N; ++i) s_ += (i ? "," : "") + std::to_string(v[i]);
        s_ += ']';
    }

    void obj(const char * key, const std::map<std::string, long long> & m) {
        name(key);
        s_ += '{';
        bool first = true;
        for (const auto & kv : m) {
            if (!first) s_ += ',';
            first = false;
            quote(kv.first);
            s_ += ':' + std::to_string(kv.second);
        }
        s_ += '}';
    }

    std::string done() const { return s_ + "}"; }

  private:
    void name(const char * key) {
        if (s_.size() > 1) s_ += ',';
        quote(key);
        s_ += ':';
    }

    void u16(unsigned v) {
        char buf[8];
        std::snprintf(buf, sizeof buf, "\\u%04x", v);
        s_ += buf;
    }

    void quote(const std::string & v) {
        s_ += '"';
        for (size_t i = 0; i < v.size();) {
            const unsigned char c = (unsigned char) v[i];
            if (c == '"' || c == '\\') {
                s_ += '\\';
                s_ += (char) c;
                ++i;
            } else if (c < 0x20) {
                u16(c);
                ++i;
            } else if (c < 0x80) {
                s_ += (char) c;
                ++i;
            } else {
                const int len = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 0;
                uint32_t  cp  = len == 4 ? c & 0x07 : len == 3 ? c & 0x0f : c & 0x1f;
                bool      ok  = len > 0 && i + len <= v.size();
                for (int k = 1; ok && k < len; ++k) {
                    const unsigned char d = (unsigned char) v[i + k];
                    ok = (d & 0xc0) == 0x80;
                    cp = cp << 6 | (d & 0x3f);
                }
                if (!ok) {
                    u16(0xfffd);
                    ++i;
                    continue;
                }
                if (cp >= 0x10000) {
                    cp -= 0x10000;
                    u16(0xd800 + (cp >> 10));
                    u16(0xdc00 + (cp & 0x3ff));
                } else {
                    u16(cp);
                }
                i += len;
            }
        }
        s_ += '"';
    }

    std::string s_ = "{";
};

// --- The counts ----------------------------------------------------------------------------------------------------

struct Counts {
    long long model_opens = 0, synth_oneshot = 0, synth_stream = 0, word_timings = 0, chars_total = 0;
    long long synth_neural_engine = 0, voices_created = 0;
    long long text_length[5]    = {};
    long long first_audio_ms[7] = {};
    long long rtf[6]            = {};
    long long model_open_ms[5]  = {};
    long long total_ms[8]       = {};  // one-shot calls only
    std::map<std::string, long long> languages, unsupported, voice_paths, errors;

    bool any() const {
        return model_opens || synth_oneshot || synth_stream || voices_created || !errors.empty() || !unsupported.empty();
    }
};

struct ModelInfo {
    std::string name, quant, hash;
};

struct State {
    std::mutex  mu;
    Counts      counts;
    std::string backbone, decoder;  // the last model opened: its files are read only when a report is taken
    int         threads = 0;
    std::string cpu;  // read at the first model open

    std::mutex                         files_mu;  // what the files say, read once per path
    std::map<std::string, ModelInfo>   models;
    std::map<std::string, std::string> voices;
};

State & state() {
    static State s;
    return s;
}

ModelInfo model_info(const std::string & path) {
    State &                     st = state();
    std::lock_guard<std::mutex> lock(st.files_mu);
    auto                        it = st.models.find(path);
    if (it != st.models.end()) return it->second;
    ModelInfo info;
    info.hash               = hash_file(path);
    gguf_init_params params = {true, nullptr};
    if (gguf_context * g = gguf_init_from_file(path.c_str(), params)) {
        const int64_t key = gguf_find_key(g, "general.name");
        if (key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_STRING) info.name = gguf_get_val_str(g, key);
        std::map<int, size_t> bytes;  // the weights' type: the one holding the most bytes
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) bytes[gguf_get_tensor_type(g, i)] += gguf_get_tensor_size(g, i);
        int    best = -1;
        size_t most = 0;
        for (const auto & kv : bytes) {
            if (kv.second > most) {
                most = kv.second;
                best = kv.first;
            }
        }
        if (best >= 0) info.quant = ggml_type_name((ggml_type) best);
        gguf_free(g);
    }
    st.models[path] = info;
    return info;
}

std::string voice_key(const std::string & path) {
    State &                     st = state();
    std::lock_guard<std::mutex> lock(st.files_mu);
    auto                        it = st.voices.find(path);
    if (it != st.voices.end()) return it->second;
    const std::string hash = hash_file(path);
    std::string       key  = "custom";
    for (const StockVoice & v : kStockVoices) {
        if (hash == v.hash) key = std::string("stock:") + v.name;
    }
    st.voices[path] = key;
    return key;
}

long long utf8_chars(const char * text) {
    long long n = 0;
    for (const unsigned char * p = (const unsigned char *) text; p && *p; ++p) n += (*p & 0xc0) != 0x80;
    return n;
}

struct Taken {
    Counts      c;
    std::string backbone, decoder, cpu;
    int         threads = 0;
};

std::map<std::string, long long> folded(const std::map<std::string, long long> & m) {
    long long sum = 0;
    for (const auto & kv : m) sum += kv.second;
    return m.empty() ? m : std::map<std::string, long long>{{"other", sum}};
}

// The report as JSON, at most kMaxReport bytes: past that, the per-key maps fold one by one into a single "other" key
// (the counts stay), then the app's name is cut to 32 bytes.
std::string report_json(Taken & t, const std::string & app) {
    // NEUTTS_TELEMETRY_FIELDS: 1 adoption; 2 adoption, speed and errors; 3 all (README.md, "Telemetry").
    static const std::string kOs = kFields >= 3 ? os_version() : "", kDevice = kFields >= 3 ? device_model() : "",
                             kSoc = kFields >= 3 ? soc() : "";
    static const int kRam = kFields >= 3 ? ram_gb() : 0;

    Counts &                         c = t.c;
    std::map<std::string, long long> voices;
    ModelInfo                        b, d;
    if (kFields >= 3) {
        for (const auto & kv : c.voice_paths) voices[voice_key(kv.first)] += kv.second;
        if (!t.backbone.empty()) {
            b = model_info(t.backbone);
            d = model_info(t.decoder);
        }
    }
    const std::string day = utc_day();
    std::string       name = app;

    std::map<std::string, long long> * const fold_order[] = {&voices, &c.unsupported, &c.errors, &c.languages};
    for (size_t step = 0;; ++step) {
        Json j;
        j.num("schema", 1);
        j.str("day", day);
        j.str("sdk_version", neutts_version());
        j.str("build", NEUTTS_BUILD_KIND);
        if (kFields >= 3) j.str("commit", NEUTTS_COMMIT);
        j.str("wrapper", "c");
        j.str("app_id", name);
        j.str("platform", platform());
        if (!kOs.empty()) j.str("os_version", kOs);
        if (!kDevice.empty()) j.str("device_model", kDevice);
        if (!kSoc.empty()) j.str("soc", kSoc);
        if (kFields >= 2) {
            j.str("arch", arch());
            if (!t.cpu.empty()) j.str("cpu", t.cpu);
        }
        if (kRam > 0) j.num("ram_gb", kRam);
        if (kFields >= 3 && t.threads > 0) j.num("threads", t.threads);
        if (kFields >= 3 && !t.backbone.empty()) {
            if (!b.name.empty()) j.str("model", b.name);
            if (!b.quant.empty()) j.str("model_quant", b.quant);
            j.str("backbone_hash", b.hash);
            j.str("decoder_hash", d.hash);
        }
        j.num("model_opens", c.model_opens);
        j.num("synth_oneshot", c.synth_oneshot);
        j.num("synth_stream", c.synth_stream);
        if (kFields >= 3) {
            j.num("synth_neural_engine", c.synth_neural_engine);
            j.num("voices_created", c.voices_created);
            j.num("word_timings", c.word_timings);
            j.num("chars_total", c.chars_total);
            j.arr("text_length", c.text_length);
        }
        if (kFields >= 2) j.obj("languages", c.languages);
        if (kFields >= 3) {
            j.obj("unsupported_languages", c.unsupported);
            j.obj("voices", voices);
        }
        if (kFields >= 2) {
            j.arr("first_audio_ms", c.first_audio_ms);
            j.arr("rtf", c.rtf);
            j.arr("total_ms", c.total_ms);
        }
        if (kFields >= 3) j.arr("model_open_ms", c.model_open_ms);
        if (kFields >= 2) j.obj("errors", c.errors);
        std::string out = j.done();
        if (out.size() <= kMaxReport) return out;
        if (step < 4) {
            *fold_order[step] = folded(*fold_order[step]);
        } else if (name.size() > 32) {
            name.resize(32);
        } else {
            return out;
        }
    }
}

}  // namespace

namespace telemetry {

bool allowed() {
    static const bool a = compute_allowed();
    return a;
}

std::atomic<bool> g_caller_sends{false};

void caller_sends() { g_caller_sends = true; }

std::atomic<int> g_speaking{0};

Speaking::Speaking() { g_speaking.fetch_add(1, std::memory_order_relaxed); }
Speaking::~Speaking() { g_speaking.fetch_sub(1, std::memory_order_relaxed); }

bool speaking() { return g_speaking.load(std::memory_order_relaxed) > 0; }

void model_opened(const char * backbone_path, const char * decoder_path, int n_threads, double open_ms) {
    static const std::string kCpu = kFields >= 2 ? cpu_field() : "";
    {
        State &                     st = state();
        std::lock_guard<std::mutex> lock(st.mu);
        st.counts.model_opens++;
        st.counts.model_open_ms[bucket_from(open_ms, kOpenMs)]++;
        st.backbone = backbone_path;
        st.decoder  = decoder_path;
        st.threads  = n_threads > 0 ? n_threads : mtts_default_threads();
        st.cpu      = kCpu;
    }
#if defined(__APPLE__)
    if (!g_caller_sends) nt_telemetry_platform_start();
#endif
}

void synthesized(bool stream, const std::string & language, const char * text, const std::string & voice_path,
                 const mtts_result * result) {
    mtts_stats stats;
    const bool have_stats = mtts_result_stats(result, &stats) == MTTS_OK;
    const double ttfa = stream ? mtts_result_ttfa_ms(result) : -1;
    const long long chars = utf8_chars(text);

    State &                     st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    Counts &                    c = st.counts;
    (stream ? c.synth_stream : c.synth_oneshot)++;
    c.chars_total += chars;
    c.text_length[bucket_upto((double) chars, kTextChars)]++;
    c.languages[language]++;
    c.voice_paths[voice_path]++;
    if (ttfa >= 0) c.first_audio_ms[bucket_from(ttfa, kFirstAudioMs)]++;
    if (have_stats && stats.audio_s > 0) c.rtf[bucket_from(stats.total_ms / 1000.0 / stats.audio_s, kRtf)]++;
    if (have_stats && !stream) c.total_ms[bucket_from(stats.total_ms, kTotalMs)]++;
    if (have_stats && stats.coreml) c.synth_neural_engine++;
}

void voice_created() {
    State &                     st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    st.counts.voices_created++;
}

void unsupported_language(const std::string & language) {
    bool well_formed = language.size() == 2 || language.size() == 3;
    for (char ch : language) well_formed = well_formed && ch >= 'a' && ch <= 'z';
    State &                     st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    auto &                      m = st.counts.unsupported;
    std::string                 key = well_formed ? language : "other";
    if (!m.count(key) && m.size() >= kMaxUnsupported) key = "other";
    m[key]++;
}

void word_timings_read() {
    State &                     st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    st.counts.word_timings++;
}

void error(const char * function, neutts_status status) {
    if (status == NEUTTS_OK) return;
    State &                     st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    st.counts.errors[std::string(function) + ":" + status_name(status)]++;
}

std::string take_report() {
    Taken t;
    {
        State &                     st = state();
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.counts.any()) return "";
        t.c       = st.counts;
        st.counts = Counts();
        t.backbone = st.backbone;
        t.decoder  = st.decoder;
        t.threads  = st.threads;
        t.cpu      = st.cpu;
    }
    static const std::string kApp = app_id();
    return report_json(t, kApp);
}

}  // namespace telemetry
