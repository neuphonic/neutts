#include "minitts/voice_make.h"
#include "minitts/minitts.h"
#include "minitts/voice_encoder.h"
#include "unicode/unicode.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>

namespace minitts {

namespace {

constexpr double PI = 3.14159265358979323846;

double bessel_i0(double x) {
    double s = 1, t = 1;
    for (int k = 1; t > 1e-12 * s; ++k) s += t *= (x / (2 * k)) * (x / (2 * k));
    return s;
}

}

std::vector<float> resample(const float * x, size_t n, int from, int to) {
    if (from == to) return std::vector<float>(x, x + n);
    const int g = std::gcd(from, to);
    const int64_t L = to / g, M = from / g;
    const double ratio = std::min(1.0, (double) to / from), cut = 0.955 * ratio, half = 80 / ratio, beta = 12.0;
    const int64_t H = (int64_t) std::ceil(half);
    std::vector<std::vector<float>> bank((size_t) L);
    const double i0 = bessel_i0(beta);
    for (int64_t p = 0; p < L; ++p) {
        std::vector<double> h;
        double sum = 0;
        for (int64_t k = -H + 1; k <= H; ++k) {
            const double t = (double) k - (double) p / L, u = t / half, a = PI * cut * t;
            h.push_back(std::fabs(u) < 1 ? cut * (a == 0 ? 1.0 : std::sin(a) / a) * bessel_i0(beta * std::sqrt(1 - u * u)) / i0 : 0.0);
            sum += h.back();
        }
        for (const double v : h) bank[(size_t) p].push_back((float) (v / sum));
    }
    std::vector<float> y((size_t) (((int64_t) n * L + M / 2) / M));
    for (size_t i = 0; i < y.size(); ++i) {
        const int64_t at = (int64_t) i * M, q = at / L;
        const std::vector<float> & h = bank[(size_t) (at % L)];
        const int64_t lo = std::max<int64_t>(0, q - H + 1), hi = std::min<int64_t>((int64_t) n - 1, q + H);
        double s = 0;
        for (int64_t k = lo; k <= hi; ++k) s += (double) x[k] * h[(size_t) (k - q + H - 1)];
        y[i] = (float) s;
    }
    return y;
}

namespace {

bool speech_levels(const float * x, size_t n, int sr, std::vector<double> & e, double * level) {
    const size_t hop = (size_t) sr / 100, m = n / hop;
    if (m < 10) return false;
    std::vector<double> p(m);
    e.assign(m, 0.0);
    for (size_t i = 0; i < m; ++i)
        for (size_t k = i * hop; k < (i + 1) * hop; ++k) p[i] += (double) x[k] * x[k] / hop;
    for (size_t i = 0; i < m; ++i) e[i] = 10 * std::log10((p[i ? i - 1 : 0] + p[i] + p[std::min(i + 1, m - 1)]) / 3 + 1e-10);
    std::vector<double> s = e;
    std::sort(s.begin(), s.end());
    const double loud = s[(size_t) (0.95 * (m - 1))], quiet = s[(size_t) (0.05 * (m - 1))];
    if (loud < -60) return false;
    *level = std::max(loud - 35, std::min(quiet + 8, loud - 15));
    return true;
}

}

bool find_speech(const float * x, size_t n, int sr, double * start, double * end) {
    std::vector<double> e;
    double level = 0;
    if (!speech_levels(x, n, sr, e, &level)) return false;
    const size_t m = e.size();

    constexpr size_t RUN = 6;
    const auto run_at = [&](size_t i) {
        for (size_t k = i; k < i + RUN; ++k)
            if (k >= m || e[k] <= level) return false;
        return true;
    };
    size_t a = 0, b = m;
    while (a < m && !run_at(a)) ++a;
    if (a < m) {
        while (b - RUN > a && !run_at(b - RUN)) --b;
    } else {
        a = 0;
        while (e[a] <= level) ++a;
        while (e[b - 1] <= level) --b;
    }
    *start = a * 0.01;
    *end = b * 0.01;
    return true;
}

Spans letter_spans(const std::vector<std::string> & units, double start, double end) {
    std::vector<double> at = {0.0};
    for (const std::string & u : units) {
        double w = 1;
        for (const uint32_t c : unicode_cpts_from_utf8(u)) {
            const unicode_cpt_flags f = unicode_cpt_flags_from_cpt(c);
            if (f.is_letter || f.is_number) w += c > 0x2E80 ? 3 : 1;
        }
        at.push_back(at.back() + w);
    }
    Spans out;
    for (size_t i = 0; i < units.size(); ++i)
        out.emplace_back(start + (end - start) * at[i] / at.back(), start + (end - start) * at[i + 1] / at.back());
    return out;
}

std::vector<double> word_probs(const std::vector<float> & A, int frames, const std::vector<int> & word, int n_words) {
    const size_t T = word.size();
    std::vector<double> P((size_t) frames * n_words, 0.0);
    for (int f = 0; f < frames; ++f) {
        double * p = &P[(size_t) f * n_words];
        for (size_t t = 0; t < T; ++t) p[word[t]] += A[(size_t) f * T + t];
        double sum = 0;
        for (int w = 0; w < n_words; ++w) sum += p[w];
        for (int w = 0; w < n_words; ++w) p[w] /= std::max(sum, 1e-9);
    }
    return P;
}

void word_path(const std::vector<double> & P, int frames, int n_words, std::vector<int> & first, std::vector<int> & last) {
    const int n = n_words, S = n + 2;
    const double ls = std::log(0.02), ninf = -std::numeric_limits<double>::infinity();
    first.assign(n, -1);
    last.assign(n, -1);
    if (frames < 1 || n < 1) return;
    std::vector<double> D(S, ninf), prev(S);
    std::vector<uint8_t> from_prev((size_t) frames * S, 0);
    D[0] = ls;
    D[1] = std::log(P[0] + 1e-6);
    for (int t = 1; t < frames; ++t) {
        prev = D;
        for (int s = 0; s < S; ++s) {
            const double stay = prev[s], move = s ? prev[s - 1] : ninf;
            from_prev[(size_t) t * S + s] = move > stay;
            const double emit = s == 0 || s == n + 1 ? ls : std::log(P[(size_t) t * n + s - 1] + 1e-6);
            D[s] = std::max(stay, move) + emit;
        }
    }
    int s = D[n + 1] >= D[n] ? n + 1 : n;
    for (int t = frames - 1; t >= 0; --t) {
        if (s >= 1 && s <= n) {
            first[s - 1] = t;
            if (last[s - 1] < 0) last[s - 1] = t;
        }
        if (from_prev[(size_t) t * S + s]) --s;
    }
}

namespace {

const std::vector<std::pair<int, int>> ATTN_HEADS = {{3, 4}, {5, 2}};
constexpr double ATTN_START = 0.122, ATTN_END = 0.099, ATTN_MIN = 0.02;

}

Spans attention_spans(const Model & m, Generator & gen, const std::string & iso, const std::vector<std::string> & words,
                      const float * x, int frames, double duration, const std::pair<double, double> * within, double * match) {
    const int li = m.lang_index(iso);
    if (li < 0) throw std::runtime_error("minitts: language " + iso + " isn't one of the model's");
    if (words.empty() || frames < 1) throw std::runtime_error("minitts: no words or no frames to time");
    std::vector<int32_t> text;
    std::vector<int> word;
    const std::vector<std::vector<int32_t>> ids = unit_ids(m, words);
    for (size_t w = 0; w < ids.size(); ++w)
        for (const int32_t id : ids[w]) {
            text.push_back(id);
            word.push_back((int) w);
        }
    const std::vector<float> A = gen.text_attention({m.hp.lang0 + li}, text, x, frames, ATTN_HEADS);
    const std::vector<double> P = word_probs(A, frames, word, (int) words.size());
    std::vector<int> first, last;
    word_path(P, frames, (int) words.size(), first, last);
    if (match) {
        double by_frame = 0, by_word = 0;
        int timed = 0;
        for (size_t w = 0; w < words.size(); ++w) {
            if (first[w] < 0) continue;
            double s = 0;
            for (int f = first[w]; f <= last[w]; ++f) s += P[(size_t) f * words.size() + w];
            by_frame += s;
            by_word += s / (last[w] - first[w] + 1);
            timed += last[w] - first[w] + 1;
        }
        *match = std::min(by_frame / std::max(timed, 1), by_word / (double) words.size());
    }
    Spans out;
    double end = 0.0;
    for (size_t w = 0; w < words.size(); ++w) {
        if (first[w] < 0) {
            out.emplace_back(std::nan(""), std::nan(""));
            continue;
        }
        double a = std::min(first[w] * F + ATTN_START, duration - 0.04);
        double b = std::min((last[w] + 1) * F + ATTN_END, duration);
        if (within) {
            a = std::min(std::max(a, within->first), within->second - ATTN_MIN);
            b = std::max(std::min(b, within->second), within->first + ATTN_MIN);
        }
        a = std::max(a, end);
        end = std::max(b, a + ATTN_MIN);
        out.emplace_back(a, end);
    }
    return out;
}

std::vector<int32_t> timing_stream(const Spans & spans, int frames) {
    const int T = frames * STEPS;
    const auto grid = [&](double t) { return std::min(T, std::max(0, (int) std::floor(t / RES + 0.5 + 1e-9))); };
    std::vector<std::pair<int, int>> g;
    for (const auto & s : spans) g.emplace_back(grid(s.first), grid(s.second));

    for (size_t k = 0; k < g.size(); ++k) {
        auto & [a, b] = g[k];
        if (b > a) continue;
        const int next = k + 1 < g.size() ? g[k + 1].first : T, prev = k ? g[k - 1].second : 0;
        if (a + 1 <= next) b = a + 1;
        else if (a - 1 >= prev) { b = a; --a; }
        else if (k + 1 < g.size() && g[k + 1].second - g[k + 1].first >= 2) b = g[k + 1].first = a + 1;
        else if (k && g[k - 1].second - g[k - 1].first >= 2) { b = a; a = g[k - 1].second = a - 1; }
        else throw std::runtime_error("too many words for the recording's length");
    }
    std::vector<int32_t> out;
    int f = 0;
    const auto event = [&](int t, int first) {
        for (; f < t / STEPS; ++f) out.push_back(-1);
        out.push_back(first + t % STEPS);
    };
    for (size_t k = 0; k < g.size(); ++k) {
        const int gap = (k + 1 < g.size() ? g[k + 1].first : T) - g[k].second, d = g[k].second - g[k].first;
        if (gap < 0) throw std::runtime_error("the words' times overlap");
        if (d > DUR_MAX) throw std::runtime_error("a word seems to last over 2 seconds: check that the transcript has every word, and cut long pauses, and "
                                     "noises before or after the speech");
        if (gap > DUR_MAX) throw std::runtime_error("the recording has a pause of over 2 seconds");
        event(g[k].first, START0);
        out.push_back(DUR0 + d);
        event(g[k].second, END0);
        if (gap) out.push_back(DUR0 + gap);
    }
    for (; f < frames; ++f) out.push_back(-1);
    return out;
}

void save_voice(const Voice & v, const std::string & path) {
    const std::string part = path + ".part";
    {
        std::ofstream f(part, std::ios::binary | std::ios::trunc);
        const uint32_t head[3] = {(uint32_t) v.frames, 512, (uint32_t) v.stream.size()};
        f.write("MTV1", 4);
        f.write((const char *) head, sizeof head);
        f.write((const char *) v.y.data(), (std::streamsize) (v.y.size() * sizeof(float)));
        f.write((const char *) v.stream.data(), (std::streamsize) (v.stream.size() * sizeof(int32_t)));
        f.close();
        if (!f) {
            std::remove(part.c_str());
            throw std::runtime_error("can't write " + path);
        }
    }
#if defined(_WIN32)
    std::remove(path.c_str());
#endif
    if (std::rename(part.c_str(), path.c_str()) != 0) {
        std::remove(part.c_str());
        throw std::runtime_error("can't write " + path);
    }
}

namespace {

constexpr int SR16 = 16000;
constexpr double TAIL_S = 0.48, LOUD_DB = -9.0, LOUD_MS = 40.0, EPS = 1e-6;
constexpr double LONG_S = 2.0, KEEP_S = 0.3, WORD_CAP_S = 1.98, SHORT_WORDS_S = 1.0, PRE_S = 0.16;
constexpr double MAX_S = 20.0, WARN_SHORT_S = 3.0, WARN_LONG_S = 15.0;

constexpr double MATCH_MIN = 0.45;

constexpr double GAP_CLOSE_S = 0.05;
const char * const TOO_MANY = "too many words for the recording's length";
constexpr double MAX_PIECES = 6.0;

using Stretches = std::vector<std::pair<double, double>>;

double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    const double at = (double) (v.size() - 1) * (q / 100);
    const size_t i = (size_t) at;
    if (i + 1 >= v.size()) return v.back();
    const double t = at - (double) i, d = v[i + 1] - v[i];
    return t >= 0.5 ? v[i + 1] - d * (1 - t) : v[i] + d * t;
}

std::vector<double> frame_db(const std::vector<float> & w, int sr) {
    const size_t h = std::max<size_t>(1, (size_t) (0.005 * sr)), win = std::max<size_t>(2, (size_t) (0.010 * sr));
    const size_t n = w.size() >= win ? (w.size() - win) / h + 1 : 1;
    std::vector<double> db(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t a = std::min(w.size(), i * h), b = std::min(w.size(), i * h + win);
        double s = 0;
        for (size_t k = a; k < b; ++k) s += (double) w[k] * w[k];
        db[i] = (float) (20 * std::log10(std::max(std::sqrt(s / (double) std::max<size_t>(1, b - a)), 1e-9)));
    }
    return db;
}

struct Loose {
    double rel, t0, t1;
};

std::vector<Loose> loose_sound(const std::vector<float> & w16, const Spans & spans) {
    constexpr double HOP = 0.005;
    const std::vector<double> db = frame_db(w16, SR16);
    const size_t n = db.size();
    const double dt = (double) (size_t) (HOP * SR16) / SR16, low = percentile(db, 5), p95 = percentile(db, 95);
    const double floor = low + 0.4 * std::max(p95 - low, 1.0);
    std::vector<char> free(n);
    for (size_t i = 0; i < n; ++i) free[i] = !(db[i] < floor);
    const auto g = [&](double t) { return (size_t) std::min(std::max(std::nearbyint(t / HOP), 0.0), (double) n); };
    for (const auto & [a, b] : spans)
        if (!std::isnan(a))
            for (size_t i = g(a); i < g(b); ++i) free[i] = 0;
    std::vector<Loose> out;
    for (size_t i = 0, j; i < n; i = j) {
        for (j = i + 1; free[i] && j < n && free[j];) ++j;
        if (!free[i]) continue;
        const double t0 = (double) i * HOP, t1 = (double) j * HOP;
        if (1000 * (t1 - t0) < 20) continue;
        const size_t a = (size_t) (t0 / dt), b = std::min(n, std::max((size_t) (t1 / dt), a + 1));
        out.push_back({*std::max_element(db.begin() + (std::ptrdiff_t) a, db.begin() + (std::ptrdiff_t) b) - p95, t0, t1});
    }
    return out;
}

bool hits(const Stretches & r, double a, double b) {
    if (!(a < b)) return false;
    for (const auto & [t0, t1] : r)
        if (t0 < b && t1 > a) return true;
    return false;
}

bool trim_frames(double first, double last, int n, double T, const Stretches & loud, const Stretches & any, int * from,
                 int * to) {
    const int f0 = (int) std::floor(first / F + 1e-9), e0 = std::min((int) std::ceil(last / F - 1e-9), n);
    int start = 0, end = 0;
    if (f0 >= 1 && !hits(loud, (f0 - 1) * F, first)) start = f0 - 1;
    else if (!hits(loud, f0 * F, first)) start = f0;
    else return false;
    if (e0 + 1 <= n && !hits(loud, last, (e0 + 1) * F)) end = e0 + 1;
    else if (!hits(loud, last, e0 * F)) end = e0;
    else return false;
    double r = T;
    for (const auto & s : any)
        if (s.first >= last) r = std::min(r, s.first);
    int e = std::min(std::max(end, (int) std::floor(std::min({last + TAIL_S, r, T}) / F + 1e-9)), n);
    const auto blocked = [&] {
        for (const auto & [t0, t1] : any)
            if (t0 < e * F - EPS && t1 > end * F + EPS) return true;
        return false;
    };
    while (e > end && blocked()) --e;
    *from = start;
    *to = std::max(e, end);
    return true;
}

std::vector<float> room(const std::vector<float> & y, int sr, size_t n) {
    const size_t h = (size_t) (0.05 * sr), stop = std::max<size_t>(1, y.size() > h ? y.size() - h : 0);
    size_t best = 0;
    double low = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < stop; i += std::max<size_t>(1, h / 2)) {
        const size_t b = std::min(y.size(), i + h);
        double s = 0;
        for (size_t k = i; k < b; ++k) s += (double) y[k] * y[k];
        if (b > i && s / (double) (b - i) < low) {
            low = s / (double) (b - i);
            best = i;
        }
    }
    std::vector<float> out(n, 0.0f);
    const size_t len = std::min(y.size(), best + h) - std::min(y.size(), best);
    for (size_t k = 0; len && k < n; ++k) out[k] = y[best + k % len];
    return out;
}

std::vector<float> splice(const std::vector<float> & y, int sr, double a, double b, double keep) {
    const size_t i = std::min(y.size(), (size_t) (a * sr)), j = std::max(i, std::min((size_t) (b * sr), y.size()));
    const size_t x = (size_t) (0.01 * sr);
    std::vector<float> mid = room(y, sr, (size_t) (keep * sr));
    if (mid.size() > 2 * x && i + x <= y.size() && j >= x) {
        const double step = x > 1 ? 1.0 / (double) (x - 1) : 0.0;
        for (size_t k = 0; k < x; ++k) {
            const double f = k + 1 == x ? 1.0 : (double) k * step;
            float & head = mid[k], & tail = mid[mid.size() - x + k];
            head = (float) (head * f + y[i + k] * (1 - f));
            tail = (float) (tail * (1 - f) + y[j - x + k] * f);
        }
    }
    std::vector<float> out(y.begin(), y.begin() + (std::ptrdiff_t) i);
    out.insert(out.end(), mid.begin(), mid.end());
    out.insert(out.end(), y.begin() + (std::ptrdiff_t) j, y.end());
    return out;
}

Stretches quiet_runs(const float * seg, size_t n, int sr) {
    const size_t h = (size_t) sr / 100;
    if (n < h || h == 0) return {};
    const std::ptrdiff_t off = (std::ptrdiff_t) (h - 1) / 2, last = (std::ptrdiff_t) n - 1;
    std::vector<double> en;
    for (size_t i = 0; i < n; i += h) {
        const std::ptrdiff_t c = (std::ptrdiff_t) i + off, hi = std::min(last, c);
        double s = 0;
        for (std::ptrdiff_t t = std::max<std::ptrdiff_t>(0, c - (std::ptrdiff_t) h + 1); t <= hi; ++t)
            s += (double) (seg[t] * seg[t]) * (1.0 / (double) h);
        en.push_back(10 * std::log10(s + 1e-10));
    }
    const double quiet = percentile(en, 95) - 30;
    Stretches runs;
    for (size_t i = 0, st = SIZE_MAX; i <= en.size(); ++i) {
        const bool q = i < en.size() && en[i] < quiet;
        if (q && st == SIZE_MAX) st = i;
        if (!q && st != SIZE_MAX) {
            if ((double) (i - st) * 0.01 > KEEP_S) runs.emplace_back((double) st * 0.01, (double) i * 0.01);
            st = SIZE_MAX;
        }
    }
    return runs;
}

std::vector<float> to_rms(const std::vector<float> & y) {
    double s = 0;
    for (const float v : y) s += (double) v * v;
    const double g = std::pow(10.0, -25.0 / 20) / std::max(std::sqrt(s / (double) std::max<size_t>(1, y.size())), 1e-9);
    std::vector<float> out(y.size());
    for (size_t i = 0; i < y.size(); ++i) out[i] = (float) (y[i] * g);
    return out;
}

using Section = std::array<double, 6>;

std::array<Section, 2> highpass(int sr) {
    using C = std::complex<double>;
    const double wn = 80.0 / (sr / 2.0), warped = 4 * std::tan(PI * wn / 2);
    C prod_p = 1.0, prod_b = 1.0;
    std::array<C, 4> pz;
    for (int k = 0; k < 4; ++k) {
        const C p = -std::exp(C(0, PI * (2 * k - 3) / 8.0)), hp = warped / p;
        prod_p *= -p;
        prod_b *= 4.0 - hp;
        pz[k] = (4.0 + hp) / (4.0 - hp);
    }
    const double gain = (1.0 / prod_p).real() * (std::pow(4.0, 4) / prod_b).real();

    std::array<C, 2> pole = {pz[0], pz[1]};
    if (std::fabs(1 - std::abs(pole[0])) < std::fabs(1 - std::abs(pole[1]))) std::swap(pole[0], pole[1]);
    std::array<Section, 2> sos;
    for (int s = 0; s < 2; ++s) {
        const double g = s == 0 ? gain : 1.0;
        sos[s] = {g, -2 * g, g, 1.0, -2 * pole[s].real(), std::norm(pole[s])};
    }
    return sos;
}

void sosfilt(const std::array<Section, 2> & sos, std::vector<double> & x, std::array<std::array<double, 2>, 2> z) {
    for (double & v : x) {
        double cur = v;
        for (int s = 0; s < 2; ++s) {
            const Section & c = sos[s];
            const double next = c[0] * cur + z[s][0];
            z[s][0] = c[1] * cur - c[4] * next + z[s][1];
            z[s][1] = c[2] * cur - c[5] * next;
            cur = next;
        }
        v = cur;
    }
}

std::vector<float> level(const std::vector<float> & y, int sr) {
    constexpr size_t PAD = 15;
    if (y.size() <= PAD) throw Refusal("the recording is silent");
    const std::array<Section, 2> sos = highpass(sr);

    std::array<std::array<double, 2>, 2> zi;
    double scale = 1.0;
    for (int s = 0; s < 2; ++s) {
        const Section & c = sos[s];
        const double b0 = c[0] / c[3], b1 = c[1] / c[3], b2 = c[2] / c[3], a1 = c[4] / c[3], a2 = c[5] / c[3];
        const double B0 = b1 - a1 * b0, B1 = b2 - a2 * b0, z0 = (B0 + B1) / (1 + a1 + a2);
        zi[s] = {scale * z0, scale * (B1 - a2 * z0)};
        scale *= (c[0] + c[1] + c[2]) / (c[3] + c[4] + c[5]);
    }
    const size_t n = y.size();
    std::vector<double> ext;
    ext.reserve(n + 2 * PAD);
    for (size_t k = PAD; k >= 1; --k) ext.push_back(2.0 * y[0] - y[k]);
    for (const float v : y) ext.push_back(v);
    for (size_t k = 2; k <= PAD + 1; ++k) ext.push_back(2.0 * y[n - 1] - y[n - k]);
    const auto times = [&](double v) {
        std::array<std::array<double, 2>, 2> z = zi;
        for (auto & s : z) s = {s[0] * v, s[1] * v};
        return z;
    };
    sosfilt(sos, ext, times(ext.front()));
    std::reverse(ext.begin(), ext.end());
    sosfilt(sos, ext, times(ext.front()));
    std::reverse(ext.begin(), ext.end());
    double sum = 0, peak = 0;
    for (size_t i = PAD; i < PAD + n; ++i) sum += ext[i] * ext[i];
    const double g = std::pow(10.0, -25.0 / 20) / std::max(std::sqrt(sum / (double) n), 1e-9);
    for (size_t i = PAD; i < PAD + n; ++i) peak = std::max(peak, std::fabs(ext[i] * g));
    const double top = peak > 0.97 ? 0.97 / peak : 1.0;
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = (float) (top < 1.0 ? ext[PAD + i] * g * top : ext[PAD + i] * g);
    return out;
}

struct Timer {
    const Model & m;
    Generator & gen;
    const VoiceEncoder & enc;
    std::mutex & mu;
    const std::string & iso;
    bool within;

    mutable std::vector<float> last_y{}, last_latents{};
    mutable std::vector<std::string> last_words{};
    mutable int last_sr = 0;
    mutable double last_match = 1;
    mutable Spans last_spans{};

    Spans operator()(const std::vector<float> & y, int sr, const std::vector<std::string> & words,
                     std::vector<float> * latents = nullptr, double * match = nullptr) const {
        if (!y.empty() && last_sr == sr && last_words == words && last_y.size() == y.size() &&
            std::memcmp(last_y.data(), y.data(), y.size() * sizeof(float)) == 0) {
            if (latents) *latents = last_latents;
            if (match) *match = last_match;
            return last_spans;
        }
        const int esr = enc.sample_rate();
        const std::vector<float> pcm = resample(y.data(), y.size(), sr, esr);
        if (pcm.empty()) throw Refusal("the recording is silent");
        const double dur = (double) pcm.size() / esr;
        std::pair<double, double> bound;
        bool bounded = false;
        if (within) {
            const std::vector<float> lv = to_rms(pcm);
            double s = 0, e = 0;
            if (find_speech(lv.data(), lv.size(), esr, &s, &e)) {
                bound = {std::max(0.0, s - 0.08), std::min(dur, e + 0.1)};
                bounded = true;
            }
        }
        std::lock_guard<std::mutex> lock(mu);
        std::vector<float> Y = enc.encode(gen.compute(), pcm.data(), pcm.size());
        const int frames = (int) (Y.size() / 512);
        std::vector<float> x((size_t) frames * m.hp.xdim);
        gen.x_of_y(Y.data(), frames, x.data());
        double fit = 1;
        Spans sp = attention_spans(m, gen, iso, words, x.data(), frames, dur, bounded ? &bound : nullptr, &fit);
        last_y = y;
        last_words = words;
        last_sr = sr;
        last_match = fit;
        last_spans = sp;
        last_latents = std::move(Y);
        if (latents) *latents = last_latents;
        if (match) *match = fit;
        return sp;
    }
};

bool placed(const Spans & sp, double * first, double * last) {
    *first = std::numeric_limits<double>::infinity();
    *last = -*first;
    for (const auto & [a, b] : sp)
        if (!std::isnan(a)) {
            *first = std::min(*first, a);
            *last = std::max(*last, b);
        }
    return *first <= *last;
}

MadeVoice prepare(const Timer & time, const std::vector<std::string> & words, const float * x, size_t n, int sr,
                  double speech, std::string * limit) {
    MadeVoice v;
    v.warnings = time.within ? (uint32_t) VOICE_TIMING : 0u;
    std::vector<float> y(x, x + n);
    double first = 0, last = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const Spans sp = time(y, sr, words);
        if (!placed(sp, &first, &last)) throw Refusal(TOO_MANY);
        Stretches loud, any;
        for (const Loose & r : loose_sound(resample(y.data(), y.size(), sr, SR16), sp)) {
            any.emplace_back(r.t0, r.t1);
            if (r.rel >= LOUD_DB && 1000 * (r.t1 - r.t0) >= LOUD_MS) loud.emplace_back(r.t0, r.t1);
        }
        const double dur = (double) y.size() / sr;
        int from = 0, to = 0;
        if (!trim_frames(first, last, (int) std::ceil(dur / F), dur, loud, any, &from, &to)) {
            from = (int) std::floor(first / F);
            to = (int) std::ceil(last / F);
            v.warnings |= VOICE_EDGE_NOISE;
        }
        const size_t b = std::min(y.size(), (size_t) (to * F * sr)), a = std::min(b, (size_t) (from * F * sr));
        y = std::vector<float>(y.begin() + (std::ptrdiff_t) a, y.begin() + (std::ptrdiff_t) b);
    }
    Spans sp;
    for (int round = 0; round < 3; ++round) {
        sp = time(y, sr, words);
        bool done = true;
        for (size_t k = sp.size(); k-- > 0;) {
            const auto [a, b] = sp[k];
            if (std::isnan(a)) continue;
            if (k + 1 < sp.size() && !std::isnan(sp[k + 1].first) && sp[k + 1].first - b > LONG_S) {
                y = splice(y, sr, b + 0.1, sp[k + 1].first - 0.1, KEEP_S);
                done = false;
            } else if (b - a > LONG_S) {
                const size_t i = std::min(y.size(), (size_t) (a * sr)), j = std::max(i, std::min(y.size(), (size_t) (b * sr)));
                const Stretches runs = quiet_runs(y.data() + i, j - i, sr);
                for (size_t r = runs.size(); r-- > 0;) y = splice(y, sr, a + runs[r].first, a + runs[r].second, KEEP_S);
                if (!runs.empty()) done = false;
            }
        }
        if (done) break;
    }
    if (placed(sp, &first, &last) && last - first < SHORT_WORDS_S) {
        const double pre = std::max(0.0, PRE_S - first), post = std::max(0.0, TAIL_S - ((double) y.size() / sr - last));
        std::vector<float> padded = room(y, sr, (size_t) (pre * sr));
        const std::vector<float> after = room(y, sr, (size_t) (post * sr));
        padded.insert(padded.end(), y.begin(), y.end());
        padded.insert(padded.end(), after.begin(), after.end());
        y = std::move(padded);
    }
    y = level(y, sr);

    const int esr = time.enc.sample_rate();
    std::vector<float> y24 = resample(y.data(), y.size(), sr, esr);
    double s = 0, e = 0;
    if (!find_speech(y24.data(), y24.size(), esr, &s, &e)) throw Refusal("the recording is silent");
    if (e - s > MAX_S) {
        char why[96];
        std::snprintf(why, sizeof why, "the recording has %.1f s of speech: use at most 20, best 5 to 8", e - s);
        throw Refusal(why);
    }
    const double from = std::max(0.0, s - 0.1), to = std::min((double) y24.size() / esr, e + 0.45);
    const std::vector<float> cut(y24.begin() + (std::ptrdiff_t) (from * esr), y24.begin() + (std::ptrdiff_t) (to * esr));
    double match = 1;
    sp = time(cut, esr, words, &v.y, &match);
    if (match < MATCH_MIN) v.warnings |= VOICE_TRANSCRIPT;
    v.frames = (int) (v.y.size() / 512);
    for (auto & [a, b] : sp) {
        if (std::isnan(a)) throw Refusal(TOO_MANY);
        if (b - a > WORD_CAP_S) {
            b = a + WORD_CAP_S;
            v.warnings |= VOICE_TIMING;
        }
    }
    for (size_t k = 1; k < sp.size(); ++k)
        if (sp[k].first - sp[k - 1].second < GAP_CLOSE_S) sp[k - 1].second = sp[k].first = (sp[k - 1].second + sp[k].first) / 2;
    placed(sp, &first, &last);
    const int keep = (int) std::ceil((last + TAIL_S) / F);
    if (keep < v.frames && v.frames * F - last > LONG_S) {
        v.frames = keep;
        v.y.resize((size_t) keep * 512);
    }
    try {
        v.stream = timing_stream(sp, v.frames);
    } catch (const std::runtime_error & err) {
        *limit = err.what();
        return {};
    }
    if (speech < WARN_SHORT_S) v.warnings |= VOICE_SHORT;
    if (speech > WARN_LONG_S) v.warnings |= VOICE_LONG;
    return v;
}

}

namespace {

constexpr size_t FFT_N = 256, FFT_HOP = 160;
using Spectrum = std::array<double, FFT_N / 2 + 1>;

std::vector<Spectrum> spectra(const std::vector<float> & x) {
    using C = std::complex<double>;
    std::array<double, FFT_N> win;
    std::array<C, FFT_N / 2> tw;
    double norm = 0;
    for (size_t i = 0; i < FFT_N; ++i) {
        win[i] = 0.5 - 0.5 * std::cos(2 * PI * (double) i / FFT_N);
        norm += win[i] * win[i] * FFT_N;
    }
    for (size_t i = 0; i < FFT_N / 2; ++i) tw[i] = std::polar(1.0, -2 * PI * (double) i / FFT_N);
    std::vector<Spectrum> out(x.size() < FFT_N ? 0 : (x.size() - FFT_N) / FFT_HOP + 1);
    std::array<C, FFT_N> a;
    for (size_t f = 0; f < out.size(); ++f) {
        for (size_t i = 0, r = 0; i < FFT_N; ++i) {
            a[r] = win[i] * x[f * FFT_HOP + i];
            size_t bit = FFT_N >> 1;
            for (; r & bit; bit >>= 1) r ^= bit;
            r |= bit;
        }
        for (size_t len = 2; len <= FFT_N; len *= 2)
            for (size_t i = 0; i < FFT_N; i += len)
                for (size_t k = 0; k < len / 2; ++k) {
                    const C u = a[i + k], v = a[i + k + len / 2] * tw[k * (FFT_N / len)];
                    a[i + k] = u + v;
                    a[i + k + len / 2] = u - v;
                }
        for (size_t k = 0; k <= FFT_N / 2; ++k) out[f][k] = std::norm(a[k]) / norm;
    }
    return out;
}

uint32_t sound_faults(const float * x, size_t n, int sr) {
    constexpr double STEADY_DB = 3, NOISY_DB = 18, NOISY_FLAT = 0.1, PHONE_DB = -38;
    constexpr double ECHO_DB = 11, ECHO_RANGE_DB = 25, DEEP_ECHO_DB = 8;
    constexpr size_t MIN_FRAMES = 100, DROP = 5;
    const std::vector<Spectrum> P = spectra(resample(x, n, sr, SR16));
    const size_t m = P.size();
    if (m < MIN_FRAMES) return 0;
    const auto dB = [](double v) { return 10 * std::log10(v + 1e-20); };
    const auto band = [&](size_t f, double lo, double hi) {
        double s = 0;
        for (size_t k = (size_t) (lo / 62.5); k < (size_t) (hi / 62.5); ++k) s += P[f][k];
        return s;
    };
    std::vector<double> all(m), level(m);
    for (size_t f = 0; f < m; ++f) all[f] = band(f, 125, 7500);
    for (size_t f = 0; f < m; ++f) level[f] = dB((all[f ? f - 1 : 0] + all[f] + all[std::min(f + 1, m - 1)]) / 3);
    const double top = percentile(level, 95), range = top - percentile(level, 10);
    if (top < -90) return 0;
    if (range < STEADY_DB) throw Refusal("the recording has no speech, only a steady sound");
    uint32_t faults = 0;

    std::vector<double> flat;
    double low = 0, high = 0;
    for (size_t f = 0; f < m; ++f) {
        low += band(f, 3000, 3812.5) / 13;
        high += band(f, 4625, 7000) / 38;
        if (level[f] <= top - 25) continue;
        double logs = 0, sum = 0;
        for (size_t k = 2; k < 120; ++k) {
            logs += std::log(P[f][k] + 1e-20);
            sum += P[f][k] + 1e-20;
        }
        flat.push_back(std::exp(logs / 118) / (sum / 118));
    }
    const bool hiss = percentile(flat, 50) > NOISY_FLAT;
    if (range < NOISY_DB && hiss) faults |= VOICE_NOISY;
    if (dB(high) - dB(low) < PHONE_DB) faults |= VOICE_PHONE;

    double drop = 0;
    for (double lo = 250; lo < 4000; lo *= 2) {
        std::vector<double> l(m), falls;
        for (size_t f = 0; f < m; ++f) l[f] = dB(band(f, lo, 2 * lo));
        const double loud = percentile(l, 95) - 15;
        for (size_t f = 0; f + DROP < m; ++f)
            if (l[f] > loud) falls.push_back(l[f] - l[f + DROP]);
        if (falls.empty()) return faults;
        drop += percentile(falls, 97) / 4;
    }
    if (!hiss && drop < (range > ECHO_RANGE_DB ? ECHO_DB : DEEP_ECHO_DB)) faults |= VOICE_ECHO;
    return faults;
}

}

MadeVoice make_voice(const Model & m, Generator & gen, const VoiceEncoder & enc, std::mutex & mu,
                     const std::string & iso, const std::vector<std::string> & words, const float * x, size_t n, int sr) {

    const double frames = std::ceil(((double) n / sr + PRE_S + TAIL_S) / F) + 1;
    if ((double) words.size() > frames) throw Refusal(TOO_MANY);
    size_t pieces = 0;
    for (const std::vector<int32_t> & w : unit_ids(m, words)) pieces += w.size();
    if ((double) pieces > MAX_PIECES * frames) throw Refusal("the transcript is too long for the recording's length");
    const std::vector<float> lv = to_rms(std::vector<float>(x, x + n));
    double s = 0, e = 0;
    const double speech = find_speech(lv.data(), lv.size(), sr, &s, &e) ? e - s : 0.0;
    const uint32_t faults = sound_faults(x, n, sr);
    std::string limit;
    MadeVoice v = prepare(Timer{m, gen, enc, mu, iso, false}, words, x, n, sr, speech, &limit);
    if (!limit.empty()) {
        limit.clear();
        v = prepare(Timer{m, gen, enc, mu, iso, true}, words, x, n, sr, speech, &limit);
        if (!limit.empty()) throw Refusal(limit);
    }
    v.warnings |= faults;
    return v;
}

}
