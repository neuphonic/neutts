#include "neutts_mini.h"

#include "minitts/minidec.h"
#include "minitts/minitts.h"
#include "minitts/voice_encoder.h"
#include "minitts/voice_make.h"
#include "neurun/backend.h"
#include "neurun/coreml.h"
#include "neurun/matmul.h"
#include "neurun/memory.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
#if defined(__linux__)
#include <unistd.h>
#endif

#ifndef MTTS_VERSION
#define MTTS_VERSION "0.0.0"
#endif

namespace {

using clk = std::chrono::steady_clock;
double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

thread_local std::string g_error;

struct Error : std::runtime_error {
    mtts_status status;
    Error(mtts_status s, const std::string & what) : std::runtime_error(what), status(s) {}
};

struct NoWords : Error {
    NoWords() : Error(MTTS_ERR_INVALID_ARG, "the text has no word to speak") {}
};

mtts_status fail(mtts_status s, const std::string & what) {
    g_error = what;
    return s;
}

template <typename F>
mtts_status guarded(mtts_status on_error, F && f) {
    try {
        g_error.clear();
        f();
        return MTTS_OK;
    } catch (const Error & e) {
        return fail(e.status, e.what());
    } catch (const std::bad_alloc &) {
        return fail(MTTS_ERR_OUT_OF_MEMORY, "out of memory");
    } catch (const std::exception & e) {
        return fail(on_error, e.what());
    } catch (...) {
        return fail(MTTS_ERR_INTERNAL, "unknown error");
    }
}

void need_file(const char * path, mtts_status missing, const char * what) {
    struct stat st;
    if (!path || !*path) throw Error(MTTS_ERR_INVALID_ARG, std::string("no ") + what + " path");
    if (::stat(path, &st) != 0) throw Error(missing, std::string("no ") + what + " at " + path);
}

std::string iso_of(const char * language) {
    std::string iso = language ? language : "";
    iso = iso.substr(0, iso.find_first_of("-_"));
    std::transform(iso.begin(), iso.end(), iso.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return iso;
}

}

struct mtts_engine {
    std::unique_ptr<minitts::Model> model;
    std::unique_ptr<minitts::Decoder> dec;
    std::unique_ptr<minitts::Generator> gen;
    int chunk = 72;
    int dec_threads = 0;
    bool trim = true;
    bool generate_pause = false;
    std::mutex mu;
    std::unique_ptr<neurun::Compute> side;
    std::atomic<int> coreml{MTTS_COREML_NONE};
    std::atomic<bool> closing{false};

    std::thread later;

    static constexpr int WARM_PERIOD_MS = 2000, PREPARE_SPIN_MS = 500;
    std::thread warm;
    std::mutex warm_mu;
    std::condition_variable warm_cv;
    int keep_warm_ms = 20000;
    std::chrono::steady_clock::time_point warm_until{}, last_end{};
    bool warm_now = false, warm_stop = false;
    std::vector<std::thread> spin;
    std::atomic<int> requests{0}, spinning{0};
    std::atomic<int64_t> spin_until{0};
    mtts_engine() = default;
    mtts_engine(const mtts_engine &) = delete;
    mtts_engine & operator=(const mtts_engine &) = delete;
    ~mtts_engine() {
        closing = true;
        {
            std::lock_guard<std::mutex> lk(warm_mu);
            warm_stop = true;
        }
        warm_cv.notify_all();
        if (warm.joinable()) warm.join();
        spin_until = 0;
        for (std::thread & t : spin) t.join();
        if (later.joinable()) later.join();
    }
};

struct mtts_voice {
    mtts_engine * engine = nullptr;
    minitts::Voice voice;
    std::vector<std::string> units;
    minitts::Decoder::State warm;

    mutable std::vector<minitts::Decoder::State> pause_states;
};

struct mtts_result {
    std::vector<float> audio;
    std::vector<std::string> words;
    std::vector<std::pair<double, double>> times;
    std::vector<int32_t> stream;
    std::vector<float> frames;
    int frame_dim = 0;
    mtts_stats stats{};

    double ttfa_ms = -1, ttfa_prefill_ms = 0, ttfa_word_ms = 0, ttfa_steps_ms = 0, ttfa_decode_ms = 0;
    int chunks = 0;
};

namespace {

void set_pause(mtts_engine & e) {
    e.gen->prefill_pause(e.generate_pause || !e.trim ? std::vector<float>() : minitts::pause_stand_in(*e.model));
}

struct Request {
    std::vector<std::string> units;
    minitts::Prompt p;
};

Request make_request(const mtts_engine & e, const mtts_voice & v, const char * text, const char * language) {
    const std::string iso = iso_of(language);
    if (e.model->lang_index(iso) < 0)
        throw Error(MTTS_ERR_UNSUPPORTED_LANGUAGE, "language '" + std::string(language) + "' isn't one of the model's");
    Request q;
    const std::string norm = minitts::quote_map(text);
    q.units = minitts::whitespace_units(norm);
    q.p = minitts::make_prompt(*e.model, iso, v.units, norm, q.units);
    if (q.p.n_units <= 0) throw NoWords();

    const double cap = e.model->settings.max_frames_cap, spf = e.dec->samples_per_frame(), sr = e.dec->sample_rate();
    if (q.p.typical_frames > 1.5 * cap) {
        char why[160];
        std::snprintf(why, sizeof why, "the text is too long: about %.0f s of speech, and one request speaks at most %.0f s: split it",
                      q.p.typical_frames * spf / sr, cap * spf / sr);
        throw Error(MTTS_ERR_INVALID_ARG, why);
    }
    return q;
}

size_t lead_cut(bool trim, double first_start, size_t samples, int sr) {
    if (!trim || !(first_start > 0.0)) return 0;
    const double s = std::nearbyint(first_start * 1e4) / 1e4;
    return std::min(samples, (size_t) std::nearbyint(s * sr));
}

bool lead_skip() {
    static const bool on = [] {
        const char * env = ((const char *) 0);
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return on;
}

std::vector<std::string> word_texts(const std::vector<std::string> & units) {
    std::vector<int> heads;
    for (int i = 0; i < (int) units.size(); ++i)
        if (!minitts::is_nonspeech(units[i])) heads.push_back(i);
    if (!heads.empty()) heads[0] = 0;
    std::vector<std::string> out;
    for (size_t w = 0; w < heads.size(); ++w) {
        std::string t;
        const int end = w + 1 < heads.size() ? heads[w + 1] : (int) units.size();
        for (int i = heads[w]; i < end; ++i) t += (t.empty() ? "" : " ") + units[i];
        out.push_back(std::move(t));
    }
    return out;
}

void plan(mtts_plan_fn on_plan, const std::vector<std::string> & texts, void * user) {
    if (!on_plan) return;
    std::vector<const char *> t;
    for (const std::string & w : texts) t.push_back(w.c_str());
    on_plan((int) t.size(), t.data(), user);
}

void fill_result(mtts_result & res, minitts::Result & r, const Request & q, int frame_dim, size_t cut, int sr) {
    const double cut_s = cut / (double) sr;
    std::vector<std::string> texts = word_texts(q.units);
    for (size_t w = 0; w < texts.size() && w < r.units.size(); ++w) {
        res.words.push_back(std::move(texts[w]));
        res.times.emplace_back(r.units[w].first - cut_s, r.units[w].second - cut_s);
    }
    res.stream = std::move(r.stream);
    res.frames = std::move(r.x);
    res.frame_dim = frame_dim;
    mtts_stats & s = res.stats;
    s.frames = r.frames;
    s.frame_cap = q.p.max_frames;
    s.ended = r.eos ? 1 : 0;
    s.words_placed = (int) r.units.size();
    s.words = q.p.n_units;
    s.violations = (int) r.violations.size();
    s.trimmed_s = cut_s;
}

class Streamer : public minitts::Listener {
public:

    Streamer(mtts_engine & e, const mtts_voice & v, const minitts::Prompt & p, const mtts_stream_options & o,
             mtts_audio_fn fn, void * user, clk::time_point t0, mtts_word_fn on_word = nullptr, int word0 = 0,
             double at = 0.0)
        : e_(e), gen_(*e.gen), dec_(*e.dec), fn_(fn), user_(user), t0_(t0), X_(e.model->hp.xdim),
          spf_(e.dec->samples_per_frame()), sr_(e.dec->sample_rate()), mf_(p.max_frames),
          first_(o.first_chunk_frames > 0 ? o.first_chunk_frames : 1), chunk_(o.chunk_frames > 0 ? o.chunk_frames : e.chunk),
          overlap_(o.overlap < 0 ? e.model->steps_on_sme : o.overlap != 0),
          after_(o.gen_threads_after_first < 0 ? (e.model->steps_on_sme ? 1 : 0) : o.gen_threads_after_first),
          voice_(v), warm_(v.warm), st_(v.warm),
          audio_(new float[(size_t) std::max(1, mf_) * spf_]), wfn_(on_word), word0_(word0), at_(at) {
        if (wfn_) texts_ = word_texts(p.units);
        if (!e_.trim) set_cut(0, clk::now());
        if (!overlap_) return;
        if (!e_.side) e_.side = std::make_unique<neurun::Compute>(1);
        xs_.reset(new float[(size_t) std::max(1, mf_) * X_]);
        worker_ = std::thread([this] { work(); });
    }
    ~Streamer() override { stop_worker(); }
    Streamer(const Streamer &) = delete;
    Streamer & operator=(const Streamer &) = delete;

    void generation_started(clk::time_point t) { t_gen_ = t; }
    bool stopped() const { return stopped_; }

    bool step(const minitts::Result & r) override {
        const auto ts = clk::now();
        const int n = (int) (r.x.size() / (size_t) X_);
        if (cut_ < 0) {
            const double fs = minitts::first_unit_start(r.stream, mf_);
            if (fs >= 0.0) set_cut((long) lead_cut(true, fs, SIZE_MAX, sr_), ts);
        }
        if (wfn_) words(r);
        const int avail = n - (n > 0 && dec_.alone_if_last(warm_, n - 1) ? 1 : 0);
        if (first_end_ >= 0 && n >= first_end_ && !have_frames_) { have_frames_ = true; t_frames_ = ts; }
        if (!first_sent_) {
            if (first_end_ >= 0 && avail >= first_end_) {
                pause_k_ = r.pause_frames;
                decode_chunk(r.x.data(), first_end_);
            }
        } else if (!overlap_) {
            while (!stopped_ && avail - decoded_ >= next_) decode_chunk(r.x.data(), decoded_ + next_);
        }
        if (overlap_ && first_sent_ && !stopped_) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                std::copy(r.x.begin() + (std::ptrdiff_t) n_ * X_, r.x.begin() + (std::ptrdiff_t) n * X_, xs_.get() + (size_t) n_ * X_);
                n_ = n;
                release_ = avail;
                if (!handed_) {
                    w_st_ = std::move(st_);
                    w_decoded_ = decoded_;
                    w_next_ = next_;
                    handed_ = true;
                }
            }
            cv_.notify_one();
            forward();
        }
        listener_ms_ += ms(ts, clk::now());
        return !stopped_;
    }

    size_t finish(const minitts::Result & r) {
        const auto tf = clk::now();
        if (overlap_) {
            stop_worker();
            if (error_) std::rethrow_exception(error_);
            if (!stopped_ && handed_) send(decoded_);
            dec_ms_ += ms(tf, clk::now());
        }
        if (stopped_) return (size_t) std::max(0L, cut_);
        const int total = r.frames;
        const size_t samples = (size_t) total * spf_;
        const size_t cut = lead_cut(e_.trim, r.units.empty() ? 0.0 : r.units[0].first, samples, sr_);
        if (cut_ >= 0 && std::min((size_t) cut_, samples) != cut)
            throw Error(MTTS_ERR_INTERNAL, "stream: the first word's start differs from the batch's");
        if (cut_ < 0) set_cut((long) cut, tf);
        if (wfn_) say(r.units);
        if (!have_frames_) { have_frames_ = true; t_frames_ = tf; }

        while (!stopped_ && decoded_ < total) {
            const int b = first_sent_ ? std::min(total, decoded_ + next_) : std::max(decoded_ + 1, std::min(total, first_end_));
            decode_chunk(r.x.data(), b, b == total && dec_.alone_if_last(warm_, total - 1));
        }
        if (!stopped_ && sent_ < samples) send(total);
        return cut;
    }

    std::vector<float> audio(size_t from) const {
        from = std::min(from, sent_);
        return std::vector<float>(audio_.get() + from, audio_.get() + sent_);
    }

    void stats(mtts_result & res, const minitts::Result & r) const {
        res.chunks = chunks_;
        if (chunks_ > 0) {
            const clk::time_point tg = std::min(t_gen_, t_first_), tw = std::min(std::max(t_word_, tg), t_first_);
            res.ttfa_ms = ms(t0_, t_first_);
            res.ttfa_prefill_ms = ms(t0_, tg);
            res.ttfa_word_ms = ms(tg, tw);
            const clk::time_point tf = std::min(std::max(tw, t_frames_), t_first_);
            res.ttfa_steps_ms = ms(tw, tf);
            res.ttfa_decode_ms = ms(tf, t_first_);
        }
        res.stats.gen_ms = std::max(0.0, r.gen_ms - listener_ms_);
        res.stats.decode_ms = dec_ms_;
    }

private:
    void set_cut(long cut, clk::time_point t) {
        cut_ = cut;
        first_end_ = (int) (cut / spf_) + first_;
        t_word_ = t;
    }

    int grow(int k) const { return std::min(2 * k, chunk_); }

    void words(const minitts::Result & r) {
        if (cut_ < 0 || stopped_) return;
        bool end = false;
        for (size_t i = seen_; i < r.stream.size(); ++i) end = end || (r.stream[i] >= minitts::END0 && r.stream[i] < minitts::DUR0);
        seen_ = r.stream.size();
        if (!end) return;
        viol_.clear();
        minitts::parse_stream(r.stream, units_, viol_);
        say(units_);
    }

    void say(const std::vector<std::pair<double, double>> & units) {
        if (cut_ < 0 || stopped_) return;
        const double cut_s = (size_t) cut_ / (double) sr_;
        for (; said_ < texts_.size() && said_ < units.size(); ++said_)
            wfn_(word0_ + (int) said_, texts_[said_].c_str(), (units[said_].first - cut_s) + at_,
                 (units[said_].second - cut_s) + at_, user_);
    }

    void decode_chunk(const float * x, int b, bool last_alone = false) {
        if (b <= decoded_) return;
        const auto td = clk::now();
        const bool first = !first_sent_;
        neurun::Compute & c = gen_.compute();
        const int had = c.active_threads();
        c.use_threads(e_.dec_threads);

        static const bool pause_ahead = [] {
            const char * env = ((const char *) 0);
            return !(env && env[0] == '0' && env[1] == '\0');
        }();
        if (first && pause_ahead && decoded_ == 0 && pause_k_ > 0 && pause_k_ <= 8 && pause_k_ < b) {
            std::vector<minitts::Decoder::State> & ps = voice_.pause_states;
            while ((int) ps.size() < pause_k_) {
                minitts::Decoder::State s = ps.empty() ? voice_.warm : ps.back();
                std::vector<float> y(512), in(512), au((size_t) spf_);
                gen_.output_y(x + (size_t) ps.size() * X_, 1, y.data());
                dec_.latent_in(c, y.data(), 1, nullptr, in.data());
                dec_.decode_cpu(c, s, in.data(), 1, au.data(), e_.chunk);
                ps.push_back(std::move(s));
            }
            st_ = ps[(size_t) pause_k_ - 1];
            decoded_ = pause_k_;
        }
        const long from = (long) decoded_ * spf_;
        decode(c, st_, x + (size_t) decoded_ * X_, decoded_, b, last_alone, lead_skip() && cut_ > from ? cut_ - from : 0);

        c.use_threads(first && after_ > 0 ? std::min(after_, had) : had);
        decoded_ = b;
        dec_ms_ += ms(td, clk::now());
        send(b);
        next_ = grow(first ? first_ : next_);
    }

    void decode(neurun::Compute & c, minitts::Decoder::State & st, const float * x, int a, int b, bool last_alone,
                long skip = 0) const {
        const int n = b - a;
        std::vector<float> y((size_t) n * 512), in((size_t) n * 512);
        gen_.output_y(x, n, y.data());
        dec_.latent_in(c, y.data(), n, nullptr, in.data());
        dec_.decode_more(c, st, in.data(), n, audio_.get() + (size_t) a * spf_, e_.chunk, last_alone, skip);
    }

    void send(int b) {
        const size_t to = (size_t) b * spf_;
        if (cut_ < 0 || stopped_) return;
        const size_t from = std::max(sent_, (size_t) cut_);
        if (to <= from) return;
        const bool first = !first_sent_;
        if (first) t_first_ = clk::now();
        first_sent_ = true;
        ++chunks_;
        sent_ = to;
        if (!fn_(audio_.get() + from, to - from, user_)) stopped_ = true;

        if (first) gen_.start_next();
    }

    void forward() {
        int d;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (error_) std::rethrow_exception(error_);
            d = w_decoded_;
        }
        decoded_ = d;
        send(d);
    }

    void work() {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(side_qos(), 0);
#endif
        std::vector<float> xg;
        try {
            for (;;) {
                int a, b;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] { return quit_ || (handed_ && release_ - w_decoded_ >= w_next_); });
                    if (quit_) return;
                    a = w_decoded_;
                    b = a + w_next_;
                    w_next_ = grow(w_next_);
                    xg.assign(xs_.get() + (size_t) a * X_, xs_.get() + (size_t) b * X_);
                }
                decode(*e_.side, w_st_, xg.data(), a, b, false);
                std::lock_guard<std::mutex> lk(mu_);
                w_decoded_ = b;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            error_ = std::current_exception();
        }
    }

#if defined(__APPLE__)

    qos_class_t side_qos() const {
        const int steps = after_ > 0 ? std::min(after_, gen_.gen_threads()) : gen_.gen_threads();
        return steps < neurun::performance_cores() ? QOS_CLASS_USER_INITIATED : QOS_CLASS_BACKGROUND;
    }
#endif

    void stop_worker() {
        if (!worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_one();
        worker_.join();
        if (!handed_) return;
        st_ = std::move(w_st_);
        decoded_ = w_decoded_;
        next_ = w_next_;
    }

    mtts_engine & e_;
    minitts::Generator & gen_;
    const minitts::Decoder & dec_;
    mtts_audio_fn fn_;
    void * user_;
    const clk::time_point t0_;
    const int X_, spf_, sr_, mf_, first_, chunk_;
    const bool overlap_;
    const int after_;
    const mtts_voice & voice_;
    int pause_k_ = 0;
    const minitts::Decoder::State & warm_;
    minitts::Decoder::State st_;
    std::unique_ptr<float[]> audio_;
    int decoded_ = 0;
    int next_ = 0;
    long cut_ = -1;
    int first_end_ = -1;
    size_t sent_ = 0;
    bool first_sent_ = false, stopped_ = false, have_frames_ = false;
    int chunks_ = 0;
    clk::time_point t_gen_{}, t_word_{}, t_frames_{}, t_first_{};
    double listener_ms_ = 0, dec_ms_ = 0;

    std::mutex mu_;
    std::condition_variable cv_;
    std::unique_ptr<float[]> xs_;
    int n_ = 0, release_ = 0, w_decoded_ = 0, w_next_ = 0;
    bool quit_ = false, handed_ = false;
    std::exception_ptr error_;
    minitts::Decoder::State w_st_;
    std::thread worker_;

    mtts_word_fn wfn_;
    const int word0_;
    const double at_;
    std::vector<std::string> texts_;
    size_t seen_ = 0, said_ = 0;
    std::vector<std::pair<double, double>> units_;
    std::vector<std::string> viol_;
};

void keep_warm(mtts_engine & e) {
    std::unique_lock<std::mutex> lk(e.warm_mu);
    while (!e.warm_stop) {
        const auto now = clk::now();
        if (!e.warm_now && now >= e.warm_until) {
            e.warm_cv.wait(lk);
            continue;
        }
        if (!e.warm_now) {
            e.warm_cv.wait_for(lk, std::chrono::milliseconds(mtts_engine::WARM_PERIOD_MS));
            if (e.warm_stop) break;
            const auto t = clk::now();
            if (!e.warm_now && (t >= e.warm_until || ms(e.last_end, t) < mtts_engine::WARM_PERIOD_MS / 2)) continue;
        }
        e.warm_now = false;
        lk.unlock();
        {
            std::unique_lock<std::mutex> el(e.mu, std::try_to_lock);
            if (el.owns_lock() && !e.closing) {
                e.gen->coreml_wake();
                e.dec->coreml_wake();
            }
        }
        lk.lock();
    }
}

void spin_from_now(mtts_engine & e) {
    e.spin_until = (clk::now() + std::chrono::milliseconds(mtts_engine::PREPARE_SPIN_MS)).time_since_epoch().count();
    if (e.spinning.load() > 0) return;
    for (std::thread & t : e.spin) t.join();
    e.spin.clear();
    const int n = std::max(1, e.gen->gen_threads());
    e.spinning = n;
    for (int i = 0; i < n; ++i)
        e.spin.emplace_back([&e] {
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
            volatile uint64_t x = 0;
            while (e.requests.load(std::memory_order_relaxed) == 0 &&
                   clk::now().time_since_epoch().count() < e.spin_until.load(std::memory_order_relaxed))
                x = x + 1;
            --e.spinning;
        });
}

struct Requesting {
    std::atomic<int> & n;
    explicit Requesting(std::atomic<int> & r) : n(r) { ++n; }
    ~Requesting() { --n; }
};

void warm_from_now(mtts_engine & e, bool now) {
    {
        std::lock_guard<std::mutex> lk(e.warm_mu);
        if ((!now && e.keep_warm_ms <= 0) || e.coreml.load() != MTTS_COREML_IN_USE) return;
        const auto t = clk::now();
        e.warm_until = std::max(e.warm_until, t + std::chrono::milliseconds(std::max(0, e.keep_warm_ms)));
        if (now) {
            e.warm_now = true;
            spin_from_now(e);
        } else {
            e.last_end = t;
        }
        if (!e.warm.joinable()) e.warm = std::thread([&e] {
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
            keep_warm(e);
        });
    }
    e.warm_cv.notify_all();
}

std::vector<std::string> split_sentences(const std::string & text, bool keep_marks = false) {
    static const char * const closers[] = {"\"", "'", ")", "]", "}", "\xc2\xbb", "\xe2\x80\x9d", "\xe2\x80\x99",
                                           "\xe3\x80\x8d", "\xe3\x80\x8f", "\xef\xbc\x89"};
    static const char * const ends[] = {".", "!", "?", "\xe2\x80\xa6", "\xe3\x80\x82", "\xef\xbc\x81", "\xef\xbc\x9f"};
    auto ends_with = [](const std::string & s, size_t n, const char * t) {
        const size_t k = std::strlen(t);
        return n >= k && s.compare(n - k, k, t) == 0;
    };
    std::vector<std::string> out;
    std::string cur;
    for (const std::string & u : minitts::whitespace_units(text)) {
        if (keep_marks && cur.empty() && !out.empty() && minitts::is_nonspeech(u)) {
            out.back() += " " + u;
            continue;
        }
        cur += (cur.empty() ? "" : " ") + u;
        size_t n = u.size();
        for (bool more = true; more;) {
            more = false;
            for (const char * c : closers)
                if (ends_with(u, n, c)) {
                    n -= std::strlen(c);
                    more = true;
                    break;
                }
        }
        bool end = false;
        for (const char * c : ends) end = end || ends_with(u, n, c);
        if (end) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

std::vector<std::string> split_clauses(const std::string & text) {
    static const char * const ends[] = {",", ";", ":", "\xe3\x80\x81", "\xef\xbc\x8c", "\xef\xbc\x9b", "\xef\xbc\x9a"};
    std::vector<std::string> out;
    std::string cur;
    for (const std::string & u : minitts::whitespace_units(text)) {
        cur += (cur.empty() ? "" : " ") + u;
        for (const char * c : ends) {
            const size_t k = std::strlen(c);
            if (u.size() >= k && u.compare(u.size() - k, k, c) == 0) {
                out.push_back(cur);
                cur.clear();
                break;
            }
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

void append_part(mtts_result & all, const mtts_result & one, int sr, bool first) {
    mtts_stats & m = all.stats;
    const double at = all.audio.size() / (double) sr;
    all.audio.insert(all.audio.end(), one.audio.begin(), one.audio.end());
    for (size_t w = 0; w < one.words.size(); ++w) {
        all.words.push_back(one.words[w]);
        all.times.emplace_back(one.times[w].first + at, one.times[w].second + at);
    }
    all.stream.insert(all.stream.end(), one.stream.begin(), one.stream.end());
    all.frames.insert(all.frames.end(), one.frames.begin(), one.frames.end());
    all.frame_dim = one.frame_dim;
    all.chunks += one.chunks;
    const mtts_stats & os = one.stats;
    if (first) {
        all.ttfa_ms = one.ttfa_ms;
        all.ttfa_prefill_ms = one.ttfa_prefill_ms;
        all.ttfa_word_ms = one.ttfa_word_ms;
        all.ttfa_steps_ms = one.ttfa_steps_ms;
        all.ttfa_decode_ms = one.ttfa_decode_ms;
        m.trimmed_s = os.trimmed_s;
        m.ended = os.ended;
    }
    m.frames += os.frames;
    m.frame_cap += os.frame_cap;
    m.ended = m.ended && os.ended;
    m.words_placed += os.words_placed;
    m.words += os.words;
    m.violations += os.violations;
    m.gen_ms += os.gen_ms;
    m.decode_ms += os.decode_ms;
}

struct LongText {
    const char * iso;
    double above, part;
};
constexpr LongText LONG_TEXT[] = {{"zh", 19.0, 15.0}, {"ja", 26.5, 20.0}};

std::vector<std::string> long_text_parts(const mtts_engine & e, const mtts_voice & v, const Request & whole,
                                         const char * text, const char * language) {
    const std::string iso = iso_of(language);
    const LongText * lt = nullptr;
    for (const LongText & l : LONG_TEXT)
        if (iso == l.iso) lt = &l;
    const double fps = e.dec->sample_rate() / (double) e.dec->samples_per_frame();
    if (!lt || whole.p.typical_frames <= lt->above * fps) return {};
    auto seconds = [&](const std::string & s) {
        try {
            return make_request(e, v, s.c_str(), language).p.typical_frames / fps;
        } catch (const NoWords &) {
            return 0.0;
        }
    };

    std::vector<std::string> pieces;
    std::vector<double> len;
    double sum = 0;
    auto add = [&](const std::string & s, double t) {
        pieces.push_back(s);
        len.push_back(t);
        sum += t;
    };
    for (const std::string & s : split_sentences(text)) {
        const double t = seconds(s);
        if (t <= lt->above) {
            add(s, t);
            continue;
        }
        for (const std::string & c : split_clauses(s)) {
            const double tc = seconds(c);
            if (tc <= lt->above) {
                add(c, tc);
                continue;
            }
            const std::vector<std::string> u = minitts::whitespace_units(c);
            const size_t m = std::min(u.size(), (size_t) std::ceil(tc / lt->part));
            for (size_t j = 0; j < m; ++j) {
                std::string r;
                for (size_t i = j * u.size() / m; i < (j + 1) * u.size() / m; ++i) r += (r.empty() ? "" : " ") + u[i];
                add(r, seconds(r));
            }
        }
    }
    if (pieces.size() < 2 || sum <= 0) return {};

    const int n = std::max(1, (int) std::ceil(sum / lt->part));
    std::vector<std::string> parts;
    double at = 0;
    int cur = -1;
    for (size_t i = 0; i < pieces.size(); ++i) {
        const int k = std::min(n - 1, (int) ((at + len[i] / 2) * n / sum));
        if (k != cur) parts.push_back(pieces[i]);
        else parts.back() += " " + pieces[i];
        cur = k;
        at += len[i];
    }
    return parts;
}

const Request * within_budget(const Request & q, int budget, size_t samples, int spf, std::optional<Request> & lowered) {
    const int left = budget - (int) ((samples + spf - 1) / spf);
    if (budget <= 0 || q.p.max_frames <= left) return &q;
    if (left < 50) return nullptr;
    lowered = q;
    lowered->p.max_frames = left;
    return &*lowered;
}

void synthesize_request(mtts_engine & e, const mtts_voice & v, const Request & q, uint64_t seed, mtts_result & res) {
    const minitts::Decoder & dec = *e.dec;
    minitts::Generator & gen = *e.gen;
    minitts::NativeDraws draws(seed);
    minitts::Result r = gen.generate(q.p, v.voice, draws);
    const auto t2 = clk::now();
    const int spf = dec.samples_per_frame(), sr = dec.sample_rate();
    std::vector<float> audio((size_t) r.frames * spf);
    const size_t cut = lead_cut(e.trim, r.units.empty() ? 0.0 : r.units[0].first, audio.size(), sr);
    if (r.frames) {
        minitts::Decoder::State s = v.warm;
        std::vector<float> y((size_t) r.frames * 512), in((size_t) r.frames * 512);

        gen.output_y(r.x.data(), r.frames, y.data(), true);
        dec.latent_in(gen.compute(), y.data(), r.frames, nullptr, in.data());

        dec.decode_frames(gen.compute(), s, in.data(), r.frames, audio.data(), e.chunk, lead_skip() ? (int64_t) cut : 0);
    }
    res.audio.assign(audio.begin() + (std::ptrdiff_t) cut, audio.end());
    fill_result(res, r, q, e.model->hp.xdim, cut, sr);
    res.stats.prefill_ms = r.prefill_ms;
    res.stats.gen_ms = r.gen_ms;
    res.stats.decode_ms = ms(t2, clk::now());
}

void synthesize_parts(mtts_engine & e, const mtts_voice & v, const std::vector<std::string> & parts,
                      const char * language, uint64_t seed, mtts_result & res) {
    const int sr = e.dec->sample_rate(), budget = e.model->settings.max_frames_cap;
    double prefill_ms = 0;
    bool first = true;
    for (const std::string & part : parts) {
        std::optional<Request> q, lowered;
        try {
            q = make_request(e, v, part.c_str(), language);
        } catch (const NoWords &) {
            continue;
        }
        const Request * in = within_budget(*q, budget, res.audio.size(), e.dec->samples_per_frame(), lowered);
        if (!in) {
            res.stats.ended = 0;
            break;
        }
        mtts_result one;
        synthesize_request(e, v, *in, seed, one);
        append_part(res, one, sr, first);
        prefill_ms += one.stats.prefill_ms;
        first = false;
    }
    if (first) throw Error(MTTS_ERR_INVALID_ARG, "the text has no word to speak");
    res.stats.prefill_ms = prefill_ms;
}

void stream_sentences(mtts_engine & e, const mtts_voice & v, const std::vector<std::string> & parts,
                      const char * language, uint64_t seed, const mtts_stream_options & o, mtts_audio_fn on_audio,
                      mtts_plan_fn on_plan, mtts_word_fn on_word, void * user, std::unique_ptr<mtts_result> & res,
                      int budget) {
    const minitts::Model & model = *e.model;
    minitts::Generator & gen = *e.gen;
    const auto t0 = clk::now();

    std::vector<std::optional<Request>> qs(parts.size());
    std::vector<char> none(parts.size(), 0);
    auto request = [&](size_t k) -> const minitts::Prompt * {
        if (!qs[k] && !none[k]) {
            try {
                qs[k] = make_request(e, v, parts[k].c_str(), language);
            } catch (const NoWords &) {
                none[k] = 1;
            }
        }
        return qs[k] ? &qs[k]->p : nullptr;
    };
    size_t k0 = 0;
    while (k0 < parts.size() && !request(k0)) ++k0;
    if (k0 == parts.size()) throw Error(MTTS_ERR_INVALID_ARG, "the text has no word to speak");
    const auto t1 = clk::now();
    if (on_plan) {
        std::vector<std::string> texts;
        for (const std::string & part : parts) {
            const std::vector<std::string> units = minitts::whitespace_units(minitts::quote_map(part));
            if (std::all_of(units.begin(), units.end(), [](const std::string & u) { return minitts::is_nonspeech(u); }))
                continue;
            for (std::string & w : word_texts(units)) texts.push_back(std::move(w));
        }
        plan(on_plan, texts, user);
    }
    struct Drop {
        minitts::Generator & g;
        ~Drop() { g.drop_next(); }
    } drop{gen};
    res = std::make_unique<mtts_result>();
    const int sr = e.dec->sample_rate();
    mtts_stats & m = res->stats;
    double prefill_ms = 0;
    bool first = true;
    for (size_t k = k0; k < parts.size(); ++k) {
        gen.wait_next();
        if (!request(k)) continue;
        std::optional<Request> lowered;
        const Request * in = within_budget(*qs[k], budget, res->audio.size(), e.dec->samples_per_frame(), lowered);
        if (!in) {
            m.ended = 0;
            break;
        }
        const Request & q = *in;
        const clk::time_point tk = first ? t0 : clk::now(), tq = first ? t1 : tk;
        Streamer s(e, v, q.p, o, on_audio, user, tk, on_word, (int) res->words.size(), res->audio.size() / (double) sr);
        if (k + 1 < parts.size()) gen.set_next([&request, k] { return request(k + 1); }, &v.voice);
        minitts::NativeDraws draws(seed);
        minitts::Result r = gen.generate(q.p, v.voice, draws, false, nullptr, 0, &s);
        s.generation_started(tq + std::chrono::duration_cast<clk::duration>(
                                      std::chrono::duration<double, std::milli>(r.prefill_ms)));
        const size_t cut = s.finish(r);
        mtts_result one;
        one.audio = s.audio(cut);
        fill_result(one, r, q, model.hp.xdim, cut, sr);
        s.stats(one, r);
        append_part(*res, one, sr, first);
        first = false;
        prefill_ms += r.prefill_ms;

        if (s.stopped() || (budget <= 0 && !r.eos)) break;
    }
    m.tokenize_ms = ms(t0, t1);
    m.prefill_ms = prefill_ms;
    m.total_ms = ms(t0, clk::now());
    m.audio_s = res->audio.size() / (double) sr;
    m.mem_mb = neurun::memory_now_mb();
    m.peak_mb = neurun::memory_peak_mb();
    m.coreml = gen.coreml_on() || e.dec->coreml_on();
}

int above_slow(const std::vector<int> & caps) {
    if (caps.empty()) return 0;
    const auto [lo, hi] = std::minmax_element(caps.begin(), caps.end());
    if (2 * *lo >= *hi) return (int) caps.size();
    return (int) std::count_if(caps.begin(), caps.end(), [lo = *lo](int c) { return c > lo; });
}

int cores_above_slow() {
#if defined(__linux__)
    std::vector<int> caps;
    const long n = sysconf(_SC_NPROCESSORS_CONF);
    for (long i = 0; i < n; ++i) {
        const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpu_capacity";
        std::FILE * f = std::fopen(path.c_str(), "r");
        if (!f) return 0;
        int c = 0;
        const bool ok = std::fscanf(f, "%d", &c) == 1 && c > 0;
        std::fclose(f);
        if (!ok) return 0;
        caps.push_back(c);
    }
    return above_slow(caps);
#else
    return above_slow({});
#endif
}

static_assert(MTTS_VOICE_SHORT == minitts::VOICE_SHORT && MTTS_VOICE_LONG == minitts::VOICE_LONG &&
                  MTTS_VOICE_EDGE_NOISE == minitts::VOICE_EDGE_NOISE && MTTS_VOICE_TIMING == minitts::VOICE_TIMING &&
                  MTTS_VOICE_TRANSCRIPT == minitts::VOICE_TRANSCRIPT && MTTS_VOICE_NOISY == minitts::VOICE_NOISY &&
                  MTTS_VOICE_PHONE == minitts::VOICE_PHONE && MTTS_VOICE_ECHO == minitts::VOICE_ECHO,
              "the warnings' bits");

}

extern "C" {

const char * mtts_version(void) { return MTTS_VERSION; }

const char * mtts_status_string(mtts_status s) {
    switch (s) {
        case MTTS_OK: return "ok";
        case MTTS_ERR_INVALID_ARG: return "invalid argument";
        case MTTS_ERR_MODEL_NOT_FOUND: return "file not found";
        case MTTS_ERR_MODEL_INVALID: return "invalid model";
        case MTTS_ERR_VOICE_INVALID: return "invalid voice";
        case MTTS_ERR_UNSUPPORTED_LANGUAGE: return "unsupported language";
        case MTTS_ERR_OUT_OF_MEMORY: return "out of memory";
        case MTTS_ERR_INTERNAL: return "internal error";
    }
    return "unknown status";
}

const char * mtts_last_error(void) { return g_error.c_str(); }

int mtts_default_threads(void) {

    const int n = neurun::default_threads();
    if (neurun::accelerate_on()) return neurun::step_threads(n);
    const int fast = cores_above_slow();
    return fast > 0 ? std::max(1, std::min(n, fast)) : n;
}

double mtts_memory_mb(void) { return neurun::memory_now_mb(); }
double mtts_memory_peak_mb(void) { return neurun::memory_peak_mb(); }
const char * mtts_memory_metric(void) { return neurun::memory_metric(); }

mtts_engine_options mtts_engine_options_default(void) {
    mtts_engine_options o;
    o.n_threads = 0;
    o.decoder_chunk_frames = 8;
    o.keep_leading_silence = 0;
    o.n_gen_threads = 0;
    o.coreml = MTTS_COREML_AT_OPEN;
    std::fill(std::begin(o.reserved), std::end(o.reserved), 0);
    return o;
}

mtts_status mtts_engine_open(const char * backbone_path, const char * decoder_path, const mtts_engine_options * options,
                             mtts_engine ** out_engine) {
    if (!out_engine) return fail(MTTS_ERR_INVALID_ARG, "out_engine is NULL");
    *out_engine = nullptr;
    const mtts_engine_options o = options ? *options : mtts_engine_options_default();
    std::unique_ptr<mtts_engine> e;
    const mtts_status st = guarded(MTTS_ERR_MODEL_INVALID, [&] {
        need_file(backbone_path, MTTS_ERR_MODEL_NOT_FOUND, "backbone");
        need_file(decoder_path, MTTS_ERR_MODEL_NOT_FOUND, "decoder");
        e = std::make_unique<mtts_engine>();
        e->model = std::make_unique<minitts::Model>(neurun::GgufFile::from_file(backbone_path));
        e->dec = std::make_unique<minitts::Decoder>(neurun::GgufFile::from_file(decoder_path));

        int gen_threads = o.n_gen_threads;
        if (gen_threads <= 0) gen_threads = cores_above_slow();
        const int threads = o.n_threads > 0 ? o.n_threads : mtts_default_threads();
        e->gen = std::make_unique<minitts::Generator>(*e->model, threads, gen_threads);

        if (o.n_gen_threads <= 0 && gen_threads > 0 && gen_threads < threads) e->dec_threads = gen_threads;

        e->chunk = o.decoder_chunk_frames > 0 ? o.decoder_chunk_frames : 8;
        e->trim = !o.keep_leading_silence;
        set_pause(*e);

        if (o.coreml == MTTS_COREML_OFF) return;
        auto beside = [](const char * path, const char * suffix) {
            std::string b = path;
            if (b.size() > 5 && b.compare(b.size() - 5, 5, ".gguf") == 0) b.resize(b.size() - 5);
            struct stat sb;
            return std::make_pair(b, neurun::CoreMLModel::available() && stat((b + suffix).c_str(), &sb) == 0);
        };
        auto load = [](const char * what, const std::string & where, const std::function<bool(std::string *)> & use) {
            const auto t0 = std::chrono::steady_clock::now();
            std::string why;
            const bool ok = use(&why);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ok) (void) 0;
            else (void) 0;
            return ok;
        };
        const auto bs = beside(backbone_path, ".prefill-short.mlmodelc"), bp = beside(backbone_path, ".prefill.mlmodelc");
        const auto bb = beside(backbone_path, ".mlmodelc"), db = beside(decoder_path, ".seanet1.mlmodelc");
        const std::string full = bb.first + (bp.second ? ".prefill.mlmodelc" : ".mlmodelc"), shrt = bb.first + ".prefill-short.mlmodelc";
        const bool any_prefill = bs.second || bp.second || bb.second;
        const auto bl = beside(backbone_path, ".prefill-long.mlmodelc");
        const std::string lng = bb.first + ".prefill-long.mlmodelc";

        auto load_long = [load, bl, bp, bs, full, lng](minitts::Generator & gen, const char * what) {
            if (bl.second) return load(what, lng, [&](std::string * why) { return gen.use_coreml(lng, why); });
            if (bs.second || !bp.second) return false;
            std::string why;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = gen.use_coreml(full, &why, "long");
            if (ok)
                (void) 0;
            return ok;
        };

        auto load_short = [load, bs, bp, full, shrt](minitts::Generator & gen) {
            if (bs.second) return load("prefill (short)", shrt, [&](std::string * why) { return gen.use_coreml(shrt, why); });
            if (!bp.second) return false;
            std::string why;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = gen.use_coreml(full, &why, "short");
            if (ok)
                (void) 0;
            return ok;
        };
        const std::string full_fn = bs.second ? "" : "full";

        static const bool sea_later = [] {
            const char * env = ((const char *) 0);
            return !(env && env[0] == '0' && env[1] == '\0');
        }();

        auto sea_more = [](mtts_engine & en, const std::shared_ptr<minitts::CoreMLSeanet> & cm, bool in_use) {
            if (!cm) return;
            const auto t0 = std::chrono::steady_clock::now();
            std::string why, sizes;
            std::shared_ptr<minitts::CoreMLSeanet> more = en.dec->load_more_coreml(*cm, &why, &sizes);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!more) {
                (void) 0;
                return;
            }
            std::unique_lock<std::mutex> lock(en.mu, std::defer_lock);
            if (in_use) lock.lock();
            minitts::Decoder::add_coreml(*cm, *more);
            (void) 0;
        };
        if (o.coreml == MTTS_COREML_BACKGROUND) {
            if (!any_prefill && !db.second) return;

            e->coreml = MTTS_COREML_LOADING;
            e->gen->coreml_hold(true);
            mtts_engine * eng = e.get();
            auto loader = [eng, load, load_short, load_long, sea_more, bs, bp, bb, db, full, full_fn] {
#if defined(__APPLE__)
                pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
                mtts_engine & en = *eng;
                bool have_short = false, have_long = false, have_full = false;
                std::shared_ptr<minitts::CoreMLSeanet> seanet;
                try {
                    if (!en.closing && (bs.second || bp.second)) have_short = load_short(*en.gen);
                    if (!en.closing && db.second)
                        load("SEANet", db.first + ".seanet*.mlmodelc", [&](std::string * why) {
                            seanet = en.dec->load_coreml(db.first, why, sea_later);
                            return seanet != nullptr;
                        });
                    if (!en.closing && have_short) have_long = load_long(*en.gen, "prefill (long)");
                    if (!en.closing && (bp.second || bb.second))
                        have_full = load(have_short ? "prefill (full)" : "prefill", full, [&](std::string * why) {
                            return en.gen->use_coreml(full, why, have_short ? full_fn : "");
                        });
                    if (!en.closing && sea_later) sea_more(en, seanet, false);
                } catch (...) {
                }
                std::lock_guard<std::mutex> lock(en.mu);
                const bool any = have_short || have_long || have_full || seanet;
                if (seanet) en.dec->attach_coreml(std::move(seanet));
                en.gen->coreml_hold(false);
                en.coreml = any ? MTTS_COREML_IN_USE : MTTS_COREML_NONE;
            };
            try {
                e->later = std::thread(std::move(loader));
            } catch (const std::system_error &) {
                e->gen->coreml_hold(false);
                e->coreml = MTTS_COREML_NONE;
            }
            return;
        }

        std::thread prefill;
        std::exception_ptr prefill_error;
        bool full_later = false, long_later = false;
        if (any_prefill) {
            prefill = std::thread([&e, &load, &load_short, &prefill_error, &full_later, &long_later, bp, bb, bl, bs, full] {
                try {
                    const bool have_short = load_short(*e->gen);
                    long_later = have_short && (bl.second || (bp.second && !bs.second));
                    if (bp.second || bb.second) {
                        if (have_short) full_later = true;
                        else load("prefill", full, [&](std::string * why) { return e->gen->use_coreml(full, why); });
                    }
                } catch (...) {
                    prefill_error = std::current_exception();
                }
            });
        }
        try {
            if (db.second)
                load("SEANet", db.first + ".seanet*.mlmodelc", [&](std::string * why) { return e->dec->use_coreml(db.first, why, sea_later); });
        } catch (...) {
            if (prefill.joinable()) prefill.join();
            throw;
        }
        if (prefill.joinable()) prefill.join();
        if (prefill_error) std::rethrow_exception(prefill_error);
        e->coreml = e->gen->coreml_on() || e->dec->coreml_on() ? MTTS_COREML_IN_USE : MTTS_COREML_NONE;
        const bool sea_later_now = sea_later && e->dec->coreml_on();
        if (full_later || long_later || sea_later_now) {
            minitts::Generator * gen = e->gen.get();
            mtts_engine * eng = e.get();
            if (full_later || long_later) gen->coreml_loading(true);
            e->later = std::thread([eng, gen, load, load_long, sea_more, full, full_fn, full_later, long_later, sea_later_now] {
                try {
                    if (long_later) load_long(*gen, "prefill (long, in the background)");
                } catch (...) {
                }
                try {
                    if (full_later)
                        load("prefill (full, in the background)", full, [&](std::string * why) { return gen->use_coreml(full, why, full_fn); });
                } catch (...) {
                }
                if (full_later || long_later) gen->coreml_loading(false);
                try {
                    if (sea_later_now && !eng->closing) sea_more(*eng, eng->dec->coreml(), true);
                } catch (...) {
                }
            });
        }
    });
    if (st == MTTS_OK) *out_engine = e.release();
    return st;
}

void mtts_engine_close(mtts_engine * engine) { delete engine; }

int mtts_engine_threads(const mtts_engine * engine) { return engine ? engine->gen->compute().threads() : 0; }
int mtts_engine_gen_threads(const mtts_engine * engine) { return engine ? engine->gen->gen_threads() : 0; }

mtts_coreml_state mtts_engine_coreml(const mtts_engine * engine) {
    return engine ? (mtts_coreml_state) engine->coreml.load() : MTTS_COREML_NONE;
}

mtts_status mtts_engine_prepare(mtts_engine * engine) {
    if (!engine) return fail(MTTS_ERR_INVALID_ARG, "engine is NULL");
    return guarded(MTTS_ERR_INTERNAL, [&] { warm_from_now(*engine, true); });
}

mtts_status mtts_engine_set_keep_warm(mtts_engine * engine, int keep_warm_ms) {
    if (!engine) return fail(MTTS_ERR_INVALID_ARG, "engine is NULL");
    std::lock_guard<std::mutex> lk(engine->warm_mu);
    engine->keep_warm_ms = std::max(0, keep_warm_ms);
    if (engine->keep_warm_ms == 0) engine->warm_until = {};
    return MTTS_OK;
}

int mtts_engine_supports_language(const mtts_engine * engine, const char * language) {
    return engine && language && engine->model->lang_index(iso_of(language)) >= 0 ? 1 : 0;
}

mtts_status mtts_voice_open(mtts_engine * engine, const char * mtv_path, const char * transcript, mtts_voice ** out_voice) {
    return mtts_voice_open_ex(engine, mtv_path, transcript, out_voice, nullptr);
}

mtts_status mtts_voice_open_ex(mtts_engine * engine, const char * mtv_path, const char * transcript, mtts_voice ** out_voice,
                               uint32_t * out_warnings) {
    if (out_warnings) *out_warnings = 0;
    if (!out_voice) return fail(MTTS_ERR_INVALID_ARG, "out_voice is NULL");
    *out_voice = nullptr;
    if (!engine) return fail(MTTS_ERR_INVALID_ARG, "engine is NULL");
    if (!transcript) return fail(MTTS_ERR_INVALID_ARG, "transcript is NULL");
    std::unique_ptr<mtts_voice> v;
    const mtts_status st = guarded(MTTS_ERR_VOICE_INVALID, [&] {
        need_file(mtv_path, MTTS_ERR_MODEL_NOT_FOUND, "voice");
        std::lock_guard<std::mutex> lock(engine->mu);
        v = std::make_unique<mtts_voice>();
        v->engine = engine;
        minitts::Voice & voice = v->voice;
        voice = minitts::load_voice(mtv_path);
        if (voice.frames <= 0) throw Error(MTTS_ERR_VOICE_INVALID, std::string(mtv_path) + ": the voice has no frames");
        minitts::Generator & gen = *engine->gen;
        const minitts::Decoder & dec = *engine->dec;
        voice.x.resize((size_t) voice.frames * engine->model->hp.xdim);
        gen.x_of_y(voice.y.data(), voice.frames, voice.x.data());
        gen.prepare(voice);
        v->units = minitts::whitespace_units(minitts::quote_map(transcript));
        if (out_warnings) {
            const auto timed = std::count_if(voice.stream.begin(), voice.stream.end(),
                                             [](int32_t c) { return c >= minitts::START0 && c < minitts::END0; });
            const auto words = std::count_if(v->units.begin(), v->units.end(),
                                             [](const std::string & u) { return !minitts::is_nonspeech(u); });
            if (timed != words) *out_warnings = MTTS_VOICE_TRANSCRIPT;
        }

        const int warm = std::min(72, voice.frames);
        std::vector<float> warm_in((size_t) warm * 512);
        dec.latent_in(gen.compute(), voice.y.data() + (size_t) (voice.frames - warm) * 512, warm, nullptr, warm_in.data());
        dec.reset(v->warm);
        dec.warm_up(gen.compute(), v->warm, warm_in.data(), warm, engine->chunk);
    });
    if (st == MTTS_OK) *out_voice = v.release();
    return st;
}

mtts_status mtts_voice_create(mtts_engine * engine, const char * encoder_path, const float * samples, size_t n_samples,
                              int sample_rate, const char * transcript, const char * language, const char * out_path) {
    return mtts_voice_create_ex(engine, encoder_path, samples, n_samples, sample_rate, transcript, language, out_path,
                                nullptr, nullptr);
}

mtts_status mtts_voice_create_ex(mtts_engine * engine, const char * encoder_path, const float * samples,
                                 size_t n_samples, int sample_rate, const char * transcript, const char * language,
                                 const char * out_path, uint32_t * out_warnings, char ** out_transcript) {
    if (out_warnings) *out_warnings = 0;
    if (out_transcript) *out_transcript = nullptr;
    if (!engine) return fail(MTTS_ERR_INVALID_ARG, "engine is NULL");
    if (!samples || !n_samples) return fail(MTTS_ERR_INVALID_ARG, "no audio");
    if (!transcript || !language) return fail(MTTS_ERR_INVALID_ARG, "transcript or language is NULL");
    if (!out_path || !*out_path) return fail(MTTS_ERR_INVALID_ARG, "no path for the voice");
    if (sample_rate < 8000 || sample_rate > 192000)
        return fail(MTTS_ERR_INVALID_ARG, "a sample rate of " + std::to_string(sample_rate) + " Hz isn't supported (8000 to 192000)");
    return guarded(MTTS_ERR_INTERNAL, [&] {
        need_file(encoder_path, MTTS_ERR_MODEL_NOT_FOUND, "voice encoder");
        const auto bad = [](const std::string & what) { return Error(MTTS_ERR_INVALID_ARG, what); };
        if (engine->model->lang_index(iso_of(language)) < 0)
            throw Error(MTTS_ERR_UNSUPPORTED_LANGUAGE, "language '" + std::string(language) + "' isn't one of the model's");
        const std::vector<std::string> units = minitts::whitespace_units(minitts::quote_map(transcript));
        std::vector<std::string> words;
        for (const std::string & u : units)
            if (!minitts::is_nonspeech(u)) words.push_back(u);
        if (words.empty()) throw bad("the transcript has no words");
        if (n_samples > (size_t) sample_rate * 60) throw bad("the recording is over a minute long: 5 to 8 seconds are enough");
        for (size_t i = 0; i < n_samples; ++i) {
            if (!std::isfinite(samples[i])) throw bad("the recording has samples that aren't numbers");

            if (std::fabs(samples[i]) > 10)
                throw bad("the recording's samples should be between -1 and 1: divide 16-bit samples by 32768");
        }

        std::unique_ptr<minitts::VoiceEncoder> enc;
        try {
            enc = std::make_unique<minitts::VoiceEncoder>(neurun::GgufFile::from_file(encoder_path));
        } catch (const std::bad_alloc &) {
            throw;
        } catch (const std::exception & e) {
            throw Error(MTTS_ERR_MODEL_INVALID, e.what());
        }
        minitts::MadeVoice made;
        try {
            made = minitts::make_voice(*engine->model, *engine->gen, *enc, engine->mu, iso_of(language), words, samples,
                                       n_samples, sample_rate);
        } catch (const minitts::Refusal & e) {
            throw bad(e.what());
        }
        minitts::Voice v;
        v.y = std::move(made.y);
        v.frames = made.frames;
        v.stream = std::move(made.stream);
        minitts::save_voice(v, out_path);
        if (out_warnings) *out_warnings = made.warnings;
    });
}

void mtts_voice_close(mtts_voice * voice) { delete voice; }

mtts_status mtts_synthesize(mtts_engine * engine, const mtts_voice * voice, const char * text, const char * language,
                            uint64_t seed, mtts_result ** out_result) {
    if (!out_result) return fail(MTTS_ERR_INVALID_ARG, "out_result is NULL");
    *out_result = nullptr;
    if (!engine || !voice) return fail(MTTS_ERR_INVALID_ARG, "engine or voice is NULL");
    const Requesting busy(engine->requests);
    if (voice->engine != engine) return fail(MTTS_ERR_INVALID_ARG, "the voice was opened on another engine");
    if (!text) return fail(MTTS_ERR_INVALID_ARG, "text is NULL");
    if (!language) return fail(MTTS_ERR_INVALID_ARG, "language is NULL");
    std::unique_ptr<mtts_result> res;
    const mtts_status st = guarded(MTTS_ERR_INTERNAL, [&] {
        std::lock_guard<std::mutex> lock(engine->mu);
        const minitts::Decoder & dec = *engine->dec;
        minitts::Generator & gen = *engine->gen;
        const auto t0 = clk::now();
        const Request q = make_request(*engine, *voice, text, language);
        const auto t1 = clk::now();
        res = std::make_unique<mtts_result>();
        const std::vector<std::string> parts = long_text_parts(*engine, *voice, q, text, language);
        if (parts.size() > 1) synthesize_parts(*engine, *voice, parts, language, seed, *res);
        else synthesize_request(*engine, *voice, q, seed, *res);
        const auto t3 = clk::now();

        mtts_stats & s = res->stats;
        s.tokenize_ms = ms(t0, t1);
        s.total_ms = ms(t0, t3);
        s.audio_s = res->audio.size() / (double) dec.sample_rate();
        s.mem_mb = neurun::memory_now_mb();
        s.peak_mb = neurun::memory_peak_mb();
        s.coreml = gen.coreml_on() || dec.coreml_on();
    });
    warm_from_now(*engine, false);
    if (st == MTTS_OK) *out_result = res.release();
    return st;
}

mtts_stream_options mtts_stream_options_default(void) {
    mtts_stream_options o{};
    o.first_chunk_frames = 1;
    o.chunk_frames = 0;
    o.overlap = 0;
    return o;
}

mtts_status mtts_synthesize_stream(mtts_engine * engine, const mtts_voice * voice, const char * text,
                                   const char * language, uint64_t seed, const mtts_stream_options * options,
                                   mtts_audio_fn on_audio, void * user, mtts_result ** out_result) {
    return mtts_synthesize_stream_words(engine, voice, text, language, seed, options, on_audio, nullptr, user,
                                        out_result);
}

mtts_status mtts_synthesize_stream_words(mtts_engine * engine, const mtts_voice * voice, const char * text,
                                         const char * language, uint64_t seed, const mtts_stream_options * options,
                                         mtts_audio_fn on_audio, mtts_word_fn on_word, void * user,
                                         mtts_result ** out_result) {
    return mtts_synthesize_stream_plan(engine, voice, text, language, seed, options, on_audio, nullptr, on_word, user,
                                       out_result);
}

mtts_status mtts_synthesize_stream_plan(mtts_engine * engine, const mtts_voice * voice, const char * text,
                                        const char * language, uint64_t seed, const mtts_stream_options * options,
                                        mtts_audio_fn on_audio, mtts_plan_fn on_plan, mtts_word_fn on_word,
                                        void * user, mtts_result ** out_result) {
    if (!out_result) return fail(MTTS_ERR_INVALID_ARG, "out_result is NULL");
    *out_result = nullptr;
    if (!engine || !voice) return fail(MTTS_ERR_INVALID_ARG, "engine or voice is NULL");
    const Requesting busy(engine->requests);
    if (voice->engine != engine) return fail(MTTS_ERR_INVALID_ARG, "the voice was opened on another engine");
    if (!text) return fail(MTTS_ERR_INVALID_ARG, "text is NULL");
    if (!language) return fail(MTTS_ERR_INVALID_ARG, "language is NULL");
    if (!on_audio) return fail(MTTS_ERR_INVALID_ARG, "on_audio is NULL");
    const mtts_stream_options o = options ? *options : mtts_stream_options_default();
    std::unique_ptr<mtts_result> res;
    if (o.sentences > 0) {
        const std::vector<std::string> parts = split_sentences(text, true);
        if (parts.size() > 1) {
            const mtts_status st = guarded(MTTS_ERR_INTERNAL, [&] {
                std::lock_guard<std::mutex> lock(engine->mu);
                stream_sentences(*engine, *voice, parts, language, seed, o, on_audio, on_plan, on_word, user, res, 0);
            });
            warm_from_now(*engine, false);
            if (st == MTTS_OK) *out_result = res.release();
            return st;
        }
    }
    const mtts_status st = guarded(MTTS_ERR_INTERNAL, [&] {
        std::lock_guard<std::mutex> lock(engine->mu);
        const minitts::Model & model = *engine->model;
        minitts::Generator & gen = *engine->gen;
        const auto t0 = clk::now();
        const Request q = make_request(*engine, *voice, text, language);
        const auto t1 = clk::now();
        if (const std::vector<std::string> parts = long_text_parts(*engine, *voice, q, text, language); parts.size() > 1) {
            stream_sentences(*engine, *voice, parts, language, seed, o, on_audio, on_plan, on_word, user, res,
                             model.settings.max_frames_cap);
            return;
        }
        plan(on_plan, word_texts(q.units), user);
        Streamer s(*engine, *voice, q.p, o, on_audio, user, t0, on_word);
        minitts::NativeDraws draws(seed);
        minitts::Result r = gen.generate(q.p, voice->voice, draws, false, nullptr, 0, &s);
        s.generation_started(t1 + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double, std::milli>(r.prefill_ms)));
        const size_t cut = s.finish(r);

        res = std::make_unique<mtts_result>();
        const int sr = engine->dec->sample_rate();
        res->audio = s.audio(cut);
        fill_result(*res, r, q, model.hp.xdim, cut, sr);
        const auto t3 = clk::now();
        s.stats(*res, r);
        mtts_stats & m = res->stats;
        m.tokenize_ms = ms(t0, t1);
        m.prefill_ms = r.prefill_ms;
        m.total_ms = ms(t0, t3);
        m.audio_s = res->audio.size() / (double) sr;
        m.mem_mb = neurun::memory_now_mb();
        m.peak_mb = neurun::memory_peak_mb();
        m.coreml = gen.coreml_on() || engine->dec->coreml_on();
    });
    warm_from_now(*engine, false);
    if (st == MTTS_OK) *out_result = res.release();
    return st;
}

const float * mtts_result_samples(const mtts_result * r, size_t * n) {
    if (n) *n = r ? r->audio.size() : 0;
    return r ? r->audio.data() : nullptr;
}

int mtts_result_word_count(const mtts_result * r) { return r ? (int) r->words.size() : 0; }

mtts_status mtts_result_word(const mtts_result * r, int index, const char ** text, double * start_s, double * end_s) {
    if (!r || index < 0 || index >= (int) r->words.size()) return fail(MTTS_ERR_INVALID_ARG, "no such word");
    if (text) *text = r->words[(size_t) index].c_str();
    if (start_s) *start_s = r->times[(size_t) index].first;
    if (end_s) *end_s = r->times[(size_t) index].second;
    return MTTS_OK;
}

mtts_status mtts_result_stats(const mtts_result * r, mtts_stats * out) {
    if (!r || !out) return fail(MTTS_ERR_INVALID_ARG, "result or out_stats is NULL");
    *out = r->stats;
    return MTTS_OK;
}

const int32_t * mtts_result_stream(const mtts_result * r, size_t * n) {
    if (n) *n = r ? r->stream.size() : 0;
    return r ? r->stream.data() : nullptr;
}

const float * mtts_result_frames(const mtts_result * r, int * n_frames, int * frame_dim) {
    if (n_frames) *n_frames = r && r->frame_dim ? (int) (r->frames.size() / (size_t) r->frame_dim) : 0;
    if (frame_dim) *frame_dim = r ? r->frame_dim : 0;
    return r ? r->frames.data() : nullptr;
}

double mtts_result_ttfa_ms(const mtts_result * r) { return r ? r->ttfa_ms : -1.0; }

mtts_status mtts_result_ttfa_split(const mtts_result * r, double * prefill_ms, double * word_ms, double * steps_ms,
                                   double * decode_ms) {
    if (!r) return fail(MTTS_ERR_INVALID_ARG, "result is NULL");
    if (prefill_ms) *prefill_ms = r->ttfa_prefill_ms;
    if (word_ms) *word_ms = r->ttfa_word_ms;
    if (steps_ms) *steps_ms = r->ttfa_steps_ms;
    if (decode_ms) *decode_ms = r->ttfa_decode_ms;
    return MTTS_OK;
}

int mtts_result_chunks(const mtts_result * r) { return r ? r->chunks : 0; }

void mtts_result_free(mtts_result * r) { delete r; }

mtts_status mtts_engine_set_generate_pause(mtts_engine * engine, int generate) {
    if (!engine) return fail(MTTS_ERR_INVALID_ARG, "engine is NULL");
    return guarded(MTTS_ERR_INTERNAL, [&] {
        std::lock_guard<std::mutex> lock(engine->mu);
        engine->generate_pause = generate != 0;
        set_pause(*engine);
    });
}

#if defined(__APPLE__)

int mtts_engine_decoder_coreml(const mtts_engine * engine) {
    return engine && engine->coreml.load() == MTTS_COREML_IN_USE && engine->dec->on_neural_engine();
}
#endif

}
