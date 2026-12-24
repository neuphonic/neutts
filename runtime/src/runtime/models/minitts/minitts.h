#pragma once

#include "minitts/ops.h"
#include "neurun/backend.h"
#include "neurun/bpe_tokenizer.h"
#include "neurun/gguf_file.h"
#include "neurun/unigram_tokenizer.h"

#include <cstdint>
#include <atomic>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <random>
#include <string>
#include <utility>
#include <functional>
#include <vector>

namespace minitts {

constexpr int FRAME = 0, EOS = 1, START0 = 2, END0 = 6, DUR0 = 10, STEPS = 4, DUR_MAX = 100, NE = DUR0 + DUR_MAX + 1;
constexpr double F = 0.08, RES = 0.02;

struct HParams {
    int tok_vocab = 4000, xdim = 96, d = 512, layers = 9, heads = 8, ffn = 2048;
    int head_depth = 4, head_width = 512, z_dim = 128, table = 0;
    int lang0 = 0, text_unit = 0, timestamps = 0, ev0 = 0;
    int n_ipa = 0;
    std::vector<std::string> languages;
    float frames_scale = 1.0f;
};

struct BlockApp {
    int block;
    int pass;
};

struct Settings {
    int steps = 8;
    double temp = 0.4;
    double text = 1.0, voice = 0.5;
    bool ref_gap = true;
    int dur_floor = 8;
    double event_temp = 1.0;
    std::vector<double> r50;
    int max_frames_cap = 375;
};

struct Block {
    ggml_tensor * ln1_w, * ln1_b, * qkv, * o, * ln2_w, * ln2_b, * w1, * w2;
};

struct HeadBlock {
    ggml_tensor * ln_w, * ln_b, * mlp0_w, * mlp0_b, * mlp2_w, * mlp2_b, * ada_w, * ada_b;
};

class Model {
public:
    explicit Model(neurun::GgufFile && gguf);

    HParams hp;
    Settings settings;
    ggml_tensor * emb = nullptr, * inp = nullptr, * bos = nullptr, * ln_w = nullptr, * ln_b = nullptr, * zproj = nullptr;
    ggml_tensor * ev_w = nullptr, * ev_b = nullptr;
    std::vector<Block> blocks;
    std::vector<BlockApp> schedule;
    std::vector<float> loop_gate;
    ggml_tensor * loop_emb = nullptr;

    std::string post_tag;
    std::vector<double> post_a, post_b;
    ggml_tensor * h_inp_w, * h_inp_b, * h_cond_w, * h_cond_b, * h_fada_w, * h_fada_b, * h_out_w, * h_out_b;
    std::vector<HeadBlock> hblocks;
    ggml_tensor * fr_mean = nullptr, * fr_down_t = nullptr, * fr_up_t = nullptr;

    bool quantized = false;
    bool steps_on_sme = false;
    ggml_type kv_type = GGML_TYPE_F32;

    bool v_rows = false;
    std::vector<float> time_emb;
    ops::Rope rope;

    neurun::UnigramTokenizer spm;
    bool hangul_pua = false;
    neurun::BpeTokenizer qwen;

    const neurun::GgufFile & gguf() const { return gguf_; }
    int lang_index(const std::string & iso) const;

private:
    void compute_time_emb();
    neurun::GgufFile gguf_;
};

std::string quote_map(const std::string & text);
std::vector<std::string> whitespace_units(const std::string & text);
bool is_nonspeech(const std::string & unit);

struct Prompt {
    std::string iso;
    std::vector<int32_t> prefix;
    std::vector<int32_t> text;

    int voice_text = 0;
    std::vector<std::string> units;
    int n_units = 0;
    int max_frames = 0;
    double typical_frames = 0;
};

Prompt make_prompt(const Model & m, const std::string & iso, const std::vector<std::string> & voice_units,
                   const std::string & target_norm, const std::vector<std::string> & target_units);
int max_frames(const Model & m, const std::string & target_norm, const std::string & iso);
std::vector<int32_t> text_ids(const Model & m, const std::vector<std::string> & units);

std::vector<std::vector<int32_t>> unit_ids(const Model & m, const std::vector<std::string> & units);

struct VoiceB0;

struct Voice {
    int frames = 0;
    std::vector<float> y;
    std::vector<int32_t> stream;
    std::vector<float> x;
    std::shared_ptr<const VoiceB0> b0;
};
Voice load_voice(const std::string & mtv_path);

class Draws {
public:
    virtual ~Draws() = default;
    virtual void eps(int step, float * out, int n) = 0;
    virtual void q(int step, float * out, int n) = 0;
    virtual void refgap_q(float * out, int n) = 0;
};

class NativeDraws : public Draws {
public:
    explicit NativeDraws(uint64_t seed) : g_(seed), gc_(seed ^ 0x9E3779B97F4A7C15ull) {}
    void eps(int, float * out, int n) override;
    void q(int, float * out, int n) override;
    void refgap_q(float * out, int n) override { q(-1, out, n); }

private:
    std::mt19937_64 g_, gc_;
};

struct StepTrace {
    std::vector<float> zc, zv, zg, lg, lc, x, flow_v;
    int cls = -1, forced = -1, frames_before = 0;
    std::vector<uint8_t> allowed;
};

struct RefGap {
    bool done = false;
    int g = 0, kept = 0, end_index = 0;
    double end_s = 0, P = 0, R = 0, until = 0;
    std::vector<float> zc, zv, zg, p;
    std::vector<int32_t> stream;
};

struct Result {
    std::vector<int32_t> stream;
    std::vector<float> x;
    int frames = 0;
    bool eos = false;
    std::vector<std::pair<double, double>> units;
    std::vector<std::string> violations;
    RefGap ref_gap;
    int pause_frames = 0;
    std::vector<StepTrace> trace;

    std::vector<float> blocks_c, blocks_v;
    double prefill_ms = 0, gen_ms = 0;
};

class Branch;
class FlowHead;
struct StepGraphs;
struct CoreMLPrefill;

class Listener {
public:
    virtual ~Listener() = default;
    virtual bool step(const Result & so_far) = 0;
};

double first_unit_start(const std::vector<int32_t> & stream, int max_frames);

class Generator {
public:

    Generator(const Model & m, int threads, int gen_threads = 0);
    ~Generator();
    Generator(const Generator &) = delete;
    Generator & operator=(const Generator &) = delete;

    Result generate(const Prompt & p, const Voice & v, Draws & draws, bool trace = false,
                    const float * force_frames = nullptr, int n_force = 0, Listener * listener = nullptr);

    void prepare(Voice & v);

    std::vector<float> text_attention(const std::vector<int32_t> & prefix, const std::vector<int32_t> & text,
                                      const float * x, int n, const std::vector<std::pair<int, int>> & heads);

    void prefill_pause(std::vector<float> stand_in) { pause_ = std::move(stand_in); }

    bool use_coreml(const std::string & path, std::string * why = nullptr, const std::string & function = "");

    void coreml_loading(bool on);

    void coreml_hold(bool on) { coreml_hold_.store(on); }

    bool coreml_wake();

    void set_next(std::function<const Prompt *()> p, const Voice * v) {
        next_p_ = std::move(p);
        next_v_ = v;
    }
    void wait_next() {
        if (ahead_) ahead_wait();
    }
    void drop_next() {
        set_next({}, nullptr);
        end_ahead();
    }

    void start_next();
    bool coreml_on() const {
        return !coreml_hold_.load() &&
               (coreml_full_.load() != nullptr || coreml_short_.load() != nullptr || coreml_long_.load() != nullptr);
    }

    void x_of_y(const float * y, int n, float * x);
    void y_of_x(const float * x, int n, float * y);

    void output_y(const float * x, int n, float * y, bool threads = false);
    void post(float * y, int n);
    neurun::Compute & compute() { return compute_; }
    int gen_threads() const { return gen_threads_; }

private:
    struct Ahead;

    Result run(const Prompt & p, const Voice & v, Draws & draws, bool trace, const float * force_frames, int n_force,
               Listener * listener, Ahead * produce);
    void end_ahead();
    void ahead_wait();

    const Model & m_;
    neurun::Compute compute_;
    int gen_threads_ = 0;
    std::unique_ptr<Branch> c_, v_, t_;
    std::unique_ptr<FlowHead> head_;
    std::unique_ptr<StepGraphs> steps_;
    std::vector<float> pause_;
    std::unique_ptr<CoreMLPrefill> coreml_, coreml_s_, coreml_l_;
    std::atomic<CoreMLPrefill *> coreml_full_{nullptr}, coreml_short_{nullptr}, coreml_long_{nullptr};
    std::mutex coreml_mu_;
    std::condition_variable coreml_cv_;
    bool coreml_pending_ = false;
    std::atomic<bool> coreml_hold_{false};
    int last_model_ = 0;
    std::function<const Prompt *()> next_p_;
    const Voice * next_v_ = nullptr;
    std::unique_ptr<Ahead> ahead_;
};

std::vector<float> pause_stand_in(const Model & m);

void parse_stream(const std::vector<int32_t> & stream, std::vector<std::pair<double, double>> & units,
                  std::vector<std::string> & violations);

}
