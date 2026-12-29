#pragma once

#include "minitts/ops.h"
#include "neurun/backend.h"
#include "neurun/gguf_file.h"

#include <memory>
#include <string>
#include <vector>

namespace minitts {

struct CoreMLSeanet;

class Decoder {
public:
    explicit Decoder(neurun::GgufFile && gguf);
    ~Decoder();

    struct State {
        int pos = 0;
        std::vector<float> up_tail;
        std::vector<std::vector<float>> k, v;
        std::vector<std::vector<float>> hist;
        std::vector<std::vector<float>> tail;
    };
    void reset(State & st) const;

    void latent_in(neurun::Compute & c, const float * y, int n, float * z, float * in) const;

    void latent_in_exact(const float * y, int n, std::vector<double> & z, std::vector<double> & in) const;

    void decode(neurun::Compute & c, State & st, const float * in, int n, float * audio, int chunk = 0) const;

    void decode_frames(neurun::Compute & c, State & st, const float * in, int n, float * audio, int chunk,
                       int64_t skip = 0) const;

    void decode_more(neurun::Compute & c, State & st, const float * in, int n, float * audio, int chunk,
                     bool last_alone, int64_t skip = 0) const;

    bool alone_if_last(const State & start, int i) const;

    void warm_up(neurun::Compute & c, State & st, const float * in, int n, int chunk) const;
    int warm_frames() const { return warm_frames_; }

    bool use_coreml(const std::string & base, std::string * why = nullptr, bool later = false);

    std::shared_ptr<CoreMLSeanet> load_coreml(const std::string & base, std::string * why = nullptr, bool later = false) const;
    void attach_coreml(std::shared_ptr<CoreMLSeanet> cm) { coreml_ = std::move(cm); }
    bool coreml_on() const { return coreml_ != nullptr; }
    bool on_neural_engine() const;

    bool coreml_wake();
    std::shared_ptr<CoreMLSeanet> coreml() const { return coreml_; }

    std::shared_ptr<CoreMLSeanet> load_more_coreml(const CoreMLSeanet & cm, std::string * why = nullptr,
                                                   std::string * sizes = nullptr) const;

    static void add_coreml(CoreMLSeanet & cm, CoreMLSeanet & more);

    void decode_cpu(neurun::Compute & c, State & st, const float * in, int n, float * audio, int chunk) const;

    int samples_per_frame() const { return spf_; }
    int sample_rate() const { return sr_; }

private:
    void decode_impl(neurun::Compute & c, State & st, const float * in, int n, float * audio, bool framewise,
                     int chunk, bool pad = false, int64_t skip = 0) const;

    void transformer(neurun::Compute & c, State & st, const float * in, int n, bool framewise, float * x,
                     bool pad = false) const;
    int cached(const State & st) const { return st.k.empty() || st.k[0].empty() ? 0 : (int) (st.k[0].size() / dim_); }

    void seanet_frames(neurun::Compute & c, State & st, const float * x, int n, float * audio, int chunk,
                       int64_t skip = 0) const;

    void seanet(neurun::Compute & c, State & st, const float * x, int n, int part, float * out,
                ggml_tensor * mid = nullptr, int64_t mid_col = 0, int64_t skip = 0) const;

    bool seanet_coreml(CoreMLSeanet & cm, State & st, const float * x, int n, float * audio, int64_t skip) const;

    struct Snake { ggml_tensor * alpha, * inv; };
    struct Conv { ggml_tensor * w, * b; int k, dil, cin, cout; };
    struct Res { Snake a1; Conv c1; Snake a2; ggml_tensor * w2, * b2; };
    struct Stage { Snake act; ggml_tensor * w, * b; int r, cin, cout; std::vector<Res> res; };
    struct Layer { ggml_tensor * n1, * n2, * qkv, * o, * w1g, * w1u, * w2, * ls1, * ls2; };

    neurun::GgufFile gguf_;
    std::vector<std::shared_ptr<void>> packed_;
    int d_ = 512, dim_ = 512, heads_ = 8, ff_ = 1280, window_ = 96, spf_ = 1920, sr_ = 24000, warm_frames_ = 0;
    bool quantized_ = false;
    ggml_tensor * winv_, * w_rvq_, * nmean_, * nstd_, * inp_w_, * inp_b_, * up_w_, * up_b_, * tf_norm_;
    std::vector<Layer> layers_;
    Conv conv0_, out_;
    Snake out_act_;
    std::vector<Stage> stages_;
    ops::Rope rope_;
    std::shared_ptr<CoreMLSeanet> coreml_;
};

}
