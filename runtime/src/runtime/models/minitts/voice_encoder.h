#pragma once

#include "minitts/ops.h"
#include "neurun/backend.h"
#include "neurun/gguf_file.h"

#include <vector>

namespace minitts {

class VoiceEncoder {
public:
    explicit VoiceEncoder(neurun::GgufFile && gguf);

    int sample_rate() const { return sr_; }
    int samples_per_frame() const { return spf_; }

    std::vector<float> encode(neurun::Compute & c, const float * pcm, size_t n) const;

private:
    struct Conv {
        ggml_tensor * w, * b;
        int k, stride;
    };
    struct Layer {
        ggml_tensor * n1, * n1b, * qkv, * o, * ls1, * n2, * n2b, * fc1, * fc2, * ls2;
    };
    void seanet(neurun::Compute & c, const float * pcm, int context, int frames, float * out) const;
    void transformer(neurun::Compute & c, const float * x, int frames, float * y) const;

    neurun::GgufFile gguf_;
    std::vector<Conv> convs_;
    std::vector<Layer> layers_;
    ggml_tensor * down_ = nullptr;
    int dim_ = 0, heads_ = 0, window_ = 0, spf_ = 0, sr_ = 0, stages_ = 0, context_ = 0;
    float eps_ = 0;
    ops::Rope rope_;
};

}
