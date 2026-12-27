#include "minitts/voice_encoder.h"
#include "neurun/matmul.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace minitts {

namespace {

constexpr int CHUNK = 12;

}

VoiceEncoder::VoiceEncoder(neurun::GgufFile && gguf) : gguf_(std::move(gguf)) {
    neurun::GgufFile & g = gguf_;
    if (g.str("general.architecture") != "voiceenc") throw std::runtime_error(g.name() + ": not a voice encoder");
    dim_ = (int) g.u32("voiceenc.dim");
    heads_ = (int) g.u32("voiceenc.heads");
    window_ = (int) g.u32("voiceenc.window");
    sr_ = (int) g.u32("voiceenc.sample_rate");
    eps_ = g.f32("voiceenc.norm_eps");
    const std::vector<int32_t> ratios = g.arr_i32("voiceenc.ratios");
    stages_ = (int) ratios.size();
    auto conv = [&](const std::string & p, int stride, int cin) {
        Conv c{g.tensor(p + ".weight"), g.tensor(p + ".bias"), 0, stride};
        c.k = (int) (c.w->ne[0] / cin);
        if (c.w->ne[0] % cin || c.b->ne[0] != c.w->ne[1] || c.k < stride) throw std::runtime_error(g.name() + ": bad shape of " + p);
        convs_.push_back(c);
        return (int) c.w->ne[1];
    };
    int ch = conv("conv0", 1, 1), hop = 1;
    context_ = convs_[0].k - 1;
    for (int s = 0; s < stages_; ++s) {
        const std::string p = "st" + std::to_string(s);
        const int mid = conv(p + ".res1", 1, ch);
        if (conv(p + ".res2", 1, mid) != ch) throw std::runtime_error(g.name() + ": bad residual unit " + p);
        context_ += (convs_[convs_.size() - 2].k - 1) * hop;
        ch = conv(p + ".down", ratios[s], ch);
        context_ += (convs_.back().k - ratios[s]) * hop;
        hop *= ratios[s];
    }
    if (conv("last", 1, ch) != dim_) throw std::runtime_error(g.name() + ": bad last conv");
    context_ += (convs_.back().k - 1) * hop;
    spf_ = 2 * hop;
    context_ = (context_ + spf_ - 1) / spf_;
    for (int l = 0; l < (int) g.u32("voiceenc.layers"); ++l) {
        const std::string p = "tf." + std::to_string(l) + ".";
        auto t = [&](const char * n) { return g.tensor(p + n); };
        layers_.push_back({t("n1"), t("n1b"), t("qkv"), t("o"), t("ls1"), t("n2"), t("n2b"), t("fc1"), t("fc2"), t("ls2")});
    }
    down_ = g.tensor("down.weight");
    if (down_->ne[0] != 4 * dim_ || down_->ne[1] != 512) throw std::runtime_error(g.name() + ": bad down.weight");
    g.load(nullptr);

    const int half = dim_ / heads_ / 2;
    std::vector<float> inv;
    for (int i = 0; i < half; ++i) inv.push_back(1.0f / std::pow(10000.0f, (float) i / (float) half));
    rope_.set(std::move(inv), 256);
}

void VoiceEncoder::seanet(neurun::Compute & c, const float * pcm, int context, int frames, float * out) const {
    const size_t es = sizeof(float);
    const int64_t n = (int64_t) (context + frames) * spf_;
    ggml_context * ctx = c.graph_ctx(256);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    std::vector<ggml_tensor *> zeros;

    auto conv = [&](ggml_tensor * x, const Conv & cv) {
        const int64_t cin = x->ne[0], T = x->ne[1], pad = cv.k - cv.stride;
        if (pad > 0) {
            ggml_tensor * z = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cin, pad);
            ggml_set_input(z);
            zeros.push_back(z);
            x = ggml_concat(ctx, z, x, 1);
        }
        ggml_tensor * v = ggml_view_2d(ctx, x, cv.k * cin, T / cv.stride, (size_t) cv.stride * cin * es, 0);
        return neurun::mul_mat_f32(ctx, cv.w, v, cv.b);
    };
    ggml_tensor * in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n);
    ggml_set_input(in);
    ggml_tensor * x = conv(in, convs_[0]);
    for (int s = 0; s < stages_; ++s) {
        const Conv * cv = &convs_[1 + 3 * s];
        x = ggml_add(ctx, x, conv(ggml_elu(ctx, conv(ggml_elu(ctx, x), cv[0])), cv[1]));
        x = conv(ggml_elu(ctx, x), cv[2]);
    }
    x = conv(ggml_elu(ctx, x), convs_.back());
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    neurun::label_graph(gf, "venc.seanet");
    c.alloc(gf);
    ggml_backend_tensor_set(in, pcm, 0, (size_t) n * es);
    for (ggml_tensor * z : zeros) ggml_backend_tensor_memset(z, 0, 0, ggml_nbytes(z));
    c.run(gf);
    ggml_backend_tensor_get(x, out, (size_t) 2 * context * dim_ * es, (size_t) 2 * frames * dim_ * es);
}

void VoiceEncoder::transformer(neurun::Compute & c, const float * in, int frames, float * y) const {
    const size_t es = sizeof(float);
    const int T = 2 * frames, H = heads_, dh = dim_ / heads_;
    ggml_context * ctx = c.graph_ctx(512);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, false);
    ggml_tensor * inT = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim_, T);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, T);
    for (ggml_tensor * t : {inT, pos, mask}) ggml_set_input(t);
    auto norm = [&](ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) { return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps_), w), b); };
    ggml_tensor * x = inT;
    for (const Layer & L : layers_) {
        ggml_tensor * qkv = neurun::mul_mat_f32(ctx, L.qkv, norm(x, L.n1, L.n1b));
        auto part = [&](int i) { return ggml_view_3d(ctx, qkv, dh, H, T, dh * es, qkv->nb[1], (size_t) i * dim_ * es); };
        ggml_tensor * q = ggml_permute(ctx, ops::rope(ctx, part(0), pos, rope_), 0, 2, 1, 3);
        ggml_tensor * k = ggml_permute(ctx, ops::rope(ctx, part(1), pos, rope_), 0, 2, 1, 3);
        ggml_tensor * v = ggml_cont(ctx, ggml_permute(ctx, part(2), 1, 2, 0, 3));
        ggml_tensor * a = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), mask, 1.0f / std::sqrt((float) dh), 0.0f);
        a = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, a), 0, 2, 1, 3), dim_, T);
        x = ggml_add(ctx, x, ggml_mul(ctx, neurun::mul_mat_f32(ctx, L.o, a), L.ls1));
        ggml_tensor * h = ggml_gelu_erf(ctx, neurun::mul_mat_f32(ctx, L.fc1, norm(x, L.n2, L.n2b)));
        x = ggml_add(ctx, x, ggml_mul(ctx, neurun::mul_mat_f32(ctx, L.fc2, h), L.ls2));
    }

    ggml_tensor * x0 = ggml_view_2d(ctx, x, dim_, 1, x->nb[1], 0);
    x = ggml_concat(ctx, ggml_repeat_4d(ctx, x0, dim_, 2, 1, 1), ggml_cont(ctx, x), 1);
    x = neurun::mul_mat_f32(ctx, down_, ggml_view_2d(ctx, x, 4 * dim_, frames, (size_t) 2 * dim_ * es, 0));
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    neurun::label_graph(gf, "venc.tf");
    c.alloc(gf);
    ggml_backend_tensor_set(inT, in, 0, (size_t) dim_ * T * es);
    std::vector<int32_t> pv(T);
    std::vector<float> mv((size_t) T * T);
    for (int i = 0; i < T; ++i) {
        pv[i] = i;
        for (int j = 0; j < T; ++j) mv[(size_t) i * T + j] = j <= i && i - j < window_ ? 0.0f : -INFINITY;
    }
    ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
    ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * es);
    c.run(gf);
    ggml_backend_tensor_get(x, y, 0, (size_t) 512 * frames * es);
}

std::vector<float> VoiceEncoder::encode(neurun::Compute & c, const float * pcm, size_t n) const {
    const int frames = (int) ((n + spf_ - 1) / spf_);
    if (frames <= 0) throw std::runtime_error("voice encoder: no audio");
    std::vector<float> w((size_t) frames * spf_, 0.0f), x((size_t) 2 * frames * dim_), y((size_t) frames * 512);
    std::copy(pcm, pcm + n, w.begin());
    for (int f = 0; f < frames; f += CHUNK) {
        const int before = std::min(f, context_);
        seanet(c, &w[(size_t) (f - before) * spf_], before, std::min(CHUNK, frames - f), &x[(size_t) 2 * f * dim_]);
    }
    transformer(c, x.data(), frames, y.data());
    return y;
}

}
