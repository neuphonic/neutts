#include "minitts/minidec.h"
#include "minitts/ops.h"
#include "neurun/coreml.h"
#include "neurun/matmul.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace minitts {

namespace {

constexpr size_t MAX_GRAPH_NODES = 1024;

std::string nm(const char * fmt, int a, int b = 0) {
    char buf[128];
    std::snprintf(buf, sizeof buf, fmt, a, b);
    return buf;
}

}

struct CoreMLSeanet {
    struct Net {
        neurun::CoreMLModel model;
        int frames = 0;
    };
    std::vector<std::unique_ptr<Net>> nets;
    struct Map {
        bool tail;
        int index, rows, ch;
    };
    std::vector<Map> map;
    std::vector<std::vector<uint16_t>> s[2];
    std::vector<uint16_t> x;
    std::vector<float> audio;
    std::string prefix;
    neurun::CoreMLModel::Units units = neurun::CoreMLModel::Units::ane;
    bool all_ane = false;
};

Decoder::~Decoder() = default;

Decoder::Decoder(neurun::GgufFile && gguf) : gguf_(std::move(gguf)) {
    neurun::GgufFile & g = gguf_;
    if (g.str("general.architecture") != "minidec")
        throw std::runtime_error(g.name() + ": not a NeuTTS Mini decoder (general.architecture " + g.str("general.architecture") + ")");
    d_ = (int) g.u32("minidec.d");
    dim_ = (int) g.u32("minidec.dim");
    heads_ = (int) g.u32("minidec.heads");
    ff_ = (int) g.u32("minidec.ff");
    window_ = (int) g.u32("minidec.window");
    spf_ = (int) g.u32("minidec.samples_per_frame");
    sr_ = (int) g.u32("minidec.sample_rate");
    const int n_layers = (int) g.u32("minidec.layers");
    const std::vector<int32_t> ratios = g.arr_i32("minidec.ratios"), widths = g.arr_i32("minidec.widths"),
                               extra = g.arr_i32("minidec.extra_res");
    const int c0 = (int) g.u32("minidec.c0");
    if (ratios.size() != widths.size() || ratios.size() != extra.size()) throw std::runtime_error(g.name() + ": bad stage lists");
    if (window_ < 1) throw std::runtime_error(g.name() + ": an unlimited attention window isn't supported");

    winv_ = g.tensor("latent.winv");
    w_rvq_ = g.tensor("latent.w_rvq");
    nmean_ = g.tensor("norm.mean");
    nstd_ = g.tensor("norm.std");
    inp_w_ = g.tensor("inp.weight");
    inp_b_ = g.tensor("inp.bias");
    up_w_ = g.tensor("up.weight");
    up_b_ = g.tensor("up.bias");
    tf_norm_ = g.tensor("tf.norm");
    for (int l = 0; l < n_layers; ++l)
        layers_.push_back({g.tensor(nm("tf.%d.n1", l)), g.tensor(nm("tf.%d.n2", l)), g.tensor(nm("tf.%d.qkv", l)),
                           g.tensor(nm("tf.%d.o", l)), g.tensor(nm("tf.%d.w1g", l)), g.tensor(nm("tf.%d.w1u", l)),
                           g.tensor(nm("tf.%d.w2", l)), g.tensor(nm("tf.%d.ls1", l)), g.tensor(nm("tf.%d.ls2", l))});
    auto conv = [&](const std::string & p, int dil) {
        Conv c{g.tensor(p + ".weight"), g.tensor(p + ".bias"), 0, dil, 0, 0};
        c.cin = (int) c.w->ne[0];
        c.cout = (int) c.w->ne[1];
        c.k = (int) c.w->ne[2];
        return c;
    };
    auto snake = [&](const std::string & p) { return Snake{g.tensor(p + ".alpha"), g.tensor(p + ".inv")}; };
    conv0_ = conv("conv0", 1);
    int cin = c0;
    for (int s = 0; s < (int) ratios.size(); ++s) {
        Stage st{snake(nm("st%d.act", s)), g.tensor(nm("st%d.up.weight", s)), g.tensor(nm("st%d.up.bias", s)),
                 ratios[s], cin, widths[s], {}};
        if (st.w->ne[0] != cin || st.w->ne[1] != 2 * st.r * st.cout) throw std::runtime_error(g.name() + ": bad transposed conv shape");
        int dil = 1;
        for (int u = 0; u < 1 + extra[s]; ++u, dil *= 3) {
            Res r{snake(nm("st%d.res%d.a1", s, u)), conv(nm("st%d.res%d.conv1", s, u), dil), snake(nm("st%d.res%d.a2", s, u)),
                  g.tensor(nm("st%d.res%d.conv2.weight", s, u)), g.tensor(nm("st%d.res%d.conv2.bias", s, u))};
            st.res.push_back(r);
        }
        stages_.push_back(st);
        cin = widths[s];
    }
    out_act_ = snake("out.act");
    out_ = conv("out.conv", 1);

    std::vector<const ggml_tensor *> f32 = {winv_, w_rvq_, nmean_, nstd_, up_w_, out_act_.alpha, out_act_.inv};
    for (const Stage & s : stages_) {
        f32.insert(f32.end(), {s.act.alpha, s.act.inv});
        for (const Res & r : s.res) f32.insert(f32.end(), {r.a1.alpha, r.a1.inv, r.a2.alpha, r.a2.inv});
    }
    for (const ggml_tensor * t : f32)
        if (t->type != GGML_TYPE_F32) throw std::runtime_error(g.name() + ": " + ggml_get_name(t) + " must be f32");

    quantized_ = inp_w_->type != GGML_TYPE_F32 || conv0_.w->type != GGML_TYPE_F32;
    for (const Layer & L : layers_) quantized_ = quantized_ || L.qkv->type != GGML_TYPE_F32;
    g.load(nullptr);

    if (quantized_) {
        std::vector<ggml_tensor *> mats = {inp_w_};
        for (const Layer & L : layers_) mats.insert(mats.end(), {L.qkv, L.o, L.w1g, L.w1u, L.w2});

        std::string kai_note;
        const int kai_n = g.use_kleidiai(mats, &kai_note);
        if (!kai_note.empty()) (void) 0;
        if (kai_n == 0) {
            g.map_q8_0_panels(mats);
            g.map_q8_0_tiles(mats);
        }

        auto keep = [&](ggml_tensor * w, int r) { if (auto p = neurun::chain_prepack(w, r)) packed_.push_back(std::move(p)); };
        keep(conv0_.w, 0);
        for (const Stage & s : stages_) {
            keep(s.w, s.r);
            for (const Res & r : s.res) {
                keep(r.c1.w, 0);
                keep(r.w2, 0);
            }
        }
        keep(out_.w, 0);
    }

    double D = (double) (conv0_.k - 1) * conv0_.dil;
    for (const Stage & s : stages_) {
        D = (D + 1) * s.r;
        for (const Res & r : s.res) D += (double) (r.c1.k - 1) * r.c1.dil;
    }
    D += (double) (out_.k - 1) * out_.dil;
    warm_frames_ = (int) std::ceil(2.0 * (D / spf_ + 1.0));

    const int half = dim_ / heads_ / 2;
    std::vector<float> rope_inv;
    for (int i = 0; i < half; ++i) rope_inv.push_back(std::pow(10000.0f, -(float) i / (float) half));
    rope_.set(std::move(rope_inv), 1024);
}

void Decoder::reset(State & st) const {
    st.pos = 0;
    st.up_tail.assign((size_t) 2 * dim_, 0.0f);
    st.k.assign(layers_.size(), {});
    st.v.assign(layers_.size(), {});
    st.hist.clear();
    st.hist.emplace_back((size_t) (conv0_.k - 1) * conv0_.dil * conv0_.cin, 0.0f);
    st.tail.clear();
    for (const Stage & s : stages_) {
        st.tail.emplace_back((size_t) s.r * s.cout, 0.0f);
        for (const Res & r : s.res) st.hist.emplace_back((size_t) (r.c1.k - 1) * r.c1.dil * r.c1.cin, 0.0f);
    }
    st.hist.emplace_back((size_t) (out_.k - 1) * out_.dil * out_.cin, 0.0f);
}

void Decoder::latent_in(neurun::Compute & c, const float * y, int n, float * z, float * in) const {
    ggml_context * ctx = c.graph_ctx(64);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_tensor * yt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, n);
    ggml_set_input(yt);
    ggml_tensor * zt = neurun::mul_mat_f32(ctx, winv_, yt);
    ggml_tensor * L = neurun::mul_mat_f32(ctx, w_rvq_, zt);
    ggml_tensor * it = ggml_div(ctx, ggml_sub(ctx, L, nmean_), nstd_);
    ggml_set_output(zt);
    ggml_set_output(it);
    ggml_build_forward_expand(gf, zt);
    ggml_build_forward_expand(gf, it);
    neurun::label_graph(gf, "mdec.latent");
    c.alloc(gf);
    ggml_backend_tensor_set(yt, y, 0, (size_t) 512 * n * sizeof(float));
    c.run(gf);
    if (z) ggml_backend_tensor_get(zt, z, 0, (size_t) 512 * n * sizeof(float));
    ggml_backend_tensor_get(it, in, 0, (size_t) d_ * n * sizeof(float));
}

void Decoder::latent_in_exact(const float * y, int n, std::vector<double> & z, std::vector<double> & in) const {
    const float * wi = static_cast<const float *>(winv_->data), * wr = static_cast<const float *>(w_rvq_->data);
    const float * mu = static_cast<const float *>(nmean_->data), * sd = static_cast<const float *>(nstd_->data);
    z.assign((size_t) n * 512, 0.0);
    in.assign((size_t) n * d_, 0.0);
    for (int r = 0; r < n; ++r) {
        double * zr = &z[(size_t) r * 512];
        for (int o = 0; o < 512; ++o) {
            double a = 0;
            for (int i = 0; i < 512; ++i) a += (double) y[(size_t) r * 512 + i] * wi[(size_t) o * 512 + i];
            zr[o] = a;
        }
        for (int o = 0; o < d_; ++o) {
            double a = 0;
            for (int i = 0; i < 512; ++i) a += zr[i] * wr[(size_t) o * 512 + i];
            in[(size_t) r * d_ + o] = (a - mu[o]) / sd[o];
        }
    }
}

namespace {

constexpr int TF_FRAMES = 72;
constexpr int FRONT_FRAMES = 32;
constexpr int STATE_OUTS = 32;

struct StateIO {
    ggml_context * ctx;
    ggml_cgraph * gf;
    bool external;
    std::vector<std::pair<ggml_tensor *, const std::vector<float> *>> ins;
    std::vector<std::pair<ggml_tensor *, std::vector<float> *>> outs;
    ggml_context * xctx = nullptr;
    ggml_backend_buffer_t xbuf = nullptr;

    StateIO(ggml_context * c, ggml_cgraph * g, bool ext) : ctx(c), gf(g), external(ext) {}
    ~StateIO() {
        if (xbuf) ggml_backend_buffer_free(xbuf);
        if (xctx) ggml_free(xctx);
    }
    StateIO(const StateIO &) = delete;
    StateIO & operator=(const StateIO &) = delete;

    ggml_tensor * in(int ne0, int ne1, const std::vector<float> & host) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_input(t);
        ins.emplace_back(t, &host);
        return t;
    }

    void out(ggml_tensor * t, std::vector<float> & host) {
        if (!external) {
            ggml_tensor * c = ggml_is_contiguous(t) && !t->view_src ? t : ggml_cont(ctx, t);
            ggml_set_output(c);
            ggml_build_forward_expand(gf, c);
            outs.emplace_back(c, &host);
            return;
        }
        if (!xctx) {
            ggml_init_params ip = {ggml_tensor_overhead() * STATE_OUTS, nullptr, true};
            xctx = ggml_init(ip);
            if (!xctx) throw std::runtime_error("minidec: can't create a state context");
        }
        if ((int) outs.size() >= STATE_OUTS) throw std::runtime_error("minidec: too many state outputs");
        ggml_tensor * e = ggml_new_tensor(xctx, GGML_TYPE_F32, GGML_MAX_DIMS, t->ne);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, t, e));
        outs.emplace_back(e, &host);
    }

    ggml_tensor * out_tensor(int ne0, int ne1, std::vector<float> & host) {
        if (!external) throw std::runtime_error("minidec: an op's own state output needs external outputs");
        if (!xctx) {
            ggml_init_params ip = {ggml_tensor_overhead() * STATE_OUTS, nullptr, true};
            xctx = ggml_init(ip);
            if (!xctx) throw std::runtime_error("minidec: can't create a state context");
        }
        if ((int) outs.size() >= STATE_OUTS) throw std::runtime_error("minidec: too many state outputs");
        ggml_tensor * e = ggml_new_tensor_2d(xctx, GGML_TYPE_F32, ne0, ne1);
        outs.emplace_back(e, &host);
        return e;
    }

    void alloc(ggml_backend_t backend) {
        if (!xctx || xbuf) return;
        xbuf = ggml_backend_alloc_ctx_tensors(xctx, backend);
        if (!xbuf) throw std::runtime_error("minidec: can't allocate the state outputs");
    }
    void set() const {
        for (const auto & [t, h] : ins) {
            if ((size_t) ggml_nelements(t) != h->size()) throw std::runtime_error("minidec: state size mismatch");
            ggml_backend_tensor_set(t, h->data(), 0, h->size() * sizeof(float));
        }
    }
    void get() const {
        for (const auto & [t, h] : outs) {
            h->resize((size_t) ggml_nelements(t));
            ggml_backend_tensor_get(t, h->data(), 0, h->size() * sizeof(float));
        }
    }

    ggml_tensor * overlap(ggml_tensor * Z3, int C, int r, int T, std::vector<float> & tail, ggml_tensor * b) {
        const size_t nb1 = Z3->nb[1], nb2 = Z3->nb[2];
        ggml_tensor * prev = in(C, r, tail);
        out(ggml_view_3d(ctx, Z3, C, r, 1, nb1, nb2, (size_t) r * nb1 + (size_t) (T - 1) * nb2), tail);
        return ops::overlap_add(ctx, Z3, prev, b);
    }
};

}

void Decoder::decode(neurun::Compute & c, State & st, const float * in, int n, float * audio, int chunk) const {
    decode_impl(c, st, in, n, audio, false, chunk);
}

void Decoder::decode_frames(neurun::Compute & c, State & st, const float * in, int n, float * audio, int chunk,
                            int64_t skip) const {
    while (n > 0) {
        const int m = st.k.empty() || st.k[0].empty() ? 0 : (int) (st.k[0].size() / dim_);

        const int k = m == window_ - 1 ? std::min(n, TF_FRAMES) : 1;
        decode_impl(c, st, in, k, audio, k > 1, chunk, false, skip);
        skip = std::max<int64_t>(0, skip - (int64_t) k * spf_);
        in += (size_t) k * d_;
        audio += (size_t) k * spf_;
        n -= k;
    }
}

void Decoder::decode_more(neurun::Compute & c, State & st, const float * in, int n, float * audio, int chunk,
                          bool last_alone, int64_t skip) const {
    if (n <= 0) return;
    if (last_alone) {
        decode_more(c, st, in, n - 1, audio, chunk, false, skip);
        decode_impl(c, st, in + (size_t) (n - 1) * d_, 1, audio + (size_t) (n - 1) * spf_, false, chunk, false,
                    std::max<int64_t>(0, skip - (int64_t) (n - 1) * spf_));
        return;
    }
    while (n > 0) {
        const bool full = cached(st) == window_ - 1;
        const int k = full ? std::min(n, TF_FRAMES) : 1;
        decode_impl(c, st, in, k, audio, k > 1, chunk, full && k == 1, skip);
        skip = std::max<int64_t>(0, skip - (int64_t) k * spf_);
        in += (size_t) k * d_;
        audio += (size_t) k * spf_;
        n -= k;
    }
}

bool Decoder::alone_if_last(const State & start, int i) const {
    const int m = cached(start), f0 = m >= window_ - 1 ? 0 : (window_ - 1 - m + 1) / 2;
    return i >= f0 && (i - f0) % TF_FRAMES == 0;
}

void Decoder::warm_up(neurun::Compute & c, State & st, const float * in, int n, int chunk) const {
    if (n <= 0) return;
    if (st.pos != 0) throw std::runtime_error("minidec: warm_up() needs a reset state");
    std::vector<float> x((size_t) 2 * n * dim_);
    transformer(c, st, in, n, false, x.data());
    const int first = std::max(0, n - warm_frames_), k = n - first;
    std::vector<float> audio((size_t) k * spf_);
    seanet_frames(c, st, x.data() + (size_t) 2 * first * dim_, k, audio.data(), chunk);
}

void Decoder::decode_cpu(neurun::Compute & c, State & st, const float * in, int n, float * audio, int chunk) const {
    while (n > 0) {
        const bool full = cached(st) == window_ - 1;
        const int k = full ? std::min(n, TF_FRAMES) : 1;
        std::vector<float> x((size_t) 2 * k * dim_);
        transformer(c, st, in, k, k > 1, x.data(), full && k == 1);
        seanet_frames(c, st, x.data(), k, audio, chunk);
        in += (size_t) k * d_;
        audio += (size_t) k * spf_;
        n -= k;
    }
}

void Decoder::decode_impl(neurun::Compute & c, State & st, const float * in, int n, float * audio, bool framewise,
                          int chunk, bool pad, int64_t skip) const {
    if (n <= 0) return;
    std::vector<float> x((size_t) 2 * n * dim_);
    transformer(c, st, in, n, framewise, x.data(), pad);
    if (coreml_ && seanet_coreml(*coreml_, st, x.data(), n, audio, skip)) return;
    seanet_frames(c, st, x.data(), n, audio, chunk, skip);
}

bool Decoder::use_coreml(const std::string & base, std::string * why, bool later) {
    coreml_ = load_coreml(base, why, later);
    return coreml_ != nullptr;
}

namespace {

bool load_seanet_net(CoreMLSeanet::Net & net, const std::string & path, neurun::CoreMLModel::Units units, int dim, int spf,
                     const std::vector<CoreMLSeanet::Map> & map, std::string & w) {
    using V = std::vector<int64_t>;
    if (!net.model.load(path, units, &w)) {
        w = path + ": " + w;
        return false;
    }
    const int N = net.frames;
    if (net.model.shape("x", false) != V{1, dim, 1, 2 * N} || net.model.shape("audio", true) != V{1, (int64_t) N * spf}) {
        w = path + ": its input or audio doesn't fit this decoder";
        return false;
    }
    for (size_t k = 0; k < map.size(); ++k) {
        const V sh{1, map[k].ch, 1, map[k].rows};
        if (net.model.shape("s_" + std::to_string(k), false) != sh || net.model.shape("o_" + std::to_string(k), true) != sh) {
            w = path + ": its states don't fit this decoder";
            return false;
        }
    }
    if (!net.model.shape("s_" + std::to_string(map.size()), false).empty()) {
        w = path + ": more states than this decoder";
        return false;
    }
    return true;
}
}

std::shared_ptr<CoreMLSeanet> Decoder::load_coreml(const std::string & base, std::string * why, bool later) const {
    auto no = [&](const std::string & w) {
        if (why) *why = w;
        return std::shared_ptr<CoreMLSeanet>();
    };
        if (!neurun::CoreMLModel::available()) return no("no Core ML");
    auto cm = std::make_shared<CoreMLSeanet>();

    auto hist_rows = [](const Conv & cv) { return (cv.k - 1) * cv.dil; };
    int hi = 0;
    cm->map.push_back({false, hi++, hist_rows(conv0_), conv0_.cin});
    for (size_t si = 0; si < stages_.size(); ++si) {
        cm->map.push_back({true, (int) si, stages_[si].r, stages_[si].cout});
        for (const Res & r : stages_[si].res) cm->map.push_back({false, hi++, hist_rows(r.c1), r.c1.cin});
    }
    cm->map.push_back({false, hi++, hist_rows(out_), out_.cin});

    using Units = neurun::CoreMLModel::Units;
    auto load_net = [&](CoreMLSeanet::Net & net, const std::string & path, Units units, std::string & w) {
        return load_seanet_net(net, path, units, dim_, spf_, cm->map, w);
    };

    auto load_set = [&](const std::string & prefix, Units units, bool by_plan, std::string & w, int & off, std::string & ops) {
        cm->nets.clear();
        auto one = std::make_unique<CoreMLSeanet::Net>();
        one->frames = 1;
        if (!load_net(*one, prefix + "1.mlmodelc", units, w)) return -1;
        if (by_plan && (off = one->model.off_ane_ops(&ops)) > 0) return 0;
        for (const int N : {8, 4, 2}) {
            if (later && N != 8) continue;
            auto net = std::make_unique<CoreMLSeanet::Net>();
            net->frames = N;
            std::string nw;
            if (load_net(*net, prefix + std::to_string(N) + ".mlmodelc", units, nw)) cm->nets.push_back(std::move(net));
        }
        cm->nets.push_back(std::move(one));
        cm->prefix = prefix;
        cm->units = units;
        cm->all_ane = by_plan && off == 0;
        return 1;
    };
    std::string w, ops;
    int off = 0;
    if (((const char *) 0) || ((const char *) 0)) {
        const Units u = ((Units::ane));
        if (load_set(base + ".seanet", u, false, w, off, ops) != 1) return no(w);
    } else {
        bool ok = false;
        for (const char * variant : {".seanet", ".seanetp"}) {
            const int r = load_set(base + variant, Units::ane, true, w, off, ops);
            if (r == 1) {
                ok = true;
                break;
            }
            if (r == 0)
                (void) 0;
        }
        if (!ok) {
            if (load_set(base + ".seanet", Units::cpu, false, w, off, ops) != 1) return no(w);
            (void) 0;
        }
    }
    for (int b = 0; b < 2; ++b)
        for (const CoreMLSeanet::Map & m : cm->map) cm->s[b].emplace_back((size_t) m.rows * m.ch, 0);
    cm->x.assign((size_t) dim_ * 2 * cm->nets.front()->frames, 0);
    cm->audio.assign((size_t) spf_ * cm->nets.front()->frames, 0.0f);

    State st;
    reset(st);
    std::vector<float> x((size_t) 2 * 8 * dim_, 0.0f), audio((size_t) 8 * spf_);
    for (const int N : {8, 4, 2, 1})
        if (!seanet_coreml(*cm, st, x.data(), N, audio.data(), 0)) return no("warm-up prediction failed");
    return cm;
}

std::shared_ptr<CoreMLSeanet> Decoder::load_more_coreml(const CoreMLSeanet & cm, std::string * why, std::string * sizes) const {
    auto no = [&](const std::string & w) {
        if (why) *why = w;
        return std::shared_ptr<CoreMLSeanet>();
    };
    std::vector<int> todo;
    for (const int N : {4, 2}) {
        bool have = false;
        for (const auto & n : cm.nets) have = have || n->frames == N;
        if (!have) todo.push_back(N);
    }
    if (todo.empty()) return no("no size to add");
    auto more = std::make_shared<CoreMLSeanet>();
    more->map = cm.map;
    more->prefix = cm.prefix;
    more->units = cm.units;
    for (int b = 0; b < 2; ++b)
        for (const CoreMLSeanet::Map & m : more->map) more->s[b].emplace_back((size_t) m.rows * m.ch, 0);
    more->x.assign((size_t) dim_ * 2 * 4, 0);
    more->audio.assign((size_t) spf_ * 4, 0.0f);
    std::string w;
    auto one = std::make_unique<CoreMLSeanet::Net>();
    one->frames = 1;
    if (!load_seanet_net(*one, cm.prefix + "1.mlmodelc", cm.units, dim_, spf_, more->map, w)) return no(w);
    more->nets.push_back(std::move(one));

    State st0;
    reset(st0);
    auto fill = [](std::vector<float> & v, float seed) {
        for (size_t i = 0; i < v.size(); ++i) v[i] = 0.5f * std::sin(seed + 0.731f * (float) i);
    };
    float seed = 1.0f;
    for (auto & h : st0.hist) fill(h, seed += 1.0f);
    for (auto & t : st0.tail) fill(t, seed += 1.0f);
    std::vector<float> x((size_t) 2 * 4 * dim_);
    fill(x, 0.3f);
    std::string added;
    for (const int N : todo) {
        auto net = std::make_unique<CoreMLSeanet::Net>();
        net->frames = N;
        if (!load_seanet_net(*net, cm.prefix + std::to_string(N) + ".mlmodelc", cm.units, dim_, spf_, more->map, w)) continue;
        State a = st0, b = st0;
        std::vector<float> ya((size_t) N * spf_), yb((size_t) N * spf_);
        bool ok = seanet_coreml(*more, a, x.data(), N, ya.data(), 0);
        auto at = more->nets.end() - 1;
        more->nets.insert(at, std::move(net));
        ok = ok && seanet_coreml(*more, b, x.data(), N, yb.data(), 0);
        ok = ok && std::memcmp(ya.data(), yb.data(), ya.size() * sizeof(float)) == 0;
        for (size_t k = 0; ok && k < a.hist.size(); ++k) ok = std::memcmp(a.hist[k].data(), b.hist[k].data(), a.hist[k].size() * sizeof(float)) == 0;
        for (size_t k = 0; ok && k < a.tail.size(); ++k) ok = std::memcmp(a.tail[k].data(), b.tail[k].data(), a.tail[k].size() * sizeof(float)) == 0;
        if (!ok) {
            for (auto it = more->nets.begin(); it != more->nets.end(); ++it)
                if ((*it)->frames == N) {
                    more->nets.erase(it);
                    break;
                }
            continue;
        }
        added += (added.empty() ? "" : ", ") + std::to_string(N);
    }
    more->nets.pop_back();
    if (sizes) *sizes = added;
    if (more->nets.empty()) return no("their samples aren't the 1-frame model's on this device");
    return more;
}

void Decoder::add_coreml(CoreMLSeanet & cm, CoreMLSeanet & more) {
    if (more.nets.empty() || cm.nets.empty()) return;
    const int top = cm.nets.front()->frames;
    const size_t xf = cm.x.size() / (size_t) top, af = cm.audio.size() / (size_t) top;
    for (auto & n : more.nets) cm.nets.push_back(std::move(n));
    more.nets.clear();
    std::stable_sort(cm.nets.begin(), cm.nets.end(), [](const auto & a, const auto & b) { return a->frames > b->frames; });
    if (const int nt = cm.nets.front()->frames; nt > top) {
        cm.x.resize(xf * (size_t) nt, 0);
        cm.audio.resize(af * (size_t) nt, 0.0f);
    }
}

bool Decoder::on_neural_engine() const { return coreml_ && coreml_->all_ane; }

bool Decoder::coreml_wake() {
    if (!coreml_) return false;
    CoreMLSeanet & cm = *coreml_;
    CoreMLSeanet::Net & net = *cm.nets.back();
    const int T = 2 * net.frames;
    std::vector<neurun::CoreMLModel::Tensor> in, out;
    in.push_back({"x", cm.x.data(), {1, dim_, 1, T}, {}, false});
    out.push_back({"audio", cm.audio.data(), {1, (int64_t) net.frames * spf_}, {}, true});
    for (size_t k = 0; k < cm.map.size(); ++k) {
        const std::vector<int64_t> sh{1, cm.map[k].ch, 1, cm.map[k].rows};
        in.push_back({"s_" + std::to_string(k), cm.s[0][k].data(), sh, {}, false});
        out.push_back({"o_" + std::to_string(k), cm.s[1][k].data(), sh, {}, false});
    }
    std::string why;
    return net.model.predict(in, out, &why);
}

bool Decoder::seanet_coreml(CoreMLSeanet & cm, State & st, const float * x, int n, float * audio, int64_t skip) const {
    const size_t K = cm.map.size();
    for (size_t k = 0; k < K; ++k) {
        const CoreMLSeanet::Map & m = cm.map[k];
        const float * src = (m.tail ? st.tail : st.hist)[m.index].data();
        uint16_t * dst = cm.s[0][k].data();
        for (int r = 0; r < m.rows; ++r)
            for (int c = 0; c < m.ch; ++c) dst[(size_t) c * m.rows + r] = ggml_fp32_to_fp16(src[(size_t) r * m.ch + c]);
    }
    int cur = 0;
    for (int done = 0; done < n;) {
        CoreMLSeanet::Net * net = nullptr;
        for (const auto & nt : cm.nets)
            if (nt->frames <= n - done) {
                net = nt.get();
                break;
            }
        const int p = net->frames, T = 2 * p;
        for (int t = 0; t < T; ++t) {
            const float * row = x + (size_t) (2 * done + t) * dim_;
            for (int c = 0; c < dim_; ++c) cm.x[(size_t) c * T + t] = ggml_fp32_to_fp16(row[c]);
        }
        std::vector<neurun::CoreMLModel::Tensor> in, out;
        in.push_back({"x", cm.x.data(), {1, dim_, 1, T}, {}, false});
        out.push_back({"audio", cm.audio.data(), {1, (int64_t) p * spf_}, {}, true});
        for (size_t k = 0; k < K; ++k) {
            const std::vector<int64_t> sh{1, cm.map[k].ch, 1, cm.map[k].rows};
            in.push_back({"s_" + std::to_string(k), cm.s[cur][k].data(), sh, {}, false});
            out.push_back({"o_" + std::to_string(k), cm.s[1 - cur][k].data(), sh, {}, false});
        }
        std::string why;
        if (!net->model.predict(in, out, &why)) {
            static bool told = false;
            if (!told) (void) 0;
            told = true;
            return false;
        }
        const int64_t g0 = (int64_t) done * spf_;
        for (int64_t i = 0; i < (int64_t) p * spf_; ++i)
            if (g0 + i >= skip) audio[g0 + i] = cm.audio[(size_t) i];
        cur = 1 - cur;
        done += p;
    }
    for (size_t k = 0; k < K; ++k) {
        const CoreMLSeanet::Map & m = cm.map[k];
        float * dst = (m.tail ? st.tail : st.hist)[m.index].data();
        const uint16_t * src = cm.s[cur][k].data();
        for (int r = 0; r < m.rows; ++r)
            for (int c = 0; c < m.ch; ++c) dst[(size_t) r * m.ch + c] = ggml_fp16_to_fp32(src[(size_t) c * m.rows + r]);
    }
    return true;
}

void Decoder::seanet_frames(neurun::Compute & c, State & st, const float * x, int n, float * audio, int chunk,
                            int64_t skip) const {
    const int step = chunk > 0 ? std::min(chunk, n) : n;
    if (step <= 0) return;
    if (skip > 0 && skip / spf_ + step >= n) {
        seanet(c, st, x, n, 0, audio, nullptr, 0, std::min<int64_t>(skip, (int64_t) n * spf_ - 1));
        return;
    }
    if (n <= step) {
        seanet(c, st, x, n, 0, audio);
        return;
    }
    const int front = std::max(step, FRONT_FRAMES / step * step);
    const Stage & S0 = stages_[0];
    const int64_t per = (int64_t) 2 * S0.r;
    ggml_init_params ip = {ggml_tensor_overhead(), nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("minidec: can't create a context");
    ggml_tensor * mid = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S0.cout, (int64_t) std::min(front, n) * per);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, c.backend());
    if (!buf) {
        ggml_free(ctx);
        throw std::runtime_error("minidec: can't allocate the front's output");
    }
    try {
        for (int f0 = 0; f0 < n; f0 += front) {
            const int nf = std::min(front, n - f0);
            if (nf <= step) {
                seanet(c, st, x + (size_t) 2 * f0 * dim_, nf, 0, audio + (size_t) f0 * spf_);
                continue;
            }
            seanet(c, st, x + (size_t) 2 * f0 * dim_, nf, 1, nullptr, mid);
            int f = 0;
            if (f0 == 0 && skip > 0) {
                f = (int) std::min<int64_t>(nf, skip / spf_ + step);
                seanet(c, st, nullptr, f, 2, audio, mid, 0, std::min<int64_t>(skip, (int64_t) f * spf_ - 1));
            }
            for (; f < nf; f += step)
                seanet(c, st, nullptr, std::min(step, nf - f), 2, audio + (size_t) (f0 + f) * spf_, mid, f * per);
        }
    } catch (...) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        throw;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

void Decoder::transformer(neurun::Compute & c, State & st, const float * in, int n, bool framewise, float * xout,
                          bool pad) const {
    const size_t es = sizeof(float);
    const int T2 = 2 * n, H = heads_, dh = dim_ / heads_;
    const int m = cached(st);
    const int L = m + T2;
    const int Lw = framewise ? m + 2 : L;
    pad = pad && n == 1;
    ggml_context * ctx = c.graph_ctx(MAX_GRAPH_NODES);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, MAX_GRAPH_NODES, false);
    StateIO io(ctx, gf, false);
    auto state_in = [&](int ne0, int ne1, const std::vector<float> & host) { return io.in(ne0, ne1, host); };
    auto state_out = [&](ggml_tensor * t, std::vector<float> & host) { io.out(t, host); };
    ggml_tensor * inT = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_, pad ? 2 : n);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T2);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Lw, framewise ? 2 : T2);
    for (ggml_tensor * t : {inT, pos, mask}) ggml_set_input(t);

    ggml_tensor * x = ggml_add(ctx, neurun::mul_mat_f32(ctx, inp_w_, inT), inp_b_);
    if (pad) x = ggml_view_2d(ctx, x, dim_, 1, x->nb[1], 0);
    {
        ggml_tensor * Z3 = ggml_mul(ctx, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x, dim_, 1, n), dim_, 4, n, 1),
                                    ggml_reshape_3d(ctx, up_w_, dim_, 4, 1));
        x = io.overlap(Z3, dim_, 2, n, st.up_tail, up_b_);
    }
    for (size_t l = 0; l < layers_.size(); ++l) {
        const Layer & B = layers_[l];
        ggml_tensor * h = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), B.n1);
        ggml_tensor * qkv = neurun::mul_mat_f32(ctx, B.qkv, h);
        ggml_tensor * q = ops::rope(ctx, ggml_view_3d(ctx, qkv, dh, H, T2, dh * es, qkv->nb[1], 0), pos, rope_);
        ggml_tensor * k = ops::rope(ctx, ggml_view_3d(ctx, qkv, dh, H, T2, dh * es, qkv->nb[1], (size_t) dim_ * es), pos, rope_);
        ggml_tensor * v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, dim_, T2, qkv->nb[1], (size_t) 2 * dim_ * es));
        ggml_tensor * K = ggml_reshape_2d(ctx, k, dim_, T2), * V = v;
        if (m > 0) {
            K = ggml_concat(ctx, state_in(dim_, m, st.k[l]), K, 1);
            V = ggml_concat(ctx, state_in(dim_, m, st.v[l]), V, 1);
        } else {
            K = ggml_cont(ctx, K);
        }
        state_out(K, st.k[l]);
        state_out(V, st.v[l]);
        const float kq_scale = 1.0f / std::sqrt((float) dh);
        ggml_tensor * Vt = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, V, dh, H, L), 1, 2, 0, 3));
        ggml_tensor * a = nullptr;
        if (!framewise) {
            ggml_tensor * Kp = ggml_view_3d(ctx, K, dh, L, H, K->nb[1], dh * es, 0);
            ggml_tensor * kq = ggml_mul_mat(ctx, Kp, ggml_permute(ctx, q, 0, 2, 1, 3));
            kq = ggml_soft_max_ext(ctx, kq, mask, kq_scale, 0.0f);
            a = ggml_mul_mat(ctx, Vt, kq);
            a = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, a, 0, 2, 1, 3)), dim_, T2);
        } else {

            ggml_tensor * Kp = ggml_view_4d(ctx, K, dh, Lw, H, n, K->nb[1], dh * es, 2 * K->nb[1], 0);
            ggml_tensor * qf = ggml_view_4d(ctx, q, dh, H, 2, n, q->nb[1], q->nb[2], 2 * q->nb[2], 0);
            ggml_tensor * kq = ggml_mul_mat(ctx, Kp, ggml_permute(ctx, qf, 0, 2, 1, 3));
            kq = ggml_soft_max_ext(ctx, kq, mask, kq_scale, 0.0f);
            ggml_tensor * Vf = ggml_view_4d(ctx, Vt, Lw, dh, H, n, Vt->nb[1], Vt->nb[2], 2 * es, 0);
            ggml_tensor * af = ggml_mul_mat(ctx, Vf, kq);
            a = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, af, 0, 2, 1, 3)), dim_, T2);
        }
        x = ggml_add(ctx, x, ggml_mul(ctx, neurun::mul_mat_f32(ctx, B.o, a), B.ls1));
        h = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), B.n2);
        ggml_tensor * gu = ggml_mul(ctx, ggml_silu(ctx, neurun::mul_mat_f32(ctx, B.w1g, h)), neurun::mul_mat_f32(ctx, B.w1u, h));
        x = ggml_add(ctx, x, ggml_mul(ctx, neurun::mul_mat_f32(ctx, B.w2, gu), B.ls2));
    }
    x = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), tf_norm_);
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    neurun::label_graph(gf, framewise ? "mdec.tf" : "mdec.tf.calls");

    io.alloc(c.backend());
    c.alloc(gf);
    ggml_backend_tensor_set(inT, in, 0, (size_t) d_ * n * es);
    if (pad) ggml_backend_tensor_set(inT, in, (size_t) d_ * es, (size_t) d_ * es);
    std::vector<int32_t> pv(T2);
    for (int i = 0; i < T2; ++i) pv[i] = st.pos + i;
    ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
    const int rows = framewise ? 2 : T2;
    std::vector<float> mv((size_t) Lw * rows);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < Lw; ++j) {
            const int diff = (st.pos + i) - (st.pos - m + j);
            mv[(size_t) i * Lw + j] = diff >= 0 && diff < window_ ? 0.0f : -INFINITY;
        }
    ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * es);
    io.set();
    c.run(gf);
    ggml_backend_tensor_get(x, xout, 0, (size_t) dim_ * T2 * es);
    io.get();
    const int keep = std::min(L, window_ - 1);
    for (size_t l = 0; l < layers_.size(); ++l)
        for (std::vector<float> * kv : {&st.k[l], &st.v[l]})
            kv->erase(kv->begin(), kv->begin() + (size_t) (L - keep) * dim_);
    st.pos += T2;
}

void Decoder::seanet(neurun::Compute & c, State & st, const float * xin, int n, int part, float * out, ggml_tensor * mid,
                     int64_t mid_col, int64_t skip) const {
    const size_t es = sizeof(float);
    const int T2 = 2 * n;
    if (skip > 0 && part == 1) throw std::runtime_error("minidec: the front alone doesn't skip");

    std::vector<int64_t> from;
    if (skip > 0) {
        int64_t s = std::min<int64_t>(skip, (int64_t) n * spf_ - 1);
        auto need = [&](int64_t a) {
            s = s < 0 || a < 0 ? -1 : a;
            from.push_back(s);
        };
        need(s - (int64_t) (out_.k - 1) * out_.dil);
        for (size_t i = stages_.size(); i-- > (part == 2 ? 1 : 0);) {
            const Stage & S = stages_[i];
            for (size_t u = S.res.size(); u-- > 0;) need(s - (int64_t) (S.res[u].c1.k - 1) * S.res[u].c1.dil);
            need(s / S.r - 1);
        }
        if (part == 0) need(s - (int64_t) (conv0_.k - 1) * conv0_.dil);
        std::reverse(from.begin(), from.end());
    }
    size_t fi = 0;
    auto ahead = [&] { return fi < from.size() ? from[fi] : (int64_t) -1; };
    ggml_context * ctx = c.graph_ctx(MAX_GRAPH_NODES);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, MAX_GRAPH_NODES, false);
    StateIO io(ctx, gf, true);

    auto cols = [&](ggml_tensor * t, int64_t t0, int64_t a) {
        if (a < t0 || a >= t0 + t->ne[1]) throw std::runtime_error("minidec: bad skip");
        return a == t0 ? t : ggml_view_2d(ctx, t, t->ne[0], t->ne[1] - (a - t0), t->nb[1], (size_t) (a - t0) * t->nb[1]);
    };

    size_t hi = part == 2 ? 1 + stages_[0].res.size() : 0;

    const neurun::Sum sum = quantized_ ? neurun::Sum::chain : neurun::Sum::vec_dot;

    auto cconv = [&](ggml_tensor * x, int64_t & xs, const Conv & cv) {
        const int Hr = (cv.k - 1) * cv.dil;
        const int64_t a = fi < from.size() ? from[fi++] : -1;
        if (a >= 0) {
            ggml_tensor * e = cols(x, xs, a);
            const int64_t N = e->ne[1] - Hr;
            if (Hr > 0) io.out(ggml_view_2d(ctx, e, cv.cin, Hr, e->nb[1], (size_t) N * e->nb[1]), st.hist[hi++]);
            xs = a + Hr;
            if (sum == neurun::Sum::chain) return neurun::conv_f32_chain(ctx, cv.w, e, cv.dil, cv.b);
            ggml_tensor * y = nullptr;
            for (int j = 0; j < cv.k; ++j) {
                ggml_tensor * wj = ggml_view_2d(ctx, cv.w, cv.cin, cv.cout, cv.w->nb[1], (size_t) j * cv.w->nb[2]);
                ggml_tensor * ej = ggml_view_2d(ctx, e, cv.cin, N, e->nb[1], (size_t) j * cv.dil * e->nb[1]);
                y = neurun::mul_mat_f32(ctx, wj, ej, j == cv.k - 1 ? cv.b : nullptr, y, sum);
            }
            return y;
        }
        if (xs != 0) throw std::runtime_error("minidec: bad skip");
        const int T = (int) x->ne[1];
        if (sum == neurun::Sum::chain && Hr > 0 && T >= Hr) {
            std::vector<float> & h = st.hist[hi++];
            ggml_tensor * hin = io.in(cv.cin, Hr, h);
            io.out(ggml_view_2d(ctx, x, cv.cin, Hr, x->nb[1], (size_t) (T - Hr) * x->nb[1]), h);
            return neurun::conv_f32_chain(ctx, cv.w, x, cv.dil, cv.b, hin);
        }
        ggml_tensor * e = x;
        if (Hr > 0) {
            std::vector<float> & h = st.hist[hi++];
            e = ggml_concat(ctx, io.in(cv.cin, Hr, h), x, 1);
            io.out(ggml_view_2d(ctx, e, cv.cin, Hr, e->nb[1], (size_t) T * e->nb[1]), h);
        }
        if (sum == neurun::Sum::chain) return neurun::conv_f32_chain(ctx, cv.w, e, cv.dil, cv.b);
        ggml_tensor * y = nullptr;
        for (int j = 0; j < cv.k; ++j) {
            ggml_tensor * wj = ggml_view_2d(ctx, cv.w, cv.cin, cv.cout, cv.w->nb[1], (size_t) j * cv.w->nb[2]);
            ggml_tensor * ej = ggml_view_2d(ctx, e, cv.cin, T, e->nb[1], (size_t) j * cv.dil * e->nb[1]);
            y = neurun::mul_mat_f32(ctx, wj, ej, j == cv.k - 1 ? cv.b : nullptr, y, sum);
        }
        return y;
    };

    const Stage & S0 = stages_[0];
    if (part != 0 && (!mid || mid->ne[0] != S0.cout || mid_col + (int64_t) T2 * S0.r > mid->ne[1]))
        throw std::runtime_error("minidec: bad front buffer");
    ggml_tensor * xt = nullptr, * x = nullptr;
    int64_t xs = 0;
    if (part == 2) {
        x = ggml_view_2d(ctx, mid, S0.cout, (int64_t) T2 * S0.r, mid->nb[1], (size_t) mid_col * mid->nb[1]);
    } else {
        xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim_, T2);
        ggml_set_input(xt);
        x = cconv(xt, xs, conv0_);
    }
    for (size_t s = 0; s < stages_.size(); ++s) {
        const Stage & S = stages_[s];
        if (s == 0 && part == 2) continue;
        const int64_t a = fi < from.size() ? from[fi++] : -1;
        if (a < 0 && xs != 0) throw std::runtime_error("minidec: bad skip");
        x = ops::snake(ctx, a >= 0 ? cols(x, xs, a) : x, S.act.alpha, S.act.inv, quantized_);
        const int T = (int) x->ne[1];

        if (sum == neurun::Sum::chain) {
            ggml_tensor * prev = io.in(S.cout, S.r, st.tail[s]);
            x = neurun::tconv_f32_chain(ctx, S.w, x, S.r, S.b, prev, io.out_tensor(S.cout, S.r, st.tail[s]));
        } else {
            ggml_tensor * Z3 = ggml_reshape_3d(ctx, neurun::mul_mat_f32(ctx, S.w, x, nullptr, nullptr, sum), S.cout, 2 * S.r, T);
            x = io.overlap(Z3, S.cout, S.r, T, st.tail[s], S.b);
        }
        if (a >= 0) {
            xs = (a + 1) * S.r;
            x = cols(x, a * S.r, xs);
        }
        for (const Res & R : S.res) {
            const int64_t ra = ahead();
            ggml_tensor * xr = ra >= 0 ? cols(x, xs, ra) : x;
            int64_t ys = ra >= 0 ? ra : xs;
            ggml_tensor * y = ops::snake(ctx, xr, R.a1.alpha, R.a1.inv, quantized_);
            y = cconv(y, ys, R.c1);
            y = ops::snake(ctx, y, R.a2.alpha, R.a2.inv, quantized_);

            x = neurun::mul_mat_f32(ctx, R.w2, y, R.b2, nullptr, sum, cols(x, xs, ys));
            xs = ys;
        }
        if (part == 1) break;
    }
    ggml_tensor * res = nullptr;
    if (part != 1) {
        const int64_t oa = ahead();
        x = ops::snake(ctx, oa >= 0 ? cols(x, xs, oa) : x, out_act_.alpha, out_act_.inv, quantized_);
        if (oa >= 0) xs = oa;
        x = cconv(x, xs, out_);
        res = ggml_clamp(ctx, ggml_tanh(ctx, x), -1.0f, 1.0f);
        if (res->ne[0] != 1 || res->ne[1] != (int64_t) n * spf_ - xs || fi != from.size())
            throw std::runtime_error("minidec: unexpected output length");
        ggml_set_output(res);
    } else {
        if (x->ne[0] != S0.cout || x->ne[1] != (int64_t) T2 * S0.r) throw std::runtime_error("minidec: unexpected front output");
        res = ggml_cpy(ctx, x, ggml_view_2d(ctx, mid, S0.cout, x->ne[1], mid->nb[1], 0));
    }
    ggml_build_forward_expand(gf, res);
    neurun::label_graph(gf, part == 1 ? "mdec.seanet.front" : part == 2 ? "mdec.seanet.rest" : "mdec.seanet");

    io.alloc(c.backend());
    c.alloc(gf);
    if (xt) ggml_backend_tensor_set(xt, xin, 0, (size_t) ggml_nelements(xt) * es);
    io.set();
    c.run(gf);
    if (part != 1) ggml_backend_tensor_get(res, out + xs, 0, (size_t) ggml_nelements(res) * es);
    io.get();
}

}
