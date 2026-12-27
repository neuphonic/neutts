#include "minitts/minitts.h"
#include "minitts/ops.h"
#include "neurun/coreml.h"
#include "neurun/matmul.h"
#include "neurun/work.h"

#include "unicode/unicode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <thread>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
#include <stdexcept>

#if defined(__aarch64__) && defined(__ARM_NEON)
#define MTTS_FRAME_NEON 1
#include <arm_neon.h>
#elif defined(__AVX2__)
#define MTTS_FRAME_AVX2 1
#include <immintrin.h>
#endif

namespace minitts {

namespace {

constexpr size_t GRAPH_MAX = 8192;
constexpr size_t FLOW_GRAPH_MAX = 2048;
constexpr size_t STEP_GRAPH_MAX = 2048;

constexpr int V_GROUP = 8;

using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

std::string key(const char * s) { return std::string("minitts.") + s; }

ggml_tensor * T(const neurun::GgufFile & g, const std::string & name) { return g.tensor(name); }

std::string blk(const char * pre, int i, const char * name) {
    char b[128];
    std::snprintf(b, sizeof b, "%s.%d.%s", pre, i, name);
    return b;
}

const float * fdata(const ggml_tensor * t) { return static_cast<const float *>(t->data); }

float silu(float x) { return x / (1.0f + std::exp(-x)); }

void frame_dots(const double * in, int n, int I, const float * W, int O, double * out) {
    int r0 = 0;
#ifdef MTTS_FRAME_NEON
    if (I % 2 == 0 && O % 4 == 0) {
        std::vector<float64x2_t> xa(I), xb(I);
        for (; r0 < n; r0 += 4) {
            int r[4];
            for (int k = 0; k < 4; ++k) r[k] = std::min(r0 + k, n - 1);
            for (int i = 0; i < I; ++i) {
                xa[i] = float64x2_t{in[(size_t) r[0] * I + i], in[(size_t) r[1] * I + i]};
                xb[i] = float64x2_t{in[(size_t) r[2] * I + i], in[(size_t) r[3] * I + i]};
            }
            for (int o = 0; o < O; o += 4) {
                const float * w0 = W + (size_t) o * I, * w1 = w0 + I, * w2 = w1 + I, * w3 = w2 + I;
                float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
                for (int i = 0; i < I; i += 2) {
                    const float64x2_t v0 = vcvt_f64_f32(vld1_f32(w0 + i)), v1 = vcvt_f64_f32(vld1_f32(w1 + i));
                    const float64x2_t v2 = vcvt_f64_f32(vld1_f32(w2 + i)), v3 = vcvt_f64_f32(vld1_f32(w3 + i));
                    const float64x2_t xa0 = xa[i], xb0 = xb[i], xa1 = xa[i + 1], xb1 = xb[i + 1];
                    a0 = vaddq_f64(a0, vmulq_laneq_f64(xa0, v0, 0));
                    a1 = vaddq_f64(a1, vmulq_laneq_f64(xa0, v1, 0));
                    a2 = vaddq_f64(a2, vmulq_laneq_f64(xa0, v2, 0));
                    a3 = vaddq_f64(a3, vmulq_laneq_f64(xa0, v3, 0));
                    b0 = vaddq_f64(b0, vmulq_laneq_f64(xb0, v0, 0));
                    b1 = vaddq_f64(b1, vmulq_laneq_f64(xb0, v1, 0));
                    b2 = vaddq_f64(b2, vmulq_laneq_f64(xb0, v2, 0));
                    b3 = vaddq_f64(b3, vmulq_laneq_f64(xb0, v3, 0));
                    a0 = vaddq_f64(a0, vmulq_laneq_f64(xa1, v0, 1));
                    a1 = vaddq_f64(a1, vmulq_laneq_f64(xa1, v1, 1));
                    a2 = vaddq_f64(a2, vmulq_laneq_f64(xa1, v2, 1));
                    a3 = vaddq_f64(a3, vmulq_laneq_f64(xa1, v3, 1));
                    b0 = vaddq_f64(b0, vmulq_laneq_f64(xb1, v0, 1));
                    b1 = vaddq_f64(b1, vmulq_laneq_f64(xb1, v1, 1));
                    b2 = vaddq_f64(b2, vmulq_laneq_f64(xb1, v2, 1));
                    b3 = vaddq_f64(b3, vmulq_laneq_f64(xb1, v3, 1));
                }
                const float64x2_t sums[2][4] = {{a0, a1, a2, a3}, {b0, b1, b2, b3}};
                for (int k = 0; k < 4 && r0 + k < n; ++k)
                    for (int q = 0; q < 4; ++q)
                        out[(size_t) (r0 + k) * O + o + q] = k % 2 ? vgetq_lane_f64(sums[k / 2][q], 1)
                                                                   : vgetq_lane_f64(sums[k / 2][q], 0);
            }
        }
    }
#elif defined(MTTS_FRAME_AVX2)
    if (O % 4 == 0) {
        std::vector<double> x((size_t) I * 4);
        for (; r0 < n; r0 += 4) {
            for (int k = 0; k < 4; ++k)
                for (int i = 0; i < I; ++i) x[(size_t) i * 4 + k] = in[(size_t) std::min(r0 + k, n - 1) * I + i];
            for (int o = 0; o < O; o += 4) {
                __m256d a[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
                for (int i = 0; i < I; ++i) {
                    const __m256d xv = _mm256_loadu_pd(&x[(size_t) i * 4]);
                    for (int q = 0; q < 4; ++q)
                        a[q] = _mm256_add_pd(a[q], _mm256_mul_pd(xv, _mm256_set1_pd((double) W[(size_t) (o + q) * I + i])));
                }
                for (int q = 0; q < 4; ++q) {
                    double v[4];
                    _mm256_storeu_pd(v, a[q]);
                    for (int k = 0; k < 4 && r0 + k < n; ++k) out[(size_t) (r0 + k) * O + o + q] = v[k];
                }
            }
        }
    }
#endif
    for (int r = r0; r < n; ++r)
        for (int o = 0; o < O; ++o) {
            double acc = 0;
            for (int i = 0; i < I; ++i) acc += in[(size_t) r * I + i] * (double) W[(size_t) o * I + i];
            out[(size_t) r * O + o] = acc;
        }
}

}

Model::Model(neurun::GgufFile && gguf) : gguf_(std::move(gguf)) {
    neurun::GgufFile & g = gguf_;
    if (g.str("general.architecture") != "minitts")
        throw std::runtime_error(g.name() + ": not a NeuTTS Mini backbone (general.architecture " + g.str("general.architecture") + ")");
    hp.tok_vocab = (int) g.u32(key("tok_vocab"));
    hp.xdim = (int) g.u32(key("xdim"));
    hp.d = (int) g.u32(key("d"));
    hp.layers = (int) g.u32(key("layers"));
    hp.heads = (int) g.u32(key("heads"));
    hp.ffn = (int) g.u32(key("ffn"));
    hp.head_depth = (int) g.u32(key("head_depth"));
    hp.head_width = (int) g.u32(key("head_width"));
    hp.z_dim = (int) g.u32(key("z_dim"));
    hp.table = (int) g.u32(key("table_size"));
    hp.lang0 = (int) g.u32(key("ids.lang0"));
    hp.text_unit = (int) g.u32(key("ids.text_unit"));
    hp.timestamps = (int) g.u32(key("ids.timestamps"));
    hp.ev0 = (int) g.u32(key("ids.ev0"));
    hp.n_ipa = (int) g.u32_or(key("ids.n_ipa"), 0);
    hp.languages = g.arr_str(key("languages"));
    hp.frames_scale = g.f32(key("frames.scale"));
    if ((int) g.u32(key("frames.k")) != hp.xdim) throw std::runtime_error(g.name() + ": frames.k != xdim");
    if (hp.ev0 + NE + hp.n_ipa != hp.table) throw std::runtime_error(g.name() + ": unexpected table layout");
    if (hp.z_dim <= 0) throw std::runtime_error(g.name() + ": a backbone without zproj isn't supported");

    settings.steps = (int) g.u32(key("settings.steps"));
    settings.temp = g.f64(key("settings.temp"));
    settings.text = g.f64(key("settings.text"));
    settings.voice = g.f64(key("settings.voice"));
    settings.ref_gap = g.bool_or(key("settings.ref_gap"), false);
    settings.dur_floor = (int) g.u32_or(key("settings.dur_floor"), 0);
    settings.event_temp = g.f64_or(key("settings.event_temp"), 1.0);
    settings.max_frames_cap = (int) g.u32(key("settings.max_frames_cap"));
    settings.r50 = g.arr_f64(key("settings.r50"));
    if (settings.r50.size() != hp.languages.size()) throw std::runtime_error(g.name() + ": settings.r50 doesn't match languages");

    emb = T(g, "emb.weight");
    inp = T(g, "inp.weight");
    bos = T(g, "bos");
    ln_w = T(g, "ln.weight");
    ln_b = T(g, "ln.bias");
    zproj = T(g, "zproj.weight");
    ev_w = T(g, "ev.weight");
    ev_b = T(g, "ev.bias");
    for (int i = 0; i < hp.layers; ++i) {
        blocks.push_back({T(g, blk("blocks", i, "ln1.weight")), T(g, blk("blocks", i, "ln1.bias")),
                          T(g, blk("blocks", i, "qkv.weight")), T(g, blk("blocks", i, "o.weight")),
                          T(g, blk("blocks", i, "ln2.weight")), T(g, blk("blocks", i, "ln2.bias")),
                          T(g, blk("blocks", i, "w1.weight")), T(g, blk("blocks", i, "w2.weight"))});
    }

    int n_gates = 0;
    if (g.has(key("loop.a"))) {
        const int a = (int) g.u32(key("loop.a")), b = (int) g.u32(key("loop.b")), n = (int) g.u32(key("loop.n"));
        const int use = (int) g.u32(key("loop.use"));
        const std::string mode = g.str(key("loop.mode"));
        if (!(0 <= a && a < b && b <= hp.layers && n >= 1 && 0 <= use && use <= n) || (mode != "range" && mode != "each"))
            throw std::runtime_error(g.name() + ": unexpected loop configuration");
        if (mode == "each") {
            for (int i = 0; i < hp.layers; ++i) {
                schedule.push_back({i, -1});
                if (i >= a && i < b)
                    for (int k = 0; k < use; ++k) schedule.push_back({i, (i - a) * n + k});
            }
        } else {
            for (int i = 0; i < b; ++i) schedule.push_back({i, -1});
            for (int p = 0; p < use; ++p)
                for (int i = a; i < b; ++i) schedule.push_back({i, p});
            for (int i = b; i < hp.layers; ++i) schedule.push_back({i, -1});
        }
        n_gates = mode == "range" ? n : n * (b - a);
        if (ggml_nelements(T(g, "loop_gate")) != n_gates) throw std::runtime_error(g.name() + ": loop_gate doesn't fit the loop");
        loop_emb = g.tensor_or_null("loop_emb");
        if (loop_emb && (loop_emb->ne[0] != hp.d || loop_emb->ne[1] != n_gates || loop_emb->type != GGML_TYPE_F32))
            throw std::runtime_error(g.name() + ": loop_emb doesn't fit the loop");
    } else {
        for (int i = 0; i < hp.layers; ++i) schedule.push_back({i, -1});
    }
    h_inp_w = T(g, "head.inp.weight");
    h_inp_b = T(g, "head.inp.bias");
    h_cond_w = T(g, "head.cond.weight");
    h_cond_b = T(g, "head.cond.bias");
    h_fada_w = T(g, "head.fada.1.weight");
    h_fada_b = T(g, "head.fada.1.bias");
    h_out_w = T(g, "head.out.weight");
    h_out_b = T(g, "head.out.bias");
    for (int i = 0; i < hp.head_depth; ++i) {
        hblocks.push_back({T(g, blk("head.blocks", i, "ln.weight")), T(g, blk("head.blocks", i, "ln.bias")),
                           T(g, blk("head.blocks", i, "mlp.0.weight")), T(g, blk("head.blocks", i, "mlp.0.bias")),
                           T(g, blk("head.blocks", i, "mlp.2.weight")), T(g, blk("head.blocks", i, "mlp.2.bias")),
                           T(g, blk("head.blocks", i, "ada.1.weight")), T(g, blk("head.blocks", i, "ada.1.bias"))});
    }
    fr_mean = T(g, "frames.mean");
    fr_down_t = T(g, "frames.down_t");
    fr_up_t = T(g, "frames.up_t");

    for (const char * n : {"bos", "frames.mean", "frames.down_t", "frames.up_t", "head.times.0.freq",
                           "head.times.0.mlp.0.weight", "head.times.0.mlp.0.bias", "head.times.0.mlp.2.weight",
                           "head.times.0.mlp.2.bias", "head.times.0.mlp.3.alpha"})
        if (T(g, n)->type != GGML_TYPE_F32) throw std::runtime_error(g.name() + ": " + n + " must be f32");
    if (n_gates && T(g, "loop_gate")->type != GGML_TYPE_F32) throw std::runtime_error(g.name() + ": loop_gate must be f32");
    post_tag = g.str_or(key("post.tag"), "");
    if (!post_tag.empty()) {
        post_a = g.arr_f64(key("post.a"));
        post_b = g.arr_f64(key("post.b"));
        if ((int) post_a.size() != hp.xdim || (int) post_b.size() != hp.xdim)
            throw std::runtime_error(g.name() + ": the output rescale's a and b aren't [xdim]");
    }

    quantized = !blocks.empty() && blocks[0].qkv->type != GGML_TYPE_F32;
    kv_type = quantized ? GGML_TYPE_F16 : GGML_TYPE_F32;

#if defined(__APPLE__) && defined(__aarch64__)
    static const bool v_rows_on = [] {
        const char * env = ((const char *) 0);
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    v_rows = kv_type == GGML_TYPE_F16 && v_rows_on;
#endif

    g.load(nullptr);

    if (quantized) {
        std::vector<ggml_tensor *> mats, mlps;
        for (const Block & b : blocks) mats.insert(mats.end(), {b.qkv, b.o, b.w1, b.w2});
        const std::vector<ggml_tensor *> block_mats = mats;
        for (const HeadBlock & b : hblocks) {
            mats.push_back(b.ada_w);
            mlps.insert(mlps.end(), {b.mlp0_w, b.mlp2_w});
        }
        mats.push_back(h_fada_w);

        std::vector<ggml_tensor *> kai = mats;
        kai.insert(kai.end(), mlps.begin(), mlps.end());
        std::string kai_note;
        const int kai_n = g.use_kleidiai(kai, &kai_note);
        if (!kai_note.empty()) (void) 0;
        if (kai_n == 0) {

            g.map_q8_0_rows(block_mats);
            g.map_q8_0_panels(kai);

            const bool mapped = g.map_q8_0_sme(mats, mlps) > 0;
#if defined(__aarch64__) || defined(_M_ARM64)
            steps_on_sme = mapped;
#else
            (void) mapped;
#endif
            g.map_q8_0_tiles(block_mats);
        }
    }
    if (n_gates) loop_gate.assign(fdata(T(g, "loop_gate")), fdata(T(g, "loop_gate")) + n_gates);
    spm.load(g, key("spm."));
    hangul_pua = g.bool_or(key("spm.hangul_pua"), false);
    qwen.load(g, key("qwen."));

    const int dh = hp.d / hp.heads;
    std::vector<float> rope_inv;
    for (int i = 0; i < dh / 2; ++i) {
        const float e = (float) (2 * i) / (float) dh;
        rope_inv.push_back(1.0f / std::pow(10000.0f, e));
    }
    rope.set(std::move(rope_inv), 2048);
    compute_time_emb();
}

int Model::lang_index(const std::string & iso) const {
    for (size_t i = 0; i < hp.languages.size(); ++i)
        if (hp.languages[i] == iso) return (int) i;
    return -1;
}

void Model::compute_time_emb() {
    const neurun::GgufFile & g = gguf_;
    const ggml_tensor * freq = T(g, "head.times.0.freq");
    const ggml_tensor * w0 = T(g, "head.times.0.mlp.0.weight"), * b0 = T(g, "head.times.0.mlp.0.bias");
    const ggml_tensor * w2 = T(g, "head.times.0.mlp.2.weight"), * b2 = T(g, "head.times.0.mlp.2.bias");
    const ggml_tensor * alpha = T(g, "head.times.0.mlp.3.alpha");
    const int nf = (int) freq->ne[0], W = hp.head_width, S = settings.steps;
    if (w0->ne[0] != 2 * nf || w0->ne[1] != W || w2->ne[0] != W || w2->ne[1] != W)
        throw std::runtime_error("minitts: unexpected time embedding shapes");
    time_emb.assign((size_t) S * W, 0.0f);
    std::vector<float> in(2 * nf), h1(W), h2(W);
    for (int s = 0; s < S; ++s) {
        const float t = (float) ((double) s / (double) S);
        for (int j = 0; j < nf; ++j) {
            const float a = t * fdata(freq)[j];
            in[j] = std::cos(a);
            in[nf + j] = std::sin(a);
        }
        for (int o = 0; o < W; ++o) {
            double acc = 0;
            for (int j = 0; j < 2 * nf; ++j) acc += (double) fdata(w0)[(size_t) o * 2 * nf + j] * in[j];
            h1[o] = silu((float) acc + fdata(b0)[o]);
        }
        double mean = 0;
        for (int o = 0; o < W; ++o) {
            double acc = 0;
            for (int j = 0; j < W; ++j) acc += (double) fdata(w2)[(size_t) o * W + j] * h1[j];
            h2[o] = (float) acc + fdata(b2)[o];
            mean += h2[o];
        }
        mean /= W;
        double var = 0;
        for (int o = 0; o < W; ++o) var += (h2[o] - mean) * (h2[o] - mean);
        const float den = std::sqrt((float) (var / (W - 1)) + 1e-5f);
        for (int o = 0; o < W; ++o) time_emb[(size_t) s * W + o] = h2[o] * fdata(alpha)[o] / den;
    }
}

std::string quote_map(const std::string & text) {
    std::string out;
    for (size_t i = 0; i < text.size();) {
        if (text.compare(i, 3, "\xE2\x80\x98") == 0 || text.compare(i, 3, "\xE2\x80\x99") == 0) { out += '\''; i += 3; }
        else if (text.compare(i, 3, "\xE2\x80\x9C") == 0 || text.compare(i, 3, "\xE2\x80\x9D") == 0) { out += '"'; i += 3; }
        else out += text[i++];
    }
    return out;
}

std::vector<std::string> whitespace_units(const std::string & text) {
    std::vector<std::string> out;
    std::string cur;
    size_t off = 0;
    while (off < text.size()) {
        const size_t at = off;
        uint32_t cpt;
        try { cpt = unicode_cpt_from_utf8(text, off); } catch (...) { cpt = (unsigned char) text[off++]; }
        const bool ws = cpt == ' ' || (cpt >= 0x09 && cpt <= 0x0D) || (cpt >= 0x1C && cpt <= 0x1F) || cpt == 0x85 ||
                        cpt == 0xA0 || cpt == 0x1680 || (cpt >= 0x2000 && cpt <= 0x200A) || cpt == 0x2028 ||
                        cpt == 0x2029 || cpt == 0x202F || cpt == 0x205F || cpt == 0x3000;
        if (ws) {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur.append(text, at, off - at);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

bool is_nonspeech(const std::string & unit) {
    for (const uint32_t c : unicode_cpts_from_utf8(unit)) {
        const unicode_cpt_flags f = unicode_cpt_flags_from_cpt(c);
        if (f.is_letter || f.is_number) return false;
    }
    return true;
}

namespace {

std::string hangul_to_pua(const std::string & s) {
    std::string out;
    for (const uint32_t ch : unicode_cpts_from_utf8(s)) {
        const int k = (int) ch - 0xAC00;
        if (k >= 0 && k < 11172) {
            out += unicode_cpt_to_utf8(0xE000 + k / (21 * 28));
            out += unicode_cpt_to_utf8(0xE100 + k / 28 % 21);
            if (k % 28) out += unicode_cpt_to_utf8(0xE200 + k % 28);
        } else {
            out += unicode_cpt_to_utf8(ch);
        }
    }
    return out;
}

std::vector<int> group_heads(const std::vector<std::string> & units) {
    std::vector<int> speech;
    for (int i = 0; i < (int) units.size(); ++i)
        if (!is_nonspeech(units[i])) speech.push_back(i);
    if (speech.empty()) return {};
    speech[0] = 0;
    return speech;
}

}

std::vector<int32_t> text_ids(const Model & m, const std::vector<std::string> & units) {
    const std::vector<int> heads = group_heads(units);
    std::vector<int32_t> out;
    size_t h = 0;
    for (int i = 0; i < (int) units.size(); ++i) {
        if (h < heads.size() && heads[h] == i) { out.push_back(m.hp.text_unit); ++h; }
        for (const int32_t p : m.spm.encode(m.hangul_pua ? hangul_to_pua(units[i]) : units[i])) out.push_back(1 + p);
    }
    return out;
}

std::vector<std::vector<int32_t>> unit_ids(const Model & m, const std::vector<std::string> & units) {
    std::vector<std::vector<int32_t>> out;
    for (const std::string & u : units) {
        out.emplace_back();
        for (const int32_t p : m.spm.encode(m.hangul_pua ? hangul_to_pua(u) : u)) out.back().push_back(1 + p);
    }
    return out;
}

namespace {

long limit_tokens(const Model & m, const std::string & norm) {
    const std::vector<int32_t> ids = m.qwen.tokenize("<|im_start|>assistant\n" + norm + "<|im_end|>\n<|im_start|>assistant\n", true);
    return std::max(0L, (long) ids.size() - 8);
}

int frame_limit(const Model & m, int li, long n) {
    const double f = 3 * m.settings.r50[li] * (double) n;
    return std::min((int) std::ceil(f) + 50, m.settings.max_frames_cap);
}
}

int max_frames(const Model & m, const std::string & norm, const std::string & iso) {
    const int li = m.lang_index(iso);
    if (li < 0) throw std::runtime_error("minitts: language " + iso + " isn't one of the model's");
    return frame_limit(m, li, limit_tokens(m, norm));
}

Prompt make_prompt(const Model & m, const std::string & iso, const std::vector<std::string> & voice_units,
                   const std::string & target_norm, const std::vector<std::string> & target_units) {
    Prompt p;
    p.iso = iso;
    const int li = m.lang_index(iso);
    if (li < 0) throw std::runtime_error("minitts: language " + iso + " isn't one of the model's");
    p.prefix = {m.hp.lang0 + li, m.hp.timestamps};
    std::vector<std::string> all = voice_units;
    if (iso == "ja" && !voice_units.empty()) {
        const std::string & last = voice_units.back();
        const bool ends = last.size() >= 3 && (last.compare(last.size() - 3, 3, "\xE3\x80\x82") == 0 ||
                                               last.compare(last.size() - 3, 3, "\xEF\xBC\x81") == 0 ||
                                               last.compare(last.size() - 3, 3, "\xEF\xBC\x9F") == 0);
        if (!ends) all.push_back("\xE3\x80\x82");
    }
    const size_t nvu = all.size();
    all.insert(all.end(), target_units.begin(), target_units.end());
    p.text = text_ids(m, all);

    const std::vector<int32_t> vt = text_ids(m, std::vector<std::string>(all.begin(), all.begin() + (std::ptrdiff_t) nvu));
    if (!vt.empty() && vt.size() < p.text.size() && std::equal(vt.begin(), vt.end(), p.text.begin())) p.voice_text = (int) vt.size();
    p.units = target_units;
    for (const std::string & u : target_units) p.n_units += is_nonspeech(u) ? 0 : 1;
    std::string norm = target_norm;
    if (iso == "ja") {
        norm.clear();
        for (const std::string & u : target_units) norm += u;
    }
    const long n = limit_tokens(m, norm);
    p.max_frames = frame_limit(m, li, n);
    p.typical_frames = m.settings.r50[li] * (double) n;
    return p;
}

Voice load_voice(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("can't open voice " + path);
    char magic[4];
    uint32_t P = 0, dim = 0, S = 0;
    f.read(magic, 4);
    f.read((char *) &P, 4);
    f.read((char *) &dim, 4);
    f.read((char *) &S, 4);
    if (!f || std::memcmp(magic, "MTV1", 4) != 0 || dim != 512) throw std::runtime_error(path + ": not an MTV1 voice file");

    f.seekg(0, std::ios::end);
    const uint64_t size = (uint64_t) f.tellg();
    f.seekg(16);
    if (!f || size < 16 + ((uint64_t) P * dim + S) * 4) throw std::runtime_error(path + ": damaged voice file (shorter than its header says)");
    Voice v;
    v.frames = (int) P;
    v.y.resize((size_t) P * dim);
    v.stream.resize(S);
    f.read((char *) v.y.data(), (std::streamsize) (v.y.size() * 4));
    f.read((char *) v.stream.data(), (std::streamsize) (v.stream.size() * 4));
    if (!f) throw std::runtime_error(path + ": truncated voice file");

    for (const float y : v.y)
        if (!std::isfinite(y) || std::fabs(y) > 10000) throw std::runtime_error(path + ": damaged voice file (bad values)");
    int nf = 0;
    for (const int32_t c : v.stream) {
        if (c == -1) ++nf;
        else if (c < START0 || c >= NE) throw std::runtime_error(path + ": bad event in the voice's stream");
    }
    if (nf != (int) P) throw std::runtime_error(path + ": the voice's stream doesn't have one -1 per frame");
    return v;
}

std::vector<float> pause_stand_in(const Model & m) {
    constexpr int N = 96;
    static const float frame[N] = {
        0.6112762f, 0.24949366f, 0.1665063f, 0.4025403f, 0.5646205f, -0.4149166f, 0.10755532f, -0.038453653f,
        0.3853294f, 0.1757354f, -0.550444f, 0.10692329f, 0.10014097f, -0.23271012f, 0.26907453f, 0.61406296f,
        -0.047926623f, 0.5332284f, -1.126599f, -0.2731144f, 0.3273891f, 0.3373711f, -0.9643106f, 0.1506864f,
        -0.35352263f, -0.20590968f, 0.1990969f, -0.52834076f, -0.06728998f, -0.39207283f, 0.41507992f, 0.03517689f,
        0.04766832f, 0.43705487f, 0.25113392f, -0.8302005f, 0.20948689f, -0.48914346f, -0.18777925f, 1.1601789f,
        -0.03142424f, -0.18367578f, 0.29389355f, 0.030138498f, -0.1018864f, 0.31021658f, -0.19949816f, -0.11135071f,
        0.49549243f, -0.27706102f, -0.16384463f, 0.38984975f, -0.22244768f, -0.5266474f, 0.11486789f, -0.15722695f,
        -0.39986977f, -0.36638632f, -0.52667964f, -0.26790655f, 0.19017392f, 0.4445065f, -0.11385598f, 0.12889928f,
        -0.27398425f, 0.35831022f, -0.3820128f, -0.547522f, -1.0243864f, 0.65310645f, 0.12512888f, 0.74695355f,
        -0.06483613f, 0.02257923f, 0.020700276f, -0.6066596f, -0.25877777f, -0.30546424f, 0.29634687f, -0.0680371f,
        0.17914379f, -0.10488617f, 0.29672763f, -0.3475399f, 0.18124537f, 0.005471935f, -0.41592774f, 0.028068697f,
        0.11583642f, 0.38030186f, 0.21914835f, -0.11258179f, -0.015433341f, -0.40923777f, 0.5304573f, 0.0395652f,
    };
    if (m.hp.xdim != N) return {};
    return std::vector<float>(frame, frame + N);
}

static float unit(std::mt19937_64 & g) { return (float) g() / 18446744073709551616.0f; }

void NativeDraws::eps(int, float * out, int n) {
    for (int i = 0; i < n; i += 2) {
        float u, v, s;
        do {
            u = 2.0f * unit(g_) - 1.0f;
            v = 2.0f * unit(g_) - 1.0f;
            s = u * u + v * v;
        } while (s > 1.0f || s == 0.0f);
        const float f = std::sqrt(-2.0f * std::log(s) / s);
        out[i] = u * f;
        if (i + 1 < n) out[i + 1] = v * f;
    }
}

void NativeDraws::q(int, float * out, int n) {
    for (int i = 0; i < n; ++i) {
        float v;
        do v = -std::log(1.0f - unit(gc_)); while (!(v > 0.0f));
        out[i] = v;
    }
}

struct Elem {
    static constexpr int32_t FRAME_IN = -1, BOS_IN = -2;
    int32_t id;
    const float * x;
};

struct VoiceB0 {
    const Model * model = nullptr;
    std::vector<int32_t> stream;
    int n = 0;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * x = nullptr;
    ggml_tensor * qkv = nullptr;
    VoiceB0() = default;
    VoiceB0(const VoiceB0 &) = delete;
    VoiceB0 & operator=(const VoiceB0 &) = delete;
    ~VoiceB0() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

class Branch;

struct Seg {
    Branch * br;
    const Elem * e;
    int n;
    float * z;

    Branch * share = nullptr;
    int share_n = 0;
    float * share_z = nullptr;

    float * blocks = nullptr;

    bool steps = false;

    const VoiceB0 * b0 = nullptr;
};

struct SegGraph {
    ggml_tensor * pos = nullptr;
    std::vector<ggml_tensor *> ids, xin, badd, mask, out, share_out;
    std::vector<int> n_in;
    std::vector<std::vector<ggml_tensor *>> blocks;

    std::vector<ggml_tensor *> att;
    std::vector<std::pair<int, int>> att_q;
    ops::KvStore kvs;

    std::vector<ggml_tensor *> sel;
    ggml_tensor * sel_all = nullptr;
    std::vector<std::vector<int32_t>> sel_v;
    std::vector<int32_t> sel_all_v;
};

struct StepGraphs {
    struct Kept {
        neurun::KeptGraph kept;
        ggml_cgraph * gf = nullptr;
        uint64_t built = 0;
        SegGraph g;
        std::vector<const Branch *> br;
        std::vector<const ggml_tensor *> k0;
        std::vector<int> cap;
    };
    Kept kind[4];
};

class Branch {
public:
    Branch(const Model & m, neurun::Compute & c) : m_(m), c_(c) {}
    ~Branch() { release(); }

    void reset(int limit, int expect, int keep = 0) {
        if (keep < 0 || keep > (int) tok_.size() || keep > limit) throw std::runtime_error("minitts: bad reuse");
        n_past_ = keep;
        tok_.resize(keep);
        tok_keys_.resize(keep);
        limit_ = limit;
        reserve(std::max(keep, std::min(expect, limit)));
    }

    int reusable(const Elem * e, int n, int n_kv) const {
        constexpr int C = 64;
        int k = 0, low = n_kv;
        for (int i = 0; i + 2 < n && i < (int) tok_.size() && e[i].id >= 0 && e[i].id == tok_[i]; ++i) {
            low = std::min(low, tok_keys_[i]);
            if ((i + 1 + C - 1) / C * C > low / C * C) break;
            k = i + 1;
        }
        return k;
    }

    int n_past() const { return n_past_; }
    uint64_t allocs() const { return allocs_; }

    void took(int n) {
        n_past_ = n;
        tok_.clear();
        tok_keys_.clear();
    }
    void make_room(int n) { reserve(n); }
    ggml_tensor * k(int l) const { return k_[l]; }
    ggml_tensor * v(int l) const { return v_[l]; }

    void share_prompt(const Branch * src, int n) {
        prompt_src_ = n > 0 ? src : nullptr;
        prompt_n_ = prompt_src_ ? n : 0;
    }

    static void append(const Model & m, neurun::Compute & c, const Seg * sg, int ns, StepGraphs * steps = nullptr,
                       const char * label = "mtts.prefill") {
        const HParams & hp = m.hp;
        const int d = hp.d;
        const size_t es = sizeof(float);
        std::vector<int> off(ns);
        int N = 0;

        bool step = steps != nullptr;
        const int n0 = sg[0].n;
        const bool frames = sg[0].e[0].id == Elem::FRAME_IN;
        for (int s = 0; s < ns; ++s) {
            Branch & b = *sg[s].br;
            if (sg[s].n <= 0) throw std::runtime_error("minitts: empty append");
            if (b.n_past_ + sg[s].n > b.limit_) throw std::runtime_error("minitts: KV cache full");
            b.reserve(b.n_past_ + sg[s].n);
            off[s] = N;
            N += sg[s].n;
            step = step && sg[s].n == n0 && (n0 == 1 || (n0 == 2 && sg[s].steps && sg[s].e[1].id >= 0)) &&
                   sg[s].e[0].id != Elem::BOS_IN && (sg[s].e[0].id == Elem::FRAME_IN) == frames && !sg[s].share &&
                   !sg[s].blocks && !sg[s].b0;
            if (Branch * sh = sg[s].share) {
                if (sh->n_past_ != b.n_past_ || sg[s].share_n < 1 || sg[s].share_n > sg[s].n ||
                    sh->n_past_ + sg[s].share_n > sh->limit_)
                    throw std::runtime_error("minitts: bad shared prompt");
                sh->reserve(sh->n_past_ + sg[s].share_n);
            }
        }
        const int kind = (n0 == 2 ? 2 : 0) + (frames ? 1 : 0);
        SegGraph local;
        SegGraph * g = step ? &steps->kind[kind].g : &local;
        g->kvs.ns = ns;
        g->kvs.v_rows = m.v_rows;
        for (int s = 0; s < ns; ++s) {
            g->kvs.col0[s] = off[s];
            g->kvs.n[s] = sg[s].n;
            g->kvs.n_past[s] = sg[s].br->n_past_;
        }
        for (int s = 0; s < ns; ++s)
            if (sg[s].share) {
                const int i = g->kvs.ns++;
                if (i >= 4) throw std::runtime_error("minitts: too many caches in one append");
                g->kvs.col0[i] = off[s];
                g->kvs.n[i] = sg[s].share_n;
                g->kvs.n_past[i] = sg[s].share->n_past_;
            }
        neurun::KeptGraph * kept = nullptr;
        ggml_cgraph * gf = nullptr;
        if (step) {
            StepGraphs::Kept & k = steps->kind[kind];
            const bool pair = n0 == 2;
            bool same = (pair ? k.gf && k.built == c.graphs() : k.kept.ready()) && (int) k.br.size() == ns;
            for (int s = 0; same && s < ns; ++s)
                same = k.br[s] == sg[s].br && k.k0[s] == sg[s].br->k_[0] && k.cap[s] == sg[s].br->cap_;
            if (!same) {
                std::vector<int> n_kv(ns);
                k.br.assign(ns, nullptr);
                k.k0.assign(ns, nullptr);
                k.cap.assign(ns, 0);
                for (int s = 0; s < ns; ++s) {
                    n_kv[s] = sg[s].br->cap_;
                    k.br[s] = sg[s].br;
                    k.k0[s] = sg[s].br->k_[0];
                    k.cap[s] = sg[s].br->cap_;
                }
                static const char * const kind_label[4] = {"mtts.step.event", "mtts.step.frame", "mtts.pair.event",
                                                           "mtts.pair.frame"};
                if (pair) {
                    ggml_context * ctx = c.graph_ctx(STEP_GRAPH_MAX);
                    k.gf = ggml_new_graph_custom(ctx, STEP_GRAPH_MAX, false);
                    build(m, ctx, k.gf, sg, ns, off.data(), N, n_kv.data(), k.g);
                    neurun::label_graph(k.gf, kind_label[kind]);
                    c.alloc(k.gf);
                    k.built = c.graphs();
                } else {
                    ggml_context * ctx = k.kept.begin(c, STEP_GRAPH_MAX);
                    build(m, ctx, k.kept.graph(), sg, ns, off.data(), N, n_kv.data(), k.g);
                    neurun::label_graph(k.kept.graph(), kind_label[kind]);
                    k.kept.end();
                }
            }
            set_keys(k.g, sg);
            if (pair) gf = k.gf;
            else kept = &k.kept;
        } else {
            std::vector<int> n_kv(ns);
            for (int s = 0; s < ns; ++s) n_kv[s] = sg[s].br->n_past_ + sg[s].n;
            ggml_context * ctx = c.graph_ctx(GRAPH_MAX);
            gf = ggml_new_graph_custom(ctx, GRAPH_MAX, false);
            build(m, ctx, gf, sg, ns, off.data(), N, n_kv.data(), local);
            neurun::label_graph(gf, label);
            c.alloc(gf);
        }

        std::vector<int32_t> posv(N);
        for (int s = 0; s < ns; ++s) {
            const Branch & b = *sg[s].br;
            const Elem * e = sg[s].e;
            const int n = sg[s].n, n_past = b.n_past_, n_kv = n_past + n;
            const int ni = g->n_in[s];
            std::vector<int32_t> idv(ni);
            for (int i = 0; i < n; ++i) {
                if (i < ni) idv[i] = e[i].id >= 0 ? e[i].id : 0;
                posv[off[s] + i] = n_past + i;
            }
            ggml_backend_tensor_set(g->ids[s], idv.data(), 0, idv.size() * sizeof(int32_t));
            if (g->xin[s]) {
                std::vector<float> xs((size_t) hp.xdim * ni, 0.0f);
                for (int i = 0; i < ni; ++i)
                    if (e[i].id == Elem::FRAME_IN)
                        for (int j = 0; j < hp.xdim; ++j) xs[(size_t) i * hp.xdim + j] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(e[i].x[j]));
                ggml_backend_tensor_set(g->xin[s], xs.data(), 0, xs.size() * es);
            }
            if (g->badd[s]) {
                std::vector<float> bv((size_t) d * ni, 0.0f);
                for (int i = 0; i < ni; ++i)
                    if (e[i].id == Elem::BOS_IN) std::memcpy(&bv[(size_t) i * d], fdata(m.bos), d * es);
                ggml_backend_tensor_set(g->badd[s], bv.data(), 0, bv.size() * es);
            }
            if (g->mask[s]) {
                std::vector<float> mv((size_t) n_kv * n);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n_kv; ++j) mv[(size_t) i * n_kv + j] = j <= n_past + i ? 0.0f : -INFINITY;
                ggml_backend_tensor_set(g->mask[s], mv.data(), 0, mv.size() * es);
            }
        }
        ggml_backend_tensor_set(g->pos, posv.data(), 0, posv.size() * sizeof(int32_t));
        for (size_t s = 0; s < g->sel.size(); ++s)
            if (g->sel[s]) ggml_backend_tensor_set(g->sel[s], g->sel_v[s].data(), 0, g->sel_v[s].size() * sizeof(int32_t));
        if (g->sel_all) ggml_backend_tensor_set(g->sel_all, g->sel_all_v.data(), 0, g->sel_all_v.size() * sizeof(int32_t));
        if (kept) kept->run(c);
        else c.run(gf);
        for (int s = 0; s < ns; ++s) {
            ggml_backend_tensor_get(g->out[s], sg[s].z, 0, (size_t) hp.z_dim * es);
            Branch & b = *sg[s].br;
            const int n_kv = b.n_past_ + sg[s].n;
            if (!step && !sg[s].steps) b.note(sg[s].e, sg[s].n, n_kv);
            b.n_past_ += sg[s].n;
            if (Branch * sh = sg[s].share) {
                ggml_backend_tensor_get(g->share_out[s], sg[s].share_z, 0, (size_t) hp.z_dim * es);
                sh->note(sg[s].e, sg[s].share_n, n_kv);
                sh->n_past_ += sg[s].share_n;
            }
            for (size_t i = 0; sg[s].blocks && i < g->blocks[s].size(); ++i)
                ggml_backend_tensor_get(g->blocks[s][i], sg[s].blocks + i * d, 0, (size_t) d * es);
        }
    }

private:

    static void build(const Model & m, ggml_context * ctx, ggml_cgraph * gf, const Seg * sg, int ns, const int * off,
                      int N, const int * n_kvs, SegGraph & g) {
        const HParams & hp = m.hp;
        const int d = hp.d, H = hp.heads, dh = d / H;
        const size_t es = sizeof(float);
        g.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
        ggml_set_input(g.pos);
        g.ids.assign(ns, nullptr);
        g.xin.assign(ns, nullptr);
        g.badd.assign(ns, nullptr);
        g.mask.assign(ns, nullptr);
        g.out.assign(ns, nullptr);
        g.share_out.assign(ns, nullptr);
        g.blocks.assign(ns, {});
        g.att.clear();
        g.att_q.clear();
        g.sel.clear();
        g.sel_all = nullptr;
        g.sel_v.clear();
        g.sel_all_v.clear();
        ggml_tensor * pos = g.pos;
        ggml_tensor * x = nullptr;

        auto has = [&](int s, int32_t id) {
            for (int i = 0; i < sg[s].n; ++i)
                if (sg[s].e[i].id == id) return true;
            return false;
        };
        const VoiceB0 * b0 = ns == 1 && sg[0].b0 && !sg[0].steps && !sg[0].blocks && sg[0].n - sg[0].b0->n >= 2 &&
                                     has(0, Elem::FRAME_IN) && has(0, Elem::BOS_IN) && !m.schedule.empty() &&
                                     m.schedule[0].pass < 0 ?
                                 sg[0].b0 : nullptr;
        g.n_in.assign(ns, 0);
        for (int s = 0; s < ns; ++s) {
            const int n = sg[s].n, n_kv = n_kvs[s];
            const int ni = b0 ? n - b0->n : n;
            g.n_in[s] = ni;

            const bool frames = has(s, Elem::FRAME_IN), has_bos = has(s, Elem::BOS_IN);
            g.ids[s] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ni);
            ggml_set_input(g.ids[s]);
            if (frames) {
                g.xin[s] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.xdim, ni);
                ggml_set_input(g.xin[s]);
            }
            ggml_tensor * xs = nullptr;
            if (sg[s].steps) {
                if (has_bos) throw std::runtime_error("minitts: BOS in a step");
                for (int i = 0; i < n; ++i) {
                    ggml_tensor * xi = ggml_get_rows(ctx, m.emb, ggml_view_1d(ctx, g.ids[s], 1, (size_t) i * sizeof(int32_t)));
                    if (sg[s].e[i].id == Elem::FRAME_IN)
                        xi = ggml_add(ctx, xi, neurun::mul_mat_f32(ctx, m.inp, ggml_view_2d(ctx, g.xin[s], hp.xdim, 1, g.xin[s]->nb[1],
                                                                                            (size_t) i * g.xin[s]->nb[1])));
                    xs = xs ? ggml_concat(ctx, xs, xi, 1) : xi;
                }
            } else {
                xs = ggml_get_rows(ctx, m.emb, g.ids[s]);
                if (frames) xs = ggml_add(ctx, xs, neurun::mul_mat_f32(ctx, m.inp, g.xin[s]));
            }
            if (has_bos) {
                g.badd[s] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, ni);
                ggml_set_input(g.badd[s]);
                xs = ggml_add(ctx, xs, g.badd[s]);
            }
            if (b0) xs = ggml_concat(ctx, xs, b0->x, 1);
            if (n > 1 && !sg[s].steps) {
                g.mask[s] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n);
                ggml_set_input(g.mask[s]);
            }
            x = x ? ggml_concat(ctx, x, xs, 1) : xs;
        }
        const float kq_scale = 1.0f / std::sqrt((float) dh);
        std::vector<ggml_tensor *> kc(g.kvs.ns), vc(g.kvs.ns);

        const std::vector<BlockApp> & apps = m.schedule;
        const int na = (int) apps.size();
        auto record = [&](ggml_tensor * t) {
            for (int s = 0; s < ns; ++s)
                if (sg[s].blocks) {
                    ggml_tensor * c = ggml_cont(ctx, ggml_view_2d(ctx, t, d, 1, t->nb[1], (size_t) (off[s] + sg[s].n - 1) * t->nb[1]));
                    ggml_set_output(c);
                    ggml_build_forward_expand(gf, c);
                    g.blocks[s].push_back(c);
                }
        };

        std::vector<std::vector<int32_t>> keep(ns);
        std::vector<int32_t> keep_all;
        bool trim = true;
        for (int s = 0; s < ns; ++s) {
            trim = trim && !sg[s].blocks;
            if (sg[s].share) keep[s].push_back(sg[s].share_n - 1);
            if (keep[s].empty() || keep[s].back() != sg[s].n - 1) keep[s].push_back(sg[s].n - 1);
        }
        if (ns == 1 && keep[0].size() == 1 && sg[0].n >= 2) keep[0].insert(keep[0].begin(), sg[0].n - 2);
        for (int s = 0; s < ns; ++s)
            for (const int32_t c : keep[s]) keep_all.push_back(off[s] + c);
        trim = trim && keep_all.size() >= 2 && (int) keep_all.size() < N;

        auto prompt_from = [&](ggml_tensor * kq, const Branch & b, int l) {
            if (!b.prompt_src_ || ggml_element_size(b.k_[l]) != sizeof(ggml_fp16_t)) return;
            const int32_t magic = 0x3170726e, n0 = b.prompt_n_;
            const ggml_tensor * K0 = b.prompt_src_->k_[l], * V0 = b.prompt_src_->v_[l];
            char * p = reinterpret_cast<char *>(kq->op_params);
            std::memcpy(p, &magic, sizeof magic);
            std::memcpy(p + 4, &n0, sizeof n0);
            std::memcpy(p + 8, &K0, sizeof K0);
            std::memcpy(p + 16, &V0, sizeof V0);
        };

        auto values = [&](ggml_tensor * vl, int64_t nk, ggml_tensor ** vg) {
            if (!m.v_rows) {
                vg[0] = vg[1] = vg[2] = nullptr;
                return ggml_view_3d(ctx, vl, nk, dh, H, vl->nb[1], dh * vl->nb[1], 0);
            }
            vg[0] = ggml_view_4d(ctx, vl, V_GROUP, nk, dh / V_GROUP, H, vl->nb[1], vl->nb[2], (dh / V_GROUP) * vl->nb[2], 0);
            vg[1] = ggml_permute(ctx, vg[0], 1, 0, 2, 3);
            vg[2] = ggml_cont(ctx, vg[1]);
            return ggml_reshape_3d(ctx, vg[2], nk, dh, H);
        };

        auto attend = [&](ggml_tensor * K, ggml_tensor * V, ggml_tensor * const * vg, ggml_tensor * qp,
                          ggml_tensor * mask, const Branch & b, int l, bool one) {
            ggml_tensor * kq = ggml_mul_mat(ctx, K, qp);
            if (one) prompt_from(kq, b, l);
            ggml_tensor * sm = ggml_soft_max_ext(ctx, kq, mask, kq_scale, 0.0f);
            ggml_tensor * pv = ggml_mul_mat(ctx, V, sm);
            if (m.v_rows) {
                ggml_build_forward_expand(gf, sm);
                ggml_build_forward_expand(gf, pv);
            }
            g.att.insert(g.att.end(), {K, V, vg[0], vg[1], vg[2], kq, sm});
            return pv;
        };
        ggml_tensor * x0 = nullptr, * u = nullptr;
        for (int l = 0; l < na; ++l) {
            const int p = apps[l].pass;
            const Block & B = m.blocks[apps[l].block];
            const bool last = trim && l + 1 == na;
            if (last) {
                for (int s = 0; s < ns; ++s) {
                    g.sel.push_back(sg[s].steps ? nullptr : ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) keep[s].size()));
                    if (g.sel.back()) ggml_set_input(g.sel.back());
                }
                g.sel_v = keep;
                g.sel_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) keep_all.size());
                ggml_set_input(g.sel_all);
                g.sel_all_v = keep_all;
            }
            if (p >= 0 && (l == 0 || apps[l - 1].pass != p)) {
                x0 = x;
                if (m.loop_emb) x = ggml_add(ctx, x, ggml_view_1d(ctx, m.loop_emb, d, (size_t) p * m.loop_emb->nb[1]));
                u = x;
            }
            record(x);
            ggml_tensor * h = nullptr, * qkv = nullptr;
            if (b0 && l == 0) {
                ggml_tensor * xt = ggml_view_2d(ctx, x, d, N - b0->n, x->nb[1], 0);
                h = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, xt, 1e-5f), B.ln1_w), B.ln1_b);
                qkv = ggml_concat(ctx, neurun::mul_mat_f32(ctx, B.qkv, h), b0->qkv, 1);
            } else {
                h = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), B.ln1_w), B.ln1_b);
                qkv = neurun::mul_mat_accelerate(ctx, B.qkv, h);
            }

            ggml_tensor * qk = ops::rope(ctx, ggml_view_3d(ctx, qkv, dh, 2 * H, N, dh * es, qkv->nb[1], 0), pos, m.rope);
            ggml_tensor * q = ggml_view_3d(ctx, qk, dh, H, N, qk->nb[1], qk->nb[2], 0);
            ggml_tensor * k = ggml_view_3d(ctx, qk, dh, H, N, qk->nb[1], qk->nb[2], (size_t) d * es);
            for (int s = 0, i = ns; s < ns; ++s) {
                kc[s] = sg[s].br->k_[l];
                vc[s] = sg[s].br->v_[l];
                if (sg[s].share) {
                    kc[i] = sg[s].share->k_[l];
                    vc[i++] = sg[s].share->v_[l];
                }
            }

            ggml_build_forward_expand(gf, ops::kv_store(ctx, ggml_view_2d(ctx, k, d, N, k->nb[2], 0),
                                                        ggml_view_2d(ctx, qkv, d, N, qkv->nb[1], (size_t) 2 * d * es),
                                                        kc.data(), vc.data(), g.kvs));
            ggml_tensor * a = nullptr;
            for (int s = 0; s < ns; ++s) {
                const Branch & b = *sg[s].br;
                const int n = sg[s].n, n_kv = n_kvs[s];
                ggml_tensor * kl = b.k_[l], * vl = b.v_[l];
                if (sg[s].steps) {
                    for (int i = 0; i < n; ++i) {
                        if (last && std::find(keep[s].begin(), keep[s].end(), i) == keep[s].end()) continue;
                        const int nk = n_kv - (n - 1 - i);
                        ggml_tensor * K = ggml_view_3d(ctx, kl, dh, nk, H, kl->nb[1], kl->nb[2], 0);
                        ggml_tensor * vr[3];
                        ggml_tensor * V = values(vl, nk, vr);
                        ggml_tensor * qi = ggml_view_3d(ctx, q, dh, H, 1, q->nb[1], q->nb[2], (size_t) (off[s] + i) * q->nb[2]);
                        ggml_tensor * as = ggml_reshape_2d(ctx, attend(K, V, vr, ggml_permute(ctx, qi, 0, 2, 1, 3), nullptr,
                                                                      b, l, true), d, 1);
                        g.att_q.push_back({s, i});
                        a = a ? ggml_concat(ctx, a, as, 1) : as;
                    }
                    continue;
                }
                const size_t kes = ggml_element_size(kl);
                ggml_tensor * qs = ggml_view_3d(ctx, q, dh, H, n, q->nb[1], q->nb[2], (size_t) off[s] * q->nb[2]);
                ggml_tensor * mask = g.mask[s];
                int nq = n;
                if (last) {
                    nq = (int) keep[s].size();
                    qs = ggml_reshape_3d(ctx, ggml_get_rows(ctx, ggml_view_2d(ctx, qk, d, n, qk->nb[2], (size_t) off[s] * qk->nb[2]),
                                                            g.sel[s]), dh, H, nq);
                    if (mask) {

                        mask = ggml_get_rows(ctx, mask, g.sel[s]);
                        ggml_build_forward_expand(gf, mask);
                    }
                }
                ggml_tensor * K = ggml_view_3d(ctx, kl, dh, n_kv, H, kl->nb[1], kl->nb[2], 0);
                ggml_tensor * vr[3];
                ggml_tensor * V = values(vl, n_kv, vr);
                ggml_tensor * qp = ggml_permute(ctx, qs, 0, 2, 1, 3);

                if (kes == sizeof(ggml_fp16_t) && nq > 1) qp = ggml_cont(ctx, qp);
                ggml_tensor * as = attend(K, V, vr, qp, mask, b, l, nq == 1 && !mask);
                g.att_q.push_back({s, 0});

                as = ggml_reshape_2d(ctx, nq == 1 ? as : ggml_cont(ctx, ggml_permute(ctx, as, 0, 2, 1, 3)), d, nq);
                a = a ? ggml_concat(ctx, a, as, 1) : as;
            }
            if (last) {
                if (p >= 0) {
                    ggml_tensor * x0s = ggml_get_rows(ctx, x0, g.sel_all);
                    u = u == x0 ? x0s : ggml_get_rows(ctx, u, g.sel_all);
                    x0 = x0s;
                }
                x = ggml_get_rows(ctx, x, g.sel_all);
            }
            x = ggml_add(ctx, x, neurun::mul_mat_accelerate(ctx, B.o, a));
            h = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), B.ln2_w), B.ln2_b);
            ggml_tensor * f = ops::gelu_tanh(ctx, neurun::mul_mat_accelerate(ctx, B.w1, h), m.quantized);
            x = ggml_add(ctx, x, neurun::mul_mat_accelerate(ctx, B.w2, f));
            record(x);
            if (p >= 0 && (l + 1 == na || apps[l + 1].pass != p))
                x = ggml_add(ctx, x0, ggml_scale(ctx, ggml_sub(ctx, x, u), m.loop_gate[p]));
        }
        auto z_at = [&](int col) {
            if (trim) col = (int) (std::find(keep_all.begin(), keep_all.end(), col) - keep_all.begin());
            ggml_tensor * last = ggml_view_2d(ctx, x, d, 1, x->nb[1], (size_t) col * x->nb[1]);
            ggml_tensor * z = neurun::mul_mat_f32(ctx, m.zproj, ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, last, 1e-5f), m.ln_w), m.ln_b));
            ggml_set_output(z);
            ggml_build_forward_expand(gf, z);
            return z;
        };
        for (int s = 0; s < ns; ++s) {
            g.out[s] = z_at(off[s] + sg[s].n - 1);
            if (sg[s].share) g.share_out[s] = z_at(off[s] + sg[s].share_n - 1);
        }
    }

    static void set_keys(SegGraph & g, const Seg * sg) {
        auto keys = [](ggml_tensor * t, int dim, int64_t n) {
            t->ne[dim] = n;
            if (t->view_src) return;
            for (int i = 1; i < GGML_MAX_DIMS; ++i) t->nb[i] = t->nb[i - 1] * t->ne[i - 1];
        };
        for (size_t a = 0; a < g.att_q.size(); ++a) {
            ggml_tensor * const * t = &g.att[7 * a];
            const int64_t n_kv = sg[g.att_q[a].first].br->n_past_ + g.att_q[a].second + 1;
            keys(t[0], 1, n_kv);
            if (t[2]) {
                keys(t[2], 1, n_kv);
                keys(t[3], 0, n_kv);
                keys(t[4], 0, n_kv);
                t[1]->ne[0] = n_kv;
                for (int i = 1; i < GGML_MAX_DIMS; ++i) t[1]->nb[i] = t[1]->nb[i - 1] * t[1]->ne[i - 1];
            } else {
                keys(t[1], 0, n_kv);
            }
            keys(t[5], 0, n_kv);
            keys(t[6], 0, n_kv);
        }
    }

    void reserve(int n) {
        if (n <= cap_) return;
        const int L = (int) m_.schedule.size(), d = m_.hp.d, H = m_.hp.heads, dh = d / H;
        const int cap = (std::max({n, cap_ + cap_ / 2, 256}) + 63) / 64 * 64;
        ggml_init_params ip = {ggml_tensor_overhead() * (size_t) (2 * L + 2), nullptr, true};
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) throw std::runtime_error("minitts: can't create a KV cache context");
        std::vector<ggml_tensor *> k, v;
        for (int l = 0; l < L; ++l) {
            k.push_back(ggml_new_tensor_3d(ctx, m_.kv_type, dh, cap, H));
            v.push_back(m_.v_rows ? ggml_new_tensor_3d(ctx, m_.kv_type, V_GROUP, cap, d / V_GROUP)
                                  : ggml_new_tensor_2d(ctx, m_.kv_type, cap, d));
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, c_.backend());
        if (!buf) {
            ggml_free(ctx);
            throw std::runtime_error("minitts: can't allocate a KV cache");
        }
        if (n_past_ > 0) {
            const size_t es = ggml_type_size(m_.kv_type);
            for (int l = 0; l < L; ++l) {
                for (int h = 0; h < H; ++h)
                    std::memcpy(static_cast<char *>(k[l]->data) + (size_t) h * k[l]->nb[2],
                                static_cast<const char *>(k_[l]->data) + (size_t) h * k_[l]->nb[2],
                                (size_t) n_past_ * dh * es);
                for (int r = 0; r < (m_.v_rows ? d / V_GROUP : d); ++r)
                    std::memcpy(static_cast<char *>(v[l]->data) + (size_t) r * v[l]->nb[m_.v_rows ? 2 : 1],
                                static_cast<const char *>(v_[l]->data) + (size_t) r * v_[l]->nb[m_.v_rows ? 2 : 1],
                                (size_t) n_past_ * (m_.v_rows ? V_GROUP : 1) * es);
            }
        }
        release();
        kv_ctx_ = ctx;
        kv_buf_ = buf;
        k_.swap(k);
        v_.swap(v);
        cap_ = cap;
        ++allocs_;
    }

    void release() {
        if (kv_buf_) ggml_backend_buffer_free(kv_buf_);
        if (kv_ctx_) ggml_free(kv_ctx_);
        kv_buf_ = nullptr;
        kv_ctx_ = nullptr;
        k_.clear();
        v_.clear();
        cap_ = 0;
    }

    void note(const Elem * e, int n, int n_kv) {
        if ((int) tok_.size() > n_past_) {
            tok_.resize(n_past_);
            tok_keys_.resize(n_past_);
        }
        if ((int) tok_.size() < n_past_) return;
        for (int i = 0; i < n && e[i].id >= 0; ++i) {
            tok_.push_back(e[i].id);
            tok_keys_.push_back(n_kv);
        }
    }

    const Model & m_;
    neurun::Compute & c_;
    ggml_context * kv_ctx_ = nullptr;
    ggml_backend_buffer_t kv_buf_ = nullptr;
    std::vector<ggml_tensor *> k_, v_;
    int cap_ = 0, n_past_ = 0, limit_ = 0;
    uint64_t allocs_ = 0;

    std::vector<int32_t> tok_, tok_keys_;
    const Branch * prompt_src_ = nullptr;
    int prompt_n_ = 0;
};

class FlowHead {
public:
    FlowHead(const Model & m, neurun::Compute & c) : m_(m), c_(c) {}

    void logits(const float * zg, const float * zc, float * lg, float * lc) {
        const HParams & hp = m_.hp;
        const size_t es = sizeof(float);
        if (!ev_.kept.ready()) {
            ggml_context * ctx = ev_.kept.begin(c_, 64);
            ev_.zg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.z_dim);
            ev_.zc = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.z_dim);
            for (ggml_tensor * t : {ev_.zg, ev_.zc}) ggml_set_input(t);
            ev_.lg = neurun::mul_mat_f32(ctx, m_.ev_w, ev_.zg, m_.ev_b);
            ev_.lc = neurun::mul_mat_f32(ctx, m_.ev_w, ev_.zc, m_.ev_b);
            for (ggml_tensor * t : {ev_.lg, ev_.lc}) {
                ggml_set_output(t);
                ggml_build_forward_expand(ev_.kept.graph(), t);
            }
            neurun::label_graph(ev_.kept.graph(), "mtts.event");
            ev_.kept.end();
        }
        ggml_backend_tensor_set(ev_.zg, zg, 0, hp.z_dim * es);
        ggml_backend_tensor_set(ev_.zc, zc, 0, hp.z_dim * es);

        ev_.kept.run(c_);
        ggml_backend_tensor_get(ev_.lg, lg, 0, NE * es);
        ggml_backend_tensor_get(ev_.lc, lc, 0, NE * es);
    }

    void flow(const float * zg, const float * x0, float * x_out, float * v_out) {
        const HParams & hp = m_.hp;
        const int S = m_.settings.steps;
        const size_t es = sizeof(float);
        FlowGraph & g = graph_[v_out ? 1 : 0];
        if (!g.kept.ready()) build(g, v_out != nullptr);
        ggml_backend_tensor_set(g.zg, zg, 0, hp.z_dim * es);
        ggml_backend_tensor_set(g.x0, x0, 0, hp.xdim * es);
        ggml_backend_tensor_set(g.te, m_.time_emb.data(), 0, m_.time_emb.size() * es);
        g.kept.run(c_);
        ggml_backend_tensor_get(g.x, x_out, 0, hp.xdim * es);
        if (v_out)
            for (int i = 0; i < S; ++i) ggml_backend_tensor_get(g.v[i], v_out + (size_t) i * hp.xdim, 0, hp.xdim * es);
    }

private:
    struct EventGraph {
        neurun::KeptGraph kept;
        ggml_tensor * zg = nullptr, * zc = nullptr, * lg = nullptr, * lc = nullptr;
    };

    struct FlowGraph {
        neurun::KeptGraph kept;
        ggml_tensor * zg = nullptr, * x0 = nullptr, * te = nullptr, * x = nullptr;
        std::vector<ggml_tensor *> v;
    };

    void build(FlowGraph & fg, bool with_v) {
        const HParams & hp = m_.hp;
        const int W = hp.head_width, S = m_.settings.steps;
        const size_t es = sizeof(float);
        ggml_context * ctx = fg.kept.begin(c_, FLOW_GRAPH_MAX);
        ggml_cgraph * gf = fg.kept.graph();
        ggml_tensor * zgt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.z_dim);
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.xdim);
        ggml_tensor * te = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, S);
        for (ggml_tensor * t : {zgt, x, te}) ggml_set_input(t);
        ggml_tensor * x0t = x;
        ggml_tensor * cz = neurun::mul_mat_f32(ctx, m_.h_cond_w, zgt, m_.h_cond_b);
        ggml_tensor * sy = ggml_silu(ctx, ggml_add(ctx, te, cz));
        std::vector<ggml_tensor *> ada, sc1;
        for (const HeadBlock & B : m_.hblocks) {
            ggml_tensor * a = neurun::mul_mat_f32(ctx, B.ada_w, sy, B.ada_b);
            ada.push_back(a);
            sc1.push_back(ggml_scale_bias(ctx, ggml_view_2d(ctx, a, W, S, a->nb[1], (size_t) W * es), 1.0f, 1.0f));
        }
        ggml_tensor * f = neurun::mul_mat_f32(ctx, m_.h_fada_w, sy, m_.h_fada_b);
        ggml_tensor * fsc1 = ggml_scale_bias(ctx, ggml_view_2d(ctx, f, W, S, f->nb[1], (size_t) W * es), 1.0f, 1.0f);
        std::vector<ggml_tensor *> vs;
        for (int i = 0; i < S; ++i) {
            ggml_tensor * h = neurun::mul_mat_f32(ctx, m_.h_inp_w, x, m_.h_inp_b);
            for (size_t b = 0; b < m_.hblocks.size(); ++b) {
                const HeadBlock & B = m_.hblocks[b];
                ggml_tensor * a = ada[b];
                ggml_tensor * sh = ggml_view_1d(ctx, a, W, (size_t) i * a->nb[1]);
                ggml_tensor * g = ggml_view_1d(ctx, a, W, (size_t) i * a->nb[1] + (size_t) 2 * W * es);
                ggml_tensor * sc = ggml_view_1d(ctx, sc1[b], W, (size_t) i * sc1[b]->nb[1]);
                ggml_tensor * t = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, h, 1e-6f), B.ln_w), B.ln_b);
                t = ggml_add(ctx, ggml_mul(ctx, t, sc), sh);
                t = ggml_silu(ctx, neurun::mul_mat_f32(ctx, B.mlp0_w, t, B.mlp0_b));
                t = neurun::mul_mat_f32(ctx, B.mlp2_w, t, B.mlp2_b);
                h = ggml_add(ctx, h, ggml_mul(ctx, g, t));
            }
            ggml_tensor * sh = ggml_view_1d(ctx, f, W, (size_t) i * f->nb[1]);
            ggml_tensor * sc = ggml_view_1d(ctx, fsc1, W, (size_t) i * fsc1->nb[1]);
            ggml_tensor * o = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, h, 1e-6f), sc), sh);
            ggml_tensor * v = neurun::mul_mat_f32(ctx, m_.h_out_w, o, m_.h_out_b);
            if (with_v) {
                ggml_set_output(v);
                vs.push_back(v);
            }
            x = ggml_add(ctx, x, ggml_scale(ctx, v, 1.0f / (float) S));
        }
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
        neurun::label_graph(gf, with_v ? "mtts.flow.v" : "mtts.flow");
        fg.kept.end();
        fg.zg = zgt;
        fg.x0 = x0t;
        fg.te = te;
        fg.x = x;
        fg.v = vs;
    }

    const Model & m_;
    neurun::Compute & c_;
    EventGraph ev_;
    FlowGraph graph_[2];
};

namespace {

struct Grammar {
    enum Phase { FREE, STRESS, OPEN, GAP, PAUSE, TRAIL };
    int n_units, done = 0;
    Phase phase = FREE;
    double last_end = 0.0, start = 0.0, end = 0.0, until = 0.0;
    bool has_end = false;

    Grammar(int n, bool ref_timed) : n_units(n) {
        if (ref_timed && n) { phase = PAUSE; until = 0.0; }
    }

    static double time(int frames, int o) { return frames * F + o * RES; }
    static std::pair<int, bool> slot(double t, int frames) {
        const double j0 = frames * F;
        const int o = (int) std::nearbyint((t - j0) / RES);
        return {o, 0 <= o && o < STEPS && std::fabs(t - (j0 + o * RES)) < 1e-6};
    }

    int allowed(int frames, uint8_t * al) const {
        std::fill(al, al + NE, 0);
        const int k = done;
        if (phase == GAP) {
            const bool last = done == n_units;
            const int o = slot(last_end, frames).first;
            const int e = (int) std::nearbyint(last_end / RES);
            for (int g = 1; g <= DUR_MAX; ++g) al[DUR0 + g] = !last || (e + g) % STEPS == 0;
            if (last) al[EOS] = o == 0;
            else if (o >= 0 && o < STEPS) al[START0 + o] = 1;
            return -1;
        }
        if (phase == PAUSE || phase == TRAIL) {
            const auto [o, fits] = slot(until, frames);
            if (fits) return phase == TRAIL ? EOS : START0 + o;
            al[FRAME] = 1;
            return -1;
        }
        if (phase == STRESS) {
            for (int g = 1; g <= DUR_MAX; ++g) al[DUR0 + g] = 1;
            return -1;
        }
        if (phase == OPEN) {
            if (!has_end) {
                al[FRAME] = 1;
                for (int o = 0; o < STEPS; ++o) al[END0 + o] = time(frames, o) >= start + RES - 1e-6;
                return -1;
            }
            const auto [o, fits] = slot(end, frames);
            if (fits) return END0 + o;
            al[FRAME] = 1;
            return -1;
        }
        al[FRAME] = 1;
        if (k < n_units) {
            for (int o = 0; o < STEPS; ++o) al[START0 + o] = time(frames, o) >= last_end - 1e-6;
            return -1;
        }
        al[EOS] = 1;
        return -1;
    }

    void advance(int c, int frames) {
        if (c >= START0 && c < END0) {
            start = time(frames, c - START0);
            phase = STRESS;
        } else if (phase == GAP && c >= DUR0 && c < NE) {
            until = last_end + (c - DUR0) * RES;
            phase = done == n_units ? TRAIL : PAUSE;
        } else if (c >= DUR0 && c < NE) {
            end = start + (c - DUR0) * RES;
            has_end = true;
            phase = OPEN;
        } else if (c >= END0 && c < DUR0) {
            last_end = has_end ? end : time(frames, c - END0);
            ++done;
            has_end = false;
            phase = GAP;
        }
    }
};

int draw(const float * lg, const uint8_t * al, const float * q, int n, std::vector<float> * p_out = nullptr) {
    float mx = -INFINITY;
    for (int i = 0; i < n; ++i)
        if (al[i]) mx = std::max(mx, lg[i]);
    std::vector<float> p(n, 0.0f);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i)
        if (al[i]) { p[i] = std::exp(lg[i] - mx); sum += p[i]; }
    const float inv = 1.0f / sum;
    int best = -1;
    float bv = -1.0f;
    for (int i = 0; i < n; ++i) {
        p[i] *= inv;
        const float r = p[i] / q[i];
        if (best < 0 || r > bv) { best = i; bv = r; }
    }
    if (p_out) *p_out = p;
    return best;
}

}

void parse_stream(const std::vector<int32_t> & stream, std::vector<std::pair<double, double>> & units,
                  std::vector<std::string> & viol) {
    units.clear();
    int j = 0;
    bool pending = false, open = false, after_end = false;
    double pend_t = 0, open_t = 0;
    int open_d = 0;
    std::vector<int> durs, gaps;
    for (const int32_t c : stream) {
        const bool gap_slot = after_end;
        after_end = false;
        if (c == -1) {
            ++j;
            if (pending) { viol.push_back("START without DUR"); pending = false; }
            continue;
        }
        if (c >= START0 && c < END0) {
            if (open) viol.push_back("START inside a unit");
            pending = true;
            pend_t = Grammar::time(j, c - START0);
            open = false;
        } else if (gap_slot && c >= DUR0 && c < NE) {
            gaps.back() = c - DUR0;
        } else if (c >= DUR0 && c < NE) {
            if (!pending) { viol.push_back("DUR outside a START"); continue; }
            open = true;
            open_t = pend_t;
            open_d = c - DUR0;
            pending = false;
        } else if (c >= END0 && c < DUR0) {
            if (!open) { viol.push_back("END outside a unit"); continue; }
            units.emplace_back(open_t, Grammar::time(j, c - END0));
            durs.push_back(open_d);
            open = false;
            gaps.push_back(0);
            after_end = true;
        }
    }
    if (open || pending) viol.push_back("unit left open");
    for (size_t i = 0; i < units.size(); ++i)
        if (std::fabs((units[i].second - units[i].first) - durs[i] * RES) > 1e-6) viol.push_back("stated DUR differs from END");
    for (size_t i = 0; i + 1 < units.size(); ++i)
        if (std::fabs(units[i + 1].first - (units[i].second + gaps[i] * RES)) > 1e-6) viol.push_back("START differs from stated pause");
    if (!units.empty() && std::fabs(j * F - (units.back().second + gaps.back() * RES)) > 1e-6)
        viol.push_back("trailing silence differs from stated pause");
}

double first_unit_start(const std::vector<int32_t> & stream, int max_frames) {
    int j = 0;
    size_t i = 0;
    for (; i < stream.size() && !(stream[i] >= START0 && stream[i] < END0); ++i)
        if (stream[i] == -1) ++j;
    if (i + 1 >= stream.size()) return -1.0;
    const int d = stream[i + 1];
    if (d < DUR0 || d >= NE) return -1.0;
    const double start = Grammar::time(j, stream[i] - START0);
    int n = j;
    for (size_t k = i + 2; k < stream.size(); ++k) {
        if (stream[k] >= END0 && stream[k] < DUR0) return start;
        if (stream[k] != -1) return -1.0;
        ++n;
    }

    const double end = start + (d - DUR0) * RES;
    for (int e = n; e < max_frames; ++e)
        if (Grammar::slot(end, e).second) return (int) stream.size() + (e - n) + 1 <= 4 * max_frames ? start : -1.0;
    return -1.0;
}

Generator::Generator(const Model & m, int threads, int gen_threads) : m_(m), compute_(threads) {
    gen_threads_ = std::min(gen_threads > 0 ? gen_threads : neurun::step_threads(compute_.threads()), compute_.threads());
    c_ = std::make_unique<Branch>(m_, compute_);
    v_ = std::make_unique<Branch>(m_, compute_);
    t_ = std::make_unique<Branch>(m_, compute_);
    head_ = std::make_unique<FlowHead>(m_, compute_);
    steps_ = std::make_unique<StepGraphs>();
}

Generator::~Generator() { end_ahead(); }

template <typename Dst>
static void transpose_rows8(const uint16_t * src, int64_t rs, int rows, int np, Dst dst, size_t pstride) {
    const int np8 = (np + 7) / 8 * 8;
    for (int r8 = 0; r8 < rows / 8; ++r8) {
        const uint16_t * s0 = src + (size_t) r8 * 8 * rs;
        char * d0 = dst(r8);
        for (int p = 0; p < np8; p += 8) {
#if defined(MTTS_FRAME_NEON)
            uint16x8_t r[8];
            for (int k = 0; k < 8; ++k) r[k] = vld1q_u16(s0 + (size_t) k * rs + p);
            const uint16x8x2_t t0 = vtrnq_u16(r[0], r[1]), t1 = vtrnq_u16(r[2], r[3]);
            const uint16x8x2_t t2 = vtrnq_u16(r[4], r[5]), t3 = vtrnq_u16(r[6], r[7]);
            const uint32x4x2_t u0 = vtrnq_u32(vreinterpretq_u32_u16(t0.val[0]), vreinterpretq_u32_u16(t1.val[0]));
            const uint32x4x2_t u1 = vtrnq_u32(vreinterpretq_u32_u16(t0.val[1]), vreinterpretq_u32_u16(t1.val[1]));
            const uint32x4x2_t u2 = vtrnq_u32(vreinterpretq_u32_u16(t2.val[0]), vreinterpretq_u32_u16(t3.val[0]));
            const uint32x4x2_t u3 = vtrnq_u32(vreinterpretq_u32_u16(t2.val[1]), vreinterpretq_u32_u16(t3.val[1]));
            auto c64 = [](uint32x4_t a) { return vreinterpretq_u64_u32(a); };
            const uint16x8_t o[8] = {
                vreinterpretq_u16_u64(vtrn1q_u64(c64(u0.val[0]), c64(u2.val[0]))),
                vreinterpretq_u16_u64(vtrn1q_u64(c64(u1.val[0]), c64(u3.val[0]))),
                vreinterpretq_u16_u64(vtrn1q_u64(c64(u0.val[1]), c64(u2.val[1]))),
                vreinterpretq_u16_u64(vtrn1q_u64(c64(u1.val[1]), c64(u3.val[1]))),
                vreinterpretq_u16_u64(vtrn2q_u64(c64(u0.val[0]), c64(u2.val[0]))),
                vreinterpretq_u16_u64(vtrn2q_u64(c64(u1.val[0]), c64(u3.val[0]))),
                vreinterpretq_u16_u64(vtrn2q_u64(c64(u0.val[1]), c64(u2.val[1]))),
                vreinterpretq_u16_u64(vtrn2q_u64(c64(u1.val[1]), c64(u3.val[1]))),
            };
            for (int k = 0; k < 8; ++k) vst1q_u16(reinterpret_cast<uint16_t *>(d0 + (size_t) (p + k) * pstride), o[k]);
#else
            for (int k = 0; k < 8; ++k)
                for (int j = 0; j < 8; ++j)
                    reinterpret_cast<uint16_t *>(d0 + (size_t) (p + k) * pstride)[j] = s0[(size_t) j * rs + p + k];
#endif
        }
    }
}

struct CoreMLPrefill {
    neurun::CoreMLModel model;
    int S = 0;

    bool cf = false;

    int kvstack = 0;
    std::vector<std::string> kv_names(int A) const {
        if (kvstack == 2) return {"k", "v"};
        if (kvstack == 1) return {"kv"};
        std::vector<std::string> n;
        for (int l = 0; l < A; ++l) n.insert(n.end(), {"k_" + std::to_string(l), "v_" + std::to_string(l)});
        return n;
    }
    bool own = false;
    std::vector<uint16_t> emb, frames, sel;
    std::vector<float> z;
    std::vector<neurun::CoreMLModel::Tensor> in, out;

    bool explicit_in = false;
    int J = 2;
    std::vector<uint16_t> mask, cos, sin;
    std::vector<uint16_t> cos_tab, sin_tab;

    struct Cand {
        int g, col0, m;
        int start = -1, vcol = -1, jz = -1, jv = -1;
        int pause = 0;
    };
    int vblk = -1, vblk_n = 0;
    std::vector<Cand> cands;

    int P = 0;
    std::vector<uint16_t> pk, pv, pmask;
    std::vector<int32_t> pre_ids;
    int pmask_n = -1;

    void pre_alloc(int A, int d, bool own) {
        std::string ow;
        if (own) own_pkv = model.own_inputs({"pk", "pv"}, &ow);
        if (own && !own_pkv) (void) 0;
        if (!own_pkv) {
            pk.assign((size_t) P * A * d, 0);
            pv.assign((size_t) d * A * P, 0);
        }
        in[ipk].data = own_pkv ? nullptr : pk.data();
        in[ipk + 1].data = own_pkv ? nullptr : pv.data();
    }

    template <typename F>
    void pkv(int d, F && f) {
        if (!own_pkv) {
            f(pk.data(), (int64_t) d, pv.data(), (int64_t) P);
            return;
        }
        model.with_input("pk", [&](uint16_t * k, int64_t rk) {
            model.with_input("pv", [&](uint16_t * v, int64_t rv) { f(k, rk, v, rv); });
        });
    }

    bool pre_held = false;
    uint64_t pre_allocs[2] = {0, 0};

    bool own_pkv = false;
    int ipk = -1;

    struct Job {
        const uint16_t * src;
        int64_t rs;
        bool is_k;
        int l;
    };
    struct Transposes {
        std::vector<Job> jobs;
        Branch * br[2] = {nullptr, nullptr};
        int np[2] = {0, 0};
        int p0 = 0;
        int d = 0, dh = 0;
    } tr;
    neurun::KeptGraph tr_graph;

    bool jobs_of(const std::vector<neurun::CoreMLModel::View> & views, int A, int d, std::vector<Job> & jobs) const {
        jobs.clear();
        for (const auto & vw : views) {
            if (vw.f32 || vw.shape.size() != 4 || vw.strides[3] != 1) return false;
            const uint16_t * src = static_cast<const uint16_t *>(vw.data);
            const int64_t rs = vw.strides[1];
            if (kvstack == 0) {
                if (vw.name.size() < 3 || vw.name[1] != '_') return false;
                const int l = std::atoi(vw.name.c_str() + 2);
                if (l < 0 || l >= A) return false;
                jobs.push_back({src, rs, vw.name[0] == 'k', l});
            } else if (kvstack == 2 && (vw.name == "k" || vw.name == "v") && vw.shape[1] == (int64_t) A * d) {
                for (int l = 0; l < A; ++l) jobs.push_back({src + (size_t) l * d * rs, rs, vw.name == "k", l});
            } else if (kvstack == 1 && vw.name == "kv" && vw.shape[1] == (int64_t) 2 * A * d) {
                for (int l = 0; l < A; ++l) {
                    jobs.push_back({src + (size_t) l * d * rs, rs, true, l});
                    jobs.push_back({src + (size_t) (A + l) * d * rs, rs, false, l});
                }
            } else {
                return false;
            }
        }
        return (int) jobs.size() == 2 * A;
    }
};

struct Generator::Ahead {
    std::thread th;
    std::mutex m;
    std::condition_variable cv;
    std::function<const Prompt *()> get;
    const Prompt * p = nullptr;
    const Voice * v = nullptr;
    int state = 0;
    bool released = false;
    const std::vector<neurun::CoreMLModel::View> * views = nullptr;
    CoreMLPrefill * cmp = nullptr;
    int P0 = 0;
    std::vector<int> gs;
    void publish(const std::vector<neurun::CoreMLModel::View> & vs) {
        std::unique_lock<std::mutex> lk(m);
        views = &vs;
        state = 1;
        cv.notify_all();
        cv.wait(lk, [&] { return released; });
    }
    int wait() {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return state != 0; });
        return state;
    }
    void release() {
        {
            std::lock_guard<std::mutex> lk(m);
            released = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
    }
};

void Generator::ahead_wait() { ahead_->wait(); }

void Generator::start_next() {
    if (!next_p_) return;
    end_ahead();
    ahead_ = std::make_unique<Ahead>();
    Ahead * a = ahead_.get();
    a->get = std::move(next_p_);
    a->v = next_v_;
    next_p_ = nullptr;
    next_v_ = nullptr;
    a->th = std::thread([this, a] {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
        NativeDraws none(0);
        try {
            const Prompt * p = a->get();
            {
                std::lock_guard<std::mutex> lk(a->m);
                a->p = p;
            }
            if (p) run(*p, *a->v, none, false, nullptr, 0, nullptr, a);
        } catch (...) {
        }
        std::lock_guard<std::mutex> lk(a->m);
        if (a->state == 0) a->state = 2;
        a->cv.notify_all();
    });
}

void Generator::end_ahead() {
    if (!ahead_) return;
    ahead_->release();
    ahead_.reset();
}

static void coreml_transposes(ggml_tensor * dst, int, int nth, void * ud) {
    const CoreMLPrefill::Transposes & tr = *static_cast<const CoreMLPrefill::Transposes *>(ud);
    neurun::WorkUnits w(dst, nth, (int) tr.jobs.size() * 2);
    for (int u; w.next(u);) {
        const CoreMLPrefill::Job & j = tr.jobs[u / 2];
        Branch * b = tr.br[u % 2];
        ggml_tensor * t = j.is_k ? b->k(j.l) : b->v(j.l);
        transpose_rows8(j.src, j.rs, tr.d, tr.np[u % 2], [&](int r8) {
            const int c0 = r8 * 8;
            return static_cast<char *>(t->data) + (size_t) tr.p0 * t->nb[1] +
                   (j.is_k ? (size_t) (c0 / tr.dh) * t->nb[2] + (size_t) (c0 % tr.dh) * sizeof(ggml_fp16_t)
                           : (size_t) (c0 / V_GROUP) * t->nb[2]);
        }, t->nb[1]);
    }
}

bool Generator::use_coreml(const std::string & path, std::string * why, const std::string & function) {
    auto no = [&](const std::string & w) {
        if (why) *why = w;
        return false;
    };
        if (!neurun::CoreMLModel::available()) return no("no Core ML");
    if (m_.kv_type != GGML_TYPE_F16 || !m_.v_rows) return no("not for a backbone with an f32 cache");
    if (m_.emb->type != GGML_TYPE_F32 || m_.bos->type != GGML_TYPE_F32) return no("the table isn't f32");
    auto cm = std::make_unique<CoreMLPrefill>();
    const neurun::CoreMLModel::Units units = ((neurun::CoreMLModel::Units::ane));
    std::string w;
    if (!cm->model.load(path, units, &w, function)) return no(w);
    const HParams & hp = m_.hp;
    const int d = hp.d, H = hp.heads, dh = d / H, A = (int) m_.schedule.size();
    const std::vector<int64_t> se = cm->model.shape("emb", false);
    if (se.size() != 4 || se[0] != 1 || se[1] != d || se[2] != 1 || se[3] < 2) return no("emb isn't [1, d, 1, S]");
    const int S = cm->S = (int) se[3];
    using V = std::vector<int64_t>;
    const V ss = cm->model.shape("sel", false);
    const int J = cm->J = ss.size() == 2 && ss[0] == S && ss[1] >= 2 ? (int) ss[1] : 0;
    if (cm->model.shape("frames", false) != V{1, hp.xdim, 1, S} || !J || cm->model.shape("z", true) != V{1, hp.z_dim, 1, J} ||
        !cm->model.shape("k_" + std::to_string(A), true).empty())
        return no("the model's inputs or outputs don't fit this backbone");
    cm->explicit_in = cm->model.shape("mask", false) == V{1, S, 1, S};
    if (cm->explicit_in != (cm->model.shape("cos", false) == V{1, 1, dh / 2, S}) ||
        cm->explicit_in != (cm->model.shape("sin", false) == V{1, 1, dh / 2, S}) || (J > 2 && !cm->explicit_in))
        return no("the model's mask, cos and sin inputs don't fit this backbone");
    if (const V sp = cm->model.shape("pk", false); !sp.empty()) {
        const int P = sp.size() == 4 ? (int) sp[1] : 0;
        if (!cm->explicit_in || P < 1 || sp != V{1, P, A, d} || cm->model.shape("pv", false) != V{1, d, A, P} ||
            cm->model.shape("pmask", false) != V{1, P, 1, S})
            return no("the model's prefix inputs don't fit this backbone");
        cm->P = P;
    }
    if (cm->model.shape("k", true) == V{1, (int64_t) A * d, 1, S} && cm->model.shape("v", true) == V{1, (int64_t) A * d, 1, S})
        cm->kvstack = 2;
    else if (cm->model.shape("kv", true) == V{1, (int64_t) 2 * A * d, 1, S})
        cm->kvstack = 1;
    cm->cf = cm->kvstack > 0 || cm->model.shape("k_0", true) == V{1, d, 1, S};
    if (cm->P > 0 && !cm->cf) return no("a short model's keys and values must be channels first");
    for (int l = 0; l < A && cm->kvstack == 0; ++l) {
        const V k = cm->model.shape("k_" + std::to_string(l), true), v = cm->model.shape("v_" + std::to_string(l), true);
        if (cm->cf ? (k != V{1, d, 1, S} || v != V{1, d, 1, S}) : (k != V{1, H, S, dh} || v != V{1, d / V_GROUP, S, V_GROUP}))
            return no("the model's keys and values are neither channels first nor laid out as the f16 cache");
    }
    static const bool own = [] {
        const char * env = ((const char *) 0);
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    if (cm->cf) {

        if (own && coreml_short_.load() && (cm->P == 0 || cm->S > coreml_short_.load()->S)) {
            cm->own = true;
        } else if (own) {
            std::string ow;
            if (!cm->model.own_outputs(cm->kv_names(A), &ow))
                (void) 0;
        }
        cm->tr.d = d;
        cm->tr.dh = dh;
        ggml_context * tctx = cm->tr_graph.begin(compute_, 2);
        ggml_tensor * op = ggml_custom_4d(tctx, GGML_TYPE_F32, 1, 1, 1, 1, nullptr, 0, coreml_transposes, GGML_N_TASKS_MAX, &cm->tr);
        ggml_build_forward_expand(cm->tr_graph.graph(), op);
        cm->tr_graph.end();
    }
    cm->emb.assign((size_t) d * S, 0);
    cm->frames.assign((size_t) hp.xdim * S, 0);
    cm->sel.assign((size_t) S * J, 0);
    cm->z.assign((size_t) hp.z_dim * J, 0.0f);
    cm->in = {{"emb", cm->emb.data(), {1, d, 1, S}, {}, false},
              {"frames", cm->frames.data(), {1, hp.xdim, 1, S}, {}, false},
              {"sel", cm->sel.data(), {S, J}, {}, false}};
    if (cm->explicit_in) {
        const int h = dh / 2;
        cm->cos_tab.resize((size_t) 2 * S * h);
        cm->sin_tab.resize((size_t) 2 * S * h);
        for (int i = 0; i < h; ++i) {
            const float inv = 1.0f / std::pow(10000.0f, (float) (2 * i) / (float) dh);
            for (int p = 0; p < 2 * S; ++p) {
                const float a = (float) p * inv;
                cm->cos_tab[(size_t) p * h + i] = ggml_fp32_to_fp16(std::cos(a));
                cm->sin_tab[(size_t) p * h + i] = ggml_fp32_to_fp16(std::sin(a));
            }
        }
        cm->mask.assign((size_t) S * S, 0);
        cm->cos.assign((size_t) h * S, 0);
        cm->sin.assign((size_t) h * S, 0);
        const uint16_t off = ggml_fp32_to_fp16(-1e4f);
        for (int k = 0; k < S; ++k)
            for (int q = 0; q < S; ++q) cm->mask[(size_t) k * S + q] = k <= q ? 0 : off;
        for (int j = 0; j < S; ++j)
            for (int i = 0; i < h; ++i) {
                cm->cos[(size_t) i * S + j] = cm->cos_tab[(size_t) j * h + i];
                cm->sin[(size_t) i * S + j] = cm->sin_tab[(size_t) j * h + i];
            }
        cm->in.push_back({"mask", cm->mask.data(), {1, S, 1, S}, {}, false});
        cm->in.push_back({"cos", cm->cos.data(), {1, 1, h, S}, {}, false});
        cm->in.push_back({"sin", cm->sin.data(), {1, 1, h, S}, {}, false});
    }
    if (const int P = cm->P; P > 0) {
        cm->pmask.assign((size_t) P * S, ggml_fp32_to_fp16(-1e4f));
        cm->pmask_n = 0;
        cm->in.push_back({"pmask", cm->pmask.data(), {1, P, 1, S}, {}, false});
        cm->in.push_back({"pk", nullptr, {1, P, A, d}, {}, false});
        cm->in.push_back({"pv", nullptr, {1, d, A, P}, {}, false});
        cm->ipk = (int) cm->in.size() - 2;
        if (!cm->own) cm->pre_alloc(A, d, own);
    }

    std::vector<uint16_t> scratch((size_t) 2 * d * S);
    std::vector<neurun::CoreMLModel::Tensor> out;
    for (int l = 0; l < A && !cm->cf; ++l) {
        out.push_back({"k_" + std::to_string(l), scratch.data(), {1, H, S, dh}, {}, false});
        out.push_back({"v_" + std::to_string(l), scratch.data() + (size_t) d * S, {1, d / V_GROUP, S, V_GROUP}, {}, false});
    }
    out.push_back({"z", cm->z.data(), {1, hp.z_dim, 1, J}, {}, true});
    cm->sel[0] = cm->sel[1] = ggml_fp32_to_fp16(1.0f);
    if (!cm->own && !cm->model.predict(cm->in, out, &w)) return no("warm-up: " + w);

    if (cm->P > 0) {
        if (CoreMLPrefill * sm = coreml_short_.load()) {
            if (cm->S <= sm->S) return no("a short model is already in use");
            if (coreml_long_.load()) return no("a long model is already in use");
            coreml_l_ = std::move(cm);
            coreml_long_.store(coreml_l_.get());
        } else {
            coreml_s_ = std::move(cm);
            coreml_short_.store(coreml_s_.get());
        }
    } else {
        if (coreml_full_.load()) return no("a full model is already in use");
        coreml_ = std::move(cm);
        coreml_full_.store(coreml_.get());
    }
    return true;
}

bool Generator::coreml_wake() {
    CoreMLPrefill * cm = last_model_ == 1   ? coreml_long_.load()
                         : last_model_ == 2 ? coreml_full_.load()
                                            : coreml_short_.load();
    if (!cm || coreml_hold_.load() || !cm->cf || cm->own) return false;
    std::vector<neurun::CoreMLModel::Tensor> out = {{"z", cm->z.data(), {1, m_.hp.z_dim, 1, cm->J}, {}, true}};
    std::string why;
    return cm->model.predict(cm->in, out, &why, [](const std::vector<neurun::CoreMLModel::View> &) {});
}

void Generator::coreml_loading(bool on) {
    {
        std::lock_guard<std::mutex> lk(coreml_mu_);
        coreml_pending_ = on;
    }
    if (!on) coreml_cv_.notify_all();
}

static int prefill_stream_count(const Settings & S, const std::vector<int32_t> & rs) {
    const bool timed = std::any_of(rs.begin(), rs.end(), [](int32_t c) { return c >= 0; });
    int e = -1;
    if (S.ref_gap && timed)
        for (int i = 0; i < (int) rs.size(); ++i)
            if (rs[i] >= END0 && rs[i] < DUR0) e = i;
    return e >= 0 ? e + 1 : (int) rs.size();
}

void Generator::prepare(Voice & v) {
    v.b0.reset();
    static const bool on = [] {
        const char * env = ((const char *) 0);
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    if (!on || m_.schedule.empty() || m_.schedule[0].pass >= 0) return;

    if (m_.quantized && neurun::accelerate_on()) return;

    const Settings & S = m_.settings;
    const bool use_t = S.text != 1.0, use_v = S.voice != 0.0;
    if (use_t || (use_v && !m_.quantized)) return;
    const HParams & hp = m_.hp;
    const int X = hp.xdim, d = hp.d;
    std::vector<float> rx = v.x;
    if ((int) rx.size() != v.frames * X) {
        rx.resize((size_t) v.frames * X);
        x_of_y(v.y.data(), v.frames, rx.data());
    }
    const int n = prefill_stream_count(m_.settings, v.stream);
    if (n < 2 || std::find(v.stream.begin(), v.stream.begin() + n, -1) == v.stream.begin() + n) return;

    ggml_context * ctx = compute_.graph_ctx(64);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ggml_tensor * xin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, X, n);
    ggml_tensor * badd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n);
    for (ggml_tensor * t : {ids, xin, badd}) ggml_set_input(t);
    ggml_tensor * x = ggml_add(ctx, ggml_get_rows(ctx, m_.emb, ids), neurun::mul_mat_f32(ctx, m_.inp, xin));
    x = ggml_add(ctx, x, badd);
    const Block & B = m_.blocks[m_.schedule[0].block];
    ggml_tensor * h = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), B.ln1_w), B.ln1_b);
    ggml_tensor * qkv = neurun::mul_mat_f32(ctx, B.qkv, h);
    ggml_set_output(x);
    ggml_set_output(qkv);
    ggml_build_forward_expand(gf, x);
    ggml_build_forward_expand(gf, qkv);
    compute_.alloc(gf);
    std::vector<int32_t> idv(n);
    std::vector<float> xs((size_t) X * n, 0.0f), zeros((size_t) d * n, 0.0f);
    for (int i = 0, fi = 0; i < n; ++i) {
        if (v.stream[i] == -1) {
            idv[i] = 0;
            for (int j = 0; j < X; ++j) xs[(size_t) i * X + j] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(rx[(size_t) fi * X + j]));
            ++fi;
        } else {
            idv[i] = hp.ev0 + v.stream[i];
        }
    }
    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));
    ggml_backend_tensor_set(xin, xs.data(), 0, xs.size() * sizeof(float));
    ggml_backend_tensor_set(badd, zeros.data(), 0, zeros.size() * sizeof(float));
    compute_.run(gf);

    auto b0 = std::make_shared<VoiceB0>();
    ggml_init_params ip = {ggml_tensor_overhead() * 2, nullptr, true};
    b0->ctx = ggml_init(ip);
    if (!b0->ctx) throw std::runtime_error("minitts: can't create a voice's context");
    b0->x = ggml_new_tensor_2d(b0->ctx, GGML_TYPE_F32, d, n);
    b0->qkv = ggml_new_tensor_2d(b0->ctx, GGML_TYPE_F32, qkv->ne[0], n);
    b0->buf = ggml_backend_alloc_ctx_tensors(b0->ctx, compute_.backend());
    if (!b0->buf) throw std::runtime_error("minitts: can't allocate a voice's first block columns");
    std::vector<float> tmp((size_t) qkv->ne[0] * n);
    ggml_backend_tensor_get(x, tmp.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(b0->x, tmp.data(), 0, ggml_nbytes(b0->x));
    ggml_backend_tensor_get(qkv, tmp.data(), 0, ggml_nbytes(qkv));
    ggml_backend_tensor_set(b0->qkv, tmp.data(), 0, ggml_nbytes(b0->qkv));
    b0->model = &m_;
    b0->stream.assign(v.stream.begin(), v.stream.begin() + n);
    b0->n = n;
    v.b0 = std::move(b0);
}

std::vector<float> Generator::text_attention(const std::vector<int32_t> & prefix, const std::vector<int32_t> & text,
                                             const float * x_in, int n, const std::vector<std::pair<int, int>> & heads) {
    const HParams & hp = m_.hp;
    const int d = hp.d, H = hp.heads, dh = d / H, X = hp.xdim;
    const int P = (int) (prefix.size() + text.size()), N = P + 1 + n, T = (int) text.size();
    const size_t es = sizeof(float);
    const std::vector<BlockApp> & apps = m_.schedule;
    if (n < 1 || T < 1 || heads.empty()) throw std::runtime_error("minitts: text_attention needs frames, text and heads");
    int last = 0;
    for (const auto & [l, h] : heads) {
        if (l < 0 || l >= (int) apps.size() || h < 0 || h >= H) throw std::runtime_error("minitts: no such attention head");
        last = std::max(last, l);
    }

    ggml_context * ctx = compute_.graph_ctx(GRAPH_MAX);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, GRAPH_MAX, false);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    ggml_tensor * xin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, X, N);
    ggml_tensor * badd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, N);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
    for (ggml_tensor * t : {ids, xin, badd, pos, mask}) ggml_set_input(t);
    ggml_tensor * x = ggml_add(ctx, ggml_get_rows(ctx, m_.emb, ids), neurun::mul_mat_f32(ctx, m_.inp, xin));
    x = ggml_add(ctx, x, badd);
    const float kq_scale = 1.0f / std::sqrt((float) dh);
    std::vector<ggml_tensor *> probs(apps.size(), nullptr);
    ggml_tensor * x0 = nullptr, * u = nullptr;
    for (int l = 0; l <= last; ++l) {
        const int p = apps[l].pass;
        const Block & B = m_.blocks[apps[l].block];
        if (p >= 0 && (l == 0 || apps[l - 1].pass != p)) {
            x0 = x;
            if (m_.loop_emb) x = ggml_add(ctx, x, ggml_view_1d(ctx, m_.loop_emb, d, (size_t) p * m_.loop_emb->nb[1]));
            u = x;
        }
        ggml_tensor * h = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), B.ln1_w), B.ln1_b);
        ggml_tensor * qkv = neurun::mul_mat_accelerate(ctx, B.qkv, h);
        ggml_tensor * qk = ops::rope(ctx, ggml_view_3d(ctx, qkv, dh, 2 * H, N, dh * es, qkv->nb[1], 0), pos, m_.rope);
        ggml_tensor * q = ggml_view_3d(ctx, qk, dh, H, N, qk->nb[1], qk->nb[2], 0);
        ggml_tensor * k = ggml_view_3d(ctx, qk, dh, H, N, qk->nb[1], qk->nb[2], (size_t) d * es);
        ggml_tensor * v = ggml_view_3d(ctx, qkv, dh, H, N, dh * es, qkv->nb[1], (size_t) 2 * d * es);
        ggml_tensor * kq = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3)),
                                        ggml_permute(ctx, q, 0, 2, 1, 3));
        ggml_tensor * sm = ggml_soft_max_ext(ctx, kq, mask, kq_scale, 0.0f);
        for (const auto & lh : heads)
            if (lh.first == l && !probs[l]) {
                probs[l] = sm;
                ggml_set_output(sm);
                ggml_build_forward_expand(gf, sm);
            }
        if (l == last) break;
        ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
        ggml_tensor * a = ggml_mul_mat(ctx, vt, sm);
        a = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, a, 0, 2, 1, 3)), d, N);
        x = ggml_add(ctx, x, neurun::mul_mat_accelerate(ctx, B.o, a));
        h = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), B.ln2_w), B.ln2_b);
        ggml_tensor * f = ops::gelu_tanh(ctx, neurun::mul_mat_accelerate(ctx, B.w1, h), m_.quantized);
        x = ggml_add(ctx, x, neurun::mul_mat_accelerate(ctx, B.w2, f));
        if (p >= 0 && (l + 1 == (int) apps.size() || apps[l + 1].pass != p))
            x = ggml_add(ctx, x0, ggml_scale(ctx, ggml_sub(ctx, x, u), m_.loop_gate[p]));
    }
    neurun::label_graph(gf, "mtts.text_attention");
    compute_.alloc(gf);

    std::vector<int32_t> idv(N), posv(N);
    std::vector<float> xs((size_t) X * N, 0.0f), bv((size_t) d * N, 0.0f), mv((size_t) N * N);
    for (int i = 0; i < N; ++i) {
        idv[i] = i < (int) prefix.size() ? prefix[i] : i < P ? text[i - prefix.size()] : 0;
        posv[i] = i;
        for (int j = 0; j < N; ++j) mv[(size_t) i * N + j] = j <= i ? 0.0f : -INFINITY;
    }
    std::memcpy(&bv[(size_t) P * d], fdata(m_.bos), d * es);
    for (int f = 0; f < n; ++f)
        for (int j = 0; j < X; ++j) xs[(size_t) (P + 1 + f) * X + j] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x_in[(size_t) f * X + j]));
    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));
    ggml_backend_tensor_set(pos, posv.data(), 0, posv.size() * sizeof(int32_t));
    ggml_backend_tensor_set(xin, xs.data(), 0, xs.size() * es);
    ggml_backend_tensor_set(badd, bv.data(), 0, bv.size() * es);
    ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * es);
    compute_.run(gf);

    std::vector<float> out((size_t) n * T, 0.0f), rows((size_t) n * N);
    for (const auto & [l, h] : heads) {
        ggml_backend_tensor_get(probs[l], rows.data(), ((size_t) h * N + P + 1) * N * es, rows.size() * es);
        for (int f = 0; f < n; ++f)
            for (int t = 0; t < T; ++t) out[(size_t) f * T + t] += rows[(size_t) f * N + prefix.size() + t];
    }
    for (float & a : out) a /= (float) heads.size();
    return out;
}

constexpr int FB = 4;

void Generator::x_of_y(const float * y, int n, float * x) {
    const int X = m_.hp.xdim, Y = 512;
    const float * mean = fdata(m_.fr_mean), * dt = fdata(m_.fr_down_t);
    std::vector<double> c((size_t) FB * Y), acc((size_t) FB * X);
    for (int r0 = 0; r0 < n; r0 += FB) {
        const int nb = std::min(FB, n - r0);
        for (int r = 0; r < nb; ++r)
            for (int j = 0; j < Y; ++j) c[(size_t) r * Y + j] = (double) (y[(size_t) (r0 + r) * Y + j] - mean[j]);
        frame_dots(c.data(), nb, Y, dt, X, acc.data());
        for (int r = 0; r < nb; ++r)
            for (int k = 0; k < X; ++k) x[(size_t) (r0 + r) * X + k] = (float) acc[(size_t) r * X + k] / m_.hp.frames_scale;
    }
}

void Generator::y_of_x(const float * x, int n, float * y) {
    const int X = m_.hp.xdim, Y = 512;
    const float * mean = fdata(m_.fr_mean), * ut = fdata(m_.fr_up_t);
    std::vector<double> s((size_t) FB * X), acc((size_t) FB * Y);
    for (int r0 = 0; r0 < n; r0 += FB) {
        const int nb = std::min(FB, n - r0);
        for (int r = 0; r < nb; ++r)
            for (int k = 0; k < X; ++k) s[(size_t) r * X + k] = (double) (x[(size_t) (r0 + r) * X + k] * m_.hp.frames_scale);
        frame_dots(s.data(), nb, X, ut, Y, acc.data());
        for (int r = 0; r < nb; ++r)
            for (int j = 0; j < Y; ++j) y[(size_t) (r0 + r) * Y + j] = mean[j] + (float) acc[(size_t) r * Y + j];
    }
}

void Generator::output_y(const float * x, int n, float * y, bool threads) {
    static const bool pool = [] {
        const char * env = ((const char *) 0);
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    if (!threads || n <= FB || !pool || compute_.active_threads() < 2) {
        y_of_x(x, n, y);
        post(y, n);
        return;
    }
    struct Job {
        Generator * g;
        const float * x;
        float * y;
        int n;
    } job{this, x, y, n};
    auto op = [](ggml_tensor * dst, const ggml_tensor *, int, int nth, void * ud) {
        const Job & j = *static_cast<const Job *>(ud);
        const int X = j.g->m_.hp.xdim, Y = 512;
        neurun::WorkUnits w(dst, nth, (j.n + FB - 1) / FB);
        for (int u; w.next(u);) {
            const int r0 = u * FB, nb = std::min(FB, j.n - r0);
            j.g->y_of_x(j.x + (size_t) r0 * X, nb, j.y + (size_t) r0 * Y);
            j.g->post(j.y + (size_t) r0 * Y, nb);
        }
    };
    ggml_context * ctx = compute_.graph_ctx(8);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8, false);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_input(t);
    ggml_build_forward_expand(gf, ggml_map_custom1(ctx, t, op, GGML_N_TASKS_MAX, &job));
    compute_.alloc(gf);
    compute_.run(gf);
}

void Generator::post(float * y, int n) {
    if (m_.post_tag.empty()) return;
    const int X = m_.hp.xdim, Y = 512;
    const float * mean = fdata(m_.fr_mean), * dt = fdata(m_.fr_down_t), * ut = fdata(m_.fr_up_t);
    std::vector<double> c((size_t) FB * Y), xs((size_t) FB * X), dx((size_t) FB * X), up((size_t) FB * Y);
    for (int r0 = 0; r0 < n; r0 += FB) {
        const int nb = std::min(FB, n - r0);
        float * yb = y + (size_t) r0 * Y;
        for (int r = 0; r < nb; ++r)
            for (int j = 0; j < Y; ++j) c[(size_t) r * Y + j] = (double) (yb[(size_t) r * Y + j] - mean[j]);
        frame_dots(c.data(), nb, Y, dt, X, xs.data());
        for (int r = 0; r < nb; ++r)
            for (int k = 0; k < X; ++k) {
                const double xp = (double) (float) xs[(size_t) r * X + k];
                dx[(size_t) r * X + k] = m_.post_a[k] * xp + m_.post_b[k] - xp;
            }
        frame_dots(dx.data(), nb, X, ut, Y, up.data());
        for (int r = 0; r < nb; ++r)
            for (int j = 0; j < Y; ++j) {
                float & v = yb[(size_t) r * Y + j];
                v = (float) ((double) v + up[(size_t) r * Y + j]);
            }
    }
}

Result Generator::generate(const Prompt & pr, const Voice & voice, Draws & draws, bool trace, const float * force_frames,
                           int n_force, Listener * listener) {
    return run(pr, voice, draws, trace, force_frames, n_force, listener, nullptr);
}

Result Generator::run(const Prompt & pr, const Voice & voice, Draws & draws, bool trace, const float * force_frames,
                      int n_force, Listener * listener, Ahead * produce) {

    Ahead * use = nullptr;
    if (!produce && ahead_) {
        const Ahead & a = *ahead_;
        if (ahead_->wait() == 1 && !trace && a.p && a.v == &voice && a.p->iso == pr.iso && a.p->prefix == pr.prefix &&
            a.p->text == pr.text && a.p->voice_text == pr.voice_text && a.p->max_frames == pr.max_frames)
            use = ahead_.get();
        else
            end_ahead();
    }
    const HParams & hp = m_.hp;
    const Settings & S = m_.settings;
    const int X = hp.xdim, Z = hp.z_dim;
    if (pr.n_units <= 0) throw std::runtime_error("minitts: the text has no speech units");
    Result res;
    const auto t0 = clk::now();

    std::optional<neurun::ScopedThreads> prefill_threads;
    if (const int pt = neurun::step_threads(compute_.threads());
        !produce && m_.quantized && neurun::accelerate_on() && pt < compute_.threads()) {
        prefill_threads.emplace(compute_, pt);
    }

    std::vector<int32_t> rs = voice.stream;
    std::vector<float> rx = voice.x;
    if ((int) rx.size() != voice.frames * X) {
        rx.resize((size_t) voice.frames * X);
        x_of_y(voice.y.data(), voice.frames, rx.data());
    }
    const bool timed = std::any_of(rs.begin(), rs.end(), [](int32_t c) { return c >= 0; });
    const bool use_t = S.text != 1.0, use_v = S.voice != 0.0;
    const int mf = pr.max_frames;

    std::vector<Elem> head_c, head_t;
    for (const int32_t id : pr.prefix) { head_c.push_back({id, nullptr}); head_t.push_back({id, nullptr}); }
    for (const int32_t id : pr.text) head_c.push_back({id, nullptr});
    head_c.push_back({Elem::BOS_IN, nullptr});
    head_t.push_back({Elem::BOS_IN, nullptr});
    std::vector<Elem> head_v = head_c;
    auto stream_elems = [&](const std::vector<int32_t> & st, int from, int to, int & fi, std::vector<Elem> & out) {
        for (int i = from; i < to; ++i) {
            if (st[i] == -1) out.push_back({Elem::FRAME_IN, &rx[(size_t) fi++ * X]});
            else out.push_back({hp.ev0 + st[i], nullptr});
        }
    };

    const int cap = (int) head_c.size() + (int) rs.size() + 4 * mf + 8, expect = mf / 2 + 32;

    std::vector<float> zc(Z), zv(Z), zt(Z), zg(Z);
    auto guide = [&]() {
        for (int i = 0; i < Z; ++i) {
            float g = use_t ? zt[i] + (float) S.text * (zc[i] - zt[i]) : zc[i];
            if (use_v) g = g + (float) S.voice * (zc[i] - zv[i]);
            zg[i] = g;
        }
    };

    std::vector<float> lg(NE), lc(NE);
    int fi_c = 0, fi_t = 0;
    int e = -1;
    if (S.ref_gap && timed)
        for (int i = 0; i < (int) rs.size(); ++i)
            if (rs[i] >= END0 && rs[i] < DUR0) e = i;
    std::vector<Seg> segs;
    std::optional<neurun::ScopedThreads> on_steps;
    std::vector<Elem> pause_el;

    auto append = [&](bool step = false, const char * label = "mtts.prefill") {
        Branch::append(m_, compute_, segs.data(), (int) segs.size(), step ? steps_.get() : nullptr, label);
        segs.clear();
    };

    const bool share_v = use_v && m_.quantized;

    if (trace) {
        res.blocks_c.assign(m_.schedule.size() * 2 * hp.d, 0.0f);
        if (use_v && !share_v) res.blocks_v.assign(res.blocks_c.size(), 0.0f);
    }

    std::vector<Elem> ec = head_c, et = head_t;
    stream_elems(rs, 0, e >= 0 ? e + 1 : (int) rs.size(), fi_c, ec);
    if (use_t) stream_elems(rs, 0, e >= 0 ? e + 1 : (int) rs.size(), fi_t, et);
    int kc = 0, kv = 0, kt = 0;
    if (!produce) {
        kc = c_->reusable(ec.data(), (int) ec.size(), (int) ec.size());
        if (share_v) kc = kv = std::min(kc, v_->reusable(head_v.data(), (int) head_v.size(), (int) ec.size()));
        else if (use_v) kv = v_->reusable(head_v.data(), (int) head_v.size(), (int) head_v.size());
        if (use_t) kt = t_->reusable(et.data(), (int) et.size(), (int) et.size());
    }

    struct GapPlan {
        double end_s, P, R, until;
        int kept, pause;
    };
    auto gap_plan = [&](int g) {
        GapPlan gp;
        const int n_fr = voice.frames;
        gp.end_s = fi_c * F + (rs[e] - END0) * RES;
        gp.P = gp.end_s + g * RES;
        gp.R = n_fr * F;
        gp.kept = std::min(n_fr, (int) std::floor(gp.P / F + 1e-6));
        gp.until = std::nearbyint((gp.P - gp.kept * F) / RES) * RES;
        gp.pause = 0;
        if (!pause_.empty()) {
            Grammar gr(pr.n_units, timed);
            gr.phase = Grammar::PAUSE;
            gr.until = gp.until;
            std::vector<uint8_t> al(NE);
            int n = 0, c;
            while ((c = gr.allowed(n, al.data())) < 0 && n + 1 < mf) ++n;
            if (c >= START0 && c < END0 && n >= 2) gp.pause = n - 1;
        }
        return gp;
    };

    static const bool start_cols = [] {
        const char * env = ((const char *) 0);
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    auto start_after = [&](const GapPlan & gp) {
        Grammar gr(pr.n_units, timed);
        gr.phase = Grammar::PAUSE;
        gr.until = gp.until;
        std::vector<uint8_t> al(NE);
        const int c = gr.allowed(0, al.data());
        return c >= START0 && c < END0 ? c : -1;
    };

    const bool long_tail = e >= 0 && voice.frames - fi_c >= 2;
    const bool stand_ins = long_tail && !pause_.empty();
    auto plan_cands = [&](CoreMLPrefill & cm, int own) {
        std::vector<CoreMLPrefill::Cand> cs;
        cm.vblk = -1;
        cm.vblk_n = 0;
        if (!cm.explicit_in || !cm.cf || e < 0) return cs;
        const GapPlan p0 = gap_plan(0);
        const int g0 = stand_ins ? 14 : std::max(0, (int) std::lround((p0.R - p0.end_s) / RES) - 8);
        if (stand_ins) {
            int used = 0, j = 2, nb = 0;
            std::vector<CoreMLPrefill::Cand> st;
            std::vector<int> jb;
            int vcol[STEPS], jvs[STEPS];
            std::fill_n(vcol, STEPS, -1);
            std::fill_n(jvs, STEPS, -1);
            for (int g = g0; g <= DUR_MAX && j < cm.J; ++g) {
                const GapPlan gp = gap_plan(g);
                const int m = 1 + gp.kept - fi_c, p = gp.pause;
                const int sc = p == 0 && start_cols ? start_after(gp) : -1, o = sc - START0;
                const bool new_v = sc >= 0 && vcol[o] < 0, new_b = p > 0 && (p > (int) jb.size() || jb[p - 1] < 0);
                const int grow = std::max(0, p - nb), cols = m + p + (sc >= 0 ? 1 : 0) + (new_v ? 1 : 0);
                const int sels = 1 + (new_b ? 1 : 0) + (new_v ? 1 : 0);
                if (own + nb + grow + used + cols > cm.S || j + sels > cm.J) break;
                nb += grow;
                if ((int) jb.size() < nb) jb.resize(nb, -1);
                CoreMLPrefill::Cand c{g, used, m};
                c.pause = p;
                c.jz = j++;
                if (p > 0) {
                    if (jb[p - 1] < 0) jb[p - 1] = j++;
                    c.jv = jb[p - 1];
                }
                if (sc >= 0) {
                    if (new_v) {
                        vcol[o] = used + m + 1;
                        jvs[o] = j++;
                    }
                    c.start = sc;
                    c.vcol = vcol[o];
                    c.jv = jvs[o];
                }
                st.push_back(c);
                used += cols;
            }
            for (CoreMLPrefill::Cand & c : st) {
                c.col0 += own + nb;
                if (c.vcol >= 0) c.vcol += own + nb;
            }
            cm.vblk = own;
            cm.vblk_n = nb;
            return st;
        }
        int col = own, j = 2;
        int vcol[STEPS], jv[STEPS];
        std::fill_n(vcol, STEPS, -1);
        std::fill_n(jv, STEPS, -1);
        for (int g = g0; g <= DUR_MAX && j < cm.J; ++g) {
            const GapPlan gp = gap_plan(g);
            const int m = 1 + gp.kept - fi_c;
            if (gp.pause > 0) break;
            const int st = start_cols ? start_after(gp) : -1;
            const int o = st - START0;
            const bool new_v = st >= 0 && vcol[o] < 0;
            if (st >= 0 && col + m + 1 + new_v <= cm.S && j + 1 + new_v <= cm.J) {
                if (new_v) {
                    vcol[o] = col + m + 1;
                    jv[o] = j + 1;
                }
                CoreMLPrefill::Cand c{g, col, m};
                c.start = st;
                c.vcol = vcol[o];
                c.jz = j;
                c.jv = jv[o];
                cs.push_back(c);
                col += m + 1 + new_v;
                j += 1 + new_v;
            } else {
                if (col + m > cm.S) break;
                CoreMLPrefill::Cand c{g, col, m};
                c.jz = j++;
                cs.push_back(c);
                col += m;
            }
        }
        return cs;
    };

    CoreMLPrefill * cmp = nullptr;
    int P0 = 0;
    std::vector<CoreMLPrefill::Cand> plan;
    const bool held = coreml_hold_.load();
    if (!trace && share_v && !use_t && !held) {
        CoreMLPrefill * sm = coreml_short_.load();
        const int n = (int) ec.size(), p = (int) pr.prefix.size() + pr.voice_text;
        auto takes = [&](const CoreMLPrefill * m) {
            return m && pr.voice_text > 0 && p <= m->P && p < (int) head_v.size() && n - p <= m->S;
        };
        auto other = [&]() -> CoreMLPrefill * {
            {
                std::unique_lock<std::mutex> lk(coreml_mu_);
                coreml_cv_.wait(lk, [&] { return !coreml_pending_; });
            }
            if (CoreMLPrefill * lm = coreml_long_.load(); takes(lm)) return lm;
            CoreMLPrefill * fm = coreml_full_.load();
            return fm && n <= fm->S ? fm : nullptr;
        };
        if (takes(sm)) {
            cmp = sm;
            P0 = p;
            plan = plan_cands(*sm, n - p);
            if (e >= 0 && plan.size() < 3 && (voice.frames - fi_c <= 1 || stand_ins))
                if (CoreMLPrefill * om = other()) {
                    const int o0 = om->P > 0 ? p : 0;
                    if (std::vector<CoreMLPrefill::Cand> po = plan_cands(*om, n - o0); po.size() >= 3) {
                        cmp = om;
                        P0 = o0;
                        plan = std::move(po);
                    }
                }
        } else if (CoreMLPrefill * om = other()) {
            cmp = om;
            P0 = om->P > 0 ? p : 0;
            plan = plan_cands(*om, n - P0);
        }
    }
    const bool on_coreml = cmp != nullptr;
    if (on_coreml) kc = kv = 0;
    if (on_coreml && !produce) last_model_ = cmp == coreml_long_.load() ? 1 : cmp == coreml_full_.load() ? 2 : 0;
    std::vector<int> plan_gs;
    for (const CoreMLPrefill::Cand & c : plan) plan_gs.push_back(c.g);
    if (produce) {
        if (!on_coreml || !cmp->cf) return Result();
        produce->cmp = cmp;
        produce->P0 = P0;
        produce->gs = plan_gs;
    } else if (use && (use->cmp != cmp || use->P0 != P0 || use->gs != plan_gs)) {
        end_ahead();
        use = nullptr;
    }
    for (CoreMLPrefill * pm : {coreml_short_.load(), coreml_long_.load()})
        if (!produce && !held && pm && pm != cmp) pm->pre_held = false;
    if (!produce) {
        c_->reset(cap, (int) (head_c.size() + rs.size()) + expect, kc);
        if (use_v) v_->reset(cap, (int) head_v.size() + expect, kv);
        if (use_t) t_->reset(cap, (int) (head_t.size() + rs.size()) + expect, kt);
        if (on_coreml) {

            c_->make_room(P0 + cmp->S);

            v_->make_room(std::max(P0 + ((int) head_v.size() - P0 + 7) / 8 * 8, (int) head_v.size() + 1 + cmp->vblk_n));
        }

        static const bool shared_prompt = [] {
            const char * env = ((const char *) 0);
            return !(env && env[0] == '0' && env[1] == '\0');
        }();
        v_->share_prompt(share_v && shared_prompt ? c_.get() : nullptr, (int) head_v.size());
    }

    const VoiceB0 * b0 = voice.b0.get();
    const int nv = e >= 0 ? e + 1 : (int) rs.size();
    if (trace || !b0 || b0->model != &m_ || b0->n != nv || !std::equal(rs.begin(), rs.begin() + nv, b0->stream.begin()))
        b0 = nullptr;
    auto push_first = [&](bool last) {
        segs.push_back({c_.get(), ec.data() + kc, (int) ec.size() - kc, zc.data()});
        segs.back().b0 = b0;
        if (trace && last) segs.back().blocks = res.blocks_c.data();
        if (share_v) {
            segs.back().share = v_.get();
            segs.back().share_n = (int) head_v.size() - kv;
            segs.back().share_z = zv.data();
        } else if (use_v) {
            segs.push_back({v_.get(), head_v.data() + kv, (int) head_v.size() - kv, zv.data()});
            if (trace) segs.back().blocks = res.blocks_v.data();
        }
        if (use_t) segs.push_back({t_.get(), et.data() + kt, (int) et.size() - kt, zt.data()});
        append();
    };

    RefGap & rg = res.ref_gap;
    auto draw_gap = [&]() {
        if (rg.done) return;
        guide();
        head_->logits(zg.data(), zc.data(), lg.data(), lc.data());
        const int nd = DUR_MAX + 1;
        std::vector<float> l(nd), q(nd);
        for (int i = 0; i < nd; ++i) l[i] = lg[DUR0 + i] / (float) std::max(S.event_temp, 1e-4);
        draws.refgap_q(q.data(), nd);
        std::vector<uint8_t> all(nd, 1);
        rg.g = draw(l.data(), all.data(), q.data(), nd, &rg.p);
        const GapPlan gp = gap_plan(rg.g);
        rg.end_index = e;
        rg.end_s = gp.end_s;
        rg.P = gp.P;
        rg.R = gp.R;
        rg.kept = gp.kept;
        rg.until = gp.until;
        rg.done = true;
        rg.zc = zc;
        rg.zv = zv;
        rg.zg = zg;
    };
    int gap_cm = -1;
    int pre_el = -1;

    auto coreml_first = [&]() -> bool {
        CoreMLPrefill & cm = *cmp;
        const int S = cm.S, d = hp.d, H = hp.heads, dh = d / H, A = (int) m_.schedule.size();
        const int n = (int) ec.size(), nv = (int) head_v.size();
        const float * tab = fdata(m_.emb), * bos = fdata(m_.bos);
        const uint16_t one = ggml_fp32_to_fp16(1.0f), off = ggml_fp32_to_fp16(-1e4f);
        const int J = cm.J, h2 = dh / 2;
        std::string why;
        auto failed = [&](const std::string & w) {
            static bool told = false;
            if (!told) (void) 0;
            told = true;
            return false;
        };

        auto fill = [&](const std::vector<Elem> & cols, const std::vector<int> & pos, const std::vector<int> & from,
                        const std::vector<int> & vis) {
            const int nc = (int) cols.size();
            if (cm.explicit_in) {
                for (int k = 0; k < S; ++k) {
                    uint16_t * row = &cm.mask[(size_t) k * S];
                    for (int q = 0; q < S; ++q) row[q] = k <= q && (k < vis[q] || k >= from[q]) ? 0 : off;
                }
                for (int j = 0; j < S; ++j) {
                    const int p = j < nc ? pos[j] : j;
                    for (int i = 0; i < h2; ++i) {
                        cm.cos[(size_t) i * S + j] = cm.cos_tab[(size_t) p * h2 + i];
                        cm.sin[(size_t) i * S + j] = cm.sin_tab[(size_t) p * h2 + i];
                    }
                }
            }
            for (int i = 0; i < S; ++i) {
                const Elem * el = i < nc ? &cols[i] : nullptr;
                const float * r = el ? tab + (size_t) (el->id >= 0 ? el->id : 0) * d : nullptr;
                const bool is_bos = el && el->id == Elem::BOS_IN, is_frame = el && el->id == Elem::FRAME_IN;
                for (int c = 0; c < d; ++c)
                    cm.emb[(size_t) c * S + i] = r ? ggml_fp32_to_fp16(is_bos ? r[c] + bos[c] : r[c]) : (uint16_t) 0;
                for (int j = 0; j < X; ++j) cm.frames[(size_t) j * S + i] = is_frame ? ggml_fp32_to_fp16(el->x[j]) : (uint16_t) 0;
            }
        };
        if (cm.own) {
            cm.own = false;
            std::string ow;
            if (!cm.model.own_outputs(cm.kv_names(A), &ow))
                (void) 0;
            if (cm.P > 0) cm.pre_alloc(A, d, true);
        }

        const int Pm = cm.P;
        if (P0 > 0) {
            std::vector<int32_t> ids(P0);
            for (int i = 0; i < P0; ++i) ids[i] = ec[i].id;
            if (ids != cm.pre_ids) {
                cm.pre_ids.clear();
                cm.pre_held = false;
                std::vector<Elem> pc(ec.begin(), ec.begin() + P0);
                std::vector<int> pos(P0), from(S);
                for (int i = 0; i < P0; ++i) pos[i] = i;
                for (int q = 0; q < S; ++q) from[q] = q < P0 ? 0 : q;
                fill(pc, pos, from, std::vector<int>(S, P0));
                std::fill(cm.sel.begin(), cm.sel.end(), (uint16_t) 0);
                cm.sel[(size_t) (P0 - 1) * J + 0] = cm.sel[(size_t) (P0 - 1) * J + 1] = one;
                std::fill(cm.pmask.begin(), cm.pmask.end(), off);
                cm.pmask_n = 0;
                cm.pkv(d, [&](uint16_t * k, int64_t rk, uint16_t * v, int64_t rv) {
                    for (int r = 0; r < Pm * A; ++r) std::memset(k + (size_t) r * rk, 0, (size_t) d * sizeof(uint16_t));
                    for (int r = 0; r < d * A; ++r) std::memset(v + (size_t) r * rv, 0, (size_t) Pm * sizeof(uint16_t));
                });
                std::vector<neurun::CoreMLModel::Tensor> pout = {{"z", cm.z.data(), {1, Z, 1, J}, {}, true}};
                bool ok = true;
                const bool done = cm.model.predict(cm.in, pout, &why, [&](const std::vector<neurun::CoreMLModel::View> & views) {
                    std::vector<CoreMLPrefill::Job> jobs;
                    if (!cm.jobs_of(views, A, d, jobs)) {
                        ok = false;
                        return;
                    }
                    cm.pkv(d, [&](uint16_t * k, int64_t rk, uint16_t * v, int64_t rv) {
                        for (const CoreMLPrefill::Job & j : jobs)
                            for (int c = 0; c < d; ++c)
                                for (int p = 0; p < P0; ++p) {
                                    const uint16_t x = j.src[(size_t) c * j.rs + p];
                                    if (j.is_k) k[((size_t) p * A + j.l) * rk + c] = x;
                                    else v[((size_t) c * A + j.l) * rv + p] = x;
                                }
                    });
                });
                if (!done || !ok) return failed(done ? "unexpected output" : why);
                cm.pre_ids = ids;
            }
            if (cm.pmask_n != P0) {
                for (int p = 0; p < Pm; ++p) std::fill_n(cm.pmask.begin() + (size_t) p * S, S, p < P0 ? (uint16_t) 0 : off);
                cm.pmask_n = P0;
            }
        }

        const int no = n - P0, nvo = nv - P0;
        if (use) {
            cm.cands = plan;
        } else {
            cm.cands.clear();
            std::vector<Elem> cols(ec.begin() + P0, ec.end());
            std::vector<int> pos(no);
            for (int i = 0; i < no; ++i) pos[i] = P0 + i;
            if (!rg.done) cm.cands = plan;
            else cm.vblk_n = 0;
            for (int i = 0; i < cm.vblk_n; ++i) {
                cols.push_back({Elem::FRAME_IN, pause_.data()});
                pos.push_back(nv + i);
            }
            for (const CoreMLPrefill::Cand & c : cm.cands) {
                cols.push_back({hp.ev0 + DUR0 + c.g, nullptr});
                pos.push_back(n);
                for (int i = 1; i < c.m; ++i) {
                    cols.push_back({Elem::FRAME_IN, &rx[(size_t) (fi_c + i - 1) * X]});
                    pos.push_back(n + i);
                }
                for (int i = 0; i < c.pause; ++i) {
                    cols.push_back({Elem::FRAME_IN, pause_.data()});
                    pos.push_back(n + c.m + i);
                }
                if (c.start >= 0) {
                    cols.push_back({hp.ev0 + c.start, nullptr});
                    pos.push_back(n + c.m);
                    if (c.vcol == (int) cols.size()) {
                        cols.push_back({hp.ev0 + c.start, nullptr});
                        pos.push_back(nv);
                    }
                }
            }

            std::vector<int> from(S), vis(S, no);
            for (int q = 0; q < S; ++q) from[q] = q < no ? 0 : q;
            for (const CoreMLPrefill::Cand & c : cm.cands) {
                for (int t = 0; t < c.m + c.pause + (c.start >= 0 ? 1 : 0); ++t) from[c.col0 + t] = c.col0;
                if (c.start >= 0) vis[c.vcol] = nvo;
            }
            for (int i = 0; i < cm.vblk_n; ++i) {
                from[cm.vblk + i] = cm.vblk;
                vis[cm.vblk + i] = nvo;
            }
            fill(cols, pos, from, vis);
            std::fill(cm.sel.begin(), cm.sel.end(), (uint16_t) 0);
            cm.sel[(size_t) (no - 1) * J + 0] = one;
            cm.sel[(size_t) (nvo - 1) * J + 1] = one;
            for (const CoreMLPrefill::Cand & c : cm.cands) {
                cm.sel[(size_t) (c.col0 + c.m + c.pause - (c.start >= 0 ? 0 : 1)) * J + c.jz] = one;
                if (c.start >= 0) cm.sel[(size_t) c.vcol * J + c.jv] = one;
                if (c.pause > 0) cm.sel[(size_t) (cm.vblk + c.pause - 1) * J + c.jv] = one;
            }
        }
        std::vector<neurun::CoreMLModel::Tensor> & out = cm.out;
        out.clear();
        if (cm.cf) {
            out.push_back({"z", cm.z.data(), {1, Z, 1, J}, {}, true});
            bool ok = true;
            auto read = [&](const std::vector<neurun::CoreMLModel::View> & views) {
                CoreMLPrefill::Transposes & tr = cm.tr;
                if (!cm.jobs_of(views, A, d, tr.jobs)) {
                    ok = false;
                    return;
                }
                tr.br[0] = c_.get();
                tr.br[1] = v_.get();
                tr.np[0] = no;
                tr.np[1] = nvo;
                tr.p0 = P0;
                cm.tr_graph.run(compute_);

                const bool held = P0 > 0 && cm.pre_held && cm.pre_allocs[0] == c_->allocs() && cm.pre_allocs[1] == v_->allocs();
                if (P0 > 0 && !held)
                    cm.pkv(d, [&](const uint16_t * pk, int64_t rk, const uint16_t * pv, int64_t rv) {
                        for (int l = 0; l < A; ++l)
                            for (Branch * b : {c_.get(), v_.get()}) {
                                ggml_tensor * K = b->k(l), * V = b->v(l);
                                for (int p = 0; p < P0; ++p)
                                    for (int hh = 0; hh < H; ++hh)
                                        std::memcpy(static_cast<char *>(K->data) + hh * K->nb[2] + (size_t) p * K->nb[1],
                                                    pk + ((size_t) p * A + l) * rk + (size_t) hh * dh, (size_t) dh * sizeof(uint16_t));
                                for (int g = 0; g < d / V_GROUP; ++g)
                                    for (int p = 0; p < P0; ++p) {
                                        uint16_t * dst = reinterpret_cast<uint16_t *>(static_cast<char *>(V->data) + g * V->nb[2] +
                                                                                      (size_t) p * V->nb[1]);
                                        for (int jj = 0; jj < V_GROUP; ++jj)
                                            dst[jj] = pv[((size_t) (g * V_GROUP + jj) * A + l) * rv + p];
                                    }
                            }
                    });
                cm.pre_held = P0 > 0;
                cm.pre_allocs[0] = c_->allocs();
                cm.pre_allocs[1] = v_->allocs();
                if (cm.cands.empty()) return;

                for (int i = 0; i < Z; ++i) {
                    zc[i] = cm.z[(size_t) i * J];
                    zv[i] = cm.z[(size_t) i * J + 1];
                }
                draw_gap();
                for (size_t ci = 0; ci < cm.cands.size(); ++ci)
                    if (cm.cands[ci].g == rg.g) gap_cm = (int) ci;
                if (gap_cm < 0) return;
                const CoreMLPrefill::Cand & c = cm.cands[(size_t) gap_cm];

                auto put = [&](const CoreMLPrefill::Job & j, ggml_tensor * t, int col, int p) {
                    char * dp = static_cast<char *>(t->data) + (size_t) p * t->nb[1];
                    for (int ch = 0; ch < d; ++ch) {
                        const size_t o = j.is_k ? (size_t) (ch / dh) * t->nb[2] + (size_t) (ch % dh) * sizeof(ggml_fp16_t)
                                                : (size_t) (ch / V_GROUP) * t->nb[2] + (size_t) (ch % V_GROUP) * sizeof(ggml_fp16_t);
                        std::memcpy(dp + o, j.src + (size_t) ch * j.rs + col, sizeof(uint16_t));
                    }
                };
                for (const CoreMLPrefill::Job & j : tr.jobs) {
                    ggml_tensor * t = j.is_k ? c_->k(j.l) : c_->v(j.l);
                    for (int u = 0; u < c.m + c.pause + (c.start >= 0 ? 1 : 0); ++u) put(j, t, c.col0 + u, n + u);
                    if (c.start >= 0) put(j, j.is_k ? v_->k(j.l) : v_->v(j.l), c.vcol, nv);
                    for (int u = 0; u < c.pause; ++u) put(j, j.is_k ? v_->k(j.l) : v_->v(j.l), cm.vblk + u, nv + u);
                }
            };
            bool done;
            if (produce)
                return cm.model.predict(cm.in, out, &why, [&](const std::vector<neurun::CoreMLModel::View> & views) {
                    produce->publish(views);
                });
            if (use) {
                read(*use->views);
                end_ahead();
                done = true;
            } else
                done = cm.model.predict(cm.in, out, &why, read);
            if (!done || !ok) return failed(done ? "unexpected output" : why);
            const CoreMLPrefill::Cand * hit = gap_cm >= 0 ? &cm.cands[(size_t) gap_cm] : nullptr;
            const int st = hit && hit->start >= 0 ? 1 : 0;
            const int sp = hit ? hit->pause : 0;
            c_->took(n + (hit ? hit->m + sp + st : 0));
            v_->took(nv + st + sp);
            if (rg.done) return true;
            for (int i = 0; i < Z; ++i) {
                zc[i] = cm.z[(size_t) i * J];
                zv[i] = cm.z[(size_t) i * J + 1];
            }
            return true;
        }
        for (int l = 0; l < A; ++l) {
            const ggml_tensor * K = c_->k(l), * V = c_->v(l);
            const int64_t ks1 = (int64_t) (K->nb[1] / sizeof(ggml_fp16_t)), ks2 = (int64_t) (K->nb[2] / sizeof(ggml_fp16_t));
            const int64_t vs1 = (int64_t) (V->nb[1] / sizeof(ggml_fp16_t)), vs2 = (int64_t) (V->nb[2] / sizeof(ggml_fp16_t));
            out.push_back({"k_" + std::to_string(l), K->data, {1, H, S, dh}, {H * ks2, ks2, ks1, 1}, false});
            out.push_back({"v_" + std::to_string(l), V->data, {1, d / V_GROUP, S, V_GROUP}, {(d / V_GROUP) * vs2, vs2, vs1, 1}, false});
        }
        out.push_back({"z", cm.z.data(), {1, Z, 1, J}, {}, true});
        if (!cm.model.predict(cm.in, out, &why)) return failed(why);
        for (int l = 0; l < A; ++l) {
            const ggml_tensor * Kc = c_->k(l), * Vc = c_->v(l);
            ggml_tensor * Kv = v_->k(l), * Vv = v_->v(l);
            for (int h = 0; h < H; ++h)
                std::memcpy(static_cast<char *>(Kv->data) + h * Kv->nb[2], static_cast<const char *>(Kc->data) + h * Kc->nb[2],
                            (size_t) nv * dh * sizeof(ggml_fp16_t));
            for (int g = 0; g < d / V_GROUP; ++g)
                std::memcpy(static_cast<char *>(Vv->data) + g * Vv->nb[2], static_cast<const char *>(Vc->data) + g * Vc->nb[2],
                            (size_t) nv * V_GROUP * sizeof(ggml_fp16_t));
        }
        c_->took(n);
        v_->took(nv);
        for (int i = 0; i < Z; ++i) {
            zc[i] = cm.z[(size_t) i * J];
            zv[i] = cm.z[(size_t) i * J + 1];
        }
        return true;
    };
    auto first = [&](bool last) {
        if (!on_coreml || !coreml_first()) push_first(last);
    };
    if (produce) {
        coreml_first();
        return Result();
    }
    if (e >= 0) {
        first(false);
        draw_gap();
        const int k = fi_c;
        const int n_pause = gap_plan(rg.g).pause;

        std::vector<int32_t> tail = {DUR0 + rg.g};
        for (int i = k; i < rg.kept; ++i) tail.push_back(-1);
        rs.resize(e + 1);
        rs.insert(rs.end(), tail.begin(), tail.end());
        rg.stream = rs;
        std::vector<Elem> more, more_t;
        stream_elems(rs, e + 1, (int) rs.size(), fi_c, more);
        if (use_t) stream_elems(rs, e + 1, (int) rs.size(), fi_t, more_t);

        if (n_pause > 0) {
            pause_el.assign(n_pause, {Elem::FRAME_IN, pause_.data()});
            more.insert(more.end(), pause_el.begin(), pause_el.end());
            if (use_t) more_t.insert(more_t.end(), pause_el.begin(), pause_el.end());
        }
        if (gap_cm >= 0) {

            const CoreMLPrefill & cm = *cmp;
            const CoreMLPrefill::Cand & c = cm.cands[(size_t) gap_cm];
            for (int i = 0; i < Z; ++i) zc[i] = cm.z[(size_t) i * cm.J + c.jz];
            if (c.start >= 0 || c.pause > 0)
                for (int i = 0; i < Z; ++i) zv[i] = cm.z[(size_t) i * cm.J + c.jv];
            if (c.start >= 0) pre_el = c.start;
        } else {
            segs.push_back({c_.get(), more.data(), (int) more.size(), zc.data()});
            if (trace) segs.back().blocks = res.blocks_c.data();
            if (use_v && !pause_el.empty()) segs.push_back({v_.get(), pause_el.data(), (int) pause_el.size(), zv.data()});
            if (use_t) segs.push_back({t_.get(), more_t.data(), (int) more_t.size(), zt.data()});

            static const bool gap_on_steps = [] {
                const char * env = ((const char *) 0);
                return !(env && env[0] == '0' && env[1] == '\0');
            }();
            if (gap_on_steps) on_steps.emplace(compute_, gen_threads_);
            append(false, "mtts.prefill.gap");
        }
    } else {
        first(true);
    }
    res.prefill_ms = ms_since(t0);
    res.pause_frames = (int) pause_el.size();
    prefill_threads.reset();
    const auto t1 = clk::now();

    on_steps.emplace(compute_, gen_threads_);
    Grammar gram(pr.n_units, timed);
    if (res.ref_gap.done) { gram.phase = Grammar::PAUSE; gram.until = res.ref_gap.until; }
    const float sq = (float) std::sqrt(S.temp);
    std::vector<float> eps(X), x0(X), x(X), q(NE), v(trace ? (size_t) S.steps * X : 0);
    std::vector<uint8_t> al(NE);
    int nfr = 0, step = 0;
    for (; step < (int) pause_el.size(); ++step) {
        draws.eps(step, eps.data(), X);
        draws.q(step, q.data(), NE);
        res.x.insert(res.x.end(), pause_.begin(), pause_.end());
        res.stream.push_back(-1);
        ++nfr;
    }
    for (;; ++step) {
        guide();
        draws.eps(step, eps.data(), X);
        for (int i = 0; i < X; ++i) x0[i] = eps[i] * sq;

        head_->logits(zg.data(), zc.data(), lg.data(), lc.data());
        if (trace) head_->flow(zg.data(), x0.data(), x.data(), v.data());
        if (S.event_temp != 1.0)
            for (int i = 0; i < NE; ++i) { lg[i] /= (float) std::max(S.event_temp, 1e-4); lc[i] /= (float) std::max(S.event_temp, 1e-4); }
        int c = gram.allowed(nfr, al.data());
        const int forced = c;
        if (c < 0) {
            if (S.dur_floor && gram.phase == Grammar::STRESS && gram.done == 0)
                for (int i = 0; i < S.dur_floor; ++i) al[DUR0 + i] = 0;
            draws.q(step, q.data(), NE);
            c = draw(lg.data(), al.data(), q.data(), NE);
        }
        if (trace) {
            StepTrace st;
            st.zc = zc; st.zv = zv; st.zg = zg;
            st.lg = lg; st.lc = lc; st.x = x; st.flow_v = v;
            st.cls = c;
            st.forced = forced;
            st.frames_before = nfr;
            st.allowed = forced >= 0 ? std::vector<uint8_t>(NE, 0) : al;
            res.trace.push_back(std::move(st));
        }
        if (c == EOS) { res.eos = true; break; }
        bool alive = true;
        Elem el;
        if (c == FRAME) {
            if (!trace) head_->flow(zg.data(), x0.data(), x.data(), nullptr);
            res.x.insert(res.x.end(), x.begin(), x.end());
            res.stream.push_back(-1);
            ++nfr;
            if (nfr >= mf) alive = false;
            el = {Elem::FRAME_IN, force_frames && nfr <= n_force ? force_frames + (size_t) (nfr - 1) * X : &res.x[res.x.size() - X]};
        } else {
            res.stream.push_back(c);
            gram.advance(c, nfr);
            el = {hp.ev0 + c, nullptr};
        }
        if ((int) res.stream.size() > 4 * mf) alive = false;
        if (!alive) break;

        constexpr int MERGED = 2;
        Elem els[MERGED] = {el};
        int ne = 1;
        bool eos = false;
        for (int nx; !trace && (use_v || use_t) && ne < MERGED && (nx = gram.allowed(nfr, al.data())) >= 0;) {
            draws.eps(++step, eps.data(), X);
            if (nx == EOS) { eos = true; break; }
            res.stream.push_back(nx);
            gram.advance(nx, nfr);
            if ((int) res.stream.size() > 4 * mf) { alive = false; break; }
            els[ne++] = {hp.ev0 + nx, nullptr};
        }
        if (eos) { res.eos = true; break; }
        if (!alive) break;

        if (listener && !listener->step(res)) break;
        if (pre_el >= 0) {
            if (c != pre_el || ne != 1) throw std::runtime_error("minitts: the prefill's START isn't step 0's");
            pre_el = -1;
            continue;
        }

        segs.push_back({c_.get(), els, ne, zc.data()});
        if (use_v) segs.push_back({v_.get(), els, ne, zv.data()});
        if (use_t) segs.push_back({t_.get(), els, ne, zt.data()});
        for (Seg & sg : segs) sg.steps = ne > 1;
        append(true);
    }
    res.gen_ms = ms_since(t1);
    res.frames = nfr;
    parse_stream(res.stream, res.units, res.violations);
    if ((int) res.units.size() != pr.n_units) res.violations.push_back("unit count");
    start_next();
    return res;
}

}
