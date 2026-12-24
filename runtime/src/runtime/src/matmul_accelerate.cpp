#include "ggml-backend.h"
#include "neurun/matmul.h"

#include <cstdlib>

#if defined(__APPLE__) && defined(__aarch64__)
#define NEURUN_ACCELERATE 1
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
#endif

namespace neurun {

bool accelerate_on() {
#if NEURUN_ACCELERATE
    static const bool on = [] {
        const char * env = ((const char *) 0);
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return on;
#else
    return false;
#endif
}

#if NEURUN_ACCELERATE

namespace {

constexpr int64_t kMinColumns = 48;
constexpr int kCallers = 2;

struct BlockQ8_0 {
    __fp16 d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "block_q8_0 is 34 bytes");

void widen_row(const BlockQ8_0 * x, int64_t nb, float * y) {
    for (int64_t b = 0; b < nb; ++b) {
        const float32x4_t d = vdupq_n_f32((float) x[b].d);
        const int8x16_t q0 = vld1q_s8(x[b].qs), q1 = vld1q_s8(x[b].qs + 16);
        const int16x8_t h[4] = {vmovl_s8(vget_low_s8(q0)), vmovl_s8(vget_high_s8(q0)), vmovl_s8(vget_low_s8(q1)),
                                vmovl_s8(vget_high_s8(q1))};
        float * o = y + b * 32;
        for (int i = 0; i < 4; ++i) {
            vst1q_f32(o + 8 * i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h[i]))), d));
            vst1q_f32(o + 8 * i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h[i]))), d));
        }
    }
}

bool share_on() {
    static const bool on = [] {
        const char * env = ((const char *) 0);
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return on;
}

struct FirstHalf {
    std::atomic<const ggml_tensor *> op{nullptr};
    std::atomic<float *> buf{nullptr};
    std::atomic<int> state{0};
};
FirstHalf first_half;
const ggml_tensor * const kSettingUp = reinterpret_cast<const ggml_tensor *>(&first_half);

bool ahead_on() {
    static const bool on = [] {
        const char * env = ((const char *) 0);
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return on;
}

struct NextOps {
    std::mutex mu;
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> next;
    const ggml_tensor * last = nullptr;
};
NextOps & next_ops() {
    static NextOps n;
    return n;
}

const ggml_tensor * next_weights(const ggml_tensor * op) {
    NextOps & n = next_ops();
    std::lock_guard<std::mutex> lock(n.mu);
    const auto it = n.next.find(op);
    return it == n.next.end() ? nullptr : it->second;
}

struct Ahead {
    const ggml_tensor * w = nullptr;
    const void * data = nullptr;
    int64_t rows = 0, K = 0;
    BlockQ8_0 first{}, last{};
};

const BlockQ8_0 * row_block(const ggml_tensor * w, int64_t r) {
    return reinterpret_cast<const BlockQ8_0 *>(static_cast<const char *>(w->data) + r * w->nb[1]);
}

bool holds(const Ahead & a, const ggml_tensor * w, int64_t rows) {
    return a.w == w && a.data == w->data && a.rows == rows && a.K == w->ne[0] &&
           std::memcmp(&a.first, row_block(w, 0), sizeof(BlockQ8_0)) == 0 &&
           std::memcmp(&a.last, row_block(w, rows - 1), sizeof(BlockQ8_0)) == 0;
}

std::atomic<const ggml_tensor *> ahead_ready{nullptr};

void widen_rows(const ggml_tensor * w, int64_t r0, int64_t n, float * out) {
    const int64_t K = w->ne[0];
    for (int64_t r = 0; r < n; ++r)
        widen_row(reinterpret_cast<const BlockQ8_0 *>(static_cast<const char *>(w->data) + (r0 + r) * w->nb[1]), K / 32,
                  out + r * K);
}

void accelerate_op(ggml_tensor * dst, int ith, int nth, void *) {
    const int callers = nth < kCallers ? nth : kCallers;
    if (ith >= callers) return;
    const ggml_tensor * w = dst->src[0], * x = dst->src[1];
    const int64_t K = w->ne[0], M = w->ne[1], N = x->ne[1];
    const int64_t half = ((M + kCallers - 1) / kCallers + 15) & ~(int64_t) 15;
    static thread_local std::vector<float> buf;
    static thread_local Ahead ahead;
    const int64_t split = half / 2;
    const bool share = callers == 2 && M > half && share_on();
    const bool ready = share && ith == 0 && ahead_on() && holds(ahead, w, half);
    ahead.w = nullptr;
    if (share && ith == 0) ahead_ready.store(ready ? dst : nullptr, std::memory_order_release);
    if ((int64_t) buf.size() < half * K) buf.resize((size_t) (half * K));
    if (share && ith == 1) {
        for (int spin = 0; spin < 4096 && first_half.op.load(std::memory_order_acquire) != dst &&
                           ahead_ready.load(std::memory_order_acquire) != dst;
             ++spin) {
        }
        int open = 0;
        if (first_half.op.load(std::memory_order_acquire) == dst &&
            first_half.state.compare_exchange_strong(open, 1, std::memory_order_acq_rel)) {
            widen_rows(w, 0, split, first_half.buf.load(std::memory_order_relaxed));
            first_half.state.store(2, std::memory_order_release);
        }
    }
    for (int c = ith; c < kCallers; c += callers) {
        const int64_t r0 = c * half, rows = M - r0 < half ? M - r0 : half;
        if (rows <= 0) continue;
        const ggml_tensor * mine = nullptr;
        if (c == 0 && ready) {

        } else if (share && c == 0 && first_half.op.compare_exchange_strong(mine, kSettingUp, std::memory_order_acq_rel)) {
            first_half.buf.store(buf.data(), std::memory_order_relaxed);
            first_half.state.store(0, std::memory_order_relaxed);
            first_half.op.store(dst, std::memory_order_release);
            widen_rows(w, split, rows - split, buf.data() + split * K);
            int open = 0;
            if (first_half.state.compare_exchange_strong(open, 3, std::memory_order_acq_rel)) {
                widen_rows(w, 0, split, buf.data());
            } else {
                while (first_half.state.load(std::memory_order_acquire) != 2) {
                }
            }
            first_half.op.store(nullptr, std::memory_order_release);
        } else {
            widen_rows(w, r0, rows, buf.data());
        }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) N, (int) rows, (int) K, 1.0f,
                    static_cast<const float *>(x->data), (int) (x->nb[1] / sizeof(float)), buf.data(), (int) K, 0.0f,
                    static_cast<float *>(dst->data) + r0, (int) (dst->nb[1] / sizeof(float)));
        if (c == 0 && share && ahead_on()) {
            const ggml_tensor * nw = next_weights(dst);
            if (nw && nw->type == GGML_TYPE_Q8_0 && nw->ne[0] % 32 == 0 && nw->ne[1] >= 16 && nw->ne[2] == 1 &&
                nw->ne[3] == 1 && ggml_is_contiguous_rows(nw)) {
                const int64_t nk = nw->ne[0], nh = ((nw->ne[1] + kCallers - 1) / kCallers + 15) & ~(int64_t) 15;
                const int64_t nrows = nw->ne[1] < nh ? nw->ne[1] : nh;
                if ((int64_t) buf.size() < nh * nk) buf.resize((size_t) (nh * nk));
                widen_rows(nw, 0, nrows, buf.data());
                ahead.data = nw->data;
                ahead.rows = nh;
                ahead.K = nk;
                std::memcpy(&ahead.first, row_block(nw, 0), sizeof(BlockQ8_0));
                std::memcpy(&ahead.last, row_block(nw, nh - 1), sizeof(BlockQ8_0));
                ahead.w = nw;
            }
        }
    }
}

}

static bool in_kleidiai(const ggml_tensor * w) {
    return w->buffer && std::strcmp(ggml_backend_buft_name(ggml_backend_buffer_get_type(w->buffer)), "CPU_KLEIDIAI") == 0;
}

ggml_tensor * mul_mat_accelerate(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x) {
    const bool fits = accelerate_on() && w->type == GGML_TYPE_Q8_0 && x->type == GGML_TYPE_F32 && !in_kleidiai(w) &&
                      ggml_type_size(GGML_TYPE_Q8_0) == sizeof(BlockQ8_0) && ggml_blck_size(GGML_TYPE_Q8_0) == 32 &&
                      w->ne[0] == x->ne[0] && w->ne[0] % 32 == 0 && w->ne[1] >= 16 && x->ne[1] >= kMinColumns &&
                      w->ne[2] == 1 && w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
                      ggml_is_contiguous_rows(w) && x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0;
    if (!fits) return mul_mat_f32(ctx, w, x);
    ggml_tensor * args[2] = {w, x};
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, args, 2, accelerate_op,
                                      GGML_N_TASKS_MAX, nullptr);
    NextOps & n = next_ops();
    std::lock_guard<std::mutex> lock(n.mu);
    n.next.erase(op);
    if (n.last && n.last != op) n.next[n.last] = w;
    n.last = op;
    return op;
}

#else

ggml_tensor * mul_mat_accelerate(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x) {
    return mul_mat_f32(ctx, w, x);
}

#endif

}
