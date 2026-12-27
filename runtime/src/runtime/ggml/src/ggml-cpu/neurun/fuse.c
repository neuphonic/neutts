void neurun_compute_forward_norm_mul_add(const struct ggml_compute_params * params, struct ggml_tensor * norm,
                                         struct ggml_tensor * mul, struct ggml_tensor * add);

static bool neurun_fuse_norm_enabled(void) {
    static atomic_int state = 0;
    return ((void) state, true);
}

static bool neurun_is_f32_row(const struct ggml_tensor * t, int64_t n) {
    return t != NULL && t->data != NULL && t->type == GGML_TYPE_F32 && t->ne[0] == n && t->ne[1] == 1 &&
           t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == sizeof(float);
}

static bool neurun_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool neurun_norm_mul_add_ok(const struct ggml_cgraph * cgraph, int node_n) {
    static const enum ggml_op ops[] = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
    if (!ggml_can_fuse(cgraph, node_n, ops, 3)) {
        return false;
    }
    const struct ggml_tensor * norm = cgraph->nodes[node_n];
    const struct ggml_tensor * mul  = cgraph->nodes[node_n + 1];
    const struct ggml_tensor * add  = cgraph->nodes[node_n + 2];
    const struct ggml_tensor * x    = norm->src[0];
    const int64_t              n    = norm->ne[0];
    return x != NULL && x->data != NULL && add->data != NULL && x->type == GGML_TYPE_F32 &&
           x->nb[0] == sizeof(float) && norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
           add->type == GGML_TYPE_F32 && add->nb[0] == sizeof(float) && ggml_are_same_shape(x, add) &&
           mul->src[0] == norm && add->src[0] == mul && neurun_is_f32_row(mul->src[1], n) &&
           neurun_is_f32_row(add->src[1], n) && !neurun_overlap(add, x) && !neurun_overlap(add, mul->src[1]) &&
           !neurun_overlap(add, add->src[1]);
}

#include "chain.h"

void neurun_compute_forward_norm_mul_add_chain(const struct ggml_compute_params * params, struct ggml_tensor * norm,
                                               struct ggml_tensor * mul, struct ggml_tensor * add,
                                               struct ggml_tensor * dst, const struct neurun_chain_step * steps,
                                               int n_steps);

static bool neurun_f32_rows(const struct ggml_tensor * t) {
    return t != NULL && t->data != NULL && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

static bool neurun_chain_operand(const struct ggml_tensor * t, const struct ggml_tensor * like) {
    if (!neurun_f32_rows(t) || (t->ne[0] != 1 && t->ne[0] != like->ne[0])) {
        return false;
    }
    for (int d = 1; d < 4; d++) {
        if (t->ne[d] < 1 || like->ne[d] % t->ne[d] != 0) {
            return false;
        }
    }
    return true;
}

static bool neurun_chain_read_ok(const struct ggml_tensor * t, const struct ggml_tensor * dst) {
    if (!neurun_overlap(t, dst)) {
        return true;
    }
    if (t->data != dst->data || !ggml_are_same_shape(t, dst)) {
        return false;
    }
    for (int d = 0; d < 4; d++) {
        if (t->nb[d] != dst->nb[d]) {
            return false;
        }
    }
    return true;
}

static bool neurun_scale_only(const struct ggml_tensor * node, float * s) {
    float b;
    memcpy(s, (const float *) node->op_params + 0, sizeof(float));
    memcpy(&b, (const float *) node->op_params + 1, sizeof(float));
    return b == 0.0f;
}

static int neurun_try_fuse_chain(const struct ggml_cgraph * cgraph, const int node_n,
                                 const struct ggml_compute_params * params) {
    struct ggml_tensor *       first = cgraph->nodes[node_n];
    const struct ggml_tensor * src   = first->src[0];
    if (!neurun_f32_rows(first) || first->view_src != NULL || !neurun_f32_rows(src) ||
        !ggml_are_same_shape(src, first)) {
        return 0;
    }

    struct neurun_chain_step steps[NEURUN_CHAIN_MAX];
    int                      n_steps    = 0;
    int                      last_unary = 0;
    if (first->op == GGML_OP_ADD || first->op == GGML_OP_MUL) {
        if (!neurun_chain_operand(first->src[1], first)) {
            return 0;
        }
        steps[n_steps++] = (struct neurun_chain_step) {
            first->op == GGML_OP_ADD ? NEURUN_CHAIN_ADD : NEURUN_CHAIN_MUL, first->src[1], 0.0f
        };
    } else if (first->op == GGML_OP_SCALE) {
        float s;
        if (!neurun_scale_only(first, &s)) {
            return 0;
        }
        steps[n_steps++] = (struct neurun_chain_step) { NEURUN_CHAIN_SCALE, NULL, s };
    } else if (first->op == GGML_OP_UNARY && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID) {
        steps[n_steps++] = (struct neurun_chain_step) { NEURUN_CHAIN_SIGMOID, NULL, 0.0f };
    } else {
        return 0;
    }

    struct ggml_tensor * last   = first;
    int                  last_n = node_n;
    for (int i = node_n + 1; i < cgraph->n_nodes && n_steps < NEURUN_CHAIN_MAX && last_unary == 0; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (ggml_op_is_empty(node->op)) {
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_node_has_n_uses(cgraph, last_n, 1) ||
            !neurun_f32_rows(node) || node->view_src != NULL || !ggml_are_same_shape(node, last)) {
            break;
        }
        struct neurun_chain_step st = { -1, NULL, 0.0f };
        if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
            const bool add = node->op == GGML_OP_ADD;
            if (node->src[0] == last && node->src[1] != last && neurun_chain_operand(node->src[1], node)) {
                st = (struct neurun_chain_step) { add ? NEURUN_CHAIN_ADD : NEURUN_CHAIN_MUL, node->src[1], 0.0f };
            } else if (node->src[1] == last && node->src[0] != last && neurun_f32_rows(node->src[0]) &&
                       ggml_are_same_shape(node->src[0], node)) {
                st = (struct neurun_chain_step) { add ? NEURUN_CHAIN_RADD : NEURUN_CHAIN_RMUL, node->src[0], 0.0f };
            }
        } else if (node->op == GGML_OP_SCALE && node->src[0] == last) {
            float s;
            if (neurun_scale_only(node, &s)) {
                st = (struct neurun_chain_step) { NEURUN_CHAIN_SCALE, NULL, s };
            }
        } else if (node->op == GGML_OP_UNARY && node->src[0] == last) {
            const enum ggml_unary_op u = ggml_get_unary_op(node);
            if (u == GGML_UNARY_OP_SILU || u == GGML_UNARY_OP_RELU) {
                last_unary = u == GGML_UNARY_OP_SILU ? NEURUN_CHAIN_SILU : NEURUN_CHAIN_RELU;
                last       = node;
                last_n     = i;
                continue;
            }
            if (u == GGML_UNARY_OP_SIGMOID) {
                st = (struct neurun_chain_step) { NEURUN_CHAIN_SIGMOID, NULL, 0.0f };
            }
        }
        if (st.kind < 0) {
            break;
        }
        steps[n_steps++] = st;
        last             = node;
        last_n           = i;
    }
    if (last_n == node_n) {
        return 0;
    }

    if (!neurun_chain_read_ok(src, last)) {
        return 0;
    }
    for (int k = 0; k < n_steps; k++) {
        if (steps[k].operand != NULL && !neurun_chain_read_ok(steps[k].operand, last)) {
            return 0;
        }
    }

    neurun_compute_forward_chain(params, src, last, steps, n_steps, last_unary);
    return last_n - node_n;
}

static int neurun_norm_chain(const struct ggml_cgraph * cgraph, const int add_n, struct neurun_chain_step * steps,
                             int * last_n) {
    if (!neurun_fuse_chain_enabled()) {
        return 0;
    }
    const struct ggml_tensor * add  = cgraph->nodes[add_n];
    const struct ggml_tensor * last = add;
    int                        n    = 0;
    int                        at   = add_n;
    for (int i = add_n + 1; i < cgraph->n_nodes && n < NEURUN_CHAIN_MAX; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (ggml_op_is_empty(node->op)) {
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_node_has_n_uses(cgraph, at, 1) ||
            !neurun_f32_rows(node) || node->view_src != NULL || !ggml_are_same_shape(node, last)) {
            break;
        }
        struct neurun_chain_step st = { -1, NULL, 0.0f };
        if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
            const bool is_add = node->op == GGML_OP_ADD;
            if (node->src[0] == last && node->src[1] != last && neurun_chain_operand(node->src[1], node)) {
                st = (struct neurun_chain_step) { is_add ? NEURUN_CHAIN_ADD : NEURUN_CHAIN_MUL, node->src[1], 0.0f };
            } else if (node->src[1] == last && node->src[0] != last && neurun_f32_rows(node->src[0]) &&
                       ggml_are_same_shape(node->src[0], node)) {
                st = (struct neurun_chain_step) { is_add ? NEURUN_CHAIN_RADD : NEURUN_CHAIN_RMUL, node->src[0], 0.0f };
            }
        } else if (node->op == GGML_OP_SCALE && node->src[0] == last) {
            float s;
            if (neurun_scale_only(node, &s)) {
                st = (struct neurun_chain_step) { NEURUN_CHAIN_SCALE, NULL, s };
            }
        }
        if (st.kind < 0) {
            break;
        }
        steps[n++] = st;
        last       = node;
        at         = i;
    }
    if (n == 0) {
        return 0;
    }
    const struct ggml_tensor * norm = cgraph->nodes[add_n - 2];
    const struct ggml_tensor * mul  = cgraph->nodes[add_n - 1];
    if (neurun_overlap(last, norm->src[0]) || neurun_overlap(last, mul->src[1]) || neurun_overlap(last, add->src[1])) {
        return 0;
    }
    for (int k = 0; k < n; k++) {
        if (steps[k].operand != NULL && neurun_overlap(last, steps[k].operand)) {
            return 0;
        }
    }
    *last_n = at;
    return n;
}

bool neurun_conv0_ok(const struct ggml_compute_params * params, const struct ggml_tensor * conv);
void neurun_compute_forward_conv0(const struct ggml_compute_params * params, const struct ggml_tensor * conv,
                                  const struct ggml_tensor * bias, struct ggml_tensor * out);

static int neurun_try_fuse_conv0(const struct ggml_cgraph * cgraph, const int node_n,
                                  const struct ggml_compute_params * params) {
    struct ggml_tensor * conv = cgraph->nodes[node_n];
    if (!neurun_conv0_ok(params, conv)) {
        return 0;
    }
    int idx[3] = { node_n, 0, 0 };
    int k      = 1;
    for (int i = node_n + 1; i < cgraph->n_nodes && k < 3; i++) {
        if (!ggml_op_is_empty(cgraph->nodes[i]->op)) {
            idx[k++] = i;
        }
    }
    static const enum ggml_op ops[] = { GGML_OP_CONV_2D, GGML_OP_ADD, GGML_OP_UNARY };

    if (k < 3 || !ggml_can_fuse_ext(cgraph, idx, ops, 3)) {
        return 0;
    }
    struct ggml_tensor *       add  = cgraph->nodes[idx[1]];
    struct ggml_tensor *       relu = cgraph->nodes[idx[2]];
    const struct ggml_tensor * bias = add->src[1];
    if (add->src[0] != conv || relu->src[0] != add || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU ||
        add->type != GGML_TYPE_F32 || !neurun_f32_rows(relu) || relu->view_src != NULL || bias == NULL ||
        bias == conv || bias->data == NULL || bias->type != GGML_TYPE_F32 || bias->ne[0] != 1 || bias->ne[1] != 1 ||
        bias->ne[2] != conv->ne[2] || bias->ne[3] != 1 || neurun_overlap(relu, conv->src[0]) ||
        neurun_overlap(relu, conv->src[1]) || neurun_overlap(relu, bias)) {
        return 0;
    }
    neurun_compute_forward_conv0(params, conv, bias, relu);
    return idx[2] - node_n;
}

bool neurun_dw_fusable(const struct ggml_compute_params * params, const struct ggml_tensor * dw);
void neurun_compute_forward_dw_bias(const struct ggml_compute_params * params, const struct ggml_tensor * dw,
                                    const struct ggml_tensor * bias, struct ggml_tensor * out);

static int neurun_try_fuse_dw_bias(const struct ggml_cgraph * cgraph, const int node_n,
                                   const struct ggml_compute_params * params) {
    struct ggml_tensor * dw = cgraph->nodes[node_n];
    int idx[2] = { node_n, 0 };
    int k      = 1;
    for (int i = node_n + 1; i < cgraph->n_nodes && k < 2; i++) {
        if (!ggml_op_is_empty(cgraph->nodes[i]->op)) {
            idx[k++] = i;
        }
    }
    static const enum ggml_op ops[] = { GGML_OP_CONV_2D_DW, GGML_OP_ADD };

    if (k < 2 || !ggml_can_fuse_ext(cgraph, idx, ops, 2)) {
        return 0;
    }
    struct ggml_tensor *       add  = cgraph->nodes[idx[1]];
    const struct ggml_tensor * bias = add->src[1];
    if (add->src[0] != dw || bias == NULL || bias == dw || bias->data == NULL || bias->type != GGML_TYPE_F32 ||
        bias->ne[0] != 1 || bias->ne[1] != 1 || bias->ne[2] != dw->ne[2] || bias->ne[3] != 1 ||
        add->type != GGML_TYPE_F32 || add->data == NULL || add->view_src != NULL || !ggml_is_contiguous(add) ||
        !ggml_are_same_shape(add, dw) || dw->src[0] == NULL || dw->src[1] == NULL ||
        neurun_overlap(add, dw->src[0]) || neurun_overlap(add, dw->src[1]) || neurun_overlap(add, bias) ||
        !neurun_dw_fusable(params, dw)) {
        return 0;
    }
    neurun_compute_forward_dw_bias(params, dw, bias, add);
    return idx[1] - node_n;
}

#ifdef GGML_USE_LLAMAFILE

static int neurun_next_op(const struct ggml_cgraph * cgraph, int i) {
    for (i++; i < cgraph->n_nodes; i++) {
        if (!ggml_op_is_empty(cgraph->nodes[i]->op)) {
            return i;
        }
    }
    return -1;
}

bool neurun_attn1_f16(const struct ggml_compute_params * params, const struct ggml_tensor * kq,
                      const struct ggml_tensor * sm, struct ggml_tensor * out, const struct ggml_tensor * vt,
                      const struct ggml_tensor * qv, struct ggml_tensor * dst);

static bool        neurun_profile_enabled(void);
static inline void neurun_prof_as(const struct ggml_cgraph * cgraph, int node_n);

static const struct ggml_tensor * neurun_perm_cont_src(const struct ggml_cgraph * cgraph, int c_n) {
    const struct ggml_tensor * c = cgraph->nodes[c_n];
    if (c->op != GGML_OP_CONT || c->type != GGML_TYPE_F32 || (c->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        !ggml_is_contiguous(c)) {
        return NULL;
    }
    const struct ggml_tensor * p = c->src[0];
    if (p == NULL || p->op != GGML_OP_PERMUTE || p->type != GGML_TYPE_F32 || p->view_src == NULL ||
        (p->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return NULL;
    }
    const int32_t * ax = (const int32_t *) p->op_params;
    if (ax[0] != 0 || ax[1] != 2 || ax[2] != 1 || ax[3] != 3) {
        return NULL;
    }
    for (int i = c_n - 1; i >= 0; i--) {
        if (cgraph->nodes[i] == p) {
            return ggml_node_get_use_count(cgraph, i) == 1 ? p : NULL;
        }
    }
    return NULL;
}

static int neurun_try_fuse_attn1(const struct ggml_cgraph * cgraph, const int node_n,
                                 const struct ggml_compute_params * params) {
    int                        kq_n = node_n;
    const struct ggml_tensor * qv   = NULL;
    if (cgraph->nodes[node_n]->op == GGML_OP_CONT) {
        kq_n = neurun_next_op(cgraph, node_n);
        if (kq_n < 0 || cgraph->nodes[kq_n]->op != GGML_OP_MUL_MAT ||
            cgraph->nodes[kq_n]->src[1] != cgraph->nodes[node_n] || cgraph->nodes[kq_n]->src[0] == NULL ||
            cgraph->nodes[kq_n]->src[0]->type != GGML_TYPE_F16 || !ggml_node_has_n_uses(cgraph, node_n, 1) ||
            (cgraph->nodes[node_n]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            (qv = neurun_perm_cont_src(cgraph, node_n)) == NULL) {
            return 0;
        }
    }
    const struct ggml_tensor * kq = cgraph->nodes[kq_n];
    if (kq->src[0] == NULL || kq->src[0]->type != GGML_TYPE_F16 || kq->src[1] == NULL) {
        return 0;
    }
    int idx[4] = { kq_n, 0, 0, 0 };
    for (int k = 1; k < 3; k++) {
        idx[k] = neurun_next_op(cgraph, idx[k - 1]);
        if (idx[k] < 0) {
            return 0;
        }
    }
    const struct ggml_tensor * sm   = cgraph->nodes[idx[1]];
    const struct ggml_tensor * cont = NULL;
    int                        last = idx[2];
    if (cgraph->nodes[idx[2]]->op == GGML_OP_CONT) {
        cont    = cgraph->nodes[idx[2]];
        idx[3]  = neurun_next_op(cgraph, idx[2]);
        last    = idx[3];
        if (last < 0 || cont->src[0] == NULL || cont->src[0]->type != GGML_TYPE_F16 ||
            (cont->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_node_has_n_uses(cgraph, idx[2], 1)) {
            return 0;
        }
    }
    struct ggml_tensor * out = cgraph->nodes[last];
    if (cont != NULL && out->src[0] != cont) {
        const struct ggml_tensor * c = out->src[0];
        if (c == NULL || !ggml_op_is_empty(c->op) || c->view_src != cont || c->view_offs != 0 ||
            (c->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return 0;
        }
        int i_view = -1;
        for (int i = idx[2] + 1; i < last; i++) {
            if (cgraph->nodes[i] == c) {
                i_view = i;
                break;
            }
        }
        if (i_view < 0 || ggml_node_get_use_count(cgraph, i_view) != 1) {
            return 0;
        }
    }
    if (sm->op != GGML_OP_SOFT_MAX || out->op != GGML_OP_MUL_MAT || sm->src[0] != kq || out->src[1] != sm ||
        (sm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (out->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        !ggml_node_has_n_uses(cgraph, kq_n, 1) || !ggml_node_has_n_uses(cgraph, idx[1], 1)) {
        return 0;
    }

    struct ggml_tensor * dst = NULL;
    int                  end = last;
    const int            c_n = neurun_next_op(cgraph, last);
    if (c_n >= 0 && (out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_has_n_uses(cgraph, last, 1)) {
        const struct ggml_tensor * p = neurun_perm_cont_src(cgraph, c_n);
        if (p != NULL && p->view_src == out && p->view_offs == 0) {
            dst = cgraph->nodes[c_n];
            end = c_n;
        }
    }
    const struct ggml_tensor * vt = cont != NULL ? cont->src[0] : NULL;
    if (neurun_attn1_f16(params, kq, sm, out, vt, qv, dst)) {
        if (qv != NULL && params->ith == 0 && neurun_profile_enabled()) {
            neurun_prof_as(cgraph, kq_n);
        }
        return end - node_n;
    }

    if (qv != NULL || dst == NULL || !neurun_attn1_f16(params, kq, sm, out, vt, NULL, NULL)) {
        return 0;
    }
    return last - node_n;
}

bool neurun_attn1_f16_cat(const struct ggml_compute_params * params, const struct ggml_tensor * const * kq,
                          const struct ggml_tensor * const * sm, const struct ggml_tensor * const * out, int n,
                          struct ggml_tensor * cat);

static int neurun_try_fuse_attn1_cat(const struct ggml_cgraph * cgraph, const int node_n,
                                     const struct ggml_compute_params * params) {
    int idx[7] = { node_n, 0, 0, 0, 0, 0, 0 };
    for (int k = 1; k < 7; k++) {
        idx[k] = neurun_next_op(cgraph, idx[k - 1]);
        if (idx[k] < 0) {
            return 0;
        }
    }
    struct ggml_tensor * cat = cgraph->nodes[idx[6]];
    if (cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 1 || (cat->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 0;
    }
    const struct ggml_tensor * kq[2];
    const struct ggml_tensor * sm[2];
    const struct ggml_tensor * out[2];
    for (int s = 0; s < 2; s++) {
        const int i_kq = idx[3 * s], i_sm = idx[3 * s + 1], i_out = idx[3 * s + 2];
        kq[s]          = cgraph->nodes[i_kq];
        sm[s]          = cgraph->nodes[i_sm];
        out[s]         = cgraph->nodes[i_out];
        if (kq[s]->op != GGML_OP_MUL_MAT || kq[s]->src[0] == NULL || kq[s]->src[0]->type != GGML_TYPE_F16 ||
            kq[s]->src[1] == NULL || kq[s]->src[1]->ne[1] != 1 || sm[s]->op != GGML_OP_SOFT_MAX ||
            out[s]->op != GGML_OP_MUL_MAT || sm[s]->src[0] != kq[s] || out[s]->src[1] != sm[s] ||
            (kq[s]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (sm[s]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (out[s]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (out[s]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            !ggml_node_has_n_uses(cgraph, i_kq, 1) || !ggml_node_has_n_uses(cgraph, i_sm, 1) ||
            !ggml_node_has_n_uses(cgraph, i_out, 1)) {
            return 0;
        }
        const struct ggml_tensor * c = cat->src[s];
        if (c != out[s]) {
            if (c == NULL || !ggml_op_is_empty(c->op) || c->view_src != out[s] || c->view_offs != 0 ||
                (c->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_nelements(c) != ggml_nelements(out[s])) {
                return 0;
            }
            int i_view = -1;
            for (int i = i_out + 1; i < idx[6]; i++) {
                if (cgraph->nodes[i] == c) {
                    i_view = i;
                    break;
                }
            }
            if (i_view < 0 || !ggml_node_has_n_uses(cgraph, i_view, 1)) {
                return 0;
            }
        }
    }
    if (cat->src[0] == cat->src[1] || !neurun_attn1_f16_cat(params, kq, sm, out, 2, cat)) {
        return 0;
    }
    return idx[6] - node_n;
}
#endif

static int neurun_fuse_ops(const struct ggml_cgraph * cgraph, const int node_n,
                           const struct ggml_compute_params * params) {
    const enum ggml_op op = cgraph->nodes[node_n]->op;
#ifdef GGML_USE_LLAMAFILE
    if (op == GGML_OP_MUL_MAT) {
        int n_fused = neurun_try_fuse_attn1_cat(cgraph, node_n, params);
        if (n_fused > 0) {
            return n_fused;
        }
        n_fused = neurun_try_fuse_attn1(cgraph, node_n, params);
        if (n_fused > 0) {
            return n_fused;
        }
    }
    if (op == GGML_OP_CONT) {
        const int n_fused = neurun_try_fuse_attn1(cgraph, node_n, params);
        if (n_fused > 0) {
            return n_fused;
        }
    }
#endif
    if (op == GGML_OP_NORM && neurun_fuse_norm_enabled() && neurun_norm_mul_add_ok(cgraph, node_n)) {
        struct neurun_chain_step steps[NEURUN_CHAIN_MAX];
        int                      last_n  = 0;
        const int                n_steps = neurun_norm_chain(cgraph, node_n + 2, steps, &last_n);
        if (n_steps > 0) {
            neurun_compute_forward_norm_mul_add_chain(params, cgraph->nodes[node_n], cgraph->nodes[node_n + 1],
                                                      cgraph->nodes[node_n + 2], cgraph->nodes[last_n], steps, n_steps);
            return last_n - node_n;
        }
        neurun_compute_forward_norm_mul_add(params, cgraph->nodes[node_n], cgraph->nodes[node_n + 1],
                                            cgraph->nodes[node_n + 2]);
        return 2;
    }
    if ((op == GGML_OP_ADD || op == GGML_OP_MUL || op == GGML_OP_SCALE || op == GGML_OP_UNARY) &&
        neurun_fuse_chain_enabled()) {
        const int n_fused = neurun_try_fuse_chain(cgraph, node_n, params);
        if (n_fused > 0) {
            return n_fused;
        }
    }
    if (op == GGML_OP_CONV_2D && neurun_fuse_chain_enabled()) {
        const int n_fused = neurun_try_fuse_conv0(cgraph, node_n, params);
        if (n_fused > 0) {
            return n_fused;
        }
    }
    if (op == GGML_OP_CONV_2D_DW && neurun_fuse_chain_enabled()) {
        const int n_fused = neurun_try_fuse_dw_bias(cgraph, node_n, params);
        if (n_fused > 0) {
            return n_fused;
        }
    }
    return 0;
}
