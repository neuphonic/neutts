#define NEURUN_PROF_KEYS 320

struct neurun_prof_label;

struct neurun_prof {
    const struct ggml_cgraph * graph;
    int                        graph_n_nodes;
    int64_t                    t;
    int                        key;
    int                        last_node;
    int                        n_nodes;
    int64_t                    us[NEURUN_PROF_KEYS];
    int32_t                    cnt[NEURUN_PROF_KEYS];
    struct neurun_prof_label * label;
    int64_t                    run_us;
    bool                       label_all;
};

static _Thread_local struct neurun_prof neurun_prof_state;

static bool neurun_profile_enabled(void) {
    static atomic_int state = 0;
    (void) state;
    return false;
}

static int neurun_prof_key(const struct ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_MUL_MAT:
            return node->src[0] != NULL ? 128 + (int) node->src[0]->type % 64 : (int) node->op % 128;
        case GGML_OP_UNARY:
            return 192 + (int) ggml_get_unary_op(node) % 64;
        case GGML_OP_GLU:
            return 256 + (int) ggml_get_glu_op(node) % 64;
        default:
            return (int) node->op % 128;
    }
}

static void neurun_prof_name(int key, char * buf, size_t n) {
    if (key >= 256) {
        snprintf(buf, n, "GLU %s", ggml_glu_op_name((enum ggml_glu_op) (key - 256)));
    } else if (key >= 192) {
        snprintf(buf, n, "UNARY %s", ggml_unary_op_name((enum ggml_unary_op) (key - 192)));
    } else if (key >= 128) {
        snprintf(buf, n, "MUL_MAT %s", ggml_type_name((enum ggml_type) (key - 128)));
    } else {
        snprintf(buf, n, "%s", ggml_op_name((enum ggml_op) key));
    }
}

static void neurun_prof_print(const struct neurun_prof * p) {
    int64_t total = 0;
    for (int k = 0; k < NEURUN_PROF_KEYS; ++k) {
        total += p->us[k];
    }
    char line[2048];
    int  len = snprintf(line, sizeof(line), "neutts profile: %d nodes, %.1f ms on thread 0:", p->n_nodes,
                        (double) total / 1000.0);
    bool shown[NEURUN_PROF_KEYS] = { false };
    for (int r = 0; r < 28 && len > 0 && (size_t) len < sizeof(line); ++r) {
        int best = -1;
        for (int k = 0; k < NEURUN_PROF_KEYS; ++k) {
            if (!shown[k] && p->cnt[k] > 0 && (best < 0 || p->us[k] > p->us[best])) {
                best = k;
            }
        }
        if (best < 0) {
            break;
        }
        shown[best] = true;
        char name[64];
        neurun_prof_name(best, name, sizeof(name));
        len += snprintf(line + len, sizeof(line) - (size_t) len, " | %s %.1f ms x%d", name,
                        (double) p->us[best] / 1000.0, (int) p->cnt[best]);
    }
    GGML_LOG_DEBUG("%s\n", line);
}

#define NEURUN_PROF_LABELS    16
#define NEURUN_PROF_SKIP      2
#define NEURUN_PROF_RUNS      128
#define NEURUN_PROF_US        100000
#define NEURUN_PROF_WINDOW_US 1500000

struct neurun_prof_sums {
    int64_t   us[NEURUN_PROF_KEYS];
    int32_t   cnt[NEURUN_PROF_KEYS];
    int64_t * node_us;
    int16_t * node_key;
    int32_t * node_ne;
};

struct neurun_prof_label {
    char                      name[GGML_MAX_NAME];
    int                       seen;
    int                       runs;
    int                       n_nodes;
    int                       node_runs;
    bool                      done;
    int64_t                   first_us;
    int64_t                   total_us, min_us, max_us;
    struct neurun_prof_sums * sums;
};

static _Thread_local struct neurun_prof_label * neurun_prof_labels[NEURUN_PROF_LABELS];

static void neurun_prof_sums_free(struct neurun_prof_label * lb) {
    if (lb->sums != NULL) {
        free(lb->sums->node_us);
        free(lb->sums->node_key);
        free(lb->sums->node_ne);
        free(lb->sums);
        lb->sums = NULL;
    }
}

static struct neurun_prof_label * neurun_prof_label_of(const struct ggml_cgraph * cgraph) {
    if (cgraph->n_nodes <= 0) {
        return NULL;
    }
    const char * name = cgraph->nodes[cgraph->n_nodes - 1]->name;
    if (strncmp(name, "prof:", 5) != 0) {
        return NULL;
    }
    name += 5;
    for (int i = 0; i < NEURUN_PROF_LABELS; ++i) {
        struct neurun_prof_label * lb = neurun_prof_labels[i];
        if (lb == NULL) {
            lb = (struct neurun_prof_label *) calloc(1, sizeof(*lb));
            if (lb == NULL) {
                return NULL;
            }
            snprintf(lb->name, sizeof(lb->name), "%s", name);
            neurun_prof_labels[i] = lb;
            return lb;
        }
        if (strcmp(lb->name, name) == 0) {
            return lb;
        }
    }
    return NULL;
}

static void neurun_prof_label_print(const struct neurun_prof_label * lb) {
    const struct neurun_prof_sums * s = lb->sums;
    const double runs = lb->runs > 0 ? (double) lb->runs : 1.0;
    char         line[4096];
    int          len = snprintf(line, sizeof(line),
                                "neutts profile [%s]: %d runs of %d nodes, %.1f us a run on thread 0 (%.1f to %.1f; the last "
                                "node not counted):",
                                lb->name, lb->runs, lb->n_nodes, (double) lb->total_us / runs, (double) lb->min_us,
                                (double) lb->max_us);
    bool         shown[NEURUN_PROF_KEYS] = { false };
    for (int r = 0; r < 24 && len > 0 && (size_t) len < sizeof(line); ++r) {
        int best = -1;
        for (int k = 0; k < NEURUN_PROF_KEYS; ++k) {
            if (!shown[k] && s->cnt[k] > 0 && (best < 0 || s->us[k] > s->us[best])) {
                best = k;
            }
        }
        if (best < 0) {
            break;
        }
        shown[best] = true;
        char name[64];
        neurun_prof_name(best, name, sizeof(name));
        len += snprintf(line + len, sizeof(line) - (size_t) len, " | %s %.1f us x%.1f", name,
                        (double) s->us[best] / runs, (double) s->cnt[best] / runs);
    }
    GGML_LOG_DEBUG("%s\n", line);
    if (lb->node_runs <= 0) {
        return;
    }

    const int n = lb->n_nodes;
    for (int i0 = 0; i0 < n; i0 += 32) {
        len = snprintf(line, sizeof(line), "neutts profile [%s] nodes %d-%d (us a run, %d runs):", lb->name, i0,
                       (i0 + 32 < n ? i0 + 32 : n) - 1, lb->node_runs);
        for (int i = i0; i < i0 + 32 && i < n && len > 0 && (size_t) len < sizeof(line); ++i) {
            if (s->node_key[i] < 0) {
                continue;
            }
            char name[64];
            neurun_prof_name(s->node_key[i], name, sizeof(name));
            len += snprintf(line + len, sizeof(line) - (size_t) len, " | %d %s %dx%d %.1f", i, name,
                            (int) s->node_ne[2 * i], (int) s->node_ne[2 * i + 1], (double) s->node_us[i] / lb->node_runs);
        }
        GGML_LOG_DEBUG("%s\n", line);
    }
}

static void neurun_prof_label_end(struct neurun_prof * p) {
    struct neurun_prof_label * lb = p->label;
    p->label                      = NULL;
    lb->runs += 1;
    lb->total_us += p->run_us;
    if (lb->runs == 1 || p->run_us < lb->min_us) {
        lb->min_us = p->run_us;
    }
    if (p->run_us > lb->max_us) {
        lb->max_us = p->run_us;
    }
    if (p->label_all) {
        lb->node_runs += 1;
    }
    if (lb->runs >= NEURUN_PROF_RUNS || lb->total_us >= NEURUN_PROF_US ||
        p->t - lb->first_us >= NEURUN_PROF_WINDOW_US) {
        neurun_prof_label_print(lb);
        neurun_prof_sums_free(lb);
        lb->done = true;
    }
}

static bool neurun_prof_label_start(struct neurun_prof * p, struct neurun_prof_label * lb, const struct ggml_cgraph * cgraph) {
    lb->seen += 1;
    if (lb->done || lb->seen <= NEURUN_PROF_SKIP) {
        return false;
    }
    if (lb->runs == 0) {
        const int n = cgraph->n_nodes;
        lb->sums    = (struct neurun_prof_sums *) calloc(1, sizeof(*lb->sums));
        if (lb->sums != NULL) {
            lb->sums->node_us  = (int64_t *) calloc((size_t) n, sizeof(int64_t));
            lb->sums->node_key = (int16_t *) malloc((size_t) n * sizeof(int16_t));
            lb->sums->node_ne  = (int32_t *) calloc((size_t) n * 2, sizeof(int32_t));
        }
        if (lb->sums == NULL || lb->sums->node_us == NULL || lb->sums->node_key == NULL || lb->sums->node_ne == NULL) {
            neurun_prof_sums_free(lb);
            lb->done = true;
            return false;
        }
        for (int i = 0; i < n; ++i) {
            lb->sums->node_key[i] = -1;
        }
        lb->first_us = ggml_time_us();
        lb->n_nodes  = n;
    }
    p->label     = lb;
    p->run_us    = 0;
    p->label_all = cgraph->n_nodes == lb->n_nodes;
    return true;
}

#define NEURUN_PROF_SMALL 8

struct neurun_prof_small {
    const struct ggml_cgraph * graph[NEURUN_PROF_SMALL];
    int                        size[NEURUN_PROF_SMALL];
    int                        next;
};

static _Thread_local struct neurun_prof_small neurun_prof_small_graphs;

static bool neurun_prof_is_small(const struct ggml_cgraph * cgraph) {
    const struct neurun_prof_small * s = &neurun_prof_small_graphs;
    for (int i = 0; i < NEURUN_PROF_SMALL; i++) {
        if (s->graph[i] == cgraph && s->size[i] == cgraph->n_nodes) {
            return true;
        }
    }
    return false;
}

static inline void neurun_prof_as(const struct ggml_cgraph * cgraph, int node_n) {
    struct neurun_prof * p = &neurun_prof_state;
    if (cgraph != p->graph || p->key < 0 || node_n <= p->last_node) {
        return;
    }
    p->key       = neurun_prof_key(cgraph->nodes[node_n]);
    p->last_node = node_n;
}

static void neurun_prof_node(const struct ggml_cgraph * cgraph, int node_n) {
    struct neurun_prof * p = &neurun_prof_state;
    if (cgraph != p->graph || node_n <= p->last_node) {
        if (p->label != NULL) {
            neurun_prof_label_end(p);
        } else if (p->n_nodes >= 256) {
            neurun_prof_print(p);
        } else if (p->graph != NULL && p->key >= 0) {

            struct neurun_prof_small * s = &neurun_prof_small_graphs;

            s->graph[s->next] = p->graph;
            s->size[s->next]  = p->graph_n_nodes;
            s->next           = (s->next + 1) % NEURUN_PROF_SMALL;
        }
        p->graph                       = cgraph;
        p->graph_n_nodes               = cgraph->n_nodes;
        p->n_nodes                     = 0;
        struct neurun_prof_label * lb  = neurun_prof_label_of(cgraph);
        const bool                 off = lb != NULL ? !neurun_prof_label_start(p, lb, cgraph) : neurun_prof_is_small(cgraph);
        if (off) {
            p->key       = -1;
            p->last_node = node_n;
            return;
        }
        if (lb == NULL) {
            memset(p->us, 0, sizeof(p->us));
            memset(p->cnt, 0, sizeof(p->cnt));
        }
    } else if (p->key < 0) {
        p->last_node = node_n;
        return;
    } else {
        const int64_t now = ggml_time_us();
        const int64_t dt  = now - p->t;
        struct neurun_prof_label * lb = p->label;
        if (lb != NULL) {
            struct neurun_prof_sums * s = lb->sums;
            s->us[p->key] += dt;
            s->cnt[p->key] += 1;
            p->run_us += dt;
            const int i = p->last_node;
            if (p->label_all) {
                const struct ggml_tensor * node = cgraph->nodes[i];
                s->node_us[i] += dt;
                s->node_key[i]        = (int16_t) p->key;
                s->node_ne[2 * i]     = (int32_t) node->ne[0];
                s->node_ne[2 * i + 1] = (int32_t) node->ne[1];
            }
        } else {
            p->us[p->key] += dt;
            p->cnt[p->key] += 1;
        }
        p->t         = now;
        p->key       = neurun_prof_key(cgraph->nodes[node_n]);
        p->last_node = node_n;
        p->n_nodes += 1;
        return;
    }
    p->t         = ggml_time_us();
    p->key       = neurun_prof_key(cgraph->nodes[node_n]);
    p->last_node = node_n;
    p->n_nodes += 1;
}
