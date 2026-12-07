/*===- bcir_arch_ops.c - optimized model architecture kernels (C twin) ----===*
 *
 * The C11 twin of bcir/kbcir/arch_ops.py.
 * Caller-owned, zero-heap, deterministic floating-point kernels compiled
 * with -ffp-contract=off (runtime/manifest.json) and scalar/AVX2 paths.
 *===----------------------------------------------------------------------===*/

#include "bcir_arch_ops.h"

#include <math.h>

#if defined(__AVX2__) && !defined(__BCIR_CC__)
#include <immintrin.h>
#endif

/* Exact 16-level symmetric Gaussian MSE-optimal Lloyd-Max / Pages-Printems
 * centroids for N(0, 1) (expected MSE = 0.009501 vs 0.011560 uniform 4-bit). */
const float bcir_arch_higgs4_grid[16] = {
    -2.7356689f, -2.0724480f, -1.6216830f, -1.2598173f,
    -0.9455220f, -0.6593457f, -0.3898077f, -0.1290235f,
     0.1290235f,  0.3898077f,  0.6593457f,  0.9455220f,
     1.2598173f,  1.6216830f,  2.0724480f,  2.7356689f
};

static int bcir_arch_is_pow2(size_t n) {
    return n != 0U && (n & (n - 1U)) == 0U;
}

static float bcir_arch_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        float ez = expf(-x);
        return 1.0f / (1.0f + ez);
    } else {
        float ez = expf(x);
        return ez / (1.0f + ez);
    }
}

static float bcir_arch_dot_f32(const float *a, const float *b, size_t n) {
    size_t i = 0U;
    double acc = 0.0;
#if defined(__AVX2__) && !defined(__BCIR_CC__)
    if (n >= 8U) {
        __m256 vsum = _mm256_setzero_ps();
        float lanes[8];
        size_t lane;
        for (; i + 8U <= n; i += 8U) {
            __m256 va = _mm256_loadu_ps(a + i);
            __m256 vb = _mm256_loadu_ps(b + i);
            vsum = _mm256_add_ps(vsum, _mm256_mul_ps(va, vb));
        }
        _mm256_storeu_ps(lanes, vsum);
        for (lane = 0U; lane < 8U; ++lane) {
            acc += (double)lanes[lane];
        }
    }
#endif
    for (; i < n; ++i) {
        acc += (double)a[i] * (double)b[i];
    }
    return (float)acc;
}

/* --------------------------------------------------------------------------
 * 1. Scalable-Softmax (SSMax, arXiv:2501.19399)
 * -------------------------------------------------------------------------- */
int bcir_arch_ssmax_scale_q(const float *q_in, size_t d, size_t seq_pos_1based,
                            float s_param, float *q_out) {
    size_t i;
    size_t eff_n;
    float factor;
    if (q_in == NULL || q_out == NULL || d == 0U || seq_pos_1based == 0U) {
        return -1;
    }
    if (!isfinite(s_param)) {
        return -1;
    }
    eff_n = seq_pos_1based < 2U ? 2U : seq_pos_1based;
    factor = (float)((double)s_param * log((double)eff_n));
    for (i = 0U; i < d; ++i) {
        q_out[i] = q_in[i] * factor;
    }
    return 0;
}

/* --------------------------------------------------------------------------
 * 2. LAuReL-RW+LR (arXiv:2411.07501)
 * -------------------------------------------------------------------------- */
int bcir_arch_laurel_fwd(const float *x, const float *fx,
                         const float *a_r_by_d, const float *b_d_by_r,
                         size_t d, size_t r, float alpha, float beta,
                         float *tmp_r, float *y_out) {
    size_t i;
    size_t k;
    if (x == NULL || fx == NULL || y_out == NULL || d == 0U) {
        return -1;
    }
    if (!isfinite(alpha) || !isfinite(beta)) {
        return -1;
    }
    if (r > 0U && (a_r_by_d == NULL || b_d_by_r == NULL || tmp_r == NULL)) {
        return -1;
    }
    for (k = 0U; k < r; ++k) {
        tmp_r[k] = bcir_arch_dot_f32(a_r_by_d + k * d, x, d);
    }
    for (i = 0U; i < d; ++i) {
        double acc = (double)alpha * (double)fx[i] + (double)beta * (double)x[i];
        const float *b_row = b_d_by_r != NULL ? (b_d_by_r + i * r) : NULL;
        for (k = 0U; k < r; ++k) {
            acc += (double)b_row[k] * (double)tmp_r[k];
        }
        y_out[i] = (float)acc;
    }
    return 0;
}

int bcir_arch_laurel_bwd(const float *x, const float *fx, const float *dy,
                         const float *a_r_by_d, const float *b_d_by_r,
                         size_t d, size_t r, float alpha, float beta,
                         float *tmp_r, float *tmp_dr,
                         float *dx_out, float *dfx_out,
                         float *da_acc, float *db_acc,
                         float *dalpha_acc, float *dbeta_acc) {
    size_t i;
    size_t k;
    double d_alpha = 0.0;
    double d_beta = 0.0;
    if (x == NULL || fx == NULL || dy == NULL || dx_out == NULL ||
        dfx_out == NULL || dalpha_acc == NULL || dbeta_acc == NULL || d == 0U) {
        return -1;
    }
    if (!isfinite(alpha) || !isfinite(beta)) {
        return -1;
    }
    if (r > 0U && (a_r_by_d == NULL || b_d_by_r == NULL || tmp_r == NULL ||
                   tmp_dr == NULL || da_acc == NULL || db_acc == NULL)) {
        return -1;
    }
    for (k = 0U; k < r; ++k) {
        tmp_r[k] = bcir_arch_dot_f32(a_r_by_d + k * d, x, d);
        tmp_dr[k] = 0.0f;
    }
    for (i = 0U; i < d; ++i) {
        float g = dy[i];
        d_alpha += (double)g * (double)fx[i];
        d_beta += (double)g * (double)x[i];
        dfx_out[i] = alpha * g;
        dx_out[i] = beta * g;
        if (r > 0U) {
            const float *b_row = b_d_by_r + i * r;
            float *db_row = db_acc + i * r;
            for (k = 0U; k < r; ++k) {
                tmp_dr[k] += b_row[k] * g;
                db_row[k] += g * tmp_r[k];
            }
        }
    }
    for (k = 0U; k < r; ++k) {
        float drk = tmp_dr[k];
        const float *a_row = a_r_by_d + k * d;
        float *da_row = da_acc + k * d;
        for (i = 0U; i < d; ++i) {
            dx_out[i] += a_row[i] * drk;
            da_row[i] += drk * x[i];
        }
    }
    *dalpha_acc += (float)d_alpha;
    *dbeta_acc += (float)d_beta;
    return 0;
}

/* --------------------------------------------------------------------------
 * 3. Oscillatory State-Space Models (LinOSS-IM & LinOSS-IMEX, arXiv:2410.03943)
 * -------------------------------------------------------------------------- */
int bcir_arch_linoss_im_step(const float *a_raw, const float *bu_t, float dt,
                             size_t m, float *z_state, float *y_state) {
    size_t k;
    float dt2;
    if (a_raw == NULL || bu_t == NULL || z_state == NULL || y_state == NULL ||
        m == 0U || !isfinite(dt) || dt <= 0.0f) {
        return -1;
    }
    dt2 = dt * dt;
    for (k = 0U; k < m; ++k) {
        float a = a_raw[k] > 0.0f ? a_raw[k] : 0.0f;
        float inv_denom = 1.0f / (1.0f + dt2 * a);
        float z_new = inv_denom * (z_state[k] - dt * a * y_state[k] + dt * bu_t[k]);
        float y_new = y_state[k] + dt * z_new;
        z_state[k] = z_new;
        y_state[k] = y_new;
    }
    return 0;
}

int bcir_arch_linoss_imex_step(const float *a_raw, const float *bu_t, float dt,
                               size_t m, float *z_state, float *y_state) {
    size_t k;
    if (a_raw == NULL || bu_t == NULL || z_state == NULL || y_state == NULL ||
        m == 0U || !isfinite(dt) || dt <= 0.0f) {
        return -1;
    }
    for (k = 0U; k < m; ++k) {
        float a = a_raw[k] > 0.0f ? a_raw[k] : 0.0f;
        float z_new = z_state[k] + dt * (-a * y_state[k] + bu_t[k]);
        float y_new = y_state[k] + dt * z_new;
        z_state[k] = z_new;
        y_state[k] = y_new;
    }
    return 0;
}

int bcir_arch_linoss_im_scan(const float *a_raw, const float *bu_seq, float dt,
                             size_t seq_len, size_t m,
                             float *z_seq_out, float *y_seq_out) {
    size_t t;
    size_t k;
    float dt2;
    if (a_raw == NULL || bu_seq == NULL || z_seq_out == NULL ||
        y_seq_out == NULL || seq_len == 0U || m == 0U ||
        !isfinite(dt) || dt <= 0.0f) {
        return -1;
    }
    dt2 = dt * dt;
    for (k = 0U; k < m; ++k) {
        float a = a_raw[k] > 0.0f ? a_raw[k] : 0.0f;
        float inv_denom = 1.0f / (1.0f + dt2 * a);
        float z_prev = 0.0f;
        float y_prev = 0.0f;
        for (t = 0U; t < seq_len; ++t) {
            size_t idx = t * m + k;
            float z_new = inv_denom * (z_prev - dt * a * y_prev + dt * bu_seq[idx]);
            float y_new = y_prev + dt * z_new;
            z_seq_out[idx] = z_new;
            y_seq_out[idx] = y_new;
            z_prev = z_new;
            y_prev = y_new;
        }
    }
    return 0;
}

int bcir_arch_linoss_im_bwd(const float *a_raw, const float *bu_seq,
                            const float *z_seq, const float *y_seq,
                            const float *dy_seq, float dt,
                            size_t seq_len, size_t m,
                            float *dz_scratch, float *dy_scratch,
                            float *da_raw_acc, float *dbu_seq_out) {
    size_t k;
    size_t step;
    float dt2;
    if (a_raw == NULL || bu_seq == NULL || z_seq == NULL || y_seq == NULL ||
        dy_seq == NULL || dz_scratch == NULL || dy_scratch == NULL ||
        da_raw_acc == NULL || dbu_seq_out == NULL ||
        seq_len == 0U || m == 0U || !isfinite(dt) || dt <= 0.0f) {
        return -1;
    }
    (void)bu_seq;
    dt2 = dt * dt;
    for (k = 0U; k < m; ++k) {
        dz_scratch[k] = 0.0f;
        dy_scratch[k] = 0.0f;
    }
    for (step = seq_len; step > 0U; --step) {
        size_t t = step - 1U;
        for (k = 0U; k < m; ++k) {
            size_t idx = t * m + k;
            float a = a_raw[k] > 0.0f ? a_raw[k] : 0.0f;
            float s = 1.0f / (1.0f + dt2 * a);
            float y_prev = t > 0U ? y_seq[(t - 1U) * m + k] : 0.0f;
            float z_cur = z_seq[idx];
            float dy_tot = dy_scratch[k] + dy_seq[idx];
            /* y_t = y_{t-1} + dt * z_t */
            float dz_tot = dz_scratch[k] + dt * dy_tot;
            /* z_t = s * (z_{t-1} - dt * a * y_{t-1} + dt * bu_t) */
            float d_inner = dz_tot * s;
            dbu_seq_out[idx] = d_inner * dt;
            if (a_raw[k] > 0.0f) {
                /* dz_t / da = -s * dt * y_{t-1} - dt^2 * s * z_t */
                float dz_da = -s * (dt * y_prev + dt2 * z_cur);
                da_raw_acc[k] += dz_tot * dz_da;
            }
            dz_scratch[k] = d_inner;
            dy_scratch[k] = dy_tot - d_inner * dt * a;
        }
    }
    return 0;
}

/* --------------------------------------------------------------------------
 * 4. Multi-Token Attention (MTA, arXiv:2504.00927)
 * -------------------------------------------------------------------------- */
int bcir_arch_mta_score_conv_causal(const float *scores_in, size_t seq_q,
                                    size_t seq_k, const float *kernel_cq_ck,
                                    size_t cq, size_t ck, float *scores_out) {
    size_t q;
    size_t k;
    size_t half_ck;
    if (scores_in == NULL || kernel_cq_ck == NULL || scores_out == NULL ||
        seq_q == 0U || seq_k == 0U || cq == 0U || ck == 0U) {
        return -1;
    }
    half_ck = ck / 2U;
    for (q = 0U; q < seq_q; ++q) {
        for (k = 0U; k < seq_k; ++k) {
            if (k > q) {
                scores_out[q * seq_k + k] = scores_in[q * seq_k + k];
            } else {
                double acc = 0.0;
                size_t dq;
                size_t dk;
                for (dq = 0U; dq < cq; ++dq) {
                    if (dq > q) {
                        continue;
                    }
                    {
                        size_t qp = q - dq;
                        for (dk = 0U; dk < ck; ++dk) {
                            size_t k_plus = k + dk;
                            if (k_plus < half_ck) {
                                continue;
                            }
                            {
                                size_t kp = k_plus - half_ck;
                                if (kp < seq_k && kp <= qp) {
                                    acc += (double)kernel_cq_ck[dq * ck + dk] *
                                           (double)scores_in[qp * seq_k + kp];
                                }
                            }
                        }
                    }
                }
                scores_out[q * seq_k + k] = (float)acc;
            }
        }
    }
    return 0;
}

int bcir_arch_mta_head_mix(const float *probs_in, size_t n_heads, size_t n_elem,
                           const float *mix_w_groups, size_t c_h,
                           float *probs_out) {
    size_t g;
    size_t n_groups;
    if (probs_in == NULL || mix_w_groups == NULL || probs_out == NULL ||
        n_heads == 0U || n_elem == 0U || c_h == 0U || (n_heads % c_h) != 0U) {
        return -1;
    }
    n_groups = n_heads / c_h;
    for (g = 0U; g < n_groups; ++g) {
        const float *w_grp = mix_w_groups + g * c_h * c_h;
        size_t h_out;
        for (h_out = 0U; h_out < c_h; ++h_out) {
            float *dst = probs_out + (g * c_h + h_out) * n_elem;
            size_t j;
            for (j = 0U; j < n_elem; ++j) {
                double acc = 0.0;
                size_t h_in;
                for (h_in = 0U; h_in < c_h; ++h_in) {
                    acc += (double)w_grp[h_out * c_h + h_in] *
                           (double)probs_in[(g * c_h + h_in) * n_elem + j];
                }
                dst[j] = (float)acc;
            }
        }
    }
    return 0;
}

/* --------------------------------------------------------------------------
 * 5. Autonomy-of-Experts (AoE, arXiv:2501.13074)
 * -------------------------------------------------------------------------- */
int bcir_arch_aoe_select_topk(const float *x, const float *w_down_all,
                              size_t d_model, size_t n_experts, size_t d_low,
                              size_t top_k, float *cache_out,
                              uint32_t *topk_idx_out, float *topk_weight_out,
                              float *all_norms_out) {
    size_t e;
    size_t j;
    size_t k;
    float max_norm;
    double sum_exp;
    if (x == NULL || w_down_all == NULL || cache_out == NULL ||
        topk_idx_out == NULL || topk_weight_out == NULL ||
        d_model == 0U || n_experts == 0U || d_low == 0U ||
        top_k == 0U || top_k > n_experts) {
        return -1;
    }
    /* Step 1: Compute low-rank pre-activations c_e = x * W_down_e^T and norms */
    for (e = 0U; e < n_experts; ++e) {
        const float *w_e = w_down_all + e * d_low * d_model;
        float *c_e = cache_out + e * d_low;
        double norm2 = 0.0;
        for (j = 0U; j < d_low; ++j) {
            float val = bcir_arch_dot_f32(w_e + j * d_model, x, d_model);
            c_e[j] = val;
            norm2 += (double)val * (double)val;
        }
        if (all_norms_out != NULL) {
            all_norms_out[e] = (float)sqrt(norm2);
        }
    }
    /* Step 2: Deterministic top-K selection by L2 norm (lower index breaks ties) */
    for (k = 0U; k < top_k; ++k) {
        size_t best_e = n_experts;
        double best_n2 = -1.0;
        for (e = 0U; e < n_experts; ++e) {
            int already = 0;
            size_t prev;
            for (prev = 0U; prev < k; ++prev) {
                if ((size_t)topk_idx_out[prev] == e) {
                    already = 1;
                    break;
                }
            }
            if (already) {
                continue;
            }
            {
                const float *c_e = cache_out + e * d_low;
                double n2 = 0.0;
                for (j = 0U; j < d_low; ++j) {
                    n2 += (double)c_e[j] * (double)c_e[j];
                }
                if (best_e == n_experts || n2 > best_n2) {
                    best_e = e;
                    best_n2 = n2;
                }
            }
        }
        topk_idx_out[k] = (uint32_t)best_e;
        topk_weight_out[k] = (float)sqrt(best_n2);
    }
    /* Step 3: Softmax normalize selected norms into gating weights */
    max_norm = topk_weight_out[0];
    for (k = 1U; k < top_k; ++k) {
        if (topk_weight_out[k] > max_norm) {
            max_norm = topk_weight_out[k];
        }
    }
    sum_exp = 0.0;
    for (k = 0U; k < top_k; ++k) {
        double ev = exp((double)(topk_weight_out[k] - max_norm));
        topk_weight_out[k] = (float)ev;
        sum_exp += ev;
    }
    if (sum_exp <= 0.0) {
        return -1;
    }
    for (k = 0U; k < top_k; ++k) {
        topk_weight_out[k] = (float)((double)topk_weight_out[k] / sum_exp);
    }
    return 0;
}

/* --------------------------------------------------------------------------
 * 6. Large Memory Model (LM2, arXiv:2502.06049)
 * -------------------------------------------------------------------------- */
int bcir_arch_lm2_step(const float *e_attn, float *mem_slots,
                       const float *w_o_gate, const float *w_i_gate,
                       const float *w_f_gate, size_t n_slots, size_t d,
                       float *scores_scratch, float *e_next_out) {
    size_t s;
    size_t i;
    float inv_sqrt_d;
    float max_sc;
    double sum_exp;
    if (e_attn == NULL || mem_slots == NULL || w_o_gate == NULL ||
        w_i_gate == NULL || w_f_gate == NULL || scores_scratch == NULL ||
        e_next_out == NULL || n_slots == 0U || d == 0U) {
        return -1;
    }
    inv_sqrt_d = 1.0f / (float)sqrt((double)d);
    /* Cross-attention scores between input embedding and memory bank */
    max_sc = -1.0e30f;
    for (s = 0U; s < n_slots; ++s) {
        float sc = bcir_arch_dot_f32(e_attn, mem_slots + s * d, d) * inv_sqrt_d;
        scores_scratch[s] = sc;
        if (sc > max_sc) {
            max_sc = sc;
        }
    }
    sum_exp = 0.0;
    for (s = 0U; s < n_slots; ++s) {
        double ev = exp((double)(scores_scratch[s] - max_sc));
        scores_scratch[s] = (float)ev;
        sum_exp += ev;
    }
    if (sum_exp <= 0.0) {
        return -1;
    }
    for (s = 0U; s < n_slots; ++s) {
        scores_scratch[s] = (float)((double)scores_scratch[s] / sum_exp);
    }
    /* Output retrieval + residual skip: e_next = e_attn + sigmoid(w_o * e_mem) * e_mem */
    for (i = 0U; i < d; ++i) {
        double e_mem = 0.0;
        float g_o;
        float g_i;
        float g_f;
        for (s = 0U; s < n_slots; ++s) {
            e_mem += (double)scores_scratch[s] * (double)mem_slots[s * d + i];
        }
        g_o = bcir_arch_sigmoid_f32(w_o_gate[i] * (float)e_mem);
        e_next_out[i] = e_attn[i] + g_o * (float)e_mem;
        /* Selective gated memory update weighted by slot attention */
        g_i = bcir_arch_sigmoid_f32(w_i_gate[i] * e_attn[i]);
        g_f = bcir_arch_sigmoid_f32(w_f_gate[i] * e_attn[i]);
        for (s = 0U; s < n_slots; ++s) {
            float attn_w = scores_scratch[s];
            float old_m = mem_slots[s * d + i];
            float keep = 1.0f - attn_w * (1.0f - g_f);
            float write = attn_w * g_i * e_attn[i];
            mem_slots[s * d + i] = keep * old_m + write;
        }
    }
    return 0;
}

/* --------------------------------------------------------------------------
 * 7. HIGGS-4 (arXiv:2411.17525) & SVDQuant (arXiv:2411.05007)
 * -------------------------------------------------------------------------- */
int bcir_arch_fwht_f32(float *v, size_t n) {
    size_t h;
    size_t i;
    float norm;
    if (v == NULL || !bcir_arch_is_pow2(n)) {
        return -1;
    }
    for (h = 1U; h < n; h <<= 1U) {
        size_t step = h << 1U;
        for (i = 0U; i < n; i += step) {
            size_t j = 0U;
#if defined(__AVX2__) && !defined(__BCIR_CC__)
            if (h >= 8U) {
                for (; j + 8U <= h; j += 8U) {
                    __m256 a = _mm256_loadu_ps(v + i + j);
                    __m256 b = _mm256_loadu_ps(v + i + j + h);
                    _mm256_storeu_ps(v + i + j, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(v + i + j + h, _mm256_sub_ps(a, b));
                }
            }
#endif
            for (; j < h; ++j) {
                float a = v[i + j];
                float b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    norm = 1.0f / (float)sqrt((double)n);
    for (i = 0U; i < n; ++i) {
        v[i] *= norm;
    }
    return 0;
}

static uint8_t bcir_arch_higgs4_nearest(float z) {
    uint8_t best = 0U;
    float best_d = fabsf(z - bcir_arch_higgs4_grid[0]);
    uint8_t idx;
    for (idx = 1U; idx < 16U; ++idx) {
        float d = fabsf(z - bcir_arch_higgs4_grid[idx]);
        if (d < best_d) {
            best_d = d;
            best = idx;
        }
    }
    return best;
}

int bcir_arch_higgs4_quantize(const float *w_rows, size_t rows, size_t cols,
                              size_t group_size, uint8_t *packed_out,
                              float *scales_out, float *row_scratch) {
    size_t r;
    size_t n_groups;
    size_t g;
    if (w_rows == NULL || packed_out == NULL || scales_out == NULL ||
        row_scratch == NULL || rows == 0U || cols == 0U ||
        group_size < 16U || !bcir_arch_is_pow2(group_size) ||
        (cols % group_size) != 0U) {
        return -1;
    }
    n_groups = cols / group_size;
    for (r = 0U; r < rows; ++r) {
        const float *src = w_rows + r * cols;
        uint8_t *dst_p = packed_out + r * (cols / 2U);
        float *dst_s = scales_out + r * n_groups;
        size_t c;
        for (c = 0U; c < cols; ++c) {
            row_scratch[c] = src[c];
        }
        for (g = 0U; g < n_groups; ++g) {
            float *blk = row_scratch + g * group_size;
            double sum_sq = 0.0;
            float rms;
            float inv_rms;
            size_t j;
            if (bcir_arch_fwht_f32(blk, group_size) != 0) {
                return -1;
            }
            for (j = 0U; j < group_size; ++j) {
                sum_sq += (double)blk[j] * (double)blk[j];
            }
            rms = (float)sqrt(sum_sq / (double)group_size);
            dst_s[g] = rms;
            inv_rms = rms > 1.0e-12f ? (1.0f / rms) : 0.0f;
            for (j = 0U; j < group_size; j += 2U) {
                uint8_t lo = bcir_arch_higgs4_nearest(blk[j] * inv_rms);
                uint8_t hi = bcir_arch_higgs4_nearest(blk[j + 1U] * inv_rms);
                dst_p[(g * group_size + j) / 2U] =
                    (uint8_t)((lo & UINT8_C(0x0f)) | ((hi & UINT8_C(0x0f)) << 4U));
            }
        }
    }
    return 0;
}

int bcir_arch_higgs4_matvec(const uint8_t *packed_w, const float *scales,
                            const float *x_rotated, size_t rows, size_t cols,
                            size_t group_size, float *y_out) {
    size_t r;
    size_t n_groups;
    if (packed_w == NULL || scales == NULL || x_rotated == NULL ||
        y_out == NULL || rows == 0U || cols == 0U ||
        group_size < 16U || !bcir_arch_is_pow2(group_size) ||
        (cols % group_size) != 0U) {
        return -1;
    }
    n_groups = cols / group_size;
    for (r = 0U; r < rows; ++r) {
        const uint8_t *p_row = packed_w + r * (cols / 2U);
        const float *s_row = scales + r * n_groups;
        double acc = 0.0;
        size_t g;
        for (g = 0U; g < n_groups; ++g) {
            const uint8_t *p_blk = p_row + g * (group_size / 2U);
            const float *x_blk = x_rotated + g * group_size;
            double blk_acc = 0.0;
            size_t j = 0U;
#if defined(__AVX2__) && !defined(__BCIR_CC__)
            __m256 vsum = _mm256_setzero_ps();
            float wbuf[8];
            float lanes[8];
            size_t lane;
            for (; j + 8U <= group_size; j += 8U) {
                size_t b = j / 2U;
                uint8_t b0 = p_blk[b + 0U];
                uint8_t b1 = p_blk[b + 1U];
                uint8_t b2 = p_blk[b + 2U];
                uint8_t b3 = p_blk[b + 3U];
                wbuf[0] = bcir_arch_higgs4_grid[b0 & UINT8_C(0x0f)];
                wbuf[1] = bcir_arch_higgs4_grid[b0 >> 4U];
                wbuf[2] = bcir_arch_higgs4_grid[b1 & UINT8_C(0x0f)];
                wbuf[3] = bcir_arch_higgs4_grid[b1 >> 4U];
                wbuf[4] = bcir_arch_higgs4_grid[b2 & UINT8_C(0x0f)];
                wbuf[5] = bcir_arch_higgs4_grid[b2 >> 4U];
                wbuf[6] = bcir_arch_higgs4_grid[b3 & UINT8_C(0x0f)];
                wbuf[7] = bcir_arch_higgs4_grid[b3 >> 4U];
                vsum = _mm256_add_ps(
                    vsum,
                    _mm256_mul_ps(_mm256_loadu_ps(wbuf), _mm256_loadu_ps(x_blk + j)));
            }
            _mm256_storeu_ps(lanes, vsum);
            for (lane = 0U; lane < 8U; ++lane) {
                blk_acc += (double)lanes[lane];
            }
#endif
            for (; j < group_size; j += 2U) {
                uint8_t byte = p_blk[j / 2U];
                float w0 = bcir_arch_higgs4_grid[byte & UINT8_C(0x0f)];
                float w1 = bcir_arch_higgs4_grid[byte >> 4U];
                blk_acc += (double)w0 * (double)x_blk[j] +
                           (double)w1 * (double)x_blk[j + 1U];
            }
            acc += (double)s_row[g] * blk_acc;
        }
        y_out[r] = (float)acc;
    }
    return 0;
}

int bcir_arch_svdquant_higgs4_matvec(const uint8_t *packed_res,
                                     const float *scales,
                                     const float *l1_rows_by_r,
                                     const float *l2_r_by_cols,
                                     const float *x_raw,
                                     const float *x_rotated,
                                     size_t rows, size_t cols, size_t rank,
                                     size_t group_size, float *tmp_r,
                                     float *y_out) {
    size_t k;
    size_t r;
    if (bcir_arch_higgs4_matvec(packed_res, scales, x_rotated, rows, cols,
                                group_size, y_out) != 0) {
        return -1;
    }
    if (rank == 0U) {
        return 0;
    }
    if (l1_rows_by_r == NULL || l2_r_by_cols == NULL || x_raw == NULL ||
        tmp_r == NULL) {
        return -1;
    }
    for (k = 0U; k < rank; ++k) {
        tmp_r[k] = bcir_arch_dot_f32(l2_r_by_cols + k * cols, x_raw, cols);
    }
    for (r = 0U; r < rows; ++r) {
        double corr = 0.0;
        const float *l1_row = l1_rows_by_r + r * rank;
        for (k = 0U; k < rank; ++k) {
            corr += (double)l1_row[k] * (double)tmp_r[k];
        }
        y_out[r] = (float)((double)y_out[r] + corr);
    }
    return 0;
}

/* --------------------------------------------------------------------------
 * 8. Neural Attention Memory Model (NAMM, arXiv:2410.13166)
 * -------------------------------------------------------------------------- */
int bcir_arch_namm_evict_scores(const float *attn_hist, size_t n_keys,
                                size_t hist_len, size_t n_freqs,
                                float ema_gamma,
                                const float *mlp_w1, const float *mlp_b1,
                                const float *mlp_w2, float mlp_b2,
                                size_t hidden,
                                float *feat_scratch, float *hid_scratch,
                                float *scores_out) {
    size_t k;
    size_t f;
    size_t t;
    size_t h;
    size_t in_dim;
    const double pi = 3.14159265358979323846;
    if (attn_hist == NULL || mlp_w1 == NULL || mlp_b1 == NULL ||
        mlp_w2 == NULL || feat_scratch == NULL || hid_scratch == NULL ||
        scores_out == NULL || n_keys == 0U || hist_len == 0U ||
        n_freqs == 0U || hidden == 0U || !isfinite(ema_gamma) ||
        ema_gamma <= 0.0f || ema_gamma > 1.0f) {
        return -1;
    }
    in_dim = n_freqs + 1U;
    for (k = 0U; k < n_keys; ++k) {
        const float *hist = attn_hist + k * hist_len;
        /* Hann-windowed STFT magnitude with exponential recency weighting */
        for (f = 0U; f < n_freqs; ++f) {
            double re = 0.0;
            double im = 0.0;
            double decay = 1.0;
            double angle_step = (2.0 * pi * (double)f) / (double)hist_len;
            for (t = hist_len; t > 0U; --t) {
                size_t idx = t - 1U;
                double hann = hist_len > 1U
                    ? 0.5 * (1.0 - cos((2.0 * pi * (double)idx) /
                                       (double)(hist_len - 1U)))
                    : 1.0;
                double w_val = (double)hist[idx] * hann * decay;
                double ang = angle_step * (double)idx;
                re += w_val * cos(ang);
                im -= w_val * sin(ang);
                decay *= (double)ema_gamma;
            }
            feat_scratch[f] = (float)sqrt(re * re + im * im);
        }
        feat_scratch[n_freqs] =
            n_keys > 1U ? (float)((double)k / (double)(n_keys - 1U)) : 0.0f;
        /* 2-layer ReLU MLP: s_k = w2 . ReLU(W1 * feat + b1) + b2 */
        {
            double out = (double)mlp_b2;
            for (h = 0U; h < hidden; ++h) {
                double z = (double)mlp_b1[h];
                const float *w1_row = mlp_w1 + h * in_dim;
                size_t j;
                for (j = 0U; j < in_dim; ++j) {
                    z += (double)w1_row[j] * (double)feat_scratch[j];
                }
                hid_scratch[h] = z > 0.0 ? (float)z : 0.0f;
                out += (double)mlp_w2[h] * (double)hid_scratch[h];
            }
            scores_out[k] = (float)out;
        }
    }
    return 0;
}

/* --------------------------------------------------------------------------
 * 9. Scaling with Gradient Grouping (SGG, arXiv:2506.01049)
 * -------------------------------------------------------------------------- */
static void bcir_arch_sort_f32(float *arr, size_t n) {
    size_t i;
    for (i = 1U; i < n; ++i) {
        float key = arr[i];
        size_t j = i;
        while (j > 0U && arr[j - 1U] > key) {
            arr[j] = arr[j - 1U];
            --j;
        }
        arr[j] = key;
    }
}

int bcir_arch_sgg_group_scale(const float *momentum, size_t n,
                              size_t k_clusters, float global_mda, float beta3,
                              uint8_t *cluster_idx, float *centroids,
                              float *scales_ema) {
    size_t i;
    size_t c;
    size_t iter;
    double mean_m = 0.0;
    float min_m;
    float max_m;
    if (momentum == NULL || cluster_idx == NULL || centroids == NULL ||
        scales_ema == NULL || n == 0U || k_clusters == 0U ||
        k_clusters > (size_t)BCIR_ARCH_SGG_MAX_CLUSTERS ||
        !isfinite(global_mda) || global_mda < 0.0f ||
        !isfinite(beta3) || beta3 < 0.0f || beta3 > 1.0f) {
        return -1;
    }
    min_m = momentum[0];
    max_m = momentum[0];
    for (i = 0U; i < n; ++i) {
        float v = momentum[i];
        mean_m += (double)v;
        if (v < min_m) {
            min_m = v;
        }
        if (v > max_m) {
            max_m = v;
        }
    }
    mean_m /= (double)n;
    /* Deterministic quantile-span centroid initialization */
    for (c = 0U; c < k_clusters; ++c) {
        double frac = k_clusters > 1U ? (double)c / (double)(k_clusters - 1U) : 0.5;
        centroids[c] = (float)((double)min_m + frac * ((double)max_m - (double)min_m));
    }
    /* 6-step deterministic 1D K-means */
    for (iter = 0U; iter < 6U; ++iter) {
        double sums[BCIR_ARCH_SGG_MAX_CLUSTERS];
        size_t counts[BCIR_ARCH_SGG_MAX_CLUSTERS];
        for (c = 0U; c < k_clusters; ++c) {
            sums[c] = 0.0;
            counts[c] = 0U;
        }
        for (i = 0U; i < n; ++i) {
            float v = momentum[i];
            size_t best_c = 0U;
            float best_d = fabsf(v - centroids[0]);
            for (c = 1U; c < k_clusters; ++c) {
                float d = fabsf(v - centroids[c]);
                if (d < best_d) {
                    best_d = d;
                    best_c = c;
                }
            }
            cluster_idx[i] = (uint8_t)best_c;
            sums[best_c] += (double)v;
            counts[best_c] += 1U;
        }
        for (c = 0U; c < k_clusters; ++c) {
            if (counts[c] > 0U) {
                centroids[c] = (float)(sums[c] / (double)counts[c]);
            }
        }
    }
    /* Cluster MDA = median(|m[c] - mean(m)|) on bounded strided sample (<=256) */
    for (c = 0U; c < k_clusters; ++c) {
        float sample[256];
        size_t count_c = 0U;
        size_t taken = 0U;
        size_t stride = 1U;
        size_t seen = 0U;
        float mda_c;
        float ratio;
        for (i = 0U; i < n; ++i) {
            if ((size_t)cluster_idx[i] == c) {
                count_c += 1U;
            }
        }
        if (count_c == 0U) {
            continue;
        }
        if (count_c > 256U) {
            stride = (count_c + 255U) / 256U;
        }
        for (i = 0U; i < n && taken < 256U; ++i) {
            if ((size_t)cluster_idx[i] == c) {
                if ((seen % stride) == 0U) {
                    sample[taken] = (float)fabs((double)momentum[i] - mean_m);
                    taken += 1U;
                }
                seen += 1U;
            }
        }
        bcir_arch_sort_f32(sample, taken);
        mda_c = (taken & 1U) != 0U
            ? sample[taken / 2U]
            : 0.5f * (sample[taken / 2U - 1U] + sample[taken / 2U]);
        ratio = (float)((double)global_mda / ((double)mda_c + 1.0e-8));
        if (ratio < 0.1f) {
            ratio = 0.1f;
        } else if (ratio > 10.0f) {
            ratio = 10.0f;
        }
        scales_ema[c] = (float)((double)beta3 * (double)scales_ema[c] +
                                (1.0 - (double)beta3) * (double)ratio);
    }
    return 0;
}

/* --------------------------------------------------------------------------
 * 10. Multi-Token Prediction Greedy Verification (MTP, arXiv:2404.19737)
 * -------------------------------------------------------------------------- */
int bcir_arch_mtp_verify_greedy(const uint32_t *draft_tokens,
                                const uint32_t *verify_argmax,
                                size_t n_draft,
                                uint32_t *accepted_out,
                                size_t *n_accepted_out) {
    size_t k;
    if (verify_argmax == NULL || accepted_out == NULL ||
        n_accepted_out == NULL) {
        return -1;
    }
    if (n_draft > 0U && draft_tokens == NULL) {
        return -1;
    }
    for (k = 0U; k < n_draft; ++k) {
        accepted_out[k] = verify_argmax[k];
        if (verify_argmax[k] != draft_tokens[k]) {
            *n_accepted_out = k + 1U;
            return 0;
        }
    }
    accepted_out[n_draft] = verify_argmax[n_draft];
    *n_accepted_out = n_draft + 1U;
    return 0;
}

/* --------------------------------------------------------------------------
 * 11. Soup-of-Experts Linear Parameter Blending (arXiv:2502.01804)
 * -------------------------------------------------------------------------- */
int bcir_arch_soup_blend_f32(const float *shared_s,
                             const float *const *expert_banks,
                             const float *alphas, size_t n_banks,
                             size_t n_elems, float *theta_out) {
    size_t i;
    size_t b;
    if (theta_out == NULL || n_elems == 0U) {
        return -1;
    }
    if (n_banks > 0U && (expert_banks == NULL || alphas == NULL)) {
        return -1;
    }
    for (b = 0U; b < n_banks; ++b) {
        if (expert_banks[b] == NULL || !isfinite(alphas[b])) {
            return -1;
        }
    }
    for (i = 0U; i < n_elems; ++i) {
        double acc = shared_s != NULL ? (double)shared_s[i] : 0.0;
        for (b = 0U; b < n_banks; ++b) {
            acc += (double)alphas[b] * (double)expert_banks[b][i];
        }
        theta_out[i] = (float)acc;
    }
    return 0;
}
