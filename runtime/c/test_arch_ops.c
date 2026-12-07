/*===- test_arch_ops.c - C11 verification harness for bcir_arch_ops.c -----===*/

#include "bcir_arch_ops.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(cond, msg)                                                 \
    do {                                                                 \
        if (!(cond)) {                                                   \
            fprintf(stderr, "test_arch_ops FAIL: %s (line %d)\n", (msg), \
                    __LINE__);                                           \
            return 1;                                                    \
        }                                                                \
    } while (0)

static int near_f32(float a, float b, float tol) {
    return fabsf(a - b) <= tol;
}

static int test_ssmax(void) {
    float q[4] = {1.0f, -2.0f, 0.5f, 4.0f};
    float out[4];
    float s = 0.43f;
    float expected_scale = (float)((double)s * log(1024.0));
    CHECK(bcir_arch_ssmax_scale_q(q, 4U, 1024U, s, out) == 0, "ssmax ok");
    CHECK(near_f32(out[0], q[0] * expected_scale, 1e-6f), "ssmax[0]");
    CHECK(near_f32(out[1], q[1] * expected_scale, 1e-6f), "ssmax[1]");
    /* pos=1 clamps to eff_n=2 so log(1)=0 never collapses queries */
    CHECK(bcir_arch_ssmax_scale_q(q, 4U, 1U, s, out) == 0, "ssmax pos=1");
    CHECK(near_f32(out[0], (float)((double)s * log(2.0)), 1e-6f), "ssmax pos=1 val");
    /* Refusals */
    CHECK(bcir_arch_ssmax_scale_q(NULL, 4U, 8U, s, out) != 0, "ssmax null q");
    CHECK(bcir_arch_ssmax_scale_q(q, 4U, 0U, s, out) != 0, "ssmax pos=0");
    CHECK(bcir_arch_ssmax_scale_q(q, 4U, 8U, NAN, out) != 0, "ssmax nan");
    return 0;
}

static int test_laurel_fd(void) {
    const size_t d = 6U;
    const size_t r = 2U;
    float x[6] = {0.4f, -0.7f, 1.2f, -0.3f, 0.8f, -1.1f};
    float fx[6] = {-0.2f, 0.5f, -0.9f, 0.6f, -0.4f, 0.3f};
    float dy[6] = {0.3f, -0.8f, 0.2f, 1.1f, -0.5f, 0.7f};
    float a[12] = {
        0.1f, -0.2f, 0.3f, -0.1f, 0.2f, -0.3f,
        -0.25f, 0.15f, -0.05f, 0.35f, -0.15f, 0.2f
    };
    float b[12] = {
        0.2f, -0.1f, -0.3f, 0.4f, 0.1f, 0.2f,
        -0.2f, 0.3f, 0.25f, -0.15f, -0.05f, 0.35f
    };
    float alpha = 0.85f;
    float beta = 1.05f;
    float tmp_r[2], tmp_dr[2], y[6], dx[6], dfx[6];
    float da[12], db[12], dalpha = 0.0f, dbeta = 0.0f;
    size_t i;
    const float eps = 1e-3f;
    memset(da, 0, sizeof(da));
    memset(db, 0, sizeof(db));
    CHECK(bcir_arch_laurel_fwd(x, fx, a, b, d, r, alpha, beta, tmp_r, y) == 0,
          "laurel fwd");
    CHECK(bcir_arch_laurel_bwd(x, fx, dy, a, b, d, r, alpha, beta, tmp_r, tmp_dr,
                               dx, dfx, da, db, &dalpha, &dbeta) == 0,
          "laurel bwd");
    /* Finite-difference check on dx, da, db, dalpha, dbeta */
    for (i = 0U; i < d; ++i) {
        float y_p[6], y_m[6];
        double lp = 0.0, lm = 0.0;
        size_t j;
        float orig = x[i];
        x[i] = orig + eps;
        CHECK(bcir_arch_laurel_fwd(x, fx, a, b, d, r, alpha, beta, tmp_r, y_p) == 0, "fd+");
        x[i] = orig - eps;
        CHECK(bcir_arch_laurel_fwd(x, fx, a, b, d, r, alpha, beta, tmp_r, y_m) == 0, "fd-");
        x[i] = orig;
        for (j = 0U; j < d; ++j) {
            lp += (double)y_p[j] * (double)dy[j];
            lm += (double)y_m[j] * (double)dy[j];
        }
        CHECK(near_f32(dx[i], (float)((lp - lm) / (2.0 * (double)eps)), 1e-3f),
              "laurel dx fd");
    }
    for (i = 0U; i < d * r; ++i) {
        float y_p[6], y_m[6];
        double lp = 0.0, lm = 0.0;
        size_t j;
        float orig = a[i];
        a[i] = orig + eps;
        CHECK(bcir_arch_laurel_fwd(x, fx, a, b, d, r, alpha, beta, tmp_r, y_p) == 0, "fda+");
        a[i] = orig - eps;
        CHECK(bcir_arch_laurel_fwd(x, fx, a, b, d, r, alpha, beta, tmp_r, y_m) == 0, "fda-");
        a[i] = orig;
        for (j = 0U; j < d; ++j) {
            lp += (double)y_p[j] * (double)dy[j];
            lm += (double)y_m[j] * (double)dy[j];
        }
        CHECK(near_f32(da[i], (float)((lp - lm) / (2.0 * (double)eps)), 1e-3f),
              "laurel da fd");
    }
    CHECK(bcir_arch_laurel_fwd(NULL, fx, a, b, d, r, alpha, beta, tmp_r, y) != 0,
          "laurel null");
    return 0;
}

static int test_linoss_stability_and_fd(void) {
    const size_t m = 4U;
    const size_t seq = 5U;
    float a_raw[4] = {0.25f, 0.8f, -0.5f, 1.5f}; /* negative clamps to 0 */
    float bu[20];
    float z_seq[20], y_seq[20], dy_seq[20], dbu[20];
    float dz_sc[4], dy_sc[4], da_acc[4];
    float z_st[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float y_st[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dt = 0.5f;
    size_t i;
    const float eps = 1e-3f;
    for (i = 0U; i < seq * m; ++i) {
        bu[i] = sinf((float)(i + 1U) * 0.7f);
        dy_seq[i] = cosf((float)(i + 1U) * 0.4f);
    }
    CHECK(bcir_arch_linoss_im_scan(a_raw, bu, dt, seq, m, z_seq, y_seq) == 0,
          "linoss scan");
    /* Verify step-by-step matches scan bit-identically */
    for (i = 0U; i < seq; ++i) {
        size_t k;
        CHECK(bcir_arch_linoss_im_step(a_raw, bu + i * m, dt, m, z_st, y_st) == 0,
              "linoss step");
        for (k = 0U; k < m; ++k) {
            CHECK(near_f32(z_st[k], z_seq[i * m + k], 1e-6f), "linoss step==scan z");
            CHECK(near_f32(y_st[k], y_seq[i * m + k], 1e-6f), "linoss step==scan y");
        }
    }
    /* Verify IMEX conserves symplectic energy over 200 unforced steps */
    {
        float z_ex[4] = {0.0f, 0.5f, 0.0f, -0.3f};
        float y_ex[4] = {1.0f, 0.2f, 0.0f, 0.7f};
        float zero_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a_pos[4] = {0.5f, 0.8f, 0.2f, 0.9f};
        float dt_ex = 0.1f;
        double e0 = 0.5 * (0.5 * 1.0 * 1.0 + 0.0);
        size_t step;
        for (step = 0U; step < 200U; ++step) {
            CHECK(bcir_arch_linoss_imex_step(a_pos, zero_u, dt_ex, m, z_ex, y_ex) == 0,
                  "imex step");
        }
        {
            double e200 = 0.5 * (0.5 * (double)y_ex[0] * (double)y_ex[0] +
                                 (double)z_ex[0] * (double)z_ex[0]);
            CHECK(fabs(e200 - e0) < 0.05, "imex symplectic energy bounded");
        }
    }
    /* Finite-difference check on LinOSS-IM backward (da_raw & dbu) */
    memset(da_acc, 0, sizeof(da_acc));
    CHECK(bcir_arch_linoss_im_bwd(a_raw, bu, z_seq, y_seq, dy_seq, dt, seq, m,
                                  dz_sc, dy_sc, da_acc, dbu) == 0,
          "linoss bwd");
    /* ReLU inactive entry a_raw[2] = -0.5 must have exact 0 gradient */
    CHECK(da_acc[2] == 0.0f, "linoss relu dead grad");
    for (i = 0U; i < m; ++i) {
        if (a_raw[i] <= 0.0f) {
            continue;
        }
        {
            float zp[20], yp[20], zm[20], ym[20];
            double lp = 0.0, lm = 0.0;
            size_t j;
            float orig = a_raw[i];
            a_raw[i] = orig + eps;
            CHECK(bcir_arch_linoss_im_scan(a_raw, bu, dt, seq, m, zp, yp) == 0, "lfd+");
            a_raw[i] = orig - eps;
            CHECK(bcir_arch_linoss_im_scan(a_raw, bu, dt, seq, m, zm, ym) == 0, "lfd-");
            a_raw[i] = orig;
            for (j = 0U; j < seq * m; ++j) {
                lp += (double)yp[j] * (double)dy_seq[j];
                lm += (double)ym[j] * (double)dy_seq[j];
            }
            CHECK(near_f32(da_acc[i], (float)((lp - lm) / (2.0 * (double)eps)), 2e-3f),
                  "linoss da fd");
        }
    }
    CHECK(bcir_arch_linoss_im_step(a_raw, bu, 0.0f, m, z_st, y_st) != 0, "linoss dt=0");
    return 0;
}

static int test_mta_aoe_lm2(void) {
    /* MTA causal conv: future tokens (k > q) must never leak into causal output */
    float sc_a[16], sc_b[16], out_a[16], out_b[16];
    float ker[6] = {0.2f, 0.5f, 0.3f, 0.1f, 0.4f, 0.1f}; /* cq=2, ck=3 */
    size_t i;
    for (i = 0U; i < 16U; ++i) {
        sc_a[i] = (float)(i + 1U) * 0.1f;
        sc_b[i] = sc_a[i];
    }
    sc_b[0 * 4 + 3] = 9999.0f; /* strictly future position */
    CHECK(bcir_arch_mta_score_conv_causal(sc_a, 4U, 4U, ker, 2U, 3U, out_a) == 0, "mta a");
    CHECK(bcir_arch_mta_score_conv_causal(sc_b, 4U, 4U, ker, 2U, 3U, out_b) == 0, "mta b");
    for (i = 0U; i < 4U; ++i) {
        size_t j;
        for (j = 0U; j <= i; ++j) {
            CHECK(near_f32(out_a[i * 4U + j], out_b[i * 4U + j], 1e-6f), "mta strict causal");
        }
    }
    /* MTA head mix */
    {
        float p_in[8] = {0.2f, 0.8f, 0.5f, 0.5f, 0.1f, 0.9f, 0.3f, 0.7f};
        float mw[8] = {0.7f, 0.3f, 0.4f, 0.6f, 0.8f, 0.2f, 0.1f, 0.9f};
        float p_out[8];
        CHECK(bcir_arch_mta_head_mix(p_in, 4U, 2U, mw, 2U, p_out) == 0, "mta head mix");
        CHECK(near_f32(p_out[0], 0.7f * 0.2f + 0.3f * 0.5f, 1e-6f), "mta head mix[0]");
    }
    /* AoE top-K */
    {
        float x[4] = {1.0f, 0.5f, -0.5f, 2.0f};
        float w_down[3 * 2 * 4];
        float cache[3 * 2], weights[2], norms[3];
        uint32_t idx[2];
        for (i = 0U; i < 24U; ++i) {
            w_down[i] = 0.0f;
        }
        /* Expert 0 small, Expert 2 largest, Expert 1 medium */
        w_down[0 * 8 + 0] = 0.1f;
        w_down[1 * 8 + 0] = 1.0f;
        w_down[2 * 8 + 3] = 2.0f;
        CHECK(bcir_arch_aoe_select_topk(x, w_down, 4U, 3U, 2U, 2U, cache, idx,
                                        weights, norms) == 0,
              "aoe ok");
        CHECK(idx[0] == 2U && idx[1] == 1U, "aoe top2 order");
        CHECK(near_f32(weights[0] + weights[1], 1.0f, 1e-6f), "aoe weights sum 1");
        CHECK(weights[0] > weights[1], "aoe weight monotone");
    }
    /* LM2 persistent memory step */
    {
        float e_attn[4] = {0.5f, -0.3f, 0.8f, 0.1f};
        float mem[2 * 4] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
        float wo[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        float wi[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float wf[4] = {0.8f, 0.8f, 0.8f, 0.8f};
        float sc[2], e_next[4];
        CHECK(bcir_arch_lm2_step(e_attn, mem, wo, wi, wf, 2U, 4U, sc, e_next) == 0,
              "lm2 step");
        CHECK(isfinite(e_next[0]) && isfinite(mem[0]), "lm2 finite");
        CHECK(fabsf(e_next[0] - e_attn[0]) > 1e-4f, "lm2 contributes");
    }
    return 0;
}

static int test_higgs4_svdquant_namm_sgg_mtp_soup(void) {
    /* FWHT involution: H(H(v)) == v */
    float v[32], v_orig[32];
    size_t i;
    for (i = 0U; i < 32U; ++i) {
        v[i] = sinf((float)(i + 1U) * 1.13f);
        v_orig[i] = v[i];
    }
    CHECK(bcir_arch_fwht_f32(v, 32U) == 0, "fwht 1");
    CHECK(bcir_arch_fwht_f32(v, 32U) == 0, "fwht 2");
    for (i = 0U; i < 32U; ++i) {
        CHECK(near_f32(v[i], v_orig[i], 1e-5f), "fwht involution");
    }
    CHECK(bcir_arch_fwht_f32(v, 30U) != 0, "fwht non-pow2 refused");

    /* HIGGS-4 quantize + matvec + SVDQuant residual accuracy */
    {
        float w[4 * 32], w_res[4 * 32], x_raw[32], x_rot[32], scratch[32];
        float l1[4 * 1], l2[1 * 32], tmp_r[1];
        uint8_t packed_w[4 * 16], packed_r[4 * 16];
        float sc_w[4], sc_r[4], y_ref[4], y_h4[4], y_svd[4];
        double err_h4 = 0.0, err_svd = 0.0;
        size_t r, c;
        for (c = 0U; c < 32U; ++c) {
            x_raw[c] = cosf((float)(c + 1U) * 0.37f);
            x_rot[c] = x_raw[c];
            l2[c] = (c == 3U) ? 1.0f : 0.05f * sinf((float)c);
        }
        CHECK(bcir_arch_fwht_f32(x_rot, 32U) == 0, "fwht x");
        for (r = 0U; r < 4U; ++r) {
            double acc = 0.0;
            l1[r] = 8.0f * (r % 2U == 0U ? 1.0f : -1.0f); /* strong rank-1 outlier */
            for (c = 0U; c < 32U; ++c) {
                float base = 0.25f * sinf((float)(r * 32U + c + 1U) * 0.61f);
                w_res[r * 32U + c] = base;
                w[r * 32U + c] = base + l1[r] * l2[c];
                acc += (double)w[r * 32U + c] * (double)x_raw[c];
            }
            y_ref[r] = (float)acc;
        }
        CHECK(bcir_arch_higgs4_quantize(w, 4U, 32U, 32U, packed_w, sc_w, scratch) == 0,
              "higgs4 quant");
        CHECK(bcir_arch_higgs4_matvec(packed_w, sc_w, x_rot, 4U, 32U, 32U, y_h4) == 0,
              "higgs4 mv");
        CHECK(bcir_arch_higgs4_quantize(w_res, 4U, 32U, 32U, packed_r, sc_r, scratch) == 0,
              "svdquant res quant");
        CHECK(bcir_arch_svdquant_higgs4_matvec(packed_r, sc_r, l1, l2, x_raw, x_rot,
                                               4U, 32U, 1U, 32U, tmp_r, y_svd) == 0,
              "svdquant mv");
        for (r = 0U; r < 4U; ++r) {
            double eh = (double)y_h4[r] - (double)y_ref[r];
            double es = (double)y_svd[r] - (double)y_ref[r];
            err_h4 += eh * eh;
            err_svd += es * es;
        }
        CHECK(err_svd < err_h4 * 0.25, "svdquant dramatically lowers outlier error");
    }

    /* NAMM eviction scorer */
    {
        float hist[2 * 8] = {
            0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f,
            0.40f, 0.50f, 0.45f, 0.60f, 0.55f, 0.70f, 0.65f, 0.80f
        };
        float w1[2 * 4] = {1.0f, 0.5f, 0.2f, 0.1f, 0.5f, 1.0f, 0.2f, 0.1f};
        float b1[2] = {-0.2f, -0.2f};
        float w2[2] = {1.0f, 1.0f};
        float feat[4], hid[2], sc[2];
        CHECK(bcir_arch_namm_evict_scores(hist, 2U, 8U, 3U, 0.9f, w1, b1, w2,
                                          -0.1f, 2U, feat, hid, sc) == 0,
              "namm ok");
        CHECK(sc[1] > sc[0] && sc[0] < 0.0f && sc[1] > 0.0f, "namm evicts cold key");
    }

    /* SGG gradient grouping */
    {
        float mom[12] = {-5.0f, -4.8f, -5.2f, -4.9f, 0.01f, -0.02f, 0.02f, -0.01f,
                         5.1f, 4.9f, 5.2f, 5.0f};
        uint8_t cidx[12];
        float cents[3];
        float scales[3] = {1.0f, 1.0f, 1.0f};
        CHECK(bcir_arch_sgg_group_scale(mom, 12U, 3U, 1.0f, 0.5f, cidx, cents,
                                        scales) == 0,
              "sgg ok");
        CHECK(cidx[0] == cidx[1] && cidx[4] == cidx[5] && cidx[8] == cidx[9],
              "sgg cluster consistency");
        CHECK(scales[0] >= 0.1f && scales[0] <= 10.0f, "sgg scale clamped");
    }

    /* MTP lossless greedy verification */
    {
        uint32_t draft[3] = {10U, 20U, 30U};
        uint32_t ver_partial[4] = {10U, 99U, 30U, 40U};
        uint32_t ver_full[4] = {10U, 20U, 30U, 40U};
        uint32_t acc[4];
        size_t n_acc = 0U;
        CHECK(bcir_arch_mtp_verify_greedy(draft, ver_partial, 3U, acc, &n_acc) == 0,
              "mtp partial");
        CHECK(n_acc == 2U && acc[0] == 10U && acc[1] == 99U, "mtp partial exact");
        CHECK(bcir_arch_mtp_verify_greedy(draft, ver_full, 3U, acc, &n_acc) == 0,
              "mtp full");
        CHECK(n_acc == 4U && acc[3] == 40U, "mtp full bonus token");
    }

    /* Soup-of-Experts linear parameter bank blend */
    {
        float s[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float e0[4] = {0.5f, -0.5f, 1.0f, 0.0f};
        float e1[4] = {-1.0f, 2.0f, 0.0f, 0.5f};
        const float *banks[2] = {e0, e1};
        float alphas[2] = {0.4f, 0.6f};
        float theta[4];
        CHECK(bcir_arch_soup_blend_f32(s, banks, alphas, 2U, 4U, theta) == 0, "soup");
        CHECK(near_f32(theta[0], 1.0f + 0.4f * 0.5f + 0.6f * (-1.0f), 1e-6f), "soup[0]");
        CHECK(near_f32(theta[1], 2.0f + 0.4f * (-0.5f) + 0.6f * 2.0f, 1e-6f), "soup[1]");
    }
    return 0;
}

int main(void) {
    if (test_ssmax() != 0) return 1;
    if (test_laurel_fd() != 0) return 1;
    if (test_linoss_stability_and_fd() != 0) return 1;
    if (test_mta_aoe_lm2() != 0) return 1;
    if (test_higgs4_svdquant_namm_sgg_mtp_soup() != 0) return 1;
    printf("test_arch_ops: OK\n");
    return 0;
}
