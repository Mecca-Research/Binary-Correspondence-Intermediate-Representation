/*===- test_asm_avx2.c - Contract & Bit-Exact Verification for bcir_asm_avx2 -===
 * Verifies:
 *   1. 0-ULP bit-exact parity of bcir_asm_avx2_mm_kblock_pool vs bcir_tensor_mm_kblock_pool
 *      across NN/NT/TN/TT, ragged edges, multi-KBLOCK depths (k=513, 901), alpha/beta, 1T==2T.
 *   2. 0-ULP bit-exact parity of bcir_asm_avx2_mm_fused_pool vs bcir_tensor_mm_fused_pool
 *      across NN/NT/TN/TT, ragged edges, multi-KC depths, alpha/beta, 1T==2T.
 *   3. 0-ULP bit-exact parity of AVX2 v2 SiLU, SwiGLU fwd/bwd, and fused SwiGLU dual-proj.
 *   4. End-to-end 0-ULP bit-exact parity of bcir_decoder_train using bcir_asm_avx2_provider_kblock.
 *   5. Accuracy & zero-underflow tests for RMSNorm, F16C block-scaled AdamW, and F16C GEMV.
 *===------------------------------------------------------------------------===*/
#include "bcir_asm_avx2.h"
#include "bcir_decoder_train.h"
#include "bcir_tensor.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static void fill_rand(float *buf, size_t n, uint32_t *seed, float scale) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        int32_t r = (int32_t)(xorshift32(seed) & 0xFFFFu) - 32768;
        buf[i] = ((float)r / 32768.0f) * scale;
    }
}

static int assert_bit_exact(const char *tag, const float *got, const float *ref, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        uint32_t bg = 0u, br = 0u;
        memcpy(&bg, &got[i], 4u);
        memcpy(&br, &ref[i], 4u);
        if (bg != br) {
            /* Allow +0.0 vs -0.0 only if both are signed zero? No: hold strict bit equality! */
            fprintf(stderr, "FAIL %s at [%zu]: got=%g (0x%08x) ref=%g (0x%08x)\n",
                    tag, i, (double)got[i], bg, (double)ref[i], br);
            return 0;
        }
    }
    return 1;
}

static int test_gemm_parity(bcir_tensor_pool *pool2) {
    struct { size_t m, n, k; } shapes[] = {
        {13u, 19u, 71u},
        {48u, 64u, 128u},
        {55u, 33u, 513u},
        {97u, 113u, 901u}
    };
    float alphas[] = {1.0f, 0.375f};
    float betas[] = {0.0f, 1.0f, -0.5f};
    uint32_t seed = 0x13572468u;
    size_t si;
    for (si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        size_t m = shapes[si].m;
        size_t n = shapes[si].n;
        size_t k = shapes[si].k;
        float *A = (float *)malloc(m * k * sizeof(float));
        float *B = (float *)malloc(k * n * sizeof(float));
        float *C_init = (float *)malloc(m * n * sizeof(float));
        float *C_ref = (float *)malloc(m * n * sizeof(float));
        float *C_asm1 = (float *)malloc(m * n * sizeof(float));
        float *C_asm2 = (float *)malloc(m * n * sizeof(float));
        if (!A || !B || !C_init || !C_ref || !C_asm1 || !C_asm2) return 0;

        fill_rand(A, m * k, &seed, 1.0f);
        fill_rand(B, k * n, &seed, 1.0f);
        fill_rand(C_init, m * n, &seed, 0.5f);

        int ta, tb;
        for (ta = 0; ta <= 1; ++ta) {
            for (tb = 0; tb <= 1; ++tb) {
                size_t ai = (si + (size_t)ta) % 2u;
                size_t bi = (si + (size_t)tb) % 3u;
                float alpha = alphas[ai];
                float beta = betas[bi];

                /* KBLOCK v3 parity */
                memcpy(C_ref, C_init, m * n * sizeof(float));
                memcpy(C_asm1, C_init, m * n * sizeof(float));
                memcpy(C_asm2, C_init, m * n * sizeof(float));
                bcir_tensor_mm_kblock_pool(NULL, ta, tb, m, n, k, alpha, A, B, beta, C_ref);
                bcir_asm_avx2_mm_kblock_pool(NULL, ta, tb, m, n, k, alpha, A, B, beta, C_asm1);
                bcir_asm_avx2_mm_kblock_pool(pool2, ta, tb, m, n, k, alpha, A, B, beta, C_asm2);
                if (!assert_bit_exact("kblock_1T", C_asm1, C_ref, m * n) ||
                    !assert_bit_exact("kblock_2T", C_asm2, C_ref, m * n)) {
                    free(A); free(B); free(C_init); free(C_ref); free(C_asm1); free(C_asm2);
                    return 0;
                }

                /* FUSED v2 parity */
                memcpy(C_ref, C_init, m * n * sizeof(float));
                memcpy(C_asm1, C_init, m * n * sizeof(float));
                memcpy(C_asm2, C_init, m * n * sizeof(float));
                bcir_tensor_mm_fused_pool(NULL, ta, tb, m, n, k, alpha, A, B, beta, C_ref);
                bcir_asm_avx2_mm_fused_pool(NULL, ta, tb, m, n, k, alpha, A, B, beta, C_asm1);
                bcir_asm_avx2_mm_fused_pool(pool2, ta, tb, m, n, k, alpha, A, B, beta, C_asm2);
                if (!assert_bit_exact("fused_1T", C_asm1, C_ref, m * n) ||
                    !assert_bit_exact("fused_2T", C_asm2, C_ref, m * n)) {
                    free(A); free(B); free(C_init); free(C_ref); free(C_asm1); free(C_asm2);
                    return 0;
                }
            }
        }
        free(A); free(B); free(C_init); free(C_ref); free(C_asm1); free(C_asm2);
    }
    return 1;
}

static int test_swiglu_and_fused_proj(bcir_tensor_pool *pool2) {
    size_t n = 4113u;
    float *g = (float *)malloc(n * sizeof(float));
    float *u = (float *)malloc(n * sizeof(float));
    float *dy = (float *)malloc(n * sizeof(float));
    float *y_ref = (float *)malloc(n * sizeof(float));
    float *y_asm = (float *)malloc(n * sizeof(float));
    float *dg_ref = (float *)malloc(n * sizeof(float));
    float *du_ref = (float *)malloc(n * sizeof(float));
    float *dg_asm = (float *)malloc(n * sizeof(float));
    float *du_asm = (float *)malloc(n * sizeof(float));
    if (!g || !u || !dy || !y_ref || !y_asm || !dg_ref || !du_ref || !dg_asm || !du_asm) return 0;

    uint32_t seed = 0x24681357u;
    fill_rand(g, n, &seed, 12.0f);
    fill_rand(u, n, &seed, 2.0f);
    fill_rand(dy, n, &seed, 1.5f);
    /* Inject boundary cases */
    g[0] = 0.0f; g[1] = -0.0f; g[2] = 95.0f; g[3] = -110.0f; g[4] = 88.7f; g[5] = -103.5f;

    bcir_tensor_silu_v2_pool(NULL, n, g, y_ref);
    bcir_asm_avx2_silu_v2_pool(pool2, n, g, y_asm);
    if (!assert_bit_exact("silu_v2", y_asm, y_ref, n)) return 0;

    bcir_tensor_silu_mul_v2_pool(NULL, n, g, u, y_ref);
    bcir_asm_avx2_swiglu_fwd_pool(pool2, n, g, u, y_asm);
    if (!assert_bit_exact("swiglu_fwd", y_asm, y_ref, n)) return 0;

    bcir_tensor_swiglu_backward_v2_pool(NULL, n, g, u, dy, dg_ref, du_ref);
    bcir_asm_avx2_swiglu_bwd_pool(pool2, n, g, u, dy, dg_asm, du_asm);
    if (!assert_bit_exact("swiglu_bwd_dg", dg_asm, dg_ref, n) ||
        !assert_bit_exact("swiglu_bwd_du", du_asm, du_ref, n)) return 0;

    free(g); free(u); free(dy); free(y_ref); free(y_asm);
    free(dg_ref); free(du_ref); free(dg_asm); free(du_asm);

    /* Fused dual-projection SwiGLU forward */
    size_t rows = 53u, d = 500u, ff = 71u;
    float *X = (float *)malloc(rows * d * sizeof(float));
    float *Wg = (float *)malloc(ff * d * sizeof(float));
    float *Wu = (float *)malloc(ff * d * sizeof(float));
    float *gr = (float *)malloc(rows * ff * sizeof(float));
    float *ur = (float *)malloc(rows * ff * sizeof(float));
    float *hr = (float *)malloc(rows * ff * sizeof(float));
    float *ga = (float *)malloc(rows * ff * sizeof(float));
    float *ua = (float *)malloc(rows * ff * sizeof(float));
    float *ha = (float *)malloc(rows * ff * sizeof(float));
    fill_rand(X, rows * d, &seed, 0.5f);
    fill_rand(Wg, ff * d, &seed, 0.2f);
    fill_rand(Wu, ff * d, &seed, 0.2f);

    bcir_tensor_mm_kblock_pool(NULL, 0, 1, rows, ff, d, 1.0f, X, Wg, 0.0f, gr);
    bcir_tensor_mm_kblock_pool(NULL, 0, 1, rows, ff, d, 1.0f, X, Wu, 0.0f, ur);
    bcir_tensor_silu_mul_v2_pool(NULL, rows * ff, gr, ur, hr);
    bcir_asm_avx2_fused_swiglu_proj_fwd_pool(pool2, rows, d, ff, X, Wg, Wu, ga, ua, ha);
    int ok = assert_bit_exact("fused_proj_gate", ga, gr, rows * ff) &&
             assert_bit_exact("fused_proj_up", ua, ur, rows * ff) &&
             assert_bit_exact("fused_proj_hid", ha, hr, rows * ff);
    free(X); free(Wg); free(Wu); free(gr); free(ur); free(hr); free(ga); free(ua); free(ha);
    return ok;
}

static int test_decoder_train_end_to_end_parity(bcir_tensor_pool *pool2) {
    bcir_decoder_spec sp = { 128u, 64u, 4u, 2u, 2u, 192u, 2u, 32u, 0u, 10000.0, 1e-5 };
    bcir_decoder_plan pl;
    if (bcir_decoder_make_plan(&sp, &pl) != BCIR_DT_OK) return 0;
    uint32_t contract = BCIR_DT_CONTRACT_KBLOCK | BCIR_DT_CONTRACT_EXP |
                        BCIR_DT_CONTRACT_REDUCE | BCIR_DT_CONTRACT_ATTN;
    size_t ws_bytes = bcir_decoder_workspace_need(&pl, contract, 2u);

    bcir_decoder_state s_ref, s_asm;
    memset(&s_ref, 0, sizeof(s_ref));
    memset(&s_asm, 0, sizeof(s_asm));
    s_ref.plan = pl; s_asm.plan = pl;
    s_ref.weight_capacity = s_asm.weight_capacity = pl.parameters;
    s_ref.gradient_capacity = s_asm.gradient_capacity = pl.parameters;
    s_ref.moment1_capacity = s_asm.moment1_capacity = pl.parameters;
    s_ref.moment2_capacity = s_asm.moment2_capacity = pl.parameters;
    s_ref.activation_capacity = s_asm.activation_capacity = pl.activations;
    s_ref.scratch_capacity = s_asm.scratch_capacity = pl.scratch;

    s_ref.weights = (float *)calloc(pl.parameters, sizeof(float));
    s_ref.gradients = (float *)calloc(pl.parameters, sizeof(float));
    s_ref.moment1 = (float *)calloc(pl.parameters, sizeof(float));
    s_ref.moment2 = (float *)calloc(pl.parameters, sizeof(float));
    s_ref.activations = (float *)calloc(pl.activations, sizeof(float));
    s_ref.scratch = (float *)calloc(pl.scratch, sizeof(float));
    s_ref.pool = pool2;
    s_ref.contract = contract;
    s_ref.beta1_power = 1.0; s_ref.beta2_power = 1.0;
    s_ref.workspace_bytes = ws_bytes;
    s_ref.workspace = ws_bytes ? calloc(1u, ws_bytes) : NULL;

    s_asm.weights = (float *)calloc(pl.parameters, sizeof(float));
    s_asm.gradients = (float *)calloc(pl.parameters, sizeof(float));
    s_asm.moment1 = (float *)calloc(pl.parameters, sizeof(float));
    s_asm.moment2 = (float *)calloc(pl.parameters, sizeof(float));
    s_asm.activations = (float *)calloc(pl.activations, sizeof(float));
    s_asm.scratch = (float *)calloc(pl.scratch, sizeof(float));
    s_asm.pool = pool2;
    s_asm.provider = bcir_asm_avx2_provider_kblock(pool2);
    s_asm.contract = contract;
    s_asm.beta1_power = 1.0; s_asm.beta2_power = 1.0;
    s_asm.workspace_bytes = ws_bytes;
    s_asm.workspace = ws_bytes ? calloc(1u, ws_bytes) : NULL;

    uint32_t seed = 0xCAFEBABEu;
    fill_rand(s_ref.weights, pl.parameters, &seed, 0.05f);
    memcpy(s_asm.weights, s_ref.weights, pl.parameters * sizeof(float));

    size_t ntok = 5u * (size_t)sp.batch * sp.time;
    uint32_t *toks = (uint32_t *)malloc(ntok * sizeof(uint32_t));
    uint32_t *tgts = (uint32_t *)malloc(ntok * sizeof(uint32_t));
    size_t i;
    for (i = 0u; i < ntok; ++i) {
        toks[i] = (uint32_t)((i * 7u + 3u) % sp.vocab);
        tgts[i] = (uint32_t)((i * 7u + 4u) % sp.vocab);
    }

    bcir_decoder_adamw opt = { 1e-3, 0.9, 0.95, 1e-8, 0.1, 1.0 };
    bcir_decoder_event ev_ref[5], ev_asm[5];
    size_t d_ref = 0u, d_asm = 0u;
    int rc1 = bcir_decoder_run(&s_ref, &opt, toks, tgts, ntok, NULL, 5u, ev_ref, 5u, &d_ref);
    int rc2 = bcir_decoder_run(&s_asm, &opt, toks, tgts, ntok, NULL, 5u, ev_asm, 5u, &d_asm);
    int ok = (rc1 == BCIR_DT_OK && rc2 == BCIR_DT_OK && d_ref == 5u && d_asm == 5u);
    if (!ok) {
        fprintf(stderr, "FAIL decoder_run rc1=%d rc2=%d d_ref=%zu d_asm=%zu\n",
                rc1, rc2, d_ref, d_asm);
    }
    if (ok) {
        for (i = 0u; i < 5u; ++i) {
            if (memcmp(&ev_ref[i].loss, &ev_asm[i].loss, sizeof(double)) != 0 ||
                memcmp(&ev_ref[i].grad_norm, &ev_asm[i].grad_norm, sizeof(double)) != 0) {
                fprintf(stderr, "FAIL decoder step %zu: loss %.17g vs %.17g\n",
                        i, ev_asm[i].loss, ev_ref[i].loss);
                ok = 0;
                break;
            }
        }
    }
    if (ok) {
        ok = assert_bit_exact("decoder_weights_5steps", s_asm.weights, s_ref.weights, pl.parameters);
    }

    free(toks); free(tgts);
    free(s_ref.weights); free(s_ref.gradients); free(s_ref.moment1); free(s_ref.moment2);
    free(s_ref.activations); free(s_ref.scratch); free(s_ref.workspace);
    free(s_asm.weights); free(s_asm.gradients); free(s_asm.moment1); free(s_asm.moment2);
    free(s_asm.activations); free(s_asm.scratch); free(s_asm.workspace);
    return ok;
}

static int test_rmsnorm_f16c_adamw_gemv(bcir_tensor_pool *pool2) {
    /* 1. RMSNorm forward & backward accuracy + FP64 large-activation (x=1e20f) check */
    size_t rows = 37u, width = 131u;
    float *x = (float *)malloc(rows * width * sizeof(float));
    float *g = (float *)malloc(width * sizeof(float));
    float *dy = (float *)malloc(rows * width * sizeof(float));
    float *y_ref = (float *)malloc(rows * width * sizeof(float));
    float *y_asm = (float *)malloc(rows * width * sizeof(float));
    float *dx_ref = (float *)calloc(rows * width, sizeof(float));
    float *dx_asm = (float *)calloc(rows * width, sizeof(float));
    float *dg_ref = (float *)calloc(width, sizeof(float));
    float *dg_asm = (float *)calloc(width, sizeof(float));
    float *inv_ref = (float *)calloc(rows, sizeof(float));
    float *inv_asm = (float *)calloc(rows, sizeof(float));
    uint32_t seed = 0x55AA55AAu;
    fill_rand(x, rows * width, &seed, 3.0f);
    fill_rand(g, width, &seed, 1.0f);
    fill_rand(dy, rows * width, &seed, 2.0f);
    bcir_tensor_rms_pool(NULL, rows, width, 1e-5f, x, g, y_ref);
    bcir_asm_avx2_rmsnorm_fwd_pool(pool2, rows, width, 1e-5f, x, g, y_asm);
    size_t i;
    for (i = 0u; i < rows * width; ++i) {
        if (fabsf(y_asm[i] - y_ref[i]) > 1e-5f) {
            fprintf(stderr, "FAIL rmsnorm fwd at %zu: %g vs %g\n", i, (double)y_asm[i], (double)y_ref[i]);
            return 0;
        }
    }
    bcir_tensor_rms_backward_into_pool(NULL, rows, width, 1e-5f, x, g, dy, dx_ref, dg_ref, inv_ref, BCIR_TENSOR_RMSB_FIRST);
    bcir_asm_avx2_rmsnorm_bwd_pool(pool2, rows, width, 1e-5f, x, g, dy, dx_asm, dg_asm, inv_asm, BCIR_TENSOR_RMSB_FIRST);
    for (i = 0u; i < rows * width; ++i) {
        if (fabsf(dx_asm[i] - dx_ref[i]) > 2e-5f) {
            fprintf(stderr, "FAIL rmsnorm bwd dx at %zu: %g vs %g\n", i, (double)dx_asm[i], (double)dx_ref[i]);
            return 0;
        }
    }
    for (i = 0u; i < width; ++i) {
        if (fabsf(dg_asm[i] - dg_ref[i]) > 2e-4f) {
            fprintf(stderr, "FAIL rmsnorm bwd dg at %zu: %g vs %g\n", i, (double)dg_asm[i], (double)dg_ref[i]);
            return 0;
        }
    }
    /* Large-activation FP64 regression (x=1e20f -> x^2=1e40 overflows FP32):
     * forward must return ~1.0f and backward must preserve inv ~ 1e-20f and dg ~ 1.0f. */
    {
        float x_big[8], g_big[8], dy_big[8], y_big[8], dx_big[8], dg_big[8], inv_big[1];
        for (i = 0u; i < 8u; ++i) {
            x_big[i] = 1e20f;
            g_big[i] = 1.0f;
            dy_big[i] = 1.0f;
            dg_big[i] = 99.0f;
        }
        bcir_asm_avx2_rmsnorm_fwd_pool(pool2, 1u, 8u, 1e-5f, x_big, g_big, y_big);
        bcir_asm_avx2_rmsnorm_bwd_pool(pool2, 1u, 8u, 1e-5f, x_big, g_big, dy_big,
                                       dx_big, dg_big, inv_big, BCIR_TENSOR_RMSB_FIRST);
        if (!isfinite(inv_big[0]) || fabsf(inv_big[0] - 1e-20f) > 1e-24f) {
            fprintf(stderr, "FAIL rmsnorm bwd 1e20f inv=%g\n", (double)inv_big[0]);
            return 0;
        }
        for (i = 0u; i < 8u; ++i) {
            if (fabsf(y_big[i] - 1.0f) > 1e-5f || fabsf(dg_big[i] - 1.0f) > 1e-5f || !isfinite(dx_big[i])) {
                fprintf(stderr, "FAIL rmsnorm 1e20f lane %zu: y=%g dg=%g dx=%g\n",
                        i, (double)y_big[i], (double)dg_big[i], (double)dx_big[i]);
                return 0;
            }
        }
    }
    free(x); free(g); free(dy); free(y_ref); free(y_asm);
    free(dx_ref); free(dx_asm); free(dg_ref); free(dg_asm); free(inv_ref); free(inv_asm);

    /* 2. F16C block-scaled AdamW vs FP32 reference (including tiny 1e-5 & extreme 1e-18 gradients!) */
    size_t n = 1037u;
    size_t nb = bcir_asm_f16c_blocks(n);
    float *w_ref = (float *)malloc(n * sizeof(float));
    float *w_f16 = (float *)malloc(n * sizeof(float));
    float *grad = (float *)malloc(n * sizeof(float));
    float *m1_ref = (float *)calloc(n, sizeof(float));
    float *m2_ref = (float *)calloc(n, sizeof(float));
    uint16_t *m1_q = (uint16_t *)calloc(n, sizeof(uint16_t));
    uint16_t *m2_q = (uint16_t *)calloc(n, sizeof(uint16_t));
    float *m1_s = (float *)malloc(nb * sizeof(float));
    float *m2_s = (float *)malloc(nb * sizeof(float));
    fill_rand(w_ref, n, &seed, 0.5f);
    memcpy(w_f16, w_ref, n * sizeof(float));
    for (i = 0u; i < nb; ++i) { m1_s[i] = 1.0f; m2_s[i] = 1.0f; }

    float lr = 1e-3f, b1 = 0.9f, b2 = 0.95f, eps = 1e-8f, wd = 0.1f;
    float b1p = 1.0f, b2p = 1.0f;
    int step;
    for (step = 0; step < 10; ++step) {
        /* Use tiny 1e-5 gradients so g^2 ~ 1e-10 (tests zero FP16 underflow!) */
        fill_rand(grad, n, &seed, 1e-5f);
        b1p *= b1; b2p *= b2;
        float ibc1 = 1.0f / (1.0f - b1p);
        float ibc2 = 1.0f / (1.0f - b2p);
        for (i = 0u; i < n; ++i) {
            m1_ref[i] = b1 * m1_ref[i] + (1.0f - b1) * grad[i];
            m2_ref[i] = b2 * m2_ref[i] + (1.0f - b2) * grad[i] * grad[i];
            w_ref[i] = w_ref[i] * (1.0f - lr * wd) - lr * ((m1_ref[i] * ibc1) / (sqrtf(m2_ref[i] * ibc2) + eps));
        }
        bcir_asm_avx2_f16c_adamw_pool(pool2, n, w_f16, grad, m1_q, m1_s, m2_q, m2_s,
                                      lr, b1, b2, ibc1, ibc2, eps, wd, 1.0f);
    }
    float max_diff = 0.0f;
    for (i = 0u; i < n; ++i) {
        float d = fabsf(w_f16[i] - w_ref[i]);
        if (d > max_diff) max_diff = d;
    }
    if (max_diff > 5e-5f || !isfinite(max_diff)) {
        fprintf(stderr, "FAIL f16c_adamw max_diff=%g\n", (double)max_diff);
        return 0;
    }
    /* Extreme subnormal-moment regression (grad = 1e-18f -> m2 ~ 5e-38f, 10 steps):
     * must stay strictly finite with zero inf/NaN quantization overflow. */
    {
        float w_tiny[64], g_tiny[64], s1_t[1] = {1.0f}, s2_t[1] = {1.0f};
        uint16_t q1_t[64], q2_t[64];
        memset(q1_t, 0, sizeof(q1_t));
        memset(q2_t, 0, sizeof(q2_t));
        for (i = 0u; i < 64u; ++i) { w_tiny[i] = 0.25f; g_tiny[i] = 1e-18f; }
        float bp1 = 1.0f, bp2 = 1.0f;
        for (step = 0; step < 10; ++step) {
            bp1 *= b1; bp2 *= b2;
            bcir_asm_avx2_f16c_adamw_pool(pool2, 64u, w_tiny, g_tiny, q1_t, s1_t, q2_t, s2_t,
                                          lr, b1, b2, 1.0f / (1.0f - bp1), 1.0f / (1.0f - bp2), eps, wd, 1.0f);
        }
        for (i = 0u; i < 64u; ++i) {
            if (!isfinite(w_tiny[i]) || (q2_t[i] & 0x7C00u) == 0x7C00u) {
                fprintf(stderr, "FAIL f16c_adamw tiny grad [%zu]: w=%g q2=0x%04x s2=%g\n",
                        i, (double)w_tiny[i], q2_t[i], (double)s2_t[0]);
                return 0;
            }
        }
    }
    free(w_ref); free(w_f16); free(grad); free(m1_ref); free(m2_ref);
    free(m1_q); free(m2_q); free(m1_s); free(m2_s);

    /* 3. Matched-precision FP32 ASM GEMV & F16C B=1 Decode GEMV accuracy & 1T==2T determinism */
    size_t out_r = 259u, in_c = 141u;
    float *W = (float *)malloc(out_r * in_c * sizeof(float));
    uint16_t *W16 = (uint16_t *)malloc(out_r * in_c * sizeof(uint16_t));
    float *vx = (float *)malloc(in_c * sizeof(float));
    float *vy_f32_1 = (float *)malloc(out_r * sizeof(float));
    float *vy_f32_2 = (float *)malloc(out_r * sizeof(float));
    float *vy1 = (float *)malloc(out_r * sizeof(float));
    float *vy2 = (float *)malloc(out_r * sizeof(float));
    fill_rand(W, out_r * in_c, &seed, 0.5f);
    fill_rand(vx, in_c, &seed, 1.0f);
    bcir_asm_avx2_fp32_gemv_pool(NULL, out_r, in_c, W, vx, vy_f32_1);
    bcir_asm_avx2_fp32_gemv_pool(pool2, out_r, in_c, W, vx, vy_f32_2);
    if (!assert_bit_exact("fp32_gemv_1T_vs_2T", vy_f32_2, vy_f32_1, out_r)) return 0;

    bcir_asm_avx2_f16c_pack_fp16(out_r * in_c, W, W16);
    bcir_asm_avx2_f16c_gemv_pool(NULL, out_r, in_c, W16, vx, vy1);
    bcir_asm_avx2_f16c_gemv_pool(pool2, out_r, in_c, W16, vx, vy2);
    if (!assert_bit_exact("f16c_gemv_1T_vs_2T", vy2, vy1, out_r)) return 0;

    double err2 = 0.0, err2_f32 = 0.0, ref2 = 0.0;
    size_t r, c;
    for (r = 0u; r < out_r; ++r) {
        double acc = 0.0;
        for (c = 0u; c < in_c; ++c) acc += (double)W[r * in_c + c] * (double)vx[c];
        double diff = (double)vy1[r] - acc;
        double diff32 = (double)vy_f32_1[r] - acc;
        err2 += diff * diff;
        err2_f32 += diff32 * diff32;
        ref2 += acc * acc;
    }
    if (sqrt(err2_f32 / (ref2 + 1e-30)) > 1e-5) {
        fprintf(stderr, "FAIL fp32_gemv rel_err=%g\n", sqrt(err2_f32 / (ref2 + 1e-30)));
        return 0;
    }
    if (sqrt(err2 / (ref2 + 1e-30)) > 2e-3) {
        fprintf(stderr, "FAIL f16c_gemv rel_err=%g\n", sqrt(err2 / (ref2 + 1e-30)));
        return 0;
    }
    free(W); free(W16); free(vx); free(vy_f32_1); free(vy_f32_2); free(vy1); free(vy2);

    /* 4. Shape-topology no-regret selector (ASM-1) policy & 0-ULP parity */
    bcir_asm_shape_desc s_nn_small = { 0, 0, 512u, 512u, 512u, 2u };
    bcir_asm_shape_desc s_tiny = { 1, 0, 1u, 256u, 256u, 2u };
    bcir_asm_shape_desc s_tn_big = { 1, 0, 1024u, 1024u, 1024u, 2u };
    if (bcir_asm_avx2_select_kblock(&s_nn_small) != BCIR_ASM_DISPATCH_C_KBLOCK ||
        bcir_asm_avx2_select_kblock(&s_tiny) != BCIR_ASM_DISPATCH_C_KBLOCK) {
        fprintf(stderr, "FAIL select_kblock fallback policy\n");
        return 0;
    }
    if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0 &&
        bcir_asm_avx2_select_kblock(&s_tn_big) != BCIR_ASM_DISPATCH_ASM_KBLOCK) {
        fprintf(stderr, "FAIL select_kblock TN policy\n");
        return 0;
    }
    {
        size_t sm = 64u, sn = 64u, sk = 64u;
        float *sa = (float *)malloc(sm * sk * sizeof(float));
        float *sb = (float *)malloc(sk * sn * sizeof(float));
        float *sc_ref = (float *)calloc(sm * sn, sizeof(float));
        float *sc_sel = (float *)calloc(sm * sn, sizeof(float));
        fill_rand(sa, sm * sk, &seed, 0.5f);
        fill_rand(sb, sk * sn, &seed, 0.5f);
        bcir_tensor_mm_kblock_pool(NULL, 0, 0, sm, sn, sk, 1.0f, sa, sb, 0.0f, sc_ref);
        bcir_asm_avx2_mm_select_pool(pool2, 0, 0, sm, sn, sk, 1.0f, sa, sb, 0.0f, sc_sel);
        int ok_sel = assert_bit_exact("select_nn_small", sc_sel, sc_ref, sm * sn);
        bcir_tensor_mm_kblock_pool(NULL, 1, 0, sm, sn, sk, 1.0f, sa, sb, 0.0f, sc_ref);
        bcir_asm_avx2_mm_select_pool(pool2, 1, 0, sm, sn, sk, 1.0f, sa, sb, 0.0f, sc_sel);
        ok_sel = ok_sel && assert_bit_exact("select_tn", sc_sel, sc_ref, sm * sn);
        bcir_tensor_provider pa = bcir_asm_avx2_provider_auto(pool2);
        ok_sel = ok_sel && (pa.mm == bcir_asm_avx2_mm_select_cb);
        free(sa); free(sb); free(sc_ref); free(sc_sel);
        if (!ok_sel) return 0;
    }
    return 1;
}

static int test_kv_codesign_and_registry(bcir_tensor_pool *pool2) {
    uint32_t seed = 0x20261225u;
    size_t i;

    /* 1. Normative Haswell-EP macro-assembly kernel registry IDs (0..12) */
    for (i = 0u; i < (size_t)BCIR_ASM_KERN_COUNT; ++i) {
        const bcir_asm_kernel_desc *d = bcir_asm_avx2_kernel_desc((bcir_asm_kernel_id)i);
        if (!d || (size_t)d->id != i || !d->name || !d->contract ||
            d->ymm_live > 16u || d->l1d_bytes > 32768u) {
            fprintf(stderr, "FAIL kernel_desc invalid at id=%zu\n", i);
            return 0;
        }
    }
    if (bcir_asm_avx2_kernel_desc(BCIR_ASM_KERN_COUNT) != NULL ||
        bcir_asm_avx2_kernel_desc((bcir_asm_kernel_id)-1) != NULL) {
        fprintf(stderr, "FAIL kernel_desc OOB did not return NULL\n");
        return 0;
    }

    /* 2. KERN_8: Head-Major Group-Shared F16C GQA Decode parity & 1T==2T */
    {
        size_t H = 8u, HKV = 2u, dh = 64u, T = 97u, Tmax = 128u;
        float scale = 1.0f / sqrtf((float)dh);
        float *q = (float *)malloc(H * dh * sizeof(float));
        float *k = (float *)malloc(HKV * Tmax * dh * sizeof(float));
        float *v = (float *)malloc(HKV * Tmax * dh * sizeof(float));
        uint16_t *k16 = (uint16_t *)malloc(HKV * Tmax * dh * sizeof(uint16_t));
        uint16_t *v16 = (uint16_t *)malloc(HKV * Tmax * dh * sizeof(uint16_t));
        float *o1 = (float *)malloc(H * dh * sizeof(float));
        float *o2 = (float *)malloc(H * dh * sizeof(float));
        fill_rand(q, H * dh, &seed, 0.5f);
        fill_rand(k, HKV * Tmax * dh, &seed, 0.5f);
        fill_rand(v, HKV * Tmax * dh, &seed, 0.5f);
        bcir_asm_avx2_f16c_pack_fp16(HKV * Tmax * dh, k, k16);
        bcir_asm_avx2_f16c_pack_fp16(HKV * Tmax * dh, v, v16);

        bcir_asm_avx2_gqa_headmajor_f16c_decode_pool(NULL, H, HKV, dh, T, Tmax, scale, q, k16, v16, o1);
        bcir_asm_avx2_gqa_headmajor_f16c_decode_pool(pool2, H, HKV, dh, T, Tmax, scale, q, k16, v16, o2);
        if (!assert_bit_exact("gqa_hm_f16c_1T_vs_2T", o2, o1, H * dh)) return 0;

        /* FP64 exact reference */
        double err2 = 0.0, ref2 = 0.0;
        size_t h, t, c;
        for (h = 0u; h < H; ++h) {
            size_t g = h / (H / HKV);
            double scores[128], mx = -1e300, z = 0.0;
            for (t = 0u; t < T; ++t) {
                double dot = 0.0;
                for (c = 0u; c < dh; ++c) dot += (double)q[h * dh + c] * (double)k[(g * Tmax + t) * dh + c];
                scores[t] = dot * (double)scale;
                if (scores[t] > mx) mx = scores[t];
            }
            for (t = 0u; t < T; ++t) { scores[t] = exp(scores[t] - mx); z += scores[t]; }
            for (c = 0u; c < dh; ++c) {
                double acc = 0.0;
                for (t = 0u; t < T; ++t) acc += (scores[t] / z) * (double)v[(g * Tmax + t) * dh + c];
                double df = (double)o1[h * dh + c] - acc;
                err2 += df * df;
                ref2 += acc * acc;
            }
        }
        if (sqrt(err2 / (ref2 + 1e-30)) > 2e-3) {
            fprintf(stderr, "FAIL gqa_hm_f16c rel_l2=%g\n", sqrt(err2 / (ref2 + 1e-30)));
            return 0;
        }
        free(q); free(k); free(v); free(k16); free(v16); free(o1); free(o2);
    }

    /* 3. KERN_9 & KERN_10: L1d-Pinned Absorbed MLA F16C & Q8 Affine-Fold parity + 1T==2T */
    {
        size_t H = 12u, dc = 128u, dr = 16u, T = 83u;
        float scale = 1.0f / sqrtf((float)(dc + dr));
        float *qa = (float *)malloc(H * dc * sizeof(float));
        float *qr = (float *)malloc(H * dr * sizeof(float));
        float *ck = (float *)malloc(T * (dc + dr) * sizeof(float));
        uint16_t *ck16 = (uint16_t *)malloc(T * (dc + dr) * sizeof(uint16_t));
        uint8_t *cu8 = (uint8_t *)malloc(T * dc);
        uint16_t *kr16 = (uint16_t *)malloc(T * dr * sizeof(uint16_t));
        float *cs = (float *)malloc(dc * sizeof(float));
        float *cz = (float *)malloc(dc * sizeof(float));
        float *o1 = (float *)malloc(H * dc * sizeof(float));
        float *o2 = (float *)malloc(H * dc * sizeof(float));
        float *q1 = (float *)malloc(H * dc * sizeof(float));
        float *q2 = (float *)malloc(H * dc * sizeof(float));
        fill_rand(qa, H * dc, &seed, 0.4f);
        fill_rand(qr, H * dr, &seed, 0.4f);
        fill_rand(ck, T * (dc + dr), &seed, 0.5f);
        bcir_asm_avx2_f16c_pack_fp16(T * (dc + dr), ck, ck16);

        /* Per-channel Q8 affine quantization of c[T][dc] */
        size_t t, c;
        for (c = 0u; c < dc; ++c) {
            float mn = ck[c], mx = ck[c];
            for (t = 1u; t < T; ++t) {
                float val = ck[t * (dc + dr) + c];
                if (val < mn) mn = val;
                if (val > mx) mx = val;
            }
            cs[c] = (mx - mn > 1e-8f) ? ((mx - mn) / 255.0f) : 1e-8f;
            cz[c] = mn;
            for (t = 0u; t < T; ++t) {
                float qf = (ck[t * (dc + dr) + c] - mn) / cs[c];
                int qi = (int)(qf + 0.5f);
                if (qi < 0) qi = 0;
                if (qi > 255) qi = 255;
                cu8[t * dc + c] = (uint8_t)qi;
            }
        }
        for (t = 0u; t < T; ++t) {
            bcir_asm_avx2_f16c_pack_fp16(dr, ck + t * (dc + dr) + dc, kr16 + t * dr);
        }

        bcir_asm_avx2_mla_l1pin_f16c_decode_pool(NULL,  H, dc, dr, T, scale, qa, qr, ck16, o1);
        bcir_asm_avx2_mla_l1pin_f16c_decode_pool(pool2, H, dc, dr, T, scale, qa, qr, ck16, o2);
        if (!assert_bit_exact("mla_l1pin_f16c_1T_vs_2T", o2, o1, H * dc)) return 0;

        bcir_asm_avx2_mla_l1pin_q8_decode_pool(NULL,  H, dc, dr, T, scale, qa, qr, cu8, cs, cz, kr16, q1);
        bcir_asm_avx2_mla_l1pin_q8_decode_pool(pool2, H, dc, dr, T, scale, qa, qr, cu8, cs, cz, kr16, q2);
        if (!assert_bit_exact("mla_l1pin_q8_1T_vs_2T", q2, q1, H * dc)) return 0;

        /* FP64 exact reference */
        double e_f16 = 0.0, e_q8 = 0.0, ref2 = 0.0;
        size_t h;
        for (h = 0u; h < H; ++h) {
            double scv[128], mx = -1e300, z = 0.0;
            for (t = 0u; t < T; ++t) {
                double dot = 0.0;
                for (c = 0u; c < dc; ++c) dot += (double)qa[h * dc + c] * (double)ck[t * (dc + dr) + c];
                for (c = 0u; c < dr; ++c) dot += (double)qr[h * dr + c] * (double)ck[t * (dc + dr) + dc + c];
                scv[t] = dot * (double)scale;
                if (scv[t] > mx) mx = scv[t];
            }
            for (t = 0u; t < T; ++t) { scv[t] = exp(scv[t] - mx); z += scv[t]; }
            for (c = 0u; c < dc; ++c) {
                double acc = 0.0;
                for (t = 0u; t < T; ++t) acc += (scv[t] / z) * (double)ck[t * (dc + dr) + c];
                double d1 = (double)o1[h * dc + c] - acc;
                double d2 = (double)q1[h * dc + c] - acc;
                e_f16 += d1 * d1;
                e_q8 += d2 * d2;
                ref2 += acc * acc;
            }
        }
        if (sqrt(e_f16 / (ref2 + 1e-30)) > 2e-3) {
            fprintf(stderr, "FAIL mla_l1pin_f16c rel_l2=%g\n", sqrt(e_f16 / (ref2 + 1e-30)));
            return 0;
        }
        if (sqrt(e_q8 / (ref2 + 1e-30)) > 2e-2) {
            fprintf(stderr, "FAIL mla_l1pin_q8 rel_l2=%g\n", sqrt(e_q8 / (ref2 + 1e-30)));
            return 0;
        }
        free(qa); free(qr); free(ck); free(ck16); free(cu8); free(kr16);
        free(cs); free(cz); free(o1); free(o2); free(q1); free(q2);
    }

    /* 4. KERN_11: K2.1 MPK Kalman-Slot Step FP64 parity */
    {
        size_t S = 32u, dh = 64u, step, j, c;
        float inv_s = 1.0f / sqrtf((float)dh);
        float *u = (float *)malloc(S * dh * sizeof(float));
        float *qv = (float *)malloc(dh * sizeof(float));
        float *kv = (float *)malloc(dh * sizeof(float));
        float *vv = (float *)malloc(dh * sizeof(float));
        float *M_asm = (float *)calloc(S * dh, sizeof(float));
        double *P_asm = (double *)malloc(S * sizeof(double));
        double *M_ref = (double *)calloc(S * dh, sizeof(double));
        double *P_ref = (double *)malloc(S * sizeof(double));
        float *y_asm = (float *)malloc(dh * sizeof(float));
        double *y_ref = (double *)malloc(dh * sizeof(double));
        fill_rand(u, S * dh, &seed, 0.3f);
        for (j = 0u; j < S; ++j) { P_asm[j] = 1.0; P_ref[j] = 1.0; }

        double err2 = 0.0, ref2 = 0.0;
        for (step = 0u; step < 8u; ++step) {
            fill_rand(qv, dh, &seed, 0.5f);
            fill_rand(kv, dh, &seed, 0.5f);
            fill_rand(vv, dh, &seed, 0.5f);
            bcir_asm_avx2_mpk_step_f32(S, dh, 0.018, 0.35, inv_s, qv, kv, vv, u, M_asm, P_asm, y_asm);

            double al[32], rw[32], mx = -1e300, rmx = -1e300, za = 0.0, zr = 0.0;
            for (j = 0u; j < S; ++j) {
                double dk = 0.0, dq = 0.0;
                for (c = 0u; c < dh; ++c) {
                    dk += (double)kv[c] * (double)u[j * dh + c];
                    dq += (double)qv[c] * (double)u[j * dh + c];
                }
                al[j] = dk * (double)inv_s;
                rw[j] = dq * (double)inv_s;
                if (al[j] > mx) mx = al[j];
                if (rw[j] > rmx) rmx = rw[j];
            }
            for (j = 0u; j < S; ++j) { al[j] = exp(al[j] - mx); za += al[j]; rw[j] = exp(rw[j] - rmx); zr += rw[j]; }
            for (c = 0u; c < dh; ++c) y_ref[c] = 0.0;
            for (j = 0u; j < S; ++j) {
                double pb = P_ref[j] + 0.018;
                double kj = ((al[j] / za) * pb) / ((al[j] / za) * pb + 0.35);
                P_ref[j] = (1.0 - kj) * pb;
                for (c = 0u; c < dh; ++c) {
                    M_ref[j * dh + c] += kj * ((double)vv[c] - M_ref[j * dh + c]);
                    y_ref[c] += (rw[j] / zr) * M_ref[j * dh + c];
                }
            }
            for (c = 0u; c < dh; ++c) {
                double df = (double)y_asm[c] - y_ref[c];
                err2 += df * df;
                ref2 += y_ref[c] * y_ref[c];
            }
        }
        if (sqrt(err2 / (ref2 + 1e-30)) > 2e-6) {
            fprintf(stderr, "FAIL mpk_step_f32 rel_l2=%g\n", sqrt(err2 / (ref2 + 1e-30)));
            return 0;
        }
        free(u); free(qv); free(kv); free(vv);
        free(M_asm); free(P_asm); free(M_ref); free(P_ref); free(y_asm); free(y_ref);
    }

    /* 5. KERN_12: HASHEVICT 64-bit POPCNT exact bit-for-bit test */
    {
        size_t N = 131u;
        uint64_t q_sig = 0xCAFEBABE12345678ULL;
        uint64_t *ks = (uint64_t *)malloc(N * sizeof(uint64_t));
        uint8_t *sc = (uint8_t *)malloc(N);
        uint64_t st = 0x9E3779B97F4A7C15ULL;
        for (i = 0u; i < N; ++i) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            ks[i] = st;
        }
        bcir_asm_avx2_hashevict_popcnt64(q_sig, ks, N, sc);
        for (i = 0u; i < N; ++i) {
            uint64_t x = q_sig ^ ks[i];
            unsigned cnt = 0u;
            while (x) { cnt += (unsigned)(x & 1ULL); x >>= 1; }
            if (sc[i] != (uint8_t)(64u - cnt)) {
                fprintf(stderr, "FAIL hashevict_popcnt64 [%zu]: got=%u want=%u\n", i, sc[i], 64u - cnt);
                return 0;
            }
        }
        free(ks); free(sc);
    }

    /* 6. Boundary & NULL-safety checks on KV kernels (must be safe no-ops) */
    bcir_asm_avx2_gqa_headmajor_f16c_decode_pool(NULL, 4u, 2u, 64u, 8u, 4u, 0.125f, NULL, NULL, NULL, NULL);
    bcir_asm_avx2_mla_l1pin_f16c_decode_pool(NULL, 4u, 64u, 16u, 8u, 0.125f, NULL, NULL, NULL, NULL);
    bcir_asm_avx2_mla_l1pin_q8_decode_pool(NULL, 4u, 64u, 16u, 8u, 0.125f, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
    /* Empty cache (n_slots == 0) with a nonzero zero-point must give zeros on
     * every path, not the per-channel offsets. */
    {
        float qa0[1] = {0.75f}, cs0[1] = {0.5f}, cz0[1] = {-2.0f};
        float out0[1] = {123.0f}, out1[1] = {123.0f};
        bcir_asm_avx2_mla_l1pin_q8_decode_pool(NULL, 1u, 1u, 0u, 0u, 0.125f, qa0, NULL, NULL, cs0, cz0, NULL, out0);
        bcir_asm_avx2_mla_l1pin_q8_decode_pool(pool2, 1u, 1u, 0u, 0u, 0.125f, qa0, NULL, NULL, cs0, cz0, NULL, out1);
        if (out0[0] != 0.0f || out1[0] != 0.0f) {
            fprintf(stderr, "FAIL mla_l1pin_q8 empty cache: got %g / %g want 0\n", (double)out0[0], (double)out1[0]);
            return 0;
        }
    }
    bcir_asm_avx2_mpk_step_f32(BCIR_ASM_MPK_MAX_SLOTS + 1u, 64u, 0.01, 0.3, 0.125f, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
    bcir_asm_avx2_hashevict_popcnt64(0ULL, NULL, 16u, NULL);
    return 1;
}

static int test_adv_mixer_loss_flash_q15(bcir_tensor_pool *pool2) {
    uint32_t seed = 0x20261227u;
    size_t i, j, t, b, h, c;

    /* 1. KERN_13: Single-pass AVX2+FMA CE loss & grad parity + 1T==2T */
    {
        size_t N = 37u, V = 263u;
        float *logits = (float *)malloc(N * V * sizeof(float));
        uint32_t *targets = (uint32_t *)malloc(N * sizeof(uint32_t));
        float *dl1 = (float *)malloc(N * V * sizeof(float));
        float *dl2 = (float *)malloc(N * V * sizeof(float));
        double *row_ws = (double *)malloc(N * sizeof(double));
        fill_rand(logits, N * V, &seed, 1.5f);
        for (i = 0u; i < N; ++i) {
            seed = seed * 1664525u + 1013904223u;
            targets[i] = (uint32_t)(seed % (uint32_t)V);
        }
        double loss1 = bcir_asm_avx2_ce_loss_pool(NULL, N, V, logits, targets, dl1, row_ws);
        double loss2 = bcir_asm_avx2_ce_loss_pool(pool2, N, V, logits, targets, dl2, row_ws);
        double loss_eval = bcir_asm_avx2_ce_loss_pool(pool2, N, V, logits, targets, NULL, row_ws);
        if (memcmp(&loss1, &loss2, sizeof(double)) != 0 ||
            !assert_bit_exact("ce_loss_1T_vs_2T", dl2, dl1, N * V)) {
            fprintf(stderr, "FAIL ce_loss 1T vs 2T mismatch: %.17g vs %.17g\n", loss1, loss2);
            return 0;
        }
        if (fabs(loss1 - loss_eval) > 1e-12) {
            fprintf(stderr, "FAIL ce_loss eval-only mismatch: %.17g vs %.17g\n", loss1, loss_eval);
            return 0;
        }
        /* Exact FP64 reference */
        double ref_loss = 0.0, g_err2 = 0.0, g_ref2 = 0.0;
        for (i = 0u; i < N; ++i) {
            const float *row = logits + i * V;
            double mx = (double)row[0];
            for (j = 1u; j < V; ++j) if ((double)row[j] > mx) mx = (double)row[j];
            double z = 0.0;
            for (j = 0u; j < V; ++j) z += exp((double)row[j] - mx);
            ref_loss += (mx + log(z) - (double)row[targets[i]]);
            for (j = 0u; j < V; ++j) {
                double p = exp((double)row[j] - mx) / z;
                double gr = (p - (j == (size_t)targets[i] ? 1.0 : 0.0)) / (double)N;
                double df = (double)dl1[i * V + j] - gr;
                g_err2 += df * df;
                g_ref2 += gr * gr;
            }
        }
        ref_loss /= (double)N;
        if (fabs(loss1 - ref_loss) / (fabs(ref_loss) + 1e-12) > 1e-6 ||
            sqrt(g_err2 / (g_ref2 + 1e-30)) > 1e-6) {
            fprintf(stderr, "FAIL ce_loss FP64 parity: loss=%.10g ref=%.10g grad_rel=%g\n",
                    loss1, ref_loss, sqrt(g_err2 / (g_ref2 + 1e-30)));
            return 0;
        }
        /* Masked/ignored target (0xFFFF) check: zeroed d_logits + n_valid normalization */
        targets[0] = 0xFFFFu;
        targets[5] = 0xFFFFu;
        for (i = 0u; i < N * V; ++i) dl1[i] = 99.0f;
        double mloss = bcir_asm_avx2_ce_loss_pool(pool2, N, V, logits, targets, dl1, row_ws);
        double mref = 0.0;
        size_t n_val = 0u;
        for (i = 0u; i < N; ++i) {
            if (targets[i] >= V) {
                for (j = 0u; j < V; ++j) {
                    if (dl1[i * V + j] != 0.0f) {
                        fprintf(stderr, "FAIL ce_loss masked row %zu not zeroed\n", i);
                        return 0;
                    }
                }
                continue;
            }
            n_val++;
            const float *row = logits + i * V;
            double mx = (double)row[0], z = 0.0;
            for (j = 1u; j < V; ++j) if ((double)row[j] > mx) mx = (double)row[j];
            for (j = 0u; j < V; ++j) z += exp((double)row[j] - mx);
            mref += mx + log(z) - (double)row[targets[i]];
        }
        mref /= (double)n_val;
        if (fabs(mloss - mref) / (fabs(mref) + 1e-12) > 1e-6) {
            fprintf(stderr, "FAIL ce_loss masked loss mismatch: %.10g vs %.10g\n", mloss, mref);
            return 0;
        }
        /* Large uniform logit offset regression: 8 identical 1e20f logits -> loss == log(8) */
        {
            float hi_logits[8];
            float hi_dlogits[8];
            uint32_t hi_tgt[1] = { 3u };
            double hi_ws[1];
            for (j = 0u; j < 8u; ++j) hi_logits[j] = 1e20f;
            double l_only = bcir_asm_avx2_ce_loss_pool(NULL, 1u, 8u, hi_logits, hi_tgt, NULL, hi_ws);
            double l_grad = bcir_asm_avx2_ce_loss_pool(pool2, 1u, 8u, hi_logits, hi_tgt, hi_dlogits, hi_ws);
            double expect = log(8.0);
            if (!isfinite(l_only) || !isfinite(l_grad) ||
                fabs(l_only - expect) > 1e-6 || fabs(l_grad - expect) > 1e-6) {
                fprintf(stderr, "FAIL ce_loss large-offset: only=%.10g grad=%.10g expect=%.10g\n",
                        l_only, l_grad, expect);
                return 0;
            }
            for (j = 0u; j < 8u; ++j) {
                double exp_g = (j == 3u) ? (0.125 - 1.0) : 0.125;
                if (!isfinite(hi_dlogits[j]) || fabs((double)hi_dlogits[j] - exp_g) > 1e-6) {
                    fprintf(stderr, "FAIL ce_loss large-offset grad[%zu]=%g expect=%g\n",
                            j, (double)hi_dlogits[j], exp_g);
                    return 0;
                }
            }
        }
        free(logits); free(targets); free(dl1); free(dl2); free(row_ws);
    }

    /* 2. KERN_14: Full-Markov MPK FP64 AVX2 fwd + chunked bwd parity, FD gradcheck & 1T==2T */
    {
        size_t B = 2u, T = 37u, H = 2u, S = 8u, dh = 12u;
        size_t BT = B * T, D = H * dh;
        size_t ws_n = bcir_asm_avx2_mpk_scan_ws_doubles(B, T, H, S, dh);
        double *ws = (double *)malloc(ws_n * sizeof(double));
        float *q = (float *)malloc(BT * D * sizeof(float));
        float *k = (float *)malloc(BT * D * sizeof(float));
        float *v = (float *)malloc(BT * D * sizeof(float));
        float *rpre = (float *)malloc(BT * H * sizeof(float));
        float *trans = (float *)malloc(H * S * S * sizeof(float));
        float *u = (float *)malloc(H * S * dh * sizeof(float));
        float *qn = (float *)malloc(H * sizeof(float));
        float *p0 = (float *)malloc(H * sizeof(float));
        float *br = (float *)malloc(H * sizeof(float));
        float *y1 = (float *)malloc(BT * D * sizeof(float));
        float *y2 = (float *)malloc(BT * D * sizeof(float));
        float *dy = (float *)malloc(BT * D * sizeof(float));
        float *dq1 = (float *)malloc(BT * D * sizeof(float));
        float *dk1 = (float *)malloc(BT * D * sizeof(float));
        float *dv1 = (float *)malloc(BT * D * sizeof(float));
        float *dr1 = (float *)malloc(BT * H * sizeof(float));
        float *dt1 = (float *)calloc(H * S * S, sizeof(float));
        float *du1 = (float *)calloc(H * S * dh, sizeof(float));
        float *dqn1 = (float *)calloc(H, sizeof(float));
        float *dp01 = (float *)calloc(H, sizeof(float));
        float *dbr1 = (float *)calloc(H, sizeof(float));
        float *dq2 = (float *)malloc(BT * D * sizeof(float));
        float *dk2 = (float *)malloc(BT * D * sizeof(float));
        float *dv2 = (float *)malloc(BT * D * sizeof(float));
        float *dr2 = (float *)malloc(BT * H * sizeof(float));
        float *dt2 = (float *)calloc(H * S * S, sizeof(float));
        float *du2 = (float *)calloc(H * S * dh, sizeof(float));
        float *dqn2 = (float *)calloc(H, sizeof(float));
        float *dp02 = (float *)calloc(H, sizeof(float));
        float *dbr2 = (float *)calloc(H, sizeof(float));

        fill_rand(q, BT * D, &seed, 0.4f);
        fill_rand(k, BT * D, &seed, 0.4f);
        fill_rand(v, BT * D, &seed, 0.4f);
        fill_rand(rpre, BT * H, &seed, 0.3f);
        fill_rand(trans, H * S * S, &seed, 0.3f);
        fill_rand(u, H * S * dh, &seed, 0.3f);
        fill_rand(qn, H, &seed, 0.3f);
        fill_rand(p0, H, &seed, 0.3f);
        fill_rand(br, H, &seed, 0.3f);
        fill_rand(dy, BT * D, &seed, 0.5f);

        bcir_asm_avx2_mpk_scan_fwd_pool(NULL, B, T, H, S, dh, q, k, v, rpre, trans, u, qn, p0, br, y1, ws);
        bcir_asm_avx2_mpk_scan_fwd_pool(pool2, B, T, H, S, dh, q, k, v, rpre, trans, u, qn, p0, br, y2, ws);
        if (!assert_bit_exact("mpk_scan_fwd_1T_vs_2T", y2, y1, BT * D)) return 0;

        bcir_asm_avx2_mpk_scan_bwd_pool(NULL, B, T, H, S, dh, q, k, v, rpre, trans, u, qn, p0, br, dy,
                                        dq1, dk1, dv1, dr1, dt1, du1, dqn1, dp01, dbr1, ws);
        bcir_asm_avx2_mpk_scan_bwd_pool(pool2, B, T, H, S, dh, q, k, v, rpre, trans, u, qn, p0, br, dy,
                                        dq2, dk2, dv2, dr2, dt2, du2, dqn2, dp02, dbr2, ws);
        if (!assert_bit_exact("mpk_dq_1T2T", dq2, dq1, BT * D) ||
            !assert_bit_exact("mpk_dk_1T2T", dk2, dk1, BT * D) ||
            !assert_bit_exact("mpk_dv_1T2T", dv2, dv1, BT * D) ||
            !assert_bit_exact("mpk_dr_1T2T", dr2, dr1, BT * H) ||
            !assert_bit_exact("mpk_dt_1T2T", dt2, dt1, H * S * S) ||
            !assert_bit_exact("mpk_du_1T2T", du2, du1, H * S * dh) ||
            !assert_bit_exact("mpk_dqn_1T2T", dqn2, dqn1, H) ||
            !assert_bit_exact("mpk_dp0_1T2T", dp02, dp01, H) ||
            !assert_bit_exact("mpk_dbr_1T2T", dbr2, dbr1, H)) return 0;

        /* Central finite-difference gradcheck across ALL 9 input/parameter tensors */
        float *y_p = (float *)malloc(BT * D * sizeof(float));
        float *y_m = (float *)malloc(BT * D * sizeof(float));
        struct { const char *name; float *param; const float *grad; size_t len; } checks[9] = {
            {"q", q, dq1, BT * D}, {"k", k, dk1, BT * D}, {"v", v, dv1, BT * D},
            {"rpre", rpre, dr1, BT * H}, {"trans", trans, dt1, H * S * S}, {"u", u, du1, H * S * dh},
            {"qn", qn, dqn1, H}, {"p0", p0, dp01, H}, {"br", br, dbr1, H}
        };
        for (i = 0u; i < 9u; ++i) {
            size_t n_probe = checks[i].len < 8u ? checks[i].len : 8u;
            double num_err2 = 0.0, num_ref2 = 0.0;
            for (j = 0u; j < n_probe; ++j) {
                size_t idx = (j * 131u + 7u) % checks[i].len;
                float orig = checks[i].param[idx];
                float eps = 1e-2f;
                float xp = orig + eps;
                float xm = orig - eps;
                double delta = (double)xp - (double)xm;
                checks[i].param[idx] = xp;
                bcir_asm_avx2_mpk_scan_fwd_pool(NULL, B, T, H, S, dh, q, k, v, rpre, trans, u, qn, p0, br, y_p, ws);
                checks[i].param[idx] = xm;
                bcir_asm_avx2_mpk_scan_fwd_pool(NULL, B, T, H, S, dh, q, k, v, rpre, trans, u, qn, p0, br, y_m, ws);
                checks[i].param[idx] = orig;
                double lp = 0.0, lm = 0.0;
                for (c = 0u; c < BT * D; ++c) {
                    lp += (double)y_p[c] * (double)dy[c];
                    lm += (double)y_m[c] * (double)dy[c];
                }
                double fd = (lp - lm) / delta;
                double an = (double)checks[i].grad[idx];
                double df = an - fd;
                num_err2 += df * df;
                num_ref2 += fd * fd;
            }
            double rel = sqrt(num_err2 / (num_ref2 + 1e-18));
            if (rel > 5e-3) {
                fprintf(stderr, "FAIL mpk_scan FD gradcheck[%s]: rel=%g\n", checks[i].name, rel);
                return 0;
            }
        }
        /* Extreme transition-prior vs key-projection divergence regression (log-domain stability) */
        {
            float ex_q[2] = { 0.0f, 0.0f };
            float ex_k[2] = { 500.0f, 360.0f };
            float ex_v[2] = { 1.0f, 0.7f };
            float ex_rpre[2] = { 0.0f, 0.0f };
            float ex_trans[4] = { 0.0f, -720.0f, 0.0f, -720.0f };
            float ex_u[2] = { -1.0f, 1.0f };
            float ex_qn[1] = { 0.0f }, ex_p0[1] = { 0.0f }, ex_br[1] = { 0.0f };
            float ex_y[2], ex_dy[2] = { 1.0f, 0.5f };
            float ex_dq[2], ex_dk[2], ex_dv[2], ex_dr[2];
            float ex_dt[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float ex_du[2] = { 0.0f, 0.0f };
            float ex_dqn[1] = { 0.0f }, ex_dp0[1] = { 0.0f }, ex_dbr[1] = { 0.0f };
            size_t ex_ws_n = bcir_asm_avx2_mpk_scan_ws_doubles(1u, 2u, 1u, 2u, 1u);
            double *ex_ws = (double *)malloc(ex_ws_n * sizeof(double));
            /* T=1 exact closed-form check: trans=[0,-720], u=[-1,1], k=500 -> alp=[exp(-280), 1] */
            bcir_asm_avx2_mpk_scan_fwd_pool(NULL, 1u, 1u, 1u, 2u, 1u,
                ex_q, ex_k, ex_v, ex_rpre, ex_trans, ex_u, ex_qn, ex_p0, ex_br, ex_y, NULL);
            double pb = 2.0 * log(2.0), r0 = log(2.0) + 1e-4;
            double expect_y0 = 0.5 * (pb / (pb + r0));
            if (!isfinite(ex_y[0]) || fabs((double)ex_y[0] - expect_y0) > 1e-5) {
                fprintf(stderr, "FAIL mpk_scan extreme prior T=1 fwd: got=%g expect=%g\n",
                        (double)ex_y[0], expect_y0);
                return 0;
            }
            /* T=2 forward + backward finiteness & finite-difference check around k=360 (balanced log-prior + phi) */
            bcir_asm_avx2_mpk_scan_fwd_pool(NULL, 1u, 2u, 1u, 2u, 1u,
                ex_q, ex_k, ex_v, ex_rpre, ex_trans, ex_u, ex_qn, ex_p0, ex_br, ex_y, NULL);
            bcir_asm_avx2_mpk_scan_bwd_pool(NULL, 1u, 2u, 1u, 2u, 1u,
                ex_q, ex_k, ex_v, ex_rpre, ex_trans, ex_u, ex_qn, ex_p0, ex_br, ex_dy,
                ex_dq, ex_dk, ex_dv, ex_dr, ex_dt, ex_du, ex_dqn, ex_dp0, ex_dbr, ex_ws);
            for (c = 0u; c < 2u; ++c) {
                if (!isfinite(ex_y[c]) || !isfinite(ex_dq[c]) || !isfinite(ex_dk[c]) ||
                    !isfinite(ex_dv[c]) || !isfinite(ex_dr[c]) || !isfinite(ex_du[c])) {
                    fprintf(stderr, "FAIL mpk_scan extreme prior non-finite grad at %zu\n", c);
                    return 0;
                }
            }
            for (c = 0u; c < 4u; ++c) {
                if (!isfinite(ex_dt[c])) {
                    fprintf(stderr, "FAIL mpk_scan extreme prior non-finite dtrans[%zu]\n", c);
                    return 0;
                }
            }
            if (!isfinite(ex_dqn[0]) || !isfinite(ex_dp0[0]) || !isfinite(ex_dbr[0])) {
                fprintf(stderr, "FAIL mpk_scan extreme prior non-finite scalar grad\n");
                return 0;
            }
            /* Central FD on trans[1] & trans[3] (near -720; trans[3] is active at t=1 via k[1]=360) */
            for (j = 1u; j <= 3u; j += 2u) {
                float ex_yp[2], ex_ym[2];
                float orig_tj = ex_trans[j];
                float h_fd = 1e-2f;
                ex_trans[j] = orig_tj + h_fd;
                bcir_asm_avx2_mpk_scan_fwd_pool(NULL, 1u, 2u, 1u, 2u, 1u,
                    ex_q, ex_k, ex_v, ex_rpre, ex_trans, ex_u, ex_qn, ex_p0, ex_br, ex_yp, NULL);
                ex_trans[j] = orig_tj - h_fd;
                bcir_asm_avx2_mpk_scan_fwd_pool(NULL, 1u, 2u, 1u, 2u, 1u,
                    ex_q, ex_k, ex_v, ex_rpre, ex_trans, ex_u, ex_qn, ex_p0, ex_br, ex_ym, NULL);
                ex_trans[j] = orig_tj;
                double fd_tj = (((double)ex_yp[0] * (double)ex_dy[0] + (double)ex_yp[1] * (double)ex_dy[1]) -
                                ((double)ex_ym[0] * (double)ex_dy[0] + (double)ex_ym[1] * (double)ex_dy[1])) /
                               ((double)(orig_tj + h_fd) - (double)(orig_tj - h_fd));
                if (fabs((double)ex_dt[j] - fd_tj) / (fabs(fd_tj) + 1e-9) > 2e-2) {
                    fprintf(stderr, "FAIL mpk_scan extreme prior dtrans[%zu] FD: an=%g fd=%g\n",
                            j, (double)ex_dt[j], fd_tj);
                    return 0;
                }
            }
            free(ex_ws);
        }
        free(ws); free(q); free(k); free(v); free(rpre); free(trans); free(u);
        free(qn); free(p0); free(br); free(y1); free(y2); free(dy);
        free(dq1); free(dk1); free(dv1); free(dr1); free(dt1); free(du1); free(dqn1); free(dp01); free(dbr1);
        free(dq2); free(dk2); free(dv2); free(dr2); free(dt2); free(du2); free(dqn2); free(dp02); free(dbr2);
        free(y_p); free(y_m);
    }

    /* 3. KERN_15: Global Query-Aware Plucker Wedge fwd + bwd parity, FD gradcheck & 1T==2T */
    {
        size_t B = 2u, T = 19u, R = 10u;
        size_t BT = B * T, P = R * (R - 1u) / 2u;
        float *z = (float *)malloc(BT * R * sizeof(float));
        float *v1 = (float *)malloc(BT * R * sizeof(float));
        float *v2 = (float *)malloc(BT * R * sizeof(float));
        float *p1 = (float *)malloc(BT * P * sizeof(float));
        float *p2 = (float *)malloc(BT * P * sizeof(float));
        float *c1 = (float *)malloc(BT * R * sizeof(float));
        float *c2 = (float *)malloc(BT * R * sizeof(float));
        float *dp = (float *)malloc(BT * P * sizeof(float));
        float *dc = (float *)malloc(BT * R * sizeof(float));
        float *dz1 = (float *)malloc(BT * R * sizeof(float));
        float *dz2 = (float *)malloc(BT * R * sizeof(float));
        fill_rand(z, BT * R, &seed, 0.5f);
        fill_rand(dp, BT * P, &seed, 0.5f);
        fill_rand(dc, BT * R, &seed, 0.5f);

        bcir_asm_avx2_wedge_fwd_pool(NULL, B, T, R, z, v1, p1, c1);
        bcir_asm_avx2_wedge_fwd_pool(pool2, B, T, R, z, v2, p2, c2);
        if (!assert_bit_exact("wedge_v_1T2T", v2, v1, BT * R) ||
            !assert_bit_exact("wedge_p_1T2T", p2, p1, BT * P) ||
            !assert_bit_exact("wedge_c_1T2T", c2, c1, BT * R)) return 0;

        bcir_asm_avx2_wedge_bwd_pool(NULL, B, T, R, z, v1, p1, dp, dc, dz1);
        bcir_asm_avx2_wedge_bwd_pool(pool2, B, T, R, z, v1, p1, dp, dc, dz2);
        if (!assert_bit_exact("wedge_dz_1T2T", dz2, dz1, BT * R)) return 0;

        /* Central FD gradcheck on dz */
        float *vp = (float *)malloc(BT * R * sizeof(float));
        float *pp = (float *)malloc(BT * P * sizeof(float));
        float *cp = (float *)malloc(BT * R * sizeof(float));
        float *pm = (float *)malloc(BT * P * sizeof(float));
        float *cm = (float *)malloc(BT * R * sizeof(float));
        double err2 = 0.0, ref2 = 0.0;
        for (j = 0u; j < 12u; ++j) {
            size_t idx = (j * 29u + 3u) % (BT * R);
            float orig = z[idx];
            float xp = orig + 2e-3f, xm = orig - 2e-3f;
            double delta = (double)xp - (double)xm;
            z[idx] = xp;
            bcir_asm_avx2_wedge_fwd_pool(NULL, B, T, R, z, vp, pp, cp);
            z[idx] = xm;
            bcir_asm_avx2_wedge_fwd_pool(NULL, B, T, R, z, vp, pm, cm);
            z[idx] = orig;
            double lp = 0.0, lm = 0.0;
            for (c = 0u; c < BT * P; ++c) { lp += (double)pp[c] * (double)dp[c]; lm += (double)pm[c] * (double)dp[c]; }
            for (c = 0u; c < BT * R; ++c) { lp += (double)cp[c] * (double)dc[c]; lm += (double)cm[c] * (double)dc[c]; }
            double fd = (lp - lm) / delta;
            double df = (double)dz1[idx] - fd;
            err2 += df * df;
            ref2 += fd * fd;
        }
        if (sqrt(err2 / (ref2 + 1e-18)) > 2e-3) {
            fprintf(stderr, "FAIL wedge FD gradcheck: rel=%g\n", sqrt(err2 / (ref2 + 1e-18)));
            return 0;
        }
        free(z); free(v1); free(v2); free(p1); free(p2); free(c1); free(c2);
        free(dp); free(dc); free(dz1); free(dz2); free(vp); free(pp); free(cp); free(pm); free(cm);
    }

    /* 4. KERN_16: L1d-tiled Flash GQA fwd + bwd exact FP64 parity & 1T==2T */
    {
        size_t B = 2u, T = 67u, H = 4u, HKV = 2u, dh = 20u;
        float scale = 1.0f / sqrtf((float)dh);
        size_t nq = B * T * H * dh, nk = B * T * HKV * dh;
        float *q = (float *)malloc(nq * sizeof(float));
        float *k = (float *)malloc(nk * sizeof(float));
        float *v = (float *)malloc(nk * sizeof(float));
        float *o1 = (float *)malloc(nq * sizeof(float));
        float *o2 = (float *)malloc(nq * sizeof(float));
        float *lse1 = (float *)malloc(B * H * T * sizeof(float));
        float *lse2 = (float *)malloc(B * H * T * sizeof(float));
        float *dout = (float *)malloc(nq * sizeof(float));
        float *dq1 = (float *)malloc(nq * sizeof(float));
        float *dq2 = (float *)malloc(nq * sizeof(float));
        float *dk1 = (float *)malloc(nk * sizeof(float));
        float *dk2 = (float *)malloc(nk * sizeof(float));
        float *dv1 = (float *)malloc(nk * sizeof(float));
        float *dv2 = (float *)malloc(nk * sizeof(float));
        fill_rand(q, nq, &seed, 0.5f);
        fill_rand(k, nk, &seed, 0.5f);
        fill_rand(v, nk, &seed, 0.5f);
        fill_rand(dout, nq, &seed, 0.5f);

        bcir_asm_avx2_flash_gqa_fwd_pool(NULL, B, T, H, HKV, dh, scale, q, k, v, o1, lse1);
        bcir_asm_avx2_flash_gqa_fwd_pool(pool2, B, T, H, HKV, dh, scale, q, k, v, o2, lse2);
        if (!assert_bit_exact("flash_gqa_o_1T2T", o2, o1, nq) ||
            !assert_bit_exact("flash_gqa_lse_1T2T", lse2, lse1, B * H * T)) return 0;

        bcir_asm_avx2_flash_gqa_bwd_pool(NULL, B, T, H, HKV, dh, scale, q, k, v, o1, lse1, dout, dq1, dk1, dv1);
        bcir_asm_avx2_flash_gqa_bwd_pool(pool2, B, T, H, HKV, dh, scale, q, k, v, o1, lse1, dout, dq2, dk2, dv2);
        if (!assert_bit_exact("flash_gqa_dq_1T2T", dq2, dq1, nq) ||
            !assert_bit_exact("flash_gqa_dk_1T2T", dk2, dk1, nk) ||
            !assert_bit_exact("flash_gqa_dv_1T2T", dv2, dv1, nk)) return 0;

        /* Exact FP64 analytical reference */
        double *o_ref = (double *)calloc(nq, sizeof(double));
        double *dq_ref = (double *)calloc(nq, sizeof(double));
        double *dk_ref = (double *)calloc(nk, sizeof(double));
        double *dv_ref = (double *)calloc(nk, sizeof(double));
        size_t groups = H / HKV;
        for (b = 0u; b < B; ++b) {
            for (h = 0u; h < H; ++h) {
                size_t kv_h = h / groups;
                for (t = 0u; t < T; ++t) {
                    const float *qt = q + ((b * T + t) * H + h) * dh;
                    const float *dot = dout + ((b * T + t) * H + h) * dh;
                    double sc[128], p[128], mx = -1e300, z = 0.0;
                    for (j = 0u; j <= t; ++j) {
                        const float *kj = k + ((b * T + j) * HKV + kv_h) * dh;
                        double s = 0.0;
                        for (c = 0u; c < dh; ++c) s += (double)qt[c] * (double)kj[c];
                        sc[j] = s * (double)scale;
                        if (sc[j] > mx) mx = sc[j];
                    }
                    for (j = 0u; j <= t; ++j) { p[j] = exp(sc[j] - mx); z += p[j]; }
                    for (j = 0u; j <= t; ++j) p[j] /= z;
                    double *ot = o_ref + ((b * T + t) * H + h) * dh;
                    for (j = 0u; j <= t; ++j) {
                        const float *vj = v + ((b * T + j) * HKV + kv_h) * dh;
                        for (c = 0u; c < dh; ++c) ot[c] += p[j] * (double)vj[c];
                    }
                    double Dval = 0.0;
                    for (c = 0u; c < dh; ++c) Dval += (double)dot[c] * ot[c];
                    double *dqt = dq_ref + ((b * T + t) * H + h) * dh;
                    for (j = 0u; j <= t; ++j) {
                        const float *kj = k + ((b * T + j) * HKV + kv_h) * dh;
                        const float *vj = v + ((b * T + j) * HKV + kv_h) * dh;
                        double *dkj = dk_ref + ((b * T + j) * HKV + kv_h) * dh;
                        double *dvj = dv_ref + ((b * T + j) * HKV + kv_h) * dh;
                        double dpv = 0.0;
                        for (c = 0u; c < dh; ++c) {
                            dpv += (double)dot[c] * (double)vj[c];
                            dvj[c] += p[j] * (double)dot[c];
                        }
                        double ds = p[j] * (dpv - Dval) * (double)scale;
                        for (c = 0u; c < dh; ++c) {
                            dqt[c] += ds * (double)kj[c];
                            dkj[c] += ds * (double)qt[c];
                        }
                    }
                }
            }
        }
        double eo = 0.0, ro = 0.0, edq = 0.0, rdq = 0.0, edk = 0.0, rdk = 0.0, edv = 0.0, rdv = 0.0;
        for (i = 0u; i < nq; ++i) {
            double d0 = (double)o1[i] - o_ref[i]; eo += d0 * d0; ro += o_ref[i] * o_ref[i];
            double d1 = (double)dq1[i] - dq_ref[i]; edq += d1 * d1; rdq += dq_ref[i] * dq_ref[i];
        }
        for (i = 0u; i < nk; ++i) {
            double d2 = (double)dk1[i] - dk_ref[i]; edk += d2 * d2; rdk += dk_ref[i] * dk_ref[i];
            double d3 = (double)dv1[i] - dv_ref[i]; edv += d3 * d3; rdv += dv_ref[i] * dv_ref[i];
        }
        if (sqrt(eo / (ro + 1e-30)) > 1e-5 || sqrt(edq / (rdq + 1e-30)) > 5e-5 ||
            sqrt(edk / (rdk + 1e-30)) > 5e-5 || sqrt(edv / (rdv + 1e-30)) > 5e-5) {
            fprintf(stderr, "FAIL flash_gqa FP64 parity: o=%g dq=%g dk=%g dv=%g\n",
                    sqrt(eo / (ro + 1e-30)), sqrt(edq / (rdq + 1e-30)),
                    sqrt(edk / (rdk + 1e-30)), sqrt(edv / (rdv + 1e-30)));
            return 0;
        }
        /* Sharp-attention regression: score - lse < -100 must flush cleanly without subnormals */
        for (i = 0u; i < nq; ++i) q[i] *= 25.0f;
        for (i = 0u; i < nk; ++i) k[i] *= 25.0f;
        bcir_asm_avx2_flash_gqa_fwd_pool(NULL, B, T, H, HKV, dh, scale, q, k, v, o1, lse1);
        bcir_asm_avx2_flash_gqa_fwd_pool(pool2, B, T, H, HKV, dh, scale, q, k, v, o2, lse2);
        bcir_asm_avx2_flash_gqa_bwd_pool(NULL, B, T, H, HKV, dh, scale, q, k, v, o1, lse1, dout, dq1, dk1, dv1);
        bcir_asm_avx2_flash_gqa_bwd_pool(pool2, B, T, H, HKV, dh, scale, q, k, v, o1, lse1, dout, dq2, dk2, dv2);
        if (!assert_bit_exact("flash_gqa_sharp_o_1T2T", o2, o1, nq) ||
            !assert_bit_exact("flash_gqa_sharp_dq_1T2T", dq2, dq1, nq) ||
            !assert_bit_exact("flash_gqa_sharp_dk_1T2T", dk2, dk1, nk) ||
            !assert_bit_exact("flash_gqa_sharp_dv_1T2T", dv2, dv1, nk)) return 0;
        for (i = 0u; i < nq; ++i) {
            if (!isfinite(o1[i]) || !isfinite(dq1[i])) {
                fprintf(stderr, "FAIL flash_gqa_sharp non-finite output\n");
                return 0;
            }
        }
        free(q); free(k); free(v); free(o1); free(o2); free(lse1); free(lse2); free(dout);
        free(dq1); free(dq2); free(dk1); free(dk2); free(dv1); free(dv2);
        free(o_ref); free(dq_ref); free(dk_ref); free(dv_ref);
    }

    /* 5. KERN_17: Exact widening-integer AVX2 Q15 squared-L2 top-k */
    {
        size_t NP = 129u, DIM = 37u, K = 7u;
        int16_t *query = (int16_t *)malloc(DIM * sizeof(int16_t));
        int16_t *pats = (int16_t *)malloc(NP * DIM * sizeof(int16_t));
        uint8_t *elig = (uint8_t *)malloc(NP);
        bcir_asm_q15_match got[7], ref[7];
        size_t got_n = 99u, ref_n = 0u;
        for (c = 0u; c < DIM; ++c) {
            seed = seed * 1664525u + 1013904223u;
            query[c] = (int16_t)(seed >> 16);
        }
        for (i = 0u; i < NP; ++i) {
            elig[i] = (uint8_t)((i % 3u) != 0u ? 1u : 0u);
            for (c = 0u; c < DIM; ++c) {
                seed = seed * 1664525u + 1013904223u;
                pats[i * DIM + c] = (int16_t)(seed >> 16);
            }
        }
        /* Extreme INT16_MIN vs INT16_MAX overflow stress + exact tie stress */
        for (c = 0u; c < DIM; ++c) {
            query[c] = -32768;
            pats[1u * DIM + c] = 32767;
            pats[2u * DIM + c] = -32768;
            pats[5u * DIM + c] = -32768;
        }
        elig[1] = 1u; elig[2] = 1u; elig[5] = 1u;
        if (bcir_asm_avx2_q15_topk(query, pats, elig, NP, DIM, K, got, K, &got_n) != 0) {
            fprintf(stderr, "FAIL q15_topk returned error\n");
            return 0;
        }
        /* Scalar exact int64 reference */
        for (i = 0u; i < NP; ++i) {
            if (!elig[i]) continue;
            uint64_t dist = 0u;
            for (c = 0u; c < DIM; ++c) {
                int64_t df = (int64_t)query[c] - (int64_t)pats[i * DIM + c];
                dist += (uint64_t)(df * df);
            }
            size_t pos = ref_n;
            if (ref_n < K) ref_n++;
            else if (dist > ref[K - 1u].squared_distance) continue;
            else pos = K - 1u;
            while (pos > 0u && dist < ref[pos - 1u].squared_distance) {
                ref[pos] = ref[pos - 1u];
                pos--;
            }
            ref[pos].index = (uint32_t)i;
            ref[pos].squared_distance = dist;
        }
        if (got_n != ref_n) {
            fprintf(stderr, "FAIL q15_topk count=%zu want=%zu\n", got_n, ref_n);
            return 0;
        }
        for (i = 0u; i < ref_n; ++i) {
            if (got[i].index != ref[i].index || got[i].squared_distance != ref[i].squared_distance) {
                fprintf(stderr, "FAIL q15_topk [%zu]: got=(%u,%llu) want=(%u,%llu)\n", i,
                        got[i].index, (unsigned long long)got[i].squared_distance,
                        ref[i].index, (unsigned long long)ref[i].squared_distance);
                return 0;
            }
        }
        /* Extreme distance check directly on pattern 1 alone */
        memset(elig, 0, NP);
        elig[1] = 1u;
        if (bcir_asm_avx2_q15_topk(query, pats, elig, NP, DIM, 1u, got, K, &got_n) != 0 ||
            got_n != 1u || got[0].index != 1u ||
            got[0].squared_distance != (uint64_t)DIM * 65535ULL * 65535ULL) {
            fprintf(stderr, "FAIL q15_topk extreme INT16_MIN/MAX distance mismatch\n");
            return 0;
        }
        /* Invalid eligible flag (>1) must fail */
        elig[1] = 2u;
        if (bcir_asm_avx2_q15_topk(query, pats, elig, NP, DIM, 1u, got, K, &got_n) == 0) {
            fprintf(stderr, "FAIL q15_topk did not reject eligible==2\n");
            return 0;
        }
        free(query); free(pats); free(elig);
    }

    /* 6. KERN_18: Head-Major Group-Shared Bc=16 FP32 GQA B=1 Decode parity + 1T==2T */
    {
        const size_t H = 4u, HKV = 2u, dh = 64u, ctx_len = 53u, stride = 64u;
        const size_t grp = H / HKV;
        const float scale = 1.0f / sqrtf((float)dh);
        float *q = (float *)malloc(H * dh * sizeof(float));
        float *kf = (float *)malloc(HKV * stride * dh * sizeof(float));
        float *vf = (float *)malloc(HKV * stride * dh * sizeof(float));
        float *o1 = (float *)malloc(H * dh * sizeof(float));
        float *o2 = (float *)malloc(H * dh * sizeof(float));
        fill_rand(q, H * dh, &seed, 0.7f);
        fill_rand(kf, HKV * stride * dh, &seed, 0.7f);
        fill_rand(vf, HKV * stride * dh, &seed, 0.7f);

        bcir_asm_avx2_gqa_headmajor_fp32_decode_pool(NULL, H, HKV, dh, ctx_len, stride, scale, q, kf, vf, o1);
        bcir_asm_avx2_gqa_headmajor_fp32_decode_pool(pool2, H, HKV, dh, ctx_len, stride, scale, q, kf, vf, o2);
        if (!assert_bit_exact("gqa_hm_fp32_decode_1T2T", o2, o1, H * dh)) return 0;

        double err2 = 0.0, ref2 = 0.0;
        for (h = 0u; h < H; ++h) {
            size_t kh = h / grp;
            const float *qh = q + h * dh;
            const float *kb = kf + kh * stride * dh;
            const float *vb = vf + kh * stride * dh;
            double sc[64], mx = -1e300, z = 0.0;
            for (t = 0u; t < ctx_len; ++t) {
                double d = 0.0;
                for (c = 0u; c < dh; ++c) d += (double)qh[c] * (double)kb[t * dh + c];
                sc[t] = d * (double)scale;
                if (sc[t] > mx) mx = sc[t];
            }
            for (t = 0u; t < ctx_len; ++t) { sc[t] = exp(sc[t] - mx); z += sc[t]; }
            for (c = 0u; c < dh; ++c) {
                double acc = 0.0;
                for (t = 0u; t < ctx_len; ++t) acc += (sc[t] / z) * (double)vb[t * dh + c];
                double df = (double)o1[h * dh + c] - acc;
                err2 += df * df;
                ref2 += acc * acc;
            }
        }
        if (sqrt(err2 / (ref2 + 1e-30)) > 1e-5) {
            fprintf(stderr, "FAIL gqa_hm_fp32_decode FP64 parity: rel=%g\n", sqrt(err2 / (ref2 + 1e-30)));
            return 0;
        }
        /* Sharp-logit subnormal-flush test */
        for (i = 0u; i < H * dh; ++i) q[i] *= 25.0f;
        for (i = 0u; i < HKV * stride * dh; ++i) kf[i] *= 25.0f;
        bcir_asm_avx2_gqa_headmajor_fp32_decode_pool(NULL, H, HKV, dh, ctx_len, stride, scale, q, kf, vf, o1);
        bcir_asm_avx2_gqa_headmajor_fp32_decode_pool(pool2, H, HKV, dh, ctx_len, stride, scale, q, kf, vf, o2);
        if (!assert_bit_exact("gqa_hm_fp32_decode_sharp_1T2T", o2, o1, H * dh)) return 0;
        for (i = 0u; i < H * dh; ++i) {
            if (!isfinite(o1[i])) {
                fprintf(stderr, "FAIL gqa_hm_fp32_decode sharp non-finite\n");
                return 0;
            }
        }
        free(q); free(kf); free(vf); free(o1); free(o2);
    }

    return 1;
}

static int test_haswell_v3_q8_prepack_epilogue(bcir_tensor_pool *pool2) {
    uint32_t seed = 0x51A9C3F7u;

    /* 1. Registry check for KERN_19 and KERN_20 + THP advise smoke + pool_pin smoke */
    const bcir_asm_kernel_desc *d19 = bcir_asm_avx2_kernel_desc(BCIR_ASM_KERN_Q8_GEMV_4ROW);
    const bcir_asm_kernel_desc *d20 = bcir_asm_avx2_kernel_desc(BCIR_ASM_KERN_GEMM_PREPACK_EPILOGUE);
    if (!d19 || d19->id != BCIR_ASM_KERN_Q8_GEMV_4ROW ||
        !d20 || d20->id != BCIR_ASM_KERN_GEMM_PREPACK_EPILOGUE ||
        bcir_asm_avx2_kernel_desc(BCIR_ASM_KERN_COUNT) != NULL) {
        fprintf(stderr, "FAIL v3 registry check for KERN_19..20\n");
        return 0;
    }
    if (bcir_asm_thp_advise(NULL, 0u) != -1) {
        fprintf(stderr, "FAIL thp_advise NULL check\n");
        return 0;
    }
    if (bcir_tensor_pool_pin(NULL) != 0) {
        fprintf(stderr, "FAIL pool_pin NULL check\n");
        return 0;
    }
    /* Verify bcir_tensor_pool_stop restores caller affinity across consecutive pinned pools */
    {
        size_t psz = bcir_tensor_pool_size(2u);
        if (psz > 0u) {
            void *pm1 = malloc(psz);
            void *pm2 = malloc(psz);
            if (!pm1 || !pm2) { free(pm1); free(pm2); return 0; }
            bcir_tensor_pool *tp1 = bcir_tensor_pool_init(pm1, psz, 2u);
            if (!tp1) { free(pm1); free(pm2); return 0; }
            int p1 = bcir_tensor_pool_pin(tp1);
            bcir_tensor_pool_stop(tp1);
            bcir_tensor_pool *tp2 = bcir_tensor_pool_init(pm2, psz, 2u);
            if (!tp2) { free(pm1); free(pm2); return 0; }
            int p2 = bcir_tensor_pool_pin(tp2);
            bcir_tensor_pool_stop(tp2);
            free(pm1);
            free(pm2);
            if (p1 != p2) {
                fprintf(stderr, "FAIL pool_pin affinity not restored across stop: p1=%d p2=%d\n", p1, p2);
                return 0;
            }
        }
    }

    /* 2. KERN_19: Q8_0 GEMV + add + fused SwiGLU GEMV (FP32/F16C/Q8_0), 0-bit 1T==2T & parity */
    {
        size_t M = 131u, K = 263u; /* ragged rows & cols! */
        size_t nb = bcir_asm_q8_blocks_per_row(K);
        float *W = (float *)malloc(M * K * sizeof(float));
        float *Wu = (float *)malloc(M * K * sizeof(float));
        float *x = (float *)malloc(K * sizeof(float));
        uint16_t *W16 = (uint16_t *)malloc(M * K * sizeof(uint16_t));
        uint16_t *Wu16 = (uint16_t *)malloc(M * K * sizeof(uint16_t));
        int8_t *Wq = (int8_t *)malloc(M * nb * BCIR_ASM_Q8_BLK * sizeof(int8_t));
        float *Wsc = (float *)malloc(M * nb * sizeof(float));
        int8_t *Wuq = (int8_t *)malloc(M * nb * BCIR_ASM_Q8_BLK * sizeof(int8_t));
        float *Wusc = (float *)malloc(M * nb * sizeof(float));
        float *y_ref = (float *)malloc(M * sizeof(float));
        float *y1 = (float *)malloc(M * sizeof(float));
        float *y2 = (float *)malloc(M * sizeof(float));
        float *y_base = (float *)malloc(M * sizeof(float));
        if (!W || !Wu || !x || !W16 || !Wu16 || !Wq || !Wsc || !Wuq || !Wusc ||
            !y_ref || !y1 || !y2 || !y_base) return 0;

        fill_rand(W, M * K, &seed, 1.0f);
        fill_rand(Wu, M * K, &seed, 1.0f);
        fill_rand(x, K, &seed, 1.0f);
        fill_rand(y_base, M, &seed, 0.5f);
        bcir_asm_avx2_f16c_pack_fp16(M * K, W, W16);
        bcir_asm_avx2_f16c_pack_fp16(M * K, Wu, Wu16);
        bcir_asm_avx2_q8_pack_weights(M, K, W, Wq, Wsc);
        bcir_asm_avx2_q8_pack_weights(M, K, Wu, Wuq, Wusc);

        for (size_t r = 0u; r < M; ++r) {
            double acc = 0.0;
            for (size_t c = 0u; c < K; ++c) acc += (double)W[r * K + c] * (double)x[c];
            y_ref[r] = (float)acc;
        }
        bcir_asm_avx2_q8_gemv_pool(NULL, M, K, Wq, Wsc, x, y1);
        bcir_asm_avx2_q8_gemv_pool(pool2, M, K, Wq, Wsc, x, y2);
        if (!assert_bit_exact("q8_gemv_1T2T", y2, y1, M)) return 0;
        double err2 = 0.0, ref2 = 0.0;
        for (size_t r = 0u; r < M; ++r) {
            double d = (double)y1[r] - (double)y_ref[r];
            err2 += d * d; ref2 += (double)y_ref[r] * (double)y_ref[r];
        }
        if (sqrt(err2 / (ref2 + 1e-30)) > 1.5e-2) {
            fprintf(stderr, "FAIL q8_gemv rel_L2=%g\n", sqrt(err2 / (ref2 + 1e-30)));
            return 0;
        }

        /* Residual-add GEMVs (FP32, F16C, Q8_0) */
        memcpy(y1, y_base, M * sizeof(float));
        memcpy(y2, y_base, M * sizeof(float));
        bcir_asm_avx2_fp32_gemv_add_pool(NULL, M, K, W, x, y1);
        bcir_asm_avx2_fp32_gemv_add_pool(pool2, M, K, W, x, y2);
        if (!assert_bit_exact("fp32_gemv_add_1T2T", y2, y1, M)) return 0;
        for (size_t r = 0u; r < M; ++r) {
            if (fabsf(y1[r] - (y_base[r] + y_ref[r])) > 1e-4f) {
                fprintf(stderr, "FAIL fp32_gemv_add parity at %zu\n", r);
                return 0;
            }
        }
        memcpy(y1, y_base, M * sizeof(float));
        memcpy(y2, y_base, M * sizeof(float));
        bcir_asm_avx2_f16c_gemv_add_pool(NULL, M, K, W16, x, y1);
        bcir_asm_avx2_f16c_gemv_add_pool(pool2, M, K, W16, x, y2);
        if (!assert_bit_exact("f16c_gemv_add_1T2T", y2, y1, M)) return 0;

        memcpy(y1, y_base, M * sizeof(float));
        memcpy(y2, y_base, M * sizeof(float));
        bcir_asm_avx2_q8_gemv_add_pool(NULL, M, K, Wq, Wsc, x, y1);
        bcir_asm_avx2_q8_gemv_add_pool(pool2, M, K, Wq, Wsc, x, y2);
        if (!assert_bit_exact("q8_gemv_add_1T2T", y2, y1, M)) return 0;

        /* Fused SwiGLU decode GEMVs (FP32, F16C, Q8_0) */
        for (size_t r = 0u; r < M; ++r) {
            double ag = 0.0, au = 0.0;
            for (size_t c = 0u; c < K; ++c) {
                ag += (double)W[r * K + c] * (double)x[c];
                au += (double)Wu[r * K + c] * (double)x[c];
            }
            double sg = 1.0 / (1.0 + exp(-ag));
            y_ref[r] = (float)(ag * sg * au);
        }
        bcir_asm_avx2_fp32_swiglu_gemv_pool(NULL, M, K, W, Wu, x, y1);
        bcir_asm_avx2_fp32_swiglu_gemv_pool(pool2, M, K, W, Wu, x, y2);
        if (!assert_bit_exact("fp32_swiglu_gemv_1T2T", y2, y1, M)) return 0;
        err2 = 0.0; ref2 = 0.0;
        for (size_t r = 0u; r < M; ++r) {
            double d = (double)y1[r] - (double)y_ref[r];
            err2 += d * d; ref2 += (double)y_ref[r] * (double)y_ref[r];
        }
        if (sqrt(err2 / (ref2 + 1e-30)) > 1e-5) {
            fprintf(stderr, "FAIL fp32_swiglu_gemv rel_L2=%g\n", sqrt(err2 / (ref2 + 1e-30)));
            return 0;
        }

        bcir_asm_avx2_f16c_swiglu_gemv_pool(NULL, M, K, W16, Wu16, x, y1);
        bcir_asm_avx2_f16c_swiglu_gemv_pool(pool2, M, K, W16, Wu16, x, y2);
        if (!assert_bit_exact("f16c_swiglu_gemv_1T2T", y2, y1, M)) return 0;

        bcir_asm_avx2_q8_swiglu_gemv_pool(NULL, M, K, Wq, Wsc, Wuq, Wusc, x, y1);
        bcir_asm_avx2_q8_swiglu_gemv_pool(pool2, M, K, Wq, Wsc, Wuq, Wusc, x, y2);
        if (!assert_bit_exact("q8_swiglu_gemv_1T2T", y2, y1, M)) return 0;
        err2 = 0.0;
        for (size_t r = 0u; r < M; ++r) {
            double d = (double)y1[r] - (double)y_ref[r];
            err2 += d * d;
        }
        if (sqrt(err2 / (ref2 + 1e-30)) > 2.5e-2) {
            fprintf(stderr, "FAIL q8_swiglu_gemv rel_L2=%g\n", sqrt(err2 / (ref2 + 1e-30)));
            return 0;
        }
        free(W); free(Wu); free(x); free(W16); free(Wu16);
        free(Wq); free(Wsc); free(Wuq); free(Wusc);
        free(y_ref); free(y1); free(y2); free(y_base);
    }

    /* 3. KERN_20: 0-ULP Prepacked B KBLOCK GEMM, Residual-Add, Prepacked SwiGLU, Prepacked QKV, dW+gnorm */
    {
        size_t M = 109u, N = 73u, K = 521u; /* ragged + multi-KBLOCK (>448!) */
        float *A = (float *)malloc(M * K * sizeof(float));
        float *B = (float *)malloc(K * N * sizeof(float));
        float *Bp = (float *)malloc(bcir_asm_avx2_pack_b_kblock_floats(N, K) * sizeof(float));
        float *res = (float *)malloc(M * N * sizeof(float));
        float *C_ref = (float *)malloc(M * N * sizeof(float));
        float *C1 = (float *)malloc(M * N * sizeof(float));
        float *C2 = (float *)malloc(M * N * sizeof(float));
        if (!A || !B || !Bp || !res || !C_ref || !C1 || !C2) return 0;

        fill_rand(A, M * K, &seed, 1.0f);
        fill_rand(B, K * N, &seed, 1.0f);
        fill_rand(res, M * N, &seed, 0.5f);

        for (int ta = 0; ta <= 1; ++ta) {
            for (int tb = 0; tb <= 1; ++tb) {
                bcir_asm_avx2_pack_b_kblock_pool(pool2, tb, N, K, B, Bp);
                memcpy(C_ref, res, M * N * sizeof(float));
                memcpy(C1, res, M * N * sizeof(float));
                memcpy(C2, res, M * N * sizeof(float));
                bcir_tensor_mm_kblock_pool(NULL, ta, tb, M, N, K, 0.75f, A, B, -0.5f, C_ref);
                bcir_asm_avx2_mm_kblock_prepacked_pool(NULL, ta, M, N, K, 0.75f, A, Bp, -0.5f, C1);
                bcir_asm_avx2_mm_kblock_prepacked_pool(pool2, ta, M, N, K, 0.75f, A, Bp, -0.5f, C2);
                if (!assert_bit_exact("prepacked_kblock_1T_ref", C1, C_ref, M * N)) return 0;
                if (!assert_bit_exact("prepacked_kblock_2T_ref", C2, C_ref, M * N)) return 0;

                /* Residual-add fusion (0-ULP vs memcpy + beta=1.0) */
                memcpy(C_ref, res, M * N * sizeof(float));
                bcir_tensor_mm_kblock_pool(NULL, ta, tb, M, N, K, 1.0f, A, B, 1.0f, C_ref);
                memset(C1, 0, M * N * sizeof(float));
                memset(C2, 0, M * N * sizeof(float));
                bcir_asm_avx2_mm_kblock_prepacked_res_add_pool(NULL, ta, M, N, K, 1.0f, A, Bp, res, C1);
                bcir_asm_avx2_mm_kblock_prepacked_res_add_pool(pool2, ta, M, N, K, 1.0f, A, Bp, res, C2);
                if (!assert_bit_exact("prepacked_res_add_1T", C1, C_ref, M * N)) return 0;
                if (!assert_bit_exact("prepacked_res_add_2T", C2, C_ref, M * N)) return 0;

                /* dW + fused deterministic FP64 ||dW||_2^2 epilogue */
                double sq1 = -1.0, sq2 = -2.0;
                memcpy(C_ref, res, M * N * sizeof(float));
                memcpy(C1, res, M * N * sizeof(float));
                memcpy(C2, res, M * N * sizeof(float));
                bcir_tensor_mm_kblock_pool(NULL, ta, tb, M, N, K, 1.0f, A, B, 1.0f, C_ref);
                bcir_asm_avx2_mm_kblock_dw_gnorm_pool(NULL, ta, tb, M, N, K, 1.0f, A, B, 1.0f, C1, &sq1);
                bcir_asm_avx2_mm_kblock_dw_gnorm_pool(pool2, ta, tb, M, N, K, 1.0f, A, B, 1.0f, C2, &sq2);
                if (!assert_bit_exact("dw_gnorm_C_1T", C1, C_ref, M * N)) return 0;
                if (!assert_bit_exact("dw_gnorm_C_2T", C2, C_ref, M * N)) return 0;
                if (memcmp(&sq1, &sq2, sizeof(double)) != 0) {
                    fprintf(stderr, "FAIL dw_gnorm sq 1T!=2T: %.17g vs %.17g\n", sq1, sq2);
                    return 0;
                }
                double sq_ref = 0.0;
                for (size_t i = 0u; i < M * N; ++i) sq_ref += (double)C_ref[i] * (double)C_ref[i];
                if (fabs(sq1 - sq_ref) / (sq_ref + 1e-30) > 1e-12) {
                    fprintf(stderr, "FAIL dw_gnorm sq parity: got=%.17g ref=%.17g\n", sq1, sq_ref);
                    return 0;
                }
            }
        }
        free(A); free(B); free(Bp); free(res); free(C_ref); free(C1); free(C2);
    }

    /* 4. Prepacked SwiGLU dual-proj & Prepacked QKV forward (0-ULP vs KBLOCK + silu_mul_v2) */
    {
        size_t rows = 53u, D = 264u, FF = 75u, NQ = 64u, NK = 32u, NV = 32u;
        float *X = (float *)malloc(rows * D * sizeof(float));
        float *Wg = (float *)malloc(FF * D * sizeof(float));
        float *Wu = (float *)malloc(FF * D * sizeof(float));
        float *Wgp = (float *)malloc(bcir_asm_avx2_pack_b_kblock_floats(FF, D) * sizeof(float));
        float *Wup = (float *)malloc(bcir_asm_avx2_pack_b_kblock_floats(FF, D) * sizeof(float));
        float *g_ref = (float *)malloc(rows * FF * sizeof(float));
        float *u_ref = (float *)malloc(rows * FF * sizeof(float));
        float *h_ref = (float *)malloc(rows * FF * sizeof(float));
        float *g1 = (float *)malloc(rows * FF * sizeof(float));
        float *u1 = (float *)malloc(rows * FF * sizeof(float));
        float *h1 = (float *)malloc(rows * FF * sizeof(float));
        float *Wq = (float *)malloc(NQ * D * sizeof(float));
        float *Wk = (float *)malloc(NK * D * sizeof(float));
        float *Wv = (float *)malloc(NV * D * sizeof(float));
        float *Wqp = (float *)malloc(bcir_asm_avx2_pack_b_kblock_floats(NQ, D) * sizeof(float));
        float *Wkp = (float *)malloc(bcir_asm_avx2_pack_b_kblock_floats(NK, D) * sizeof(float));
        float *Wvp = (float *)malloc(bcir_asm_avx2_pack_b_kblock_floats(NV, D) * sizeof(float));
        float *q_ref = (float *)malloc(rows * NQ * sizeof(float));
        float *k_ref = (float *)malloc(rows * NK * sizeof(float));
        float *v_ref = (float *)malloc(rows * NV * sizeof(float));
        float *q1 = (float *)malloc(rows * NQ * sizeof(float));
        float *k1 = (float *)malloc(rows * NK * sizeof(float));
        float *v1 = (float *)malloc(rows * NV * sizeof(float));
        if (!X || !Wg || !Wu || !Wgp || !Wup || !g_ref || !u_ref || !h_ref || !g1 || !u1 || !h1 ||
            !Wq || !Wk || !Wv || !Wqp || !Wkp || !Wvp || !q_ref || !k_ref || !v_ref || !q1 || !k1 || !v1) return 0;

        fill_rand(X, rows * D, &seed, 1.0f);
        fill_rand(Wg, FF * D, &seed, 0.5f);
        fill_rand(Wu, FF * D, &seed, 0.5f);
        fill_rand(Wq, NQ * D, &seed, 0.5f);
        fill_rand(Wk, NK * D, &seed, 0.5f);
        fill_rand(Wv, NV * D, &seed, 0.5f);
        bcir_asm_avx2_pack_b_kblock_pool(pool2, 1, FF, D, Wg, Wgp);
        bcir_asm_avx2_pack_b_kblock_pool(pool2, 1, FF, D, Wu, Wup);
        bcir_asm_avx2_pack_b_kblock_pool(pool2, 1, NQ, D, Wq, Wqp);
        bcir_asm_avx2_pack_b_kblock_pool(pool2, 1, NK, D, Wk, Wkp);
        bcir_asm_avx2_pack_b_kblock_pool(pool2, 1, NV, D, Wv, Wvp);

        bcir_tensor_mm_kblock_pool(NULL, 0, 1, rows, FF, D, 1.0f, X, Wg, 0.0f, g_ref);
        bcir_tensor_mm_kblock_pool(NULL, 0, 1, rows, FF, D, 1.0f, X, Wu, 0.0f, u_ref);
        bcir_tensor_silu_mul_v2_pool(NULL, rows * FF, g_ref, u_ref, h_ref);
        bcir_asm_avx2_fused_swiglu_proj_prepacked_fwd_pool(pool2, rows, D, FF, X, Wgp, Wup, g1, u1, h1);
        if (!assert_bit_exact("swiglu_prepacked_g", g1, g_ref, rows * FF)) return 0;
        if (!assert_bit_exact("swiglu_prepacked_u", u1, u_ref, rows * FF)) return 0;
        if (!assert_bit_exact("swiglu_prepacked_h", h1, h_ref, rows * FF)) return 0;

        bcir_tensor_mm_kblock_pool(NULL, 0, 1, rows, NQ, D, 1.0f, X, Wq, 0.0f, q_ref);
        bcir_tensor_mm_kblock_pool(NULL, 0, 1, rows, NK, D, 1.0f, X, Wk, 0.0f, k_ref);
        bcir_tensor_mm_kblock_pool(NULL, 0, 1, rows, NV, D, 1.0f, X, Wv, 0.0f, v_ref);
        bcir_asm_avx2_qkv_prepacked_fwd_pool(pool2, rows, D, NQ, NK, NV, X, Wqp, Wkp, Wvp, q1, k1, v1);
        if (!assert_bit_exact("qkv_prepacked_q", q1, q_ref, rows * NQ)) return 0;
        if (!assert_bit_exact("qkv_prepacked_k", k1, k_ref, rows * NK)) return 0;
        if (!assert_bit_exact("qkv_prepacked_v", v1, v_ref, rows * NV)) return 0;

        free(X); free(Wg); free(Wu); free(Wgp); free(Wup);
        free(g_ref); free(u_ref); free(h_ref); free(g1); free(u1); free(h1);
        free(Wq); free(Wk); free(Wv); free(Wqp); free(Wkp); free(Wvp);
        free(q_ref); free(k_ref); free(v_ref); free(q1); free(k1); free(v1);
    }

    return 1;
}

static int test_haswell_v4_tropical_q8kv_ndtmem(bcir_tensor_pool *pool2) {
    uint32_t seed = 0x7E4B219Du;
    size_t i, j, b, h, t, c;

    /* 1. Registry check for KERN_21..22 + THP nohuge NULL contract */
    const bcir_asm_kernel_desc *d21 = bcir_asm_avx2_kernel_desc(BCIR_ASM_KERN_GQA_HM_Q8_DECODE);
    const bcir_asm_kernel_desc *d22 = bcir_asm_avx2_kernel_desc(BCIR_ASM_KERN_LMH_CE_STRIP);
    if (!d21 || d21->id != BCIR_ASM_KERN_GQA_HM_Q8_DECODE ||
        !d22 || d22->id != BCIR_ASM_KERN_LMH_CE_STRIP ||
        BCIR_ASM_KERN_COUNT != 23u ||
        bcir_asm_avx2_kernel_desc(BCIR_ASM_KERN_COUNT) != NULL) {
        fprintf(stderr, "FAIL v4 registry check for KERN_21..22\n");
        return 0;
    }
    if (bcir_asm_thp_nohuge(NULL, 0u) != -1) {
        fprintf(stderr, "FAIL thp_nohuge NULL check\n");
        return 0;
    }

    /* 2. KERN_13 v4: in-place aliasing, global_n_valid scaling, +1e6f uniform offset cancellation */
    {
        size_t R = 73u, V = 131u;
        float *logits = (float *)malloc(R * V * sizeof(float));
        float *logits_shift = (float *)malloc(R * V * sizeof(float));
        float *dl_oop = (float *)malloc(R * V * sizeof(float));
        float *dl_ip1 = (float *)malloc(R * V * sizeof(float));
        float *dl_ip2 = (float *)malloc(R * V * sizeof(float));
        float *dl_sh = (float *)malloc(R * V * sizeof(float));
        uint32_t *tgt = (uint32_t *)malloc(R * sizeof(uint32_t));
        double *sc = (double *)malloc(R * sizeof(double));
        if (!logits || !logits_shift || !dl_oop || !dl_ip1 || !dl_ip2 || !dl_sh || !tgt || !sc) return 0;

        fill_rand(logits, R * V, &seed, 2.0f);
        for (i = 0u; i < R * V; ++i) logits_shift[i] = logits[i] + 1000000.0f;
        for (i = 0u; i < R; ++i) tgt[i] = (i % 7u == 0u) ? (uint32_t)(V + 5u) : (uint32_t)(xorshift32(&seed) % V);

        size_t gvalid = 211u;
        memcpy(dl_ip1, logits, R * V * sizeof(float));
        memcpy(dl_ip2, logits, R * V * sizeof(float));
        memcpy(dl_sh, logits_shift, R * V * sizeof(float));

        double s_oop = bcir_asm_avx2_ce_loss_sum_scaled_pool(NULL, R, V, logits, tgt, gvalid, dl_oop, sc);
        double s_ip1 = bcir_asm_avx2_ce_loss_sum_scaled_pool(NULL, R, V, dl_ip1, tgt, gvalid, dl_ip1, sc);
        double s_ip2 = bcir_asm_avx2_ce_loss_sum_scaled_pool(pool2, R, V, dl_ip2, tgt, gvalid, dl_ip2, sc);
        double s_sh  = bcir_asm_avx2_ce_loss_sum_scaled_pool(pool2, R, V, dl_sh,  tgt, gvalid, dl_sh,  sc);

        if (memcmp(&s_oop, &s_ip1, sizeof(double)) != 0 ||
            memcmp(&s_ip1, &s_ip2, sizeof(double)) != 0 ||
            !assert_bit_exact("ce_v4_inplace_oop", dl_ip1, dl_oop, R * V) ||
            !assert_bit_exact("ce_v4_inplace_1T2T", dl_ip2, dl_ip1, R * V)) {
            fprintf(stderr, "FAIL ce_v4 in-place/1T2T: oop=%.17g ip1=%.17g ip2=%.17g\n", s_oop, s_ip1, s_ip2);
            return 0;
        }
        double s_sh_ref = 0.0;
        for (i = 0u; i < R; ++i) {
            if (tgt[i] >= V) continue;
            const float *rw = logits_shift + i * V;
            float mx_i = rw[0];
            for (j = 1u; j < V; ++j) if (rw[j] > mx_i) mx_i = rw[j];
            double sm = 0.0;
            for (j = 0u; j < V; ++j) sm += exp((double)rw[j] - (double)mx_i);
            s_sh_ref += ((double)mx_i - (double)rw[tgt[i]]) + log(sm);
        }
        if (fabs(s_sh - s_sh_ref) / (fabs(s_sh_ref) + 1.0) > 1e-5) {
            fprintf(stderr, "FAIL ce_v4 +1e6f offset cancellation: sh=%.17g ref=%.17g\n", s_sh, s_sh_ref);
            return 0;
        }
        for (i = 0u; i < R * V; ++i) {
            if (!isfinite(dl_sh[i])) {
                fprintf(stderr, "FAIL ce_v4 +1e6f non-finite grad at %zu\n", i);
                return 0;
            }
        }
        free(logits); free(logits_shift); free(dl_oop); free(dl_ip1);
        free(dl_ip2); free(dl_sh); free(tgt); free(sc);
    }

    /* 3. KERN_14 v4: sharp Tropical (max,+) FP64 regime (gap > 42) FD gradcheck + 1T==2T */
    {
        size_t B = 2u, T = 40u, H = 4u, S = 8u, dh = 16u;
        size_t BT = B * T, D = H * dh;
        size_t ws_n = bcir_asm_avx2_mpk_scan_ws_doubles(B, T, H, S, dh);
        double *ws = (double *)malloc(ws_n * sizeof(double));
        float *q = (float *)malloc(BT * D * sizeof(float));
        float *k = (float *)malloc(BT * D * sizeof(float));
        float *v = (float *)malloc(BT * D * sizeof(float));
        float *rpre = (float *)malloc(BT * H * sizeof(float));
        float *tr = (float *)malloc(H * S * S * sizeof(float));
        float *u = (float *)malloc(H * S * dh * sizeof(float));
        float *qn = (float *)malloc(H * sizeof(float));
        float *p0 = (float *)malloc(H * sizeof(float));
        float *br = (float *)malloc(H * sizeof(float));
        float *dy = (float *)malloc(BT * D * sizeof(float));
        float *y1 = (float *)malloc(BT * D * sizeof(float));
        float *y2 = (float *)malloc(BT * D * sizeof(float));
        float *dq1 = (float *)malloc(BT * D * sizeof(float));
        float *dq2 = (float *)malloc(BT * D * sizeof(float));
        float *dk1 = (float *)malloc(BT * D * sizeof(float));
        float *dk2 = (float *)malloc(BT * D * sizeof(float));
        float *dv1 = (float *)malloc(BT * D * sizeof(float));
        float *dv2 = (float *)malloc(BT * D * sizeof(float));
        float *dr1 = (float *)malloc(BT * H * sizeof(float));
        float *dr2 = (float *)malloc(BT * H * sizeof(float));
        float *dt1 = (float *)calloc(H * S * S, sizeof(float));
        float *dt2 = (float *)calloc(H * S * S, sizeof(float));
        float *du1 = (float *)calloc(H * S * dh, sizeof(float));
        float *du2 = (float *)calloc(H * S * dh, sizeof(float));
        float *dqn1 = (float *)calloc(H, sizeof(float));
        float *dqn2 = (float *)calloc(H, sizeof(float));
        float *dp01 = (float *)calloc(H, sizeof(float));
        float *dp02 = (float *)calloc(H, sizeof(float));
        float *dbr1 = (float *)calloc(H, sizeof(float));
        float *dbr2 = (float *)calloc(H, sizeof(float));
        float *yp = (float *)malloc(BT * D * sizeof(float));
        float *ym = (float *)malloc(BT * D * sizeof(float));
        if (!ws || !q || !k || !v || !rpre || !tr || !u || !qn || !p0 || !br || !dy ||
            !y1 || !y2 || !dq1 || !dq2 || !dk1 || !dk2 || !dv1 || !dv2 || !dr1 || !dr2 ||
            !dt1 || !dt2 || !du1 || !du2 || !dqn1 || !dqn2 || !dp01 || !dp02 ||
            !dbr1 || !dbr2 || !yp || !ym) return 0;

        /* Strong transition/key separation ensures mx - mx2 > 42 -> triggers FP64 Tropical bypass */
        fill_rand(q, BT * D, &seed, 1.0f);
        fill_rand(k, BT * D, &seed, 4.0f);
        fill_rand(v, BT * D, &seed, 0.8f);
        fill_rand(rpre, BT * H, &seed, 0.5f);
        fill_rand(tr, H * S * S, &seed, 60.0f);
        fill_rand(u, H * S * dh, &seed, 4.0f);
        fill_rand(qn, H, &seed, 0.5f);
        fill_rand(p0, H, &seed, 0.5f);
        fill_rand(br, H, &seed, 0.5f);
        fill_rand(dy, BT * D, &seed, 0.5f);

        bcir_asm_avx2_mpk_scan_fwd_pool(NULL,  B, T, H, S, dh, q, k, v, rpre, tr, u, qn, p0, br, y1, ws);
        bcir_asm_avx2_mpk_scan_fwd_pool(pool2, B, T, H, S, dh, q, k, v, rpre, tr, u, qn, p0, br, y2, ws);
        if (!assert_bit_exact("mpk_v4_tropical_y_1T2T", y2, y1, BT * D)) return 0;

        bcir_asm_avx2_mpk_scan_bwd_pool(NULL,  B, T, H, S, dh, q, k, v, rpre, tr, u, qn, p0, br, dy,
                                        dq1, dk1, dv1, dr1, dt1, du1, dqn1, dp01, dbr1, ws);
        bcir_asm_avx2_mpk_scan_bwd_pool(pool2, B, T, H, S, dh, q, k, v, rpre, tr, u, qn, p0, br, dy,
                                        dq2, dk2, dv2, dr2, dt2, du2, dqn2, dp02, dbr2, ws);
        if (!assert_bit_exact("mpk_v4_tropical_dq_1T2T", dq2, dq1, BT * D) ||
            !assert_bit_exact("mpk_v4_tropical_dk_1T2T", dk2, dk1, BT * D) ||
            !assert_bit_exact("mpk_v4_tropical_dv_1T2T", dv2, dv1, BT * D) ||
            !assert_bit_exact("mpk_v4_tropical_dr_1T2T", dr2, dr1, BT * H) ||
            !assert_bit_exact("mpk_v4_tropical_dt_1T2T", dt2, dt1, H * S * S) ||
            !assert_bit_exact("mpk_v4_tropical_du_1T2T", du2, du1, H * S * dh)) return 0;

        /* Central FD gradcheck on v, q, rpre under sharp Tropical regime */
        struct { const char *name; float *param; const float *grad; size_t len; } tchk[3] = {
            {"v", v, dv1, BT * D}, {"q", q, dq1, BT * D}, {"rpre", rpre, dr1, BT * H}
        };
        for (i = 0u; i < 3u; ++i) {
            double num_err2 = 0.0, num_ref2 = 0.0;
            for (j = 0u; j < 6u; ++j) {
                size_t idx = (j * 97u + 5u) % tchk[i].len;
                float orig = tchk[i].param[idx];
                float xp = orig + 1e-2f, xm = orig - 1e-2f;
                double delta = (double)xp - (double)xm;
                tchk[i].param[idx] = xp;
                bcir_asm_avx2_mpk_scan_fwd_pool(NULL, B, T, H, S, dh, q, k, v, rpre, tr, u, qn, p0, br, yp, ws);
                tchk[i].param[idx] = xm;
                bcir_asm_avx2_mpk_scan_fwd_pool(NULL, B, T, H, S, dh, q, k, v, rpre, tr, u, qn, p0, br, ym, ws);
                tchk[i].param[idx] = orig;
                double lp = 0.0, lm = 0.0;
                for (c = 0u; c < BT * D; ++c) {
                    lp += (double)yp[c] * (double)dy[c];
                    lm += (double)ym[c] * (double)dy[c];
                }
                double fd = (lp - lm) / delta;
                double df = (double)tchk[i].grad[idx] - fd;
                num_err2 += df * df;
                num_ref2 += fd * fd;
            }
            if (sqrt(num_err2 / (num_ref2 + 1e-18)) > 5e-3) {
                fprintf(stderr, "FAIL mpk_v4 tropical FD[%s]: rel=%g\n",
                        tchk[i].name, sqrt(num_err2 / (num_ref2 + 1e-18)));
                return 0;
            }
        }
        for (i = 0u; i < BT * D; ++i) {
            if (!isfinite(y1[i]) || !isfinite(dq1[i]) || !isfinite(dk1[i]) || !isfinite(dv1[i])) {
                fprintf(stderr, "FAIL mpk_v4 tropical non-finite output/grad\n");
                return 0;
            }
        }
        free(ws); free(q); free(k); free(v); free(rpre); free(tr); free(u);
        free(qn); free(p0); free(br); free(dy); free(y1); free(y2);
        free(dq1); free(dq2); free(dk1); free(dk2); free(dv1); free(dv2);
        free(dr1); free(dr2); free(dt1); free(dt2); free(du1); free(du2);
        free(dqn1); free(dqn2); free(dp01); free(dp02); free(dbr1); free(dbr2);
        free(yp); free(ym);
    }

    /* 4. KERN_16 v4: Tropical (max,+) block pruning verification + ragged multi-slab (T=300 > 288) */
    {
        size_t B = 2u, T = 96u, H = 6u, HKV = 2u, dh = 64u;
        float scale = 1.0f / sqrtf((float)dh);
        size_t nq = B * T * H * dh, nk = B * T * HKV * dh;
        float *q = (float *)malloc(nq * sizeof(float));
        float *k = (float *)malloc(nk * sizeof(float));
        float *v = (float *)malloc(nk * sizeof(float));
        float *dout = (float *)malloc(nq * sizeof(float));
        float *o1 = (float *)malloc(nq * sizeof(float));
        float *o2 = (float *)malloc(nq * sizeof(float));
        float *lse1 = (float *)malloc(B * H * T * sizeof(float));
        float *lse2 = (float *)malloc(B * H * T * sizeof(float));
        float *dq1 = (float *)malloc(nq * sizeof(float));
        float *dq2 = (float *)malloc(nq * sizeof(float));
        float *dk1 = (float *)malloc(nk * sizeof(float));
        float *dk2 = (float *)malloc(nk * sizeof(float));
        float *dv1 = (float *)malloc(nk * sizeof(float));
        float *dv2 = (float *)malloc(nk * sizeof(float));
        if (!q || !k || !v || !dout || !o1 || !o2 || !lse1 || !lse2 ||
            !dq1 || !dq2 || !dk1 || !dk2 || !dv1 || !dv2) return 0;

        /* Create block-structured sharp Q/K where later keys strongly align with queries
         * while early key blocks are opposite-sign -> guarantees interior Tropical pruning! */
        fill_rand(q, nq, &seed, 0.25f);
        fill_rand(k, nk, &seed, 0.25f);
        fill_rand(v, nk, &seed, 0.5f);
        fill_rand(dout, nq, &seed, 0.5f);
        for (b = 0u; b < B; ++b) {
            for (t = 0u; t < T; ++t) {
                float sign = (t >= 32u) ? 4.0f : -4.0f;
                for (h = 0u; h < H; ++h) {
                    float *qt = q + ((b * T + t) * H + h) * dh;
                    for (c = 0u; c < dh; ++c) qt[c] += 4.0f;
                }
                for (h = 0u; h < HKV; ++h) {
                    float *kt = k + ((b * T + t) * HKV + h) * dh;
                    for (c = 0u; c < dh; ++c) kt[c] += sign;
                }
            }
        }

        uint64_t ft = 0u, fp = 0u, bt = 0u, bp = 0u;
        bcir_asm_avx2_flash_gqa_prune_stats(NULL, NULL, NULL, NULL, 1);
        bcir_asm_avx2_flash_gqa_fwd_pool(NULL,  B, T, H, HKV, dh, scale, q, k, v, o1, lse1);
        bcir_asm_avx2_flash_gqa_bwd_pool(NULL,  B, T, H, HKV, dh, scale, q, k, v, o1, lse1, dout, dq1, dk1, dv1);
        bcir_asm_avx2_flash_gqa_prune_stats(&ft, &fp, &bt, &bp, 1);

        if ((bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA) != 0) {
            if (ft == 0u || fp == 0u || bt == 0u || bp == 0u) {
                fprintf(stderr, "FAIL flash_gqa_v4 tropical pruning not triggered: fwd=%llu/%llu bwd=%llu/%llu\n",
                        (unsigned long long)fp, (unsigned long long)ft,
                        (unsigned long long)bp, (unsigned long long)bt);
                return 0;
            }
        }

        bcir_asm_avx2_flash_gqa_fwd_pool(pool2, B, T, H, HKV, dh, scale, q, k, v, o2, lse2);
        bcir_asm_avx2_flash_gqa_bwd_pool(pool2, B, T, H, HKV, dh, scale, q, k, v, o1, lse1, dout, dq2, dk2, dv2);
        if (!assert_bit_exact("flash_v4_trop_o_1T2T", o2, o1, nq) ||
            !assert_bit_exact("flash_v4_trop_lse_1T2T", lse2, lse1, B * H * T) ||
            !assert_bit_exact("flash_v4_trop_dq_1T2T", dq2, dq1, nq) ||
            !assert_bit_exact("flash_v4_trop_dk_1T2T", dk2, dk1, nk) ||
            !assert_bit_exact("flash_v4_trop_dv_1T2T", dv2, dv1, nk)) return 0;

        /* Exact FP64 analytical reference (verifies 0-drift under Tropical pruning) */
        double *o_ref  = (double *)calloc(nq, sizeof(double));
        double *dq_ref = (double *)calloc(nq, sizeof(double));
        double *dk_ref = (double *)calloc(nk, sizeof(double));
        double *dv_ref = (double *)calloc(nk, sizeof(double));
        if (!o_ref || !dq_ref || !dk_ref || !dv_ref) return 0;
        size_t groups = H / HKV;
        for (b = 0u; b < B; ++b) {
            for (h = 0u; h < H; ++h) {
                size_t kv_h = h / groups;
                for (t = 0u; t < T; ++t) {
                    const float *qt  = q + ((b * T + t) * H + h) * dh;
                    const float *dot = dout + ((b * T + t) * H + h) * dh;
                    double sc_v[96], pv[96], mx = -1e300, z = 0.0;
                    for (j = 0u; j <= t; ++j) {
                        const float *kj = k + ((b * T + j) * HKV + kv_h) * dh;
                        double s = 0.0;
                        for (c = 0u; c < dh; ++c) s += (double)qt[c] * (double)kj[c];
                        sc_v[j] = s * (double)scale;
                        if (sc_v[j] > mx) mx = sc_v[j];
                    }
                    for (j = 0u; j <= t; ++j) { pv[j] = exp(sc_v[j] - mx); z += pv[j]; }
                    for (j = 0u; j <= t; ++j) pv[j] /= z;
                    double *ot = o_ref + ((b * T + t) * H + h) * dh;
                    for (j = 0u; j <= t; ++j) {
                        const float *vj = v + ((b * T + j) * HKV + kv_h) * dh;
                        for (c = 0u; c < dh; ++c) ot[c] += pv[j] * (double)vj[c];
                    }
                    double Dval = 0.0;
                    for (c = 0u; c < dh; ++c) Dval += (double)dot[c] * ot[c];
                    double *dqt = dq_ref + ((b * T + t) * H + h) * dh;
                    for (j = 0u; j <= t; ++j) {
                        const float *kj = k + ((b * T + j) * HKV + kv_h) * dh;
                        const float *vj = v + ((b * T + j) * HKV + kv_h) * dh;
                        double *dkj = dk_ref + ((b * T + j) * HKV + kv_h) * dh;
                        double *dvj = dv_ref + ((b * T + j) * HKV + kv_h) * dh;
                        double dpv = 0.0;
                        for (c = 0u; c < dh; ++c) {
                            dpv += (double)dot[c] * (double)vj[c];
                            dvj[c] += pv[j] * (double)dot[c];
                        }
                        double ds = pv[j] * (dpv - Dval) * (double)scale;
                        for (c = 0u; c < dh; ++c) {
                            dqt[c] += ds * (double)kj[c];
                            dkj[c] += ds * (double)qt[c];
                        }
                    }
                }
            }
        }
        double eo = 0.0, ro = 0.0, edq = 0.0, rdq = 0.0, edk = 0.0, rdk = 0.0, edv = 0.0, rdv = 0.0;
        for (i = 0u; i < nq; ++i) {
            double d0 = (double)o1[i] - o_ref[i];   eo  += d0 * d0; ro  += o_ref[i]  * o_ref[i];
            double d1 = (double)dq1[i] - dq_ref[i]; edq += d1 * d1; rdq += dq_ref[i] * dq_ref[i];
        }
        for (i = 0u; i < nk; ++i) {
            double d2 = (double)dk1[i] - dk_ref[i]; edk += d2 * d2; rdk += dk_ref[i] * dk_ref[i];
            double d3 = (double)dv1[i] - dv_ref[i]; edv += d3 * d3; rdv += dv_ref[i] * dv_ref[i];
        }
        /* At |score| ~ 128..185 (4.0 * 4.0 * 64 / 8), 1 FP32 ULP of score is ~1.5e-5. */
        if (sqrt(eo / (ro + 1e-30)) > 3e-5 || sqrt(edq / (rdq + 1e-30)) > 5e-5 ||
            sqrt(edk / (rdk + 1e-30)) > 5e-5 || sqrt(edv / (rdv + 1e-30)) > 5e-5) {
            fprintf(stderr, "FAIL flash_v4 tropical FP64 parity: o=%g dq=%g dk=%g dv=%g\n",
                    sqrt(eo / (ro + 1e-30)), sqrt(edq / (rdq + 1e-30)),
                    sqrt(edk / (rdk + 1e-30)), sqrt(edv / (rdv + 1e-30)));
            return 0;
        }
        free(q); free(k); free(v); free(dout); free(o1); free(o2); free(lse1); free(lse2);
        free(dq1); free(dq2); free(dk1); free(dk2); free(dv1); free(dv2);
        free(o_ref); free(dq_ref); free(dk_ref); free(dv_ref);

        /* Multi-slab ragged test (T = 300 > 288 slab_rows @ dh = 64) */
        T = 300u; B = 1u; H = 4u; HKV = 2u; dh = 64u;
        nq = B * T * H * dh; nk = B * T * HKV * dh;
        q = (float *)malloc(nq * sizeof(float));
        k = (float *)malloc(nk * sizeof(float));
        v = (float *)malloc(nk * sizeof(float));
        dout = (float *)malloc(nq * sizeof(float));
        o1 = (float *)malloc(nq * sizeof(float));
        o2 = (float *)malloc(nq * sizeof(float));
        lse1 = (float *)malloc(B * H * T * sizeof(float));
        lse2 = (float *)malloc(B * H * T * sizeof(float));
        dq1 = (float *)malloc(nq * sizeof(float));
        dq2 = (float *)malloc(nq * sizeof(float));
        dk1 = (float *)malloc(nk * sizeof(float));
        dk2 = (float *)malloc(nk * sizeof(float));
        dv1 = (float *)malloc(nk * sizeof(float));
        dv2 = (float *)malloc(nk * sizeof(float));
        if (!q || !k || !v || !dout || !o1 || !o2 || !lse1 || !lse2 ||
            !dq1 || !dq2 || !dk1 || !dk2 || !dv1 || !dv2) return 0;
        fill_rand(q, nq, &seed, 0.4f);
        fill_rand(k, nk, &seed, 0.4f);
        fill_rand(v, nk, &seed, 0.4f);
        fill_rand(dout, nq, &seed, 0.4f);
        bcir_asm_avx2_flash_gqa_fwd_pool(NULL,  B, T, H, HKV, dh, scale, q, k, v, o1, lse1);
        bcir_asm_avx2_flash_gqa_fwd_pool(pool2, B, T, H, HKV, dh, scale, q, k, v, o2, lse2);
        bcir_asm_avx2_flash_gqa_bwd_pool(NULL,  B, T, H, HKV, dh, scale, q, k, v, o1, lse1, dout, dq1, dk1, dv1);
        bcir_asm_avx2_flash_gqa_bwd_pool(pool2, B, T, H, HKV, dh, scale, q, k, v, o1, lse1, dout, dq2, dk2, dv2);
        if (!assert_bit_exact("flash_v4_mslab_o_1T2T", o2, o1, nq) ||
            !assert_bit_exact("flash_v4_mslab_dq_1T2T", dq2, dq1, nq) ||
            !assert_bit_exact("flash_v4_mslab_dk_1T2T", dk2, dk1, nk) ||
            !assert_bit_exact("flash_v4_mslab_dv_1T2T", dv2, dv1, nk)) return 0;
        /* Verify last row (t = 299, inside 2nd slab) against exact FP64 reference */
        for (h = 0u; h < H; ++h) {
            size_t kv_h = h / (H / HKV);
            const float *qt = q + (299u * H + h) * dh;
            double sc_v[300], pv[300], mx = -1e300, z = 0.0;
            for (j = 0u; j <= 299u; ++j) {
                const float *kj = k + (j * HKV + kv_h) * dh;
                double s = 0.0;
                for (c = 0u; c < dh; ++c) s += (double)qt[c] * (double)kj[c];
                sc_v[j] = s * (double)scale;
                if (sc_v[j] > mx) mx = sc_v[j];
            }
            for (j = 0u; j <= 299u; ++j) { pv[j] = exp(sc_v[j] - mx); z += pv[j]; }
            for (j = 0u; j <= 299u; ++j) pv[j] /= z;
            const float *ot = o1 + (299u * H + h) * dh;
            for (c = 0u; c < dh; ++c) {
                double ref_c = 0.0;
                for (j = 0u; j <= 299u; ++j) ref_c += pv[j] * (double)v[(j * HKV + kv_h) * dh + c];
                if (fabs((double)ot[c] - ref_c) > 1e-5) {
                    fprintf(stderr, "FAIL flash_v4 multi-slab t=299 mismatch: got=%g ref=%g\n",
                            (double)ot[c], ref_c);
                    return 0;
                }
            }
        }
        free(q); free(k); free(v); free(dout); free(o1); free(o2); free(lse1); free(lse2);
        free(dq1); free(dq2); free(dk1); free(dk2); free(dv1); free(dv2);
    }

    /* 5. KERN_17 v4: monotonic partial-sum early-exit at DIM = 257 (> 64, ragged) */
    {
        size_t NP = 64u, DIM = 257u, K = 5u;
        int16_t *query = (int16_t *)malloc(DIM * sizeof(int16_t));
        int16_t *pats  = (int16_t *)malloc(NP * DIM * sizeof(int16_t));
        uint8_t *elig  = (uint8_t *)malloc(NP);
        bcir_asm_q15_match got[5], ref[5];
        size_t got_n = 99u, ref_n = 0u;
        if (!query || !pats || !elig) return 0;

        for (c = 0u; c < DIM; ++c) query[c] = (int16_t)(xorshift32(&seed) & 0xFFFFu);
        for (i = 0u; i < NP; ++i) {
            elig[i] = (uint8_t)((i % 5u != 0u) ? 1u : 0u);
            for (c = 0u; c < DIM; ++c) {
                pats[i * DIM + c] = (int16_t)(xorshift32(&seed) & 0xFFFFu);
            }
        }
        /* Plant close matches, ties, and extreme INT16_MIN/MAX distance */
        for (c = 0u; c < DIM; ++c) {
            pats[2u * DIM + c] = query[c];
            pats[7u * DIM + c] = query[c];
            pats[3u * DIM + c] = (query[c] >= 0) ? -32768 : 32767;
        }
        pats[7u * DIM + 256u] = (int16_t)(query[256u] ^ 1);

        if (bcir_asm_avx2_q15_topk(query, pats, elig, NP, DIM, K, got, K, &got_n) != 0) {
            fprintf(stderr, "FAIL q15_v4_early_exit returned error\n");
            return 0;
        }
        for (i = 0u; i < NP; ++i) {
            if (!elig[i]) continue;
            uint64_t dist = 0u;
            for (c = 0u; c < DIM; ++c) {
                int64_t d = (int64_t)query[c] - (int64_t)pats[i * DIM + c];
                dist += (uint64_t)(d * d);
            }
            if (ref_n < K || dist < ref[ref_n - 1u].squared_distance) {
                size_t pos = (ref_n < K) ? ref_n++ : (K - 1u);
                while (pos > 0u && dist < ref[pos - 1u].squared_distance) {
                    ref[pos] = ref[pos - 1u];
                    --pos;
                }
                ref[pos].index = (uint32_t)i;
                ref[pos].squared_distance = dist;
            }
        }
        if (got_n != ref_n) {
            fprintf(stderr, "FAIL q15_v4_early_exit count %zu != %zu\n", got_n, ref_n);
            return 0;
        }
        for (i = 0u; i < got_n; ++i) {
            if (got[i].index != ref[i].index || got[i].squared_distance != ref[i].squared_distance) {
                fprintf(stderr, "FAIL q15_v4_early_exit [%zu]: got=(%u,%llu) ref=(%u,%llu)\n",
                        i, got[i].index, (unsigned long long)got[i].squared_distance,
                        ref[i].index, (unsigned long long)ref[i].squared_distance);
                return 0;
            }
        }
        free(query); free(pats); free(elig);
    }

    /* 6. KERN_21: Q8_0 head-major KV-cache decode parity + sharp stability + 1T==2T */
    {
        size_t H = 6u, HKV = 2u, dh = 64u, ctx_len = 53u, stride = 64u;
        size_t nb = bcir_asm_q8_blocks_per_row(dh);
        float scale = 1.0f / sqrtf((float)dh);
        float *q   = (float *)malloc(H * dh * sizeof(float));
        float *kf  = (float *)malloc(HKV * stride * dh * sizeof(float));
        float *vf  = (float *)malloc(HKV * stride * dh * sizeof(float));
        int8_t *kq = (int8_t *)malloc(HKV * stride * nb * BCIR_ASM_Q8_BLK * sizeof(int8_t));
        float *ksc = (float *)malloc(HKV * stride * nb * sizeof(float));
        int8_t *vq = (int8_t *)malloc(HKV * stride * nb * BCIR_ASM_Q8_BLK * sizeof(int8_t));
        float *vsc = (float *)malloc(HKV * stride * nb * sizeof(float));
        float *o1  = (float *)malloc(H * dh * sizeof(float));
        float *o2  = (float *)malloc(H * dh * sizeof(float));
        if (!q || !kf || !vf || !kq || !ksc || !vq || !vsc || !o1 || !o2) return 0;

        fill_rand(q, H * dh, &seed, 0.8f);
        fill_rand(kf, HKV * stride * dh, &seed, 0.8f);
        fill_rand(vf, HKV * stride * dh, &seed, 0.8f);
        for (h = 0u; h < HKV; ++h) {
            for (t = 0u; t < ctx_len; ++t) {
                size_t row_off = h * stride + t;
                bcir_asm_avx2_q8_kv_pack_row(dh, kf + row_off * dh,
                    kq + row_off * nb * BCIR_ASM_Q8_BLK, ksc + row_off * nb);
                bcir_asm_avx2_q8_kv_pack_row(dh, vf + row_off * dh,
                    vq + row_off * nb * BCIR_ASM_Q8_BLK, vsc + row_off * nb);
            }
        }
        bcir_asm_avx2_gqa_headmajor_q8_decode_pool(NULL,  H, HKV, dh, ctx_len, stride, scale, q, kq, ksc, vq, vsc, o1);
        bcir_asm_avx2_gqa_headmajor_q8_decode_pool(pool2, H, HKV, dh, ctx_len, stride, scale, q, kq, ksc, vq, vsc, o2);
        if (!assert_bit_exact("gqa_hm_q8_decode_1T2T", o2, o1, H * dh)) return 0;

        /* FP64 reference against original FP32 K/V */
        double err2 = 0.0, ref2 = 0.0;
        size_t grp = H / HKV;
        for (h = 0u; h < H; ++h) {
            size_t kv_h = h / grp;
            double sc_v[64], pv[64], mx = -1e300, z = 0.0;
            for (t = 0u; t < ctx_len; ++t) {
                const float *kt = kf + (kv_h * stride + t) * dh;
                double s = 0.0;
                for (c = 0u; c < dh; ++c) s += (double)q[h * dh + c] * (double)kt[c];
                sc_v[t] = s * (double)scale;
                if (sc_v[t] > mx) mx = sc_v[t];
            }
            for (t = 0u; t < ctx_len; ++t) { pv[t] = exp(sc_v[t] - mx); z += pv[t]; }
            for (t = 0u; t < ctx_len; ++t) pv[t] /= z;
            for (c = 0u; c < dh; ++c) {
                double acc = 0.0;
                for (t = 0u; t < ctx_len; ++t) acc += pv[t] * (double)vf[(kv_h * stride + t) * dh + c];
                double df = (double)o1[h * dh + c] - acc;
                err2 += df * df;
                ref2 += acc * acc;
            }
        }
        if (sqrt(err2 / (ref2 + 1e-30)) > 2.5e-2) {
            fprintf(stderr, "FAIL gqa_hm_q8_decode FP64 parity: rel=%g\n", sqrt(err2 / (ref2 + 1e-30)));
            return 0;
        }
        /* Sharp-logit stress */
        for (i = 0u; i < H * dh; ++i) q[i] *= 25.0f;
        bcir_asm_avx2_gqa_headmajor_q8_decode_pool(NULL,  H, HKV, dh, ctx_len, stride, scale, q, kq, ksc, vq, vsc, o1);
        bcir_asm_avx2_gqa_headmajor_q8_decode_pool(pool2, H, HKV, dh, ctx_len, stride, scale, q, kq, ksc, vq, vsc, o2);
        if (!assert_bit_exact("gqa_hm_q8_decode_sharp_1T2T", o2, o1, H * dh)) return 0;
        for (i = 0u; i < H * dh; ++i) {
            if (!isfinite(o1[i])) {
                fprintf(stderr, "FAIL gqa_hm_q8_decode sharp non-finite\n");
                return 0;
            }
        }
        free(q); free(kf); free(vf); free(kq); free(ksc); free(vq); free(vsc); free(o1); free(o2);
    }

    /* 7. KERN_22: NDT-MEM M_strip=48 chunked LM_Head + in-place CE + dH + dW + ||dW||^2 */
    {
        size_t R = 113u, D = 64u, V = 97u, strip = 48u;
        float *H_in = (float *)malloc(R * D * sizeof(float));
        float *W    = (float *)malloc(V * D * sizeof(float));
        float *Wp_t = (float *)malloc(bcir_asm_avx2_pack_b_kblock_floats(V, D) * sizeof(float));
        float *Wp_n = (float *)malloc(bcir_asm_avx2_pack_b_kblock_floats(D, V) * sizeof(float));
        uint32_t *tgt = (uint32_t *)malloc(R * sizeof(uint32_t));
        float *logits_ref = (float *)malloc(R * V * sizeof(float));
        float *dlog_ref   = (float *)malloc(R * V * sizeof(float));
        float *dh_ref     = (float *)malloc(R * D * sizeof(float));
        float *dw_ref     = (float *)malloc(V * D * sizeof(float));
        float *sbuf       = (float *)malloc(strip * V * sizeof(float));
        double *rl_sc     = (double *)malloc(R * sizeof(double));
        float *dh1        = (float *)malloc(R * D * sizeof(float));
        float *dh2        = (float *)malloc(R * D * sizeof(float));
        float *dw1        = (float *)malloc(V * D * sizeof(float));
        float *dw2        = (float *)malloc(V * D * sizeof(float));
        if (!H_in || !W || !Wp_t || !Wp_n || !tgt || !logits_ref || !dlog_ref ||
            !dh_ref || !dw_ref || !sbuf || !rl_sc || !dh1 || !dh2 || !dw1 || !dw2) return 0;

        fill_rand(H_in, R * D, &seed, 0.75f);
        fill_rand(W, V * D, &seed, 0.5f);
        for (i = 0u; i < R; ++i) tgt[i] = (i % 9u == 0u) ? (uint32_t)(V + 1u) : (uint32_t)(xorshift32(&seed) % V);

        bcir_asm_avx2_pack_b_kblock_pool(pool2, 1, V, D, W, Wp_t);
        bcir_asm_avx2_pack_b_kblock_pool(pool2, 0, D, V, W, Wp_n);

        /* Monolithic reference */
        bcir_tensor_mm_kblock_pool(NULL, 0, 1, R, V, D, 1.0f, H_in, W, 0.0f, logits_ref);
        double loss_ref = bcir_asm_avx2_ce_loss_pool(NULL, R, V, logits_ref, tgt, dlog_ref, rl_sc);
        bcir_tensor_mm_kblock_pool(NULL, 0, 0, R, D, V, 1.0f, dlog_ref, W, 0.0f, dh_ref);
        bcir_tensor_mm_kblock_pool(NULL, 1, 0, V, D, R, 1.0f, dlog_ref, H_in, 0.0f, dw_ref);
        double dw_sq_ref = 0.0;
        for (i = 0u; i < V * D; ++i) dw_sq_ref += (double)dw_ref[i] * (double)dw_ref[i];

        double sq1 = -1.0, sq2 = -2.0;
        double loss1 = bcir_asm_avx2_lmh_ce_strip_pool(NULL,  R, D, V, strip, H_in, Wp_t, Wp_n, tgt, sbuf, rl_sc, dh1, dw1, &sq1);
        double loss2 = bcir_asm_avx2_lmh_ce_strip_pool(pool2, R, D, V, strip, H_in, Wp_t, Wp_n, tgt, sbuf, rl_sc, dh2, dw2, &sq2);

        if (memcmp(&loss1, &loss2, sizeof(double)) != 0 ||
            memcmp(&sq1, &sq2, sizeof(double)) != 0 ||
            !assert_bit_exact("lmh_ce_strip_dh_1T2T", dh2, dh1, R * D) ||
            !assert_bit_exact("lmh_ce_strip_dw_1T2T", dw2, dw1, V * D)) {
            fprintf(stderr, "FAIL lmh_ce_strip 1T!=2T: loss=(%.17g,%.17g) sq=(%.17g,%.17g)\n",
                    loss1, loss2, sq1, sq2);
            return 0;
        }
        if (fabs(loss1 - loss_ref) > 1e-12) {
            fprintf(stderr, "FAIL lmh_ce_strip loss mismatch: got=%.17g ref=%.17g\n", loss1, loss_ref);
            return 0;
        }
        if (!assert_bit_exact("lmh_ce_strip_dh_ref", dh1, dh_ref, R * D)) return 0;
        double edw = 0.0, rdw = 0.0;
        for (i = 0u; i < V * D; ++i) {
            double d = (double)dw1[i] - (double)dw_ref[i];
            edw += d * d;
            rdw += (double)dw_ref[i] * (double)dw_ref[i];
        }
        if (sqrt(edw / (rdw + 1e-30)) > 1e-5 || fabs(sq1 - dw_sq_ref) / (dw_sq_ref + 1e-30) > 1e-5) {
            fprintf(stderr, "FAIL lmh_ce_strip dW parity: rel=%g sq=%.17g ref=%.17g\n",
                    sqrt(edw / (rdw + 1e-30)), sq1, dw_sq_ref);
            return 0;
        }
        free(H_in); free(W); free(Wp_t); free(Wp_n); free(tgt);
        free(logits_ref); free(dlog_ref); free(dh_ref); free(dw_ref);
        free(sbuf); free(rl_sc); free(dh1); free(dh2); free(dw1); free(dw2);
    }

    /* 8. KERN_14 regression: preserve representable FP64 posterior tails (d = -43)
     * across subsequent Markov transitions in both forward and backward passes. */
    {
        const size_t B = 1u, T = 2u, H = 1u, S = 2u, dh = 1u;
        const float q[2] = { -50.0f, 50.0f };
        const float k[2] = { -43.0f, 50.0f };
        const float v[2] = { 1.0f, 2.0f };
        const float rpre[2] = { 0.0f, 0.0f };
        const float trans[4] = { 0.0f, -100.0f, -100.0f, 0.0f };
        const float u[2] = { 0.0f, 1.0f };
        const float qn[1] = { 0.0f };
        const float p0[1] = { 0.0f };
        const float br[1] = { 0.0f };
        float y[2] = { 0.0f, 0.0f };
        bcir_asm_avx2_mpk_scan_fwd_pool(
            NULL, B, T, H, S, dh, q, k, v, rpre, trans, u, qn, p0, br, y, NULL);
        /* Step 0 puts alp[1] = exp(-43) (~2.115e-19); step 1 transition keeps log_pi[1] ~ -43
         * so k[1]=50 drives alp[1] -> 1/(1+exp(-7)) ~ 0.99909 and y[1] ~ 1.4996 (never 0!). */
        if (!isfinite(y[1]) || fabs((double)y[1] - 1.4996) > 5e-3) {
            fprintf(stderr, "FAIL mpk_v4 posterior tail preservation: y[1]=%.8g (expected ~1.4996)\n",
                    (double)y[1]);
            return 0;
        }
        /* Verify analytical backward dL/dk[0] against central finite difference on y[1] */
        size_t ws_n = bcir_asm_avx2_mpk_scan_ws_doubles(B, T, H, S, dh);
        double *ws = (double *)malloc(ws_n * sizeof(double));
        if (!ws) return 0;
        const float dy[2] = { 0.0f, 1.0f };
        float dq[2], dk[2], dv[2], drpre[2], dtrans[4], du[2], dqn[1], dp0[1], dbr[1];
        bcir_asm_avx2_mpk_scan_bwd_pool(
            NULL, B, T, H, S, dh, q, k, v, rpre, trans, u, qn, p0, br, dy,
            dq, dk, dv, drpre, dtrans, du, dqn, dp0, dbr, ws);
        float k_p[2] = { k[0] + 1e-2f, k[1] }, k_m[2] = { k[0] - 1e-2f, k[1] };
        float y_p[2] = { 0.0f, 0.0f }, y_m[2] = { 0.0f, 0.0f };
        bcir_asm_avx2_mpk_scan_fwd_pool(
            NULL, B, T, H, S, dh, q, k_p, v, rpre, trans, u, qn, p0, br, y_p, NULL);
        bcir_asm_avx2_mpk_scan_fwd_pool(
            NULL, B, T, H, S, dh, q, k_m, v, rpre, trans, u, qn, p0, br, y_m, NULL);
        double fd_dk0 = ((double)y_p[1] - (double)y_m[1]) / 2e-2;
        if (!isfinite(dk[0]) || fabs((double)dk[0] - fd_dk0) > 1e-3 * (fabs(fd_dk0) + 1.0)) {
            fprintf(stderr, "FAIL mpk_v4 posterior tail bwd dk[0]=%.8g fd=%.8g\n",
                    (double)dk[0], fd_dk0);
            free(ws);
            return 0;
        }
        free(ws);
    }

    /* 9. KERN_16 v4 regression: catastrophic cancellation in Q.K must never falsely prune
     * an active interior block in either forward or backward. */
    {
        const size_t B = 1u, T = 24u, H = 1u, HKV = 1u, dh = 16u;
        const float scale = 0.6931471805599453f; /* scale * log2(e) == 1.0f */
        float *q    = (float *)calloc(T * dh, sizeof(float));
        float *k    = (float *)calloc(T * dh, sizeof(float));
        float *v    = (float *)calloc(T * dh, sizeof(float));
        float *dout = (float *)calloc(T * dh, sizeof(float));
        float *o    = (float *)calloc(T * dh, sizeof(float));
        float *lse  = (float *)calloc(T, sizeof(float));
        float *dq   = (float *)calloc(T * dh, sizeof(float));
        float *dk   = (float *)calloc(T * dh, sizeof(float));
        float *dv   = (float *)calloc(T * dh, sizeof(float));
        if (!q || !k || !v || !dout || !o || !lse || !dq || !dk || !dv) return 0;

        for (t = 0u; t < T; ++t) {
            for (c = 0u; c < dh; ++c) q[t * dh + c] = 1.0f;
        }
        for (t = 0u; t < 16u; ++t) {
            k[t * dh + 8u]  =  1.0e10f;
            k[t * dh + 9u]  = -128.0f;
            k[t * dh + 10u] = -1.0e10f;
            k[t * dh + 12u] =  128.0f;
            for (c = 0u; c < dh; ++c) v[t * dh + c] = 1.0f;
        }
        for (c = 0u; c < dh; ++c) dout[23u * dh + c] = 1.0f;

        uint64_t ft = 0u, fp = 0u, bt = 0u, bp = 0u;
        bcir_asm_avx2_flash_gqa_prune_stats(NULL, NULL, NULL, NULL, 1);
        bcir_asm_avx2_flash_gqa_fwd_pool(NULL, B, T, H, HKV, dh, scale, q, k, v, o, lse);
        bcir_asm_avx2_flash_gqa_bwd_pool(NULL, B, T, H, HKV, dh, scale, q, k, v, o, lse, dout, dq, dk, dv);
        bcir_asm_avx2_flash_gqa_prune_stats(&ft, &fp, &bt, &bp, 1);

        double sum_dv0 = 0.0;
        for (t = 0u; t < 16u; ++t) sum_dv0 += (double)dv[t * dh];
        if (fp != 0u || bp != 0u || fabs((double)o[23u * dh] - 1.0) > 1e-4 ||
            fabs(sum_dv0 - 1.0) > 1e-4) {
            fprintf(stderr, "FAIL flash_v4 cancellation guard: o[23]=%.6g sum_dv0=%.6g fp=%llu bp=%llu\n",
                    (double)o[23u * dh], sum_dv0, (unsigned long long)fp, (unsigned long long)bp);
            return 0;
        }
        free(q); free(k); free(v); free(dout); free(o); free(lse);
        free(dq); free(dk); free(dv);
    }

    return 1;
}

int main(void) {
    size_t psize = bcir_tensor_pool_size(2u);
    void *pmem = psize ? calloc(1u, psize) : NULL;
    bcir_tensor_pool *pool2 = pmem ? bcir_tensor_pool_init(pmem, psize, 2u) : NULL;

    if (!test_gemm_parity(pool2)) return 1;
    if (!test_swiglu_and_fused_proj(pool2)) return 1;
    if (!test_decoder_train_end_to_end_parity(pool2)) return 1;
    if (!test_rmsnorm_f16c_adamw_gemv(pool2)) return 1;
    if (!test_kv_codesign_and_registry(pool2)) return 1;
    if (!test_adv_mixer_loss_flash_q15(pool2)) return 1;
    if (!test_haswell_v3_q8_prepack_epilogue(pool2)) return 1;
    if (!test_haswell_v4_tropical_q8kv_ndtmem(pool2)) return 1;

    bcir_tensor_pool_stop(pool2);
    free(pmem);
    printf("test_asm_avx2: OK\n");
    return 0;
}
