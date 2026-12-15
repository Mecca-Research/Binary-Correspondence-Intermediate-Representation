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

int main(void) {
    size_t psize = bcir_tensor_pool_size(2u);
    void *pmem = psize ? calloc(1u, psize) : NULL;
    bcir_tensor_pool *pool2 = pmem ? bcir_tensor_pool_init(pmem, psize, 2u) : NULL;

    if (!test_gemm_parity(pool2)) return 1;
    if (!test_swiglu_and_fused_proj(pool2)) return 1;
    if (!test_decoder_train_end_to_end_parity(pool2)) return 1;
    if (!test_rmsnorm_f16c_adamw_gemv(pool2)) return 1;

    bcir_tensor_pool_stop(pool2);
    free(pmem);
    printf("test_asm_avx2: OK\n");
    return 0;
}
