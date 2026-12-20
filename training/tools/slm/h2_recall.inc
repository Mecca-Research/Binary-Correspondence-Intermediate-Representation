/* Included after the pinned study engine. Reuse its exact R0 generator and
 * optimizer. This diagnostic runs no Unicode transfer or auxiliary training. */
static void episode(bcir_sha256 *h, uint64_t *rng, int task, uint32_t *x, uint32_t *y,
                    uint8_t *mask) {
    make_r0_recall_batch(rng, 8, 48, task, x, y, mask);
    bcir_sha256_update(h, (const uint8_t *)x, 384 * sizeof(*x));
    bcir_sha256_update(h, (const uint8_t *)y, 384 * sizeof(*y));
    bcir_sha256_update(h, mask, 384);
}

static void finish_hash(bcir_sha256 *h) {
    uint8_t digest[32];
    bcir_sha256_final(h, digest);
    for (size_t i = 0; i < sizeof(digest); ++i) printf("%02x", digest[i]);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    h2_period = (uint32_t)atoi(argv[1]);
    if (h2_period < 2 || h2_period > 4) return 2;
    if (argc == 2) return run_gradcheck_all(NULL);
    if (argc != 6) return 2;
    uint32_t seed = (uint32_t)atoi(argv[2]);
    uint32_t layers = (uint32_t)atoi(argv[3]);
    if ((layers != 4 && layers != 12) || layers % h2_period) return 2;
    slm_arm_id arm = slm_arm_from_name(argv[4]);
    if (strcmp(argv[4], slm_arm_name(arm))) return 2;
    if (arm != SARM_OPT_B1 && arm != SARM_OPT_H1) return 2;
    uint32_t d = (uint32_t)atoi(argv[5]), heads = d / 32;
    if (d != 64 && d != 128) return 2;
    slm_model_cfg cfg = {
        .arm = arm, .vocab = 256, .d = d, .heads = heads, .kv_heads = heads / 2,
        .hd = 32, .layers = layers, .mla_dc = d / 2, .batch = 8, .seq_len = 48,
        .use_f16c_opt = 1, .rms_eps = 1e-5f, .rope_base = 10000.0f
    };
    cfg.ff = slm_match_ff_for_arm(arm, d, heads, heads / 2, layers, d == 128 ? 256 : 208);
    slm_apply_arm_defaults(&cfg);
    void *storage = malloc(bcir_tensor_pool_size(2));
    if (!storage) return 3;
    bcir_tensor_pool *pool = bcir_tensor_pool_init(storage, bcir_tensor_pool_size(2), 2);
    slm_model m;
    if (!pool || !slm_model_init(&m, &cfg, seed, pool)) return 3;
    act_buf *ab = alloc_acts(&m, 8, 48);
    uint32_t x[384], y[384];
    uint8_t mask[384];
    float *logits = malloc(384 * 256 * sizeof(float));
    if (!ab || !logits) return 3;
    uint64_t rng = 0xA1B2C3D4ULL ^ ((uint64_t)seed * 0x100000001b3ULL);
    bcir_sha256 train_hash, eval_hash;
    bcir_sha256_init(&train_hash);
    bcir_sha256_init(&eval_hash);
    const uint32_t steps = 260, warm = steps / 10 + 1;
    double elapsed = 0;
    for (uint32_t st = 0; st < steps; ++st) {
        float lr = st < warm ? 0.003f * (float)(st + 1) / (float)warm
            : 0.003f * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * (float)(st - warm) /
                                                            (float)(steps - warm))));
        episode(&train_hash, &rng, st % 4, x, y, mask);
        double start = now_s();
        fwd_metrics fm = model_forward_backward(&m, ab, x, y, mask, 8, 48, 1, 0, NULL);
        double norm = adamw_step(&m, lr, 0.01f, 1.0f);
        double dt = now_s() - start;
        if (!isfinite(fm.lm_loss) || !isfinite(norm)) return 4;
        elapsed += dt;
        printf("{\"step\":%u,\"lr\":%.9g,\"loss\":%.12g,\"grad_norm\":%.12g,\"seconds\":%.9g}\n",
               st + 1, lr, fm.lm_loss, norm, dt);
    }
    FILE *file = fopen("final.f32", "wb");
    if (!file || fwrite(m.params, sizeof(float), m.n_params, file) != m.n_params ||
        fclose(file)) return 5;
    rng = 0xDEADBEEF9999ULL ^ (uint64_t)seed;
    for (int task = 0; task < 4; ++task) {
        for (int b = 0; b < 12; ++b) {
            episode(&eval_hash, &rng, task, x, y, mask);
            model_forward_backward(&m, ab, x, NULL, NULL, 8, 48, 0, 0, logits);
            for (int i = 0; i < 384; ++i) if (mask[i]) {
                const float *row = logits + i * 256;
                unsigned best = 0;
                for (unsigned k = 0; k < 256; ++k) {
                    if (!isfinite(row[k])) return 4;
                    if (row[k] > row[best]) best = k;
                }
                printf("{\"task\":%d,\"episode\":%d,\"position\":%d,\"target\":%u,\"prediction\":%u}\n",
                       task, b * 8 + i / 48, i % 48, y[i], best);
            }
        }
    }
    /* Account for the per-position scratch/history buffers outside the
     * original mixer's byte counter, even in arms with no UC features. */
    decode_ctx dc;
    decode_ctx_init(&dc, &m, 4096, 0);
    if (dc.state_bytes_allocated != slm_state_bytes_at_context(&cfg, 4096)) return 6;
    printf("{\"seed\":%u,\"layers\":%u,\"width\":%u,\"ff\":%u,\"params\":%zu,"
           "\"active_params\":%zu,\"mixer_state_4k\":%zu,\"history_4k\":%zu,"
           "\"seconds\":%.9f,\"mixers\":\"", seed, layers, d, cfg.ff, m.n_params,
           m.n_active_params, dc.state_bytes_allocated,
           4096 * (sizeof(*dc.hist_toks) + sizeof(*dc.clause_id) + sizeof(*dc.is_anchor)), elapsed);
    for (uint32_t i = 0; i < layers; ++i)
        putchar(m.lo[i].mix == SMIX_MLA ? 'M' : m.lo[i].mix == SMIX_GDN2 ? 'D' : 'Q');
    printf("\",\"train_sha256\":\"");
    finish_hash(&train_hash);
    printf("\",\"eval_sha256\":\"");
    finish_hash(&eval_hash);
    printf("\"}\n");
    decode_ctx_free(&dc);
    free(logits);
    free_acts(ab, layers);
    slm_model_free(&m);
    bcir_tensor_pool_stop(pool);
    free(storage);
    return 0;
}
