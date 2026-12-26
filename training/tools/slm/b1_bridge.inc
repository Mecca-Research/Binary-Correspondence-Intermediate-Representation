/* One private instance per study process. All exported calls use the same B1 weights.
 * Included after the pinned reference engine in a generated translation unit. */
#define API __attribute__((visibility("default")))
static bcir_model net;
static bcir_act_buf *tape;
static decode_ctx cache;
static void *arena;

API size_t study_init(unsigned seed, const float *features) {
    bcir_model_cfg cfg = {0};
    cfg.arm = ARM_B1;
    cfg.vocab = 8192;
    cfg.d = 192;
    cfg.heads = 6;
    cfg.kv_heads = 3;
    cfg.layers = 8;
    cfg.ff = 448;
    cfg.batch = 4;
    cfg.seq_len = 256;
    cfg.rms_eps = 1e-5f;
    cfg.rope_base = 10000.f;
    study_features = features;
    size_t n = bcir_tensor_pool_size(2);
    arena = malloc(n);
    bcir_tensor_pool *pool = arena ? bcir_tensor_pool_init(arena, n, 2) : NULL;
    if (!pool || !bcir_model_init(&net, &cfg, seed, pool)) return 0;
    tape = alloc_acts(&net, 4, 256, 1);
    if (!tape) return 0;
    decode_ctx_init(&cache, &net, 256, 0);
    return net.n_params;
}

API float *study_array(int index) {
    float *parts[] = {net.params, net.m1, net.m2, net.grads, tape->logits};
    return index >= 0 && index < 5 ? parts[index] : NULL;
}

API void study_restore(unsigned step) { net.step = step; }

API double study_batch(const uint32_t *input, const uint32_t *target, unsigned b, unsigned t,
                       int backward, double *rms) {
    if (!b || b > 4 || !t || t > 256 || !input || !target) return NAN;
    for (size_t i = 0; i < b * t; ++i)
        if (input[i] >= 8192 || target[i] >= 8192) return NAN;
    return model_forward_backward(&net, tape, input, target, NULL, b, t, backward, 0, rms);
}

API double study_update(float lr) { return adamw_step(&net, lr, 0.1f, 1.f); }

API int study_decode(unsigned token, unsigned pos, float *out) {
    if (token >= 8192 || pos >= 256 || !out) return 0;
    if (pos == 0) decode_ctx_reset(&cache);
    decode_step_1tok(&cache, token, pos, out);
    return 1;
}

API void study_close(void) {
    bcir_tensor_pool *pool = net.pool;
    decode_ctx_free(&cache);
    free_acts(tape, net.cfg.layers);
    bcir_model_free(&net);
    bcir_tensor_pool_stop(pool);
    free(arena);
    study_features = NULL;
}
