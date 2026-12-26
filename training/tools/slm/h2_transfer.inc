/* Single-model, single-caller research bridge. h2_native.py inserts the same
 * input hook into full forward and decode. The tied LM head stays untouched. */
static slm_model net, resolver;
static act_buf *acts;
static void *storage;
static bcir_tensor_pool *pool;

int a2_open(const char *image_path, const char *sha, const char *lut) {
    resolver.cfg.vocab = 8192;
    storage = malloc(bcir_tensor_pool_size(2));
    if (!storage || !load_global_uc_view(image_path, sha) || !slm_load_uc_lut(&resolver,lut)) return 0;
    pool = bcir_tensor_pool_init(storage,bcir_tensor_pool_size(2),2);
    return pool != NULL;
}

void a2_close(void) {
    free(resolver.uc_lut); free(g_uc_img_buf);
    bcir_tensor_pool_stop(pool);
    free(storage);
}

int a2_rows(const uint32_t *x, uint32_t B, uint32_t T, bcir_uc_tok_feat *out) {
    for (uint32_t b=0; b<B; ++b) {
        const uint32_t *s = x+(size_t)b*T;
        for (uint32_t t=0; t<T; ++t) {
            if (s[t]>=8192) return 0;
            bcir_uc_tok_feat tmp;
            *out++ = *resolve_causal_feat(&resolver,s,t,&tmp);
        }
    }
    return 1;
}

int a2_start(int h1, uint32_t seed, char *schedule, uint32_t *ff) {
    slm_model_cfg cfg = {
        .arm=h1 ? SARM_OPT_H1 : SARM_OPT_B1, .vocab=8192, .d=128, .heads=4, .kv_heads=2,
        .hd=32, .layers=4, .mla_dc=64, .batch=8, .seq_len=16,
        .use_f16c_opt=0, .rms_eps=1e-5f, .rope_base=10000.0f
    };
    *ff = cfg.ff = slm_match_ff_for_arm(cfg.arm,128,4,2,4,128);
    slm_apply_arm_defaults(&cfg);
    if (!slm_model_init(&net,&cfg,seed+500,pool)) return 0;
    for (int i=0;i<4;++i)
        schedule[i] = net.lo[i].mix==SMIX_MLA ? 'M' : net.lo[i].mix==SMIX_GDN2 ? 'D' : 'Q';
    acts = alloc_acts(&net,8,16);
    return acts && net.m1 && net.m2 ? (int)net.n_params : 0;
}

void a2_stop(void) {
    free_acts(acts,4);
    slm_model_free(&net);
}

float *a2_state(int group) {
    return group == 0 ? net.params : group == 1 ? net.m1 : net.m2;
}

uint64_t a2_step(void) { return net.step; }

double a2_batch(uint32_t B, uint32_t T, const uint32_t *x, const uint32_t *y,
                const uint8_t *mask, float *delta, uint8_t *skip, float *dx,
                float *logits, int backward, float lr, double *norm) {
    if (B==0 || B>8 || T==0 || T>16) return NAN;
    a2_delta=delta; a2_skip=skip; a2_dx=dx;
    fwd_metrics fm = model_forward_backward(&net,acts,x,y,mask,B,T,backward,0,logits);
    *norm = backward && lr>0 ? adamw_step(&net,lr,0.01f,1.0f) : 0;
    a2_delta=NULL;
    return y ? fm.lm_loss : 0;
}

void a2_cached(uint32_t T, const uint32_t *x, float *delta, uint8_t *skip, float *logits) {
    decode_ctx dc;
    decode_ctx_init(&dc,&net,T,0);
    dc.use_f16c=0;
    decode_ctx_reset(&dc);
    a2_delta=delta; a2_skip=skip;
    for (uint32_t i=0;i<T;++i) decode_step_1tok(&dc,x[i],i,logits+(size_t)i*8192);
    a2_delta=NULL;
    decode_ctx_free(&dc);
}
