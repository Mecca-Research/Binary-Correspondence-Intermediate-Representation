/* Compile only against the pinned, locally generated study sources. */
#define main archived_main
#include "bcir_kv_train_cli.c"
#undef main

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed: %s\n", #x); exit(2); } } while (0)

static void moments(kv_model *m, int write_mode) {
    FILE *f = fopen("moments.bin", write_mode ? "wb" : "rb");
    CHECK(f);
    size_t n = m->n_params, b = bcir_asm_f16c_blocks(n);
#define XFER(buf, len) CHECK((write_mode ? fwrite(buf, sizeof(*buf), len, f) : fread(buf, sizeof(*buf), len, f)) == len)
    XFER(m->m1_q, n);
    XFER(m->m2_q, n);
    XFER(m->m1_s, b);
    XFER(m->m2_s, b);
#undef XFER
    CHECK(fclose(f) == 0);
}

static void equal_update(const kv_model *m, const kv_model *other) {
    size_t n = m->n_params, b = bcir_asm_f16c_blocks(n);
    CHECK(other->n_params == n && m->step == other->step);
#define SAME(buf, len) CHECK(!memcmp(m->buf, other->buf, len * sizeof(*m->buf)))
    SAME(params, n);
    SAME(m1_q, n);
    SAME(m2_q, n);
    SAME(m1_s, b);
    SAME(m2_s, b);
#undef SAME
}

int main(int argc, char **argv) {
    CHECK(argc == 5);
    int heads = atoi(argv[1]);
    unsigned seed = (unsigned)atoi(argv[2]), steps = (unsigned)atoi(argv[3]);
    CHECK((heads == 0 || heads == 4 || heads == 8) && steps >= 12);
    rcl_set_t data;
    CHECK(!rcl_load(argv[4], &data));
    unsigned batch = 16;
    CHECK(data.T == 256 && data.vocab == 512 && data.n >= steps * batch);
    bcir_tensor_pool *pool = bcir_tensor_pool_create(2);
    CHECK(pool && (bcir_asm_avx2_available() & 3) == 3);
    extern unsigned study_heads;
    study_heads = heads;
    kv_model_cfg c = kv_build_cfg(heads ? KV_ARM_MPK_GQA : KV_ARM_GQA_B0, data.vocab, 128, 4, 352, batch, data.T, 1);
    kv_model m;
    CHECK(!kv_model_init(&m, &c, seed, pool));
    kv_train_ws ws;
    kv_ws_alloc(&ws, &m, batch, data.T);
    unsigned warm = steps / 50 > 10 ? steps / 50 : 10;
    double elapsed = 0;
    FILE *curve = fopen("steps.csv", "w");
    CHECK(curve);
    fprintf(curve, "step,lr,loss,gradient_norm,correct,scored,elapsed_s\n");
    for (unsigned i = 0; i < steps; ++i) {
        size_t off = (size_t)i * batch * data.T;
        float lr = 0.0005f * (i < warm ? (float)(i + 1) / warm :
            (float)(0.55 + 0.45 * cos(3.141592653589793 * (i - warm) / (steps - warm))));
        int restart = i == steps / 2;
        if (restart) {
            CHECK(!kv_model_save(&m, "half.bin"));
            moments(&m, 1);
        }
        uint64_t scored, correct;
        double begin = now_sec();
        double loss = kv_forward_backward(&m, &ws, data.in + off, data.tg + off,
                                          batch, data.T, 1, &scored, &correct);
        double norm = kv_adamw_step(&m, lr, 0.02f, 1.0f);
        elapsed += now_sec() - begin;
        CHECK(isfinite(loss) && isfinite(norm) && scored);
        if (restart) {
            kv_model other;
            CHECK(!kv_model_load(&other, "half.bin", pool) && other.step == i);
            moments(&other, 0);
            double next = kv_forward_backward(&other, &ws, data.in + off, data.tg + off,
                                              batch, data.T, 1, NULL, NULL);
            CHECK(next == loss && kv_adamw_step(&other, lr, 0.02f, 1.0f) == norm);
            equal_update(&m, &other);
            kv_model_free(&m);
            m = other;
            remove("half.bin");
            remove("moments.bin");
        }
        fprintf(curve, "%u,%.9g,%.17g,%.17g,%llu,%llu,%.7f\n", i+1, lr, loss, norm,
                (unsigned long long)correct, (unsigned long long)scored, elapsed);
        if ((i+1) % 50 == 0 || i == 4) {
            fflush(curve);
            fprintf(stderr, "seed %u mpk %d step %u loss %.4f %.1f tok/s\n",
                    seed, heads, i+1, loss, (i+1)*4096 / elapsed);
        }
    }
    CHECK(!fclose(curve) && !kv_model_save(&m, "final.bin"));
    printf("{\"seed\":%u,\"heads\":%u,\"groups\":%u,\"mpk_layers\":%u,\"ff\":%u,"
           "\"params\":%zu,\"non_embedding\":%zu,\"steps\":%u,\"tokens\":%u,"
           "\"state_4k_fp16_bytes\":%zu,\"state_4k_fp32_bytes\":%zu,"
           "\"resume_exact\":true,\"seconds\":%.7f,\"train_tok_s\":%.3f,\"vmhwm_kib\":%zu}\n",
           seed,c.heads,c.kv_heads,heads ? 2 : 0,c.ff,m.n_params,m.n_non_embed_params,steps,steps*4096,
           kv_decode_state_bytes(&c,4096,2),kv_decode_state_bytes(&c,4096,4),
           elapsed,steps*4096/elapsed,read_vmhwm_kb());
    kv_ws_free(&ws, &m);
    kv_model_free(&m);
    bcir_tensor_pool_destroy(pool);
    rcl_free(&data);
    return 0;
}
