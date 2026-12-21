/* Private bridge for the pinned #243 corpus builder. All inputs are verified by
 * h2_native.py before this code runs. No generation, tokenizer fit or cache reuse. */
#define main archived_builder_main
#include "build_uc_bpe_corpus.c"
#undef main

static bcir_uc_view image;
static uint8_t *backing;
static bcir_bpe *raw;
static bcir_uc_ranks ranks;
static uint32_t slots[16384], rules[7932 * 3];

int a2_tables(const char *img, const char *hex, const char *der, const char *tokhex,
              const char *first, const char *second, const char *raw_path,
              const uint32_t *merges) {
    size_t n, len, count, bytes;
    uint8_t digest[32], tokenizer[32];
    backing = read_file_all(img, &n);
    uint8_t *data = read_file_all(der, &len);
    uint8_t *spec = read_file_all(raw_path, &bytes);
    bcir_uc_record *rows = calloc(4096, sizeof(*rows));
    tok_str *v = calloc(8192, sizeof(*v));
    bcir_bpe_diag diag;
    if (!backing || !data || !spec || !rows || !v || !parse_hex32(hex, digest) ||
        !parse_hex32(tokhex, tokenizer) ||
        bcir_uc_open(&image, (const uint32_t *)backing, n/4, digest) ||
        bcir_uc_records(&image, data, len, rows, 4096, &count) || count != 2285 ||
        bcir_bpe_load(spec, bytes, NULL, &raw, &diag) != BCIR_BPE_OK) return 0;
    memcpy(rules, merges, sizeof(rules));
    if (bcir_uc_rank(&ranks, rules, 7932, slots, 16384)) return 0;
    for (unsigned i=4; i<8192; ++i) {
        if (i<260) {
            v[i].data = malloc(1);
            if (!v[i].data) return 0;
            v[i].data[0] = (uint8_t)(i-4);
            v[i].len = 1;
        } else {
            const uint32_t *r = rules + 3*(i-260);
            if (r[0] >= i || r[1] >= i || r[2]!=i) return 0;
            tok_str a = v[r[0]], b = v[r[1]];
            v[i].len = a.len + b.len;
            v[i].data = malloc(v[i].len);
            if (!v[i].data) return 0;
            memcpy(v[i].data, a.data, a.len);
            memcpy(v[i].data+a.len, b.data, b.len);
        }
    }
    size_t latin=0, conf=0;
    build_uc_feature_tables(&image, data, len, rows, count, v, 8192,
                            (const uint8_t *)(image.header+8), (const uint8_t *)(image.header+24),
                            tokenizer, first, second, &latin, &conf);
    for (unsigned i=4; i<8192; ++i) free(v[i].data);
    free(v); free(data); free(rows); free(spec);
    return 1;
}

/* A2 compares the exact same complete NFC+LF byte spans under the two tokenizers. */
int a2_encode(int v2, const uint8_t *s, size_t n, uint32_t *ids) {
    size_t got = 0;
    if (!v2) return bcir_bpe_encode(raw,s,n,ids,n,&got)==BCIR_BPE_OK ? (int)got : -1;
    size_t np = 0;
    byte_piece *pieces = segment_uax29_pieces(&image, s, n, &np);
    if (!pieces) return -1;
    uint32_t work[64*5+16];
    for (size_t i=0; i<np; ++i) {
        size_t k = 0;
        if (pieces[i].len>64 || bcir_uc_encode(&ranks,s+pieces[i].start,pieces[i].len,
                                               0,work,ids+got,&k)) {
            free(pieces);
            return -1;
        }
        got += k;
    }
    free(pieces);
    return (int)got;
}

int a2_normalization(const uint8_t *s, size_t n, const uint8_t *expected, size_t len) {
    size_t size = 0;
    uint8_t *actual = uc_normalize_nfc_lf_all(&image, s, n, &size);
    int ok = actual && (size == len) && !memcmp(actual, expected, size);
    free(actual);
    return ok;
}

void a2_free_tables(void) {
    bcir_bpe_free(raw);
    free(backing);
}
