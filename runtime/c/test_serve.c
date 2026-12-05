/*===- test_serve.c - the serving control plane: contracts, and a driver for the oracle's comparison ------===
 *
 *   test_serve          the contracts the oracle cannot state: a page table with too few page records says how
 *                       many it needs and writes nothing, page arithmetic past 64 bits is refused, the DFA's
 *                       layout and order laws, its transition bound, every NULL. Prints `test_serve: OK`.
 *   test_serve FILE     one request per line, as bcir/tests/test_c_serve.py writes them:
 *                         `bank CAP TILE ALIGN`, `reset`                 the banks (no output)
 *                         `kv NL KVDIM CAP PSIZE BANK RID`             -> `ok NPAGES ROWELEMS PAGEBYTES` | `ERR C P B`
 *                         `append`                                     -> `ok POS` | `ERR C`
 *                         `pageof POS`, `evict P`                      -> `ok P`, `ok OFFSET` | `ERR C`
 *                         `state`                                      -> `pos N RID:MAP:DATA:LIVE ...`
 *                         `dfa VOCAB START N K T:S ... K T:S ...`      -> `check BITS`
 *                         `step STATE L0 L1 ...`                       -> `ok TOKEN NEXT` | `ERR C`
 *                         `scope T*8 TIER*14 THETA*8 POLICY*12 NW W...` the session scope (no output)
 *                         `measured N OP:COUNT:CODE:Q8 ...`            the measured table (no output)
 *                         `session NL PL MN BATCHED`                   -> `ok HEX` | `ERR C WHY`
 *                         `certify NL PL MN`                           -> `ok BATCHED SEQUENTIAL ADMITTED` | `ERR C WHY`
 *                       decimal, the logits as C99 strtof reads them (hexadecimal, nan, inf).
 *===----------------------------------------------------------------------===*/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bcir_serve.h"

static int failures;
#define CHECK(cond)                                                                                  \
  do {                                                                                               \
    if (!(cond)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; }          \
  } while (0)

static uint32_t big_tokens[BCIR_DFA_MAX_TRANSITIONS + 1u], big_next[BCIR_DFA_MAX_TRANSITIONS + 1u];

static void contracts(void) {
  const bcir_dma_bank banks[2] = {{1u << 20, 16, 64}, {UINT64_MAX, 1, 1}};
  bcir_kv_page pages[8], none[1];
  bcir_kv_table t;
  uint32_t bad = 7;
  unsigned bits = 7;
  /* 2 layers x kv_dim 8: 32 elements a row, 16-row pages of 2 KiB */
  CHECK(bcir_kv_init(&t, 2, 8, 32, 16, banks, 2, 0, 7000, pages, 8, &bad, &bits) == BCIR_KV_OK);
  CHECK(t.n_pages == 2 && t.row_elems == 32 && t.page_bytes == 2048 && pages[1].rid == 7001 && bad == 0);
  /* too few page records: the count it needs, nothing written */
  memset(none, 0xEE, sizeof none);
  CHECK(bcir_kv_init(&t, 2, 8, 32, 8, banks, 2, 0, 7000, none, 1, &bad, &bits) == BCIR_KV_ERR_SPACE && bad == 4);
  CHECK(none[0].rid == 0xEEEEEEEEu && t.n_pages == 2);
  /* a page that fragments the tile: refused before anything is written */
  CHECK(bcir_kv_init(&t, 2, 8, 30, 15, banks, 2, 0, 7000, pages, 8, &bad, &bits) == BCIR_KV_ERR_VIEW && bad == 0 &&
        bits == BCIR_DMA_BAD_TILE_OUTER);
  CHECK(t.n_pages == 2 && t.page_size == 16);
  /* page arithmetic past 64 bits: refused as overflow, on the page that leaves 64 bits */
  CHECK(bcir_kv_init(&t, 0xFFFFFFFFu, 0xFFFFFFFFu, 4, 1, banks, 2, 1, 7000, pages, 8, &bad, &bits) ==
            BCIR_KV_ERR_VIEW &&
        bad == 0 && bits == BCIR_DMA_BAD_OVERFLOW);
  /* 2**62-byte pages: the fourth one's end is 2**64, past what a view can say */
  CHECK(bcir_kv_init(&t, 1u << 31, 1u << 28, 4, 1, banks, 2, 1, 7000, pages, 8, &bad, &bits) == BCIR_KV_ERR_VIEW &&
        bad == 3 && bits == BCIR_DMA_BAD_OVERFLOW);
  /* the last RID: 2**32 - 1 is a page's, one more is not */
  CHECK(bcir_kv_init(&t, 2, 8, 32, 16, banks, 2, 0, UINT32_MAX - 1u, pages, 8, &bad, &bits) == BCIR_KV_OK);
  CHECK(bcir_kv_init(&t, 2, 8, 48, 16, banks, 2, 0, UINT32_MAX - 1u, pages, 8, &bad, &bits) == BCIR_KV_ERR_RID_RANGE);
  CHECK(bcir_kv_init(&t, 2, 8, 32, 16, banks, 2, 0, 7000, pages, 8, &bad, &bits) == BCIR_KV_OK);
  /* every NULL */
  CHECK(bcir_kv_init(NULL, 2, 8, 32, 16, banks, 2, 0, 7000, pages, 8, &bad, &bits) == BCIR_KV_ERR_ARG);
  CHECK(bcir_kv_init(&t, 2, 8, 32, 16, NULL, 2, 0, 7000, pages, 8, &bad, &bits) == BCIR_KV_ERR_ARG);
  CHECK(bcir_kv_init(&t, 2, 8, 32, 16, banks, 2, 0, 7000, NULL, 8, NULL, NULL) == BCIR_KV_ERR_ARG);
  CHECK(bcir_kv_append(NULL) == BCIR_KV_ERR_ARG && bcir_kv_evict(NULL, 0, NULL) == BCIR_KV_ERR_ARG);
  uint32_t page;
  CHECK(bcir_kv_page_of(&t, 0, NULL) == BCIR_KV_ERR_ARG && bcir_kv_page_of(NULL, 0, &page) == BCIR_KV_ERR_ARG);
  bcir_dma_view v;
  CHECK(bcir_kv_view(&t, 0, NULL) == BCIR_KV_ERR_ARG && bcir_kv_view(&t, 2, &v) == BCIR_KV_ERR_NO_PAGE);
  CHECK(bcir_kv_view(&t, 1, &v) == BCIR_KV_OK && v.offset == 2048 && v.shape[0] == 16 && v.strides[0] == 32);

  /* the DFA's layout and order */
  const uint32_t off[3] = {0, 2, 3}, tok[3] = {4, 9, 1}, nxt[3] = {1, 0, 0};
  bcir_token_dfa d = {2, 0, off, tok, nxt};
  CHECK(bcir_dfa_check(&d, 16) == 0);
  CHECK(bcir_dfa_check(NULL, 16) == BCIR_DFA_BAD_LAYOUT);
  const uint32_t falling[3] = {9, 4, 1};
  d.tokens = falling;
  CHECK(bcir_dfa_check(&d, 16) == BCIR_DFA_BAD_ORDER);
  d.tokens = tok;
  const uint32_t from1[3] = {1, 2, 3}, down[3] = {0, 3, 2};
  d.offsets = from1;
  CHECK(bcir_dfa_check(&d, 16) == BCIR_DFA_BAD_LAYOUT);
  d.offsets = down;
  CHECK(bcir_dfa_check(&d, 16) == BCIR_DFA_BAD_LAYOUT);
  d.offsets = off;
  d.next = NULL;
  CHECK(bcir_dfa_check(&d, 16) == BCIR_DFA_BAD_LAYOUT);
  d.next = nxt;
  /* the transition bound: 2**20 transitions are admitted, one more is refused */
  static uint32_t big_off[2];
  for (uint32_t k = 0; k <= BCIR_DFA_MAX_TRANSITIONS; k++) big_tokens[k] = k;
  big_off[1] = BCIR_DFA_MAX_TRANSITIONS;
  bcir_token_dfa b = {1, 0, big_off, big_tokens, big_next};
  CHECK(bcir_dfa_check(&b, BCIR_DFA_MAX_TRANSITIONS) == 0);
  big_off[1] = BCIR_DFA_MAX_TRANSITIONS + 1u;
  CHECK(bcir_dfa_check(&b, BCIR_DFA_MAX_TRANSITIONS + 1u) == BCIR_DFA_BAD_TRANSITIONS);
  big_tokens[BCIR_DFA_MAX_TRANSITIONS] = BCIR_DFA_MAX_TRANSITIONS - 1u; /* a repeat is one transition */
  CHECK(bcir_dfa_check(&b, BCIR_DFA_MAX_TRANSITIONS + 1u) == BCIR_DFA_BAD_DUPLICATE);
  /* a step's ties, NaN and refusals */
  float logits[16] = {0};
  uint32_t token, next;
  CHECK(bcir_dfa_step(&d, 0, logits, 16, &token, &next) == BCIR_DFA_OK && token == 4 && next == 1);
  logits[9] = 1.0f;
  CHECK(bcir_dfa_step(&d, 0, logits, 16, &token, &next) == BCIR_DFA_OK && token == 9 && next == 0);
  logits[4] = NAN;
  CHECK(bcir_dfa_step(&d, 0, logits, 16, &token, &next) == BCIR_DFA_OK && token == 4); /* NaN first: kept */
  const uint32_t empty_off[3] = {0, 0, 1};
  bcir_token_dfa e = {2, 0, empty_off, tok, nxt};
  CHECK(bcir_dfa_step(&e, 0, logits, 16, &token, &next) == BCIR_DFA_ERR_DEADLOCK);
  CHECK(bcir_dfa_step(&e, 2, logits, 16, &token, &next) == BCIR_DFA_ERR_ARG);
  CHECK(bcir_dfa_step(&d, 0, logits, 5, &token, &next) == BCIR_DFA_ERR_ARG); /* token 9 past the logits */
  CHECK(bcir_dfa_step(&d, 0, NULL, 16, &token, &next) == BCIR_DFA_ERR_ARG);
  CHECK(bcir_dfa_step(NULL, 0, logits, 16, &token, &next) == BCIR_DFA_ERR_ARG);
}

/* x86_avx2 under Theta.cool() and PERF: the oracle's certificate of a 3-layer session, 2 prompt tokens and 2 new,
 * is (64, 154) */
static void avx2_scope(bcir_session_scope *sc) {
  static const uint32_t target[8] = {64, 4, 32, 1, 4, 64, 64, 1};
  static const uint32_t tiers[7][2] = {{16, 16}, {32, 48}, {96, 96}, {256, 256}, {64, 192}, {384, 512}, {1024, 4096}};
  static const uint32_t policy[12] = {2, 2, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1};
  memset(sc, 0, sizeof *sc);
  memcpy(sc->target, target, sizeof target);
  memcpy(sc->tiers, tiers, sizeof tiers);
  memcpy(sc->policy, policy, sizeof policy);
  sc->n_widths = 2;
  sc->widths[0] = 1;
  sc->widths[1] = 8;
}

static int all_zero(const uint8_t *p, size_t n) {
  for (size_t k = 0; k < n; k++)
    if (p[k]) return 0;
  return 1;
}

static void session_contracts(void) {
  bcir_session_scope sc;
  avx2_scope(&sc);
  static uint8_t buf[1u << 16];
  bcir_status why = BCIR_OK;
  size_t len = 0;
  /* every NULL, and a measured entry naming neither op */
  CHECK(bcir_session_input(3, 2, 2, 1, &sc, NULL, 0, buf, sizeof buf, NULL, &why) == BCIR_SESSION_ERR_ARG);
  CHECK(bcir_session_input(3, 2, 2, 1, &sc, NULL, 0, buf, sizeof buf, &len, NULL) == BCIR_SESSION_ERR_ARG);
  CHECK(bcir_session_input(3, 2, 2, 1, NULL, NULL, 0, buf, sizeof buf, &len, &why) == BCIR_SESSION_ERR_ARG);
  CHECK(bcir_session_input(3, 2, 2, 1, &sc, NULL, 1, buf, sizeof buf, &len, &why) == BCIR_SESSION_ERR_ARG);
  const bcir_session_measured neither = {2u, 3u, 1u, 128u};
  CHECK(bcir_session_input(3, 2, 2, 1, &sc, &neither, 1, buf, sizeof buf, &len, &why) == BCIR_SESSION_ERR_ARG);
  /* the session's shape: decode_session_module's ValueError */
  CHECK(bcir_session_input(0, 2, 2, 1, &sc, NULL, 0, buf, sizeof buf, &len, &why) == BCIR_SESSION_ERR_SHAPE);
  CHECK(bcir_session_input(3, 0, 2, 1, &sc, NULL, 0, buf, sizeof buf, &len, &why) == BCIR_SESSION_ERR_SHAPE);
  CHECK(bcir_session_input(3, BCIR_KV_MAX_CONTEXT, 1, 1, &sc, NULL, 0, buf, sizeof buf, &len, &why) ==
        BCIR_SESSION_ERR_SHAPE);
  CHECK(bcir_session_input(3, BCIR_KV_MAX_CONTEXT + 1u, 0, 1, &sc, NULL, 0, buf, sizeof buf, &len, &why) ==
        BCIR_SESSION_ERR_SHAPE);
  CHECK(bcir_session_input(3, BCIR_KV_MAX_CONTEXT, 0, 1, &sc, NULL, 0, buf, sizeof buf, &len, &why) ==
        BCIR_SESSION_OK && why == BCIR_OK);
  /* the size first, then a cap one short writes nothing, then the record */
  CHECK(bcir_session_input(3, 2, 2, 1, &sc, NULL, 0, NULL, 0, &len, &why) == BCIR_SESSION_ERR_SPACE);
  size_t size = len;
  CHECK(size == 64u + 168u + 8u + 36u + 8u + 144u + 60u + 16u + 4u + 26u + 4u);
  memset(buf, 0xAB, sizeof buf);
  CHECK(bcir_session_input(3, 2, 2, 1, &sc, NULL, 0, buf, size - 1u, &len, &why) == BCIR_SESSION_ERR_SPACE &&
        len == size && all_zero(buf, size - 1u) && buf[size - 1u] == 0xAB);
  CHECK(bcir_session_input(3, 2, 2, 1, &sc, NULL, 0, buf, size, &len, &why) == BCIR_SESSION_OK && len == size);
  bcir_kp_input in;
  CHECK(bcir_kp_decode_input(buf, len, &in) == BCIR_OK && in.n_claims == 3u && in.n_resources == 4u && in.n_ops == 2u);
  /* a claim count no record holds, a constant past the domain, more widths than the record holds: refused as the
   * oracle's encoder refuses them, the output zeroed */
  memset(buf, 0xAB, sizeof buf);
  CHECK(bcir_session_input(4096, BCIR_KV_MAX_CONTEXT, 0, 1, &sc, NULL, 0, buf, sizeof buf, &len, &why) ==
        BCIR_SESSION_ERR_RECORD && why == BCIR_ERR_PLANNER && len == 0 && all_zero(buf, sizeof buf));
  CHECK(bcir_session_input(4095, BCIR_KV_MAX_CONTEXT, 0, 1, &sc, NULL, 0, buf, sizeof buf, &len, &why) ==
        BCIR_SESSION_OK);
  bcir_session_scope wide = sc;
  wide.target[0] = BCIR_KP_PARAM_MAX + 1u;
  memset(buf, 0xAB, sizeof buf);
  CHECK(bcir_session_input(3, 2, 2, 1, &wide, NULL, 0, buf, sizeof buf, &len, &why) == BCIR_SESSION_ERR_RECORD &&
        why == BCIR_ERR_PLANNER && len == 0 && all_zero(buf, sizeof buf));
  wide = sc;
  wide.n_widths = BCIR_KP_WIDTHS_MAX + 1u;
  CHECK(bcir_session_input(3, 2, 2, 1, &wide, NULL, 0, buf, sizeof buf, &len, &why) == BCIR_SESSION_ERR_RECORD &&
        why == BCIR_ERR_PLANNER);
  /* a measured entry the session reads makes version 1; one it does not read is left out */
  const bcir_session_measured read = {BCIR_SESSION_OP_DECODE, 3u, 1u, 128u}, unread = {BCIR_SESSION_OP_DECODE, 4u, 1u, 128u};
  CHECK(bcir_session_input(3, 2, 2, 1, &sc, &read, 1, buf, sizeof buf, &len, &why) == BCIR_SESSION_OK &&
        len == size + 12u && buf[4] == 1u);
  CHECK(bcir_session_input(3, 2, 2, 1, &sc, &unread, 1, buf, sizeof buf, &len, &why) == BCIR_SESSION_OK &&
        len == size && buf[4] == 0u);
  /* the certificate: the oracle's, its scratch settling within four calls */
  bcir_session_certificate cert;
  size_t need = 0;
  int calls = 0, r = BCIR_SESSION_ERR_SPACE;
  size_t have = 0;
  while (r == BCIR_SESSION_ERR_SPACE && calls++ < 4) {
    CHECK(need <= sizeof buf);
    have = need;
    r = bcir_session_certify(3, 2, 2, &sc, NULL, 0, have ? buf : NULL, have, &need, &cert, &why);
  }
  CHECK(r == BCIR_SESSION_OK && cert.prefill_batched == 64u && cert.prefill_sequential == 154u &&
        bcir_session_admitted(&cert));
  CHECK(bcir_session_certify(3, 2, 2, &sc, NULL, 0, buf, have - 1u, &need, &cert, &why) == BCIR_SESSION_ERR_SPACE &&
        cert.prefill_batched == 0u && cert.prefill_sequential == 0u);
  CHECK(bcir_session_certify(3, 2, 2, &sc, NULL, 0, NULL, 8, &need, &cert, &why) == BCIR_SESSION_ERR_ARG);
  CHECK(bcir_session_certify(3, 2, 2, &sc, NULL, 0, buf, sizeof buf, NULL, &cert, &why) == BCIR_SESSION_ERR_ARG);
  CHECK(bcir_session_certify(0, 2, 2, &sc, NULL, 0, buf, sizeof buf, &need, &cert, &why) == BCIR_SESSION_ERR_SHAPE);
  wide = sc;
  wide.theta[0] = BCIR_KP_THETA_MAX + 1u;
  CHECK(bcir_session_certify(3, 2, 2, &wide, NULL, 0, buf, sizeof buf, &need, &cert, &why) ==
        BCIR_SESSION_ERR_RECORD && why == BCIR_ERR_PLANNER);
  const bcir_session_certificate lose = {155u, 154u}, tie = {154u, 154u}, free_ = {0u, 154u};
  CHECK(!bcir_session_admitted(&lose) && bcir_session_admitted(&tie) && !bcir_session_admitted(&free_) &&
        !bcir_session_admitted(NULL));
}

#define MAX_STATES 256u
#define MAX_ENTRIES 4096u
#define MAX_VOCAB 4096u

static bcir_dma_bank banks[16];
static uint32_t n_banks;
static bcir_kv_page pages[BCIR_KV_MAX_PAGES];
static bcir_kv_table table;
static int have_table;
static uint32_t dfa_off[MAX_STATES + 1u], dfa_tok[MAX_ENTRIES], dfa_next[MAX_ENTRIES];
static bcir_token_dfa dfa;
static float logits[MAX_VOCAB];

static int read_u64(char **p, unsigned long long *v) {
  char *end;
  *v = strtoull(*p, &end, 10);
  if (end == *p) return 0;
  *p = end;
  return 1;
}

#define MAX_MEASURED 64u
static bcir_session_scope scope;
static bcir_session_measured measured[MAX_MEASURED];
static size_t n_measured;

static int read_u32s(char **p, uint32_t *v, size_t n) {
  unsigned long long x;
  for (size_t k = 0; k < n; k++) {
    if (!read_u64(p, &x) || x > UINT32_MAX) return 0;
    v[k] = (uint32_t)x;
  }
  return 1;
}

/* certify with a scratch grown to what each refusal says it needs */
static int certify_line(uint32_t nl, uint32_t pl, uint32_t mn) {
  bcir_session_certificate cert;
  bcir_status why = BCIR_OK;
  size_t need = 0, len = 0;
  void *scratch = NULL;
  int r = BCIR_SESSION_ERR_SPACE, calls = 0;
  while (r == BCIR_SESSION_ERR_SPACE && calls++ < 4) {
    if (need > len) {
      free(scratch);
      scratch = malloc(need);
      if (!scratch) { printf("TOOL out of memory\n"); return 2; }
      len = need;
    }
    r = bcir_session_certify(nl, pl, mn, &scope, measured, n_measured, scratch, len, &need, &cert, &why);
  }
  free(scratch);
  if (r == BCIR_SESSION_ERR_SPACE) { printf("TOOL the scratch did not settle\n"); return 2; }
  if (r) printf("ERR %d %d\n", r, (int)why);
  else
    printf("ok %llu %llu %d\n", (unsigned long long)cert.prefill_batched,
           (unsigned long long)cert.prefill_sequential, bcir_session_admitted(&cert));
  return 0;
}

static int session_line(uint32_t nl, uint32_t pl, uint32_t mn, int batched) {
  bcir_status why = BCIR_OK;
  size_t len = 0;
  int r = bcir_session_input(nl, pl, mn, batched, &scope, measured, n_measured, NULL, 0, &len, &why);
  uint8_t *out = NULL;
  if (r == BCIR_SESSION_ERR_SPACE) {
    out = malloc(len ? len : 1u);
    if (!out) { printf("TOOL out of memory\n"); return 2; }
    size_t cap = len;
    r = bcir_session_input(nl, pl, mn, batched, &scope, measured, n_measured, out, cap, &len, &why);
  }
  if (r) printf("ERR %d %d\n", r, (int)why);
  else {
    printf("ok ");
    for (size_t k = 0; k < len; k++) printf("%02x", out[k]);
    printf("\n");
  }
  free(out);
  return 0;
}

static int drive(const char *path) {
  FILE *f = fopen(path, "r");
  if (!f) { printf("TOOL cannot read the file\n"); return 2; }
  static char line[1 << 16];
  int rc = 0;
  while (fgets(line, sizeof line, f)) {
    char *p = line;
    unsigned long long a[6];
    if (!strncmp(line, "bank ", 5) && n_banks < 16) {
      p += 5;
      if (!read_u64(&p, &a[0]) || !read_u64(&p, &a[1]) || !read_u64(&p, &a[2])) { rc = 2; break; }
      banks[n_banks].capacity = a[0];
      banks[n_banks].native_tile = (uint32_t)a[1];
      banks[n_banks].align = (uint32_t)a[2];
      n_banks++;
    } else if (!strcmp(line, "reset\n")) {
      n_banks = 0;
      have_table = 0;
    } else if (!strncmp(line, "kv ", 3)) {
      p += 3;
      int k = 0;
      while (k < 6 && read_u64(&p, &a[k])) k++;
      if (k != 6) { rc = 2; break; }
      uint32_t bad = 0;
      unsigned bits = 0;
      int r = bcir_kv_init(&table, (uint32_t)a[0], (uint32_t)a[1], (uint32_t)a[2], (uint32_t)a[3], banks, n_banks,
                           (uint32_t)a[4], (uint32_t)a[5], pages, BCIR_KV_MAX_PAGES, &bad, &bits);
      if (r) {
        printf("ERR %d %u %u\n", r, bad, bits);
        have_table = 0;
      } else {
        printf("ok %u %llu %llu\n", table.n_pages, (unsigned long long)table.row_elems,
               (unsigned long long)table.page_bytes);
        have_table = 1;
      }
    } else if (!strcmp(line, "append\n") && have_table) {
      int r = bcir_kv_append(&table);
      if (r) printf("ERR %d\n", r);
      else printf("ok %u\n", table.pos);
    } else if (!strncmp(line, "pageof ", 7) && have_table) {
      p += 7;
      uint32_t page = 0;
      if (!read_u64(&p, &a[0])) { rc = 2; break; }
      int r = bcir_kv_page_of(&table, a[0], &page);
      if (r) printf("ERR %d\n", r);
      else printf("ok %u\n", page);
    } else if (!strncmp(line, "evict ", 6) && have_table) {
      p += 6;
      bcir_dma_view v;
      if (!read_u64(&p, &a[0])) { rc = 2; break; }
      int r = bcir_kv_evict(&table, a[0] > UINT32_MAX ? UINT32_MAX : (uint32_t)a[0], &v);
      if (r) printf("ERR %d\n", r);
      else printf("ok %llu\n", (unsigned long long)v.offset);
    } else if (!strcmp(line, "state\n") && have_table) {
      printf("pos %u", table.pos);
      for (uint32_t k = 0; k < table.n_pages; k++)
        printf(" %u:%u:%u:%u", pages[k].rid, pages[k].map_gen, pages[k].data_gen, pages[k].live);
      printf("\n");
    } else if (!strncmp(line, "dfa ", 4)) {
      p += 4;
      if (!read_u64(&p, &a[0]) || !read_u64(&p, &a[1]) || !read_u64(&p, &a[2]) || a[2] > MAX_STATES) {
        rc = 2;
        break;
      }
      uint32_t e = 0;
      dfa_off[0] = 0;
      for (uint32_t s = 0; s < a[2] && !rc; s++) {
        unsigned long long k, tk, nx;
        if (!read_u64(&p, &k) || e + k > MAX_ENTRIES) { rc = 2; break; }
        for (unsigned long long j = 0; j < k; j++) {
          if (!read_u64(&p, &tk) || *p != ':') { rc = 2; break; }
          p++;
          if (!read_u64(&p, &nx)) { rc = 2; break; }
          dfa_tok[e] = (uint32_t)tk;
          dfa_next[e] = (uint32_t)nx;
          e++;
        }
        dfa_off[s + 1u] = e;
      }
      if (rc) break;
      dfa.n_states = (uint32_t)a[2];
      dfa.start = (uint32_t)a[1];
      dfa.offsets = dfa_off;
      dfa.tokens = dfa_tok;
      dfa.next = dfa_next;
      printf("check %u\n", bcir_dfa_check(&dfa, (uint32_t)a[0]));
    } else if (!strncmp(line, "step ", 5)) {
      p += 5;
      uint32_t vocab = 0, token = 0, next = 0;
      if (!read_u64(&p, &a[0])) { rc = 2; break; }
      for (;;) {
        char *end;
        float x = strtof(p, &end);
        if (end == p) break;
        if (vocab == MAX_VOCAB) { rc = 2; break; }
        logits[vocab++] = x;
        p = end;
      }
      if (rc) break;
      int r = bcir_dfa_step(&dfa, (uint32_t)a[0], logits, vocab, &token, &next);
      if (r) printf("ERR %d\n", r);
      else printf("ok %u %u\n", token, next);
    } else if (!strncmp(line, "scope ", 6)) {
      p += 6;
      uint32_t flat[42];
      if (!read_u32s(&p, flat, 42) || !read_u32s(&p, &scope.n_widths, 1) || scope.n_widths > BCIR_KP_WIDTHS_MAX ||
          !read_u32s(&p, scope.widths, scope.n_widths)) {
        rc = 2;
        break;
      }
      for (unsigned k = 0; k < 8u; k++) scope.target[k] = flat[k];
      for (unsigned k = 0; k < 7u; k++) {
        scope.tiers[k][0] = flat[8u + 2u * k];
        scope.tiers[k][1] = flat[9u + 2u * k];
      }
      for (unsigned k = 0; k < 8u; k++) scope.theta[k] = flat[22u + k];
      for (unsigned k = 0; k < 12u; k++) scope.policy[k] = flat[30u + k];
    } else if (!strncmp(line, "measured ", 9)) {
      p += 9;
      if (!read_u64(&p, &a[0]) || a[0] > MAX_MEASURED) { rc = 2; break; }
      n_measured = (size_t)a[0];
      for (size_t k = 0; k < n_measured && !rc; k++) {
        for (unsigned f = 0; f < 4u; f++) {
          if (!read_u64(&p, &a[f]) || (f < 3u && *p != ':')) { rc = 2; break; }
          if (f < 3u) p++;
        }
        if (rc) break;
        if (a[0] > UINT32_MAX || a[1] > UINT32_MAX || a[2] > 0xFFFFu || a[3] > 0xFFFFu) { rc = 2; break; }
        measured[k].op = (uint32_t)a[0];
        measured[k].count = (uint32_t)a[1];
        measured[k].code = (uint16_t)a[2];
        measured[k].q8 = (uint16_t)a[3];
      }
      if (rc) break;
    } else if (!strncmp(line, "session ", 8)) {
      p += 8;
      uint32_t v[4];
      if (!read_u32s(&p, v, 4) || v[3] > 1u) { rc = 2; break; }
      if ((rc = session_line(v[0], v[1], v[2], (int)v[3]))) break;
    } else if (!strncmp(line, "certify ", 8)) {
      p += 8;
      uint32_t v[3];
      if (!read_u32s(&p, v, 3)) { rc = 2; break; }
      if ((rc = certify_line(v[0], v[1], v[2]))) break;
    } else {
      rc = 2;
      break;
    }
  }
  if (rc) printf("TOOL malformed line\n");
  fclose(f);
  return rc;
}

int main(int argc, char **argv) {
  if (argc == 2) return drive(argv[1]);
  contracts();
  session_contracts();
  if (failures) { printf("test_serve: %d FAILED\n", failures); return 1; }
  printf("test_serve: OK\n");
  return 0;
}
