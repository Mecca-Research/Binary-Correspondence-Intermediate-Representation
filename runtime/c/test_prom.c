/*===- test_prom.c - the Prometheus exposition: contracts, and a driver for the oracle's comparison ---------===
 *
 *   test_prom          the contracts the oracle cannot state: a short output says the text's length and writes
 *                      nothing, names out of order or not UTF-8 refused, a reading without its definition, every
 *                      NULL, and a known snapshot's text. Prints `test_prom: OK`.
 *   test_prom FILE     one request per line, as bcir/tests/test_c_prom.py writes them:
 *                        `prom CHANNEL N SERIES... K SENS... WITNESS`   -> `ok HEX` | `ERR CODE`
 *                        `promt3 CHANNEL N SERIES... K SENS... D DERIVED... WITNESS`   -> the same, with the T3
 *                                                derived rows (`FIELD PRESENT FLOATS V V V V V`, `-` an absent one)
 *                        `otlp CHANNEL N SERIES... K SENS... D DERIVED... WITNESS`   -> the OTLP payload, as
 *                                                promt3 with each SERIES ending `TEMPORALITY MONOTONIC`
 *                        `redfish ID TS` and then a `prom` request's words  -> the Redfish MetricReport of its
 *                                                series (ID and TS in hexadecimal)
 *                        `float HEX`             -> repr of the double whose bits HEX spells
 *                        `derive N V...`         -> `derive PRESENT V V V V V` (derive_field_metrics)
 *                      a VALUE (and an ABS, a derived V) is a decimal integer or `f:HEX`, a double's 64 bits.
 *                      a SERIES `NAME AVAIL HASDEF COUNTER DEFNAME DESC COST PROV UNIT VALUE`, a SENS `SIGNAL ABS`,
 *                      the WITNESS `-` or its eight counters; texts in hexadecimal, `-` for empty.
 *===----------------------------------------------------------------------===*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bcir_prom.h"

static int failures;
#define CHECK(cond)                                                                                  \
  do {                                                                                               \
    if (!(cond)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; }          \
  } while (0)

static bcir_prom_text T(const char *s) {
  bcir_prom_text t = {(const uint8_t *)s, strlen(s)};
  return t;
}

static const char known[] =
    "# HELP bcir_signal_up 1 if the telemetry source is available on this host, else 0 (honest real/unavailable "
    "split).\n"
    "# TYPE bcir_signal_up gauge\n"
    "bcir_signal_up{channel=\"h\\\"1\",cost_dim=\"thermal\",provenance=\"measured\",unit=\"millicelsius\"} 1\n"
    "bcir_signal_up{channel=\"h\\\"1\"} 0\n"
    "# HELP bcir_thermal_die die temp\n"
    "# TYPE bcir_thermal_die gauge\n"
    "bcir_thermal_die{channel=\"h\\\"1\",cost_dim=\"thermal\",provenance=\"measured\",unit=\"millicelsius\"} -5\n";

static void contracts_t3(void) {
  /* repr(float) by hand: the layouts and the specials */
  static const struct {
    double v;
    const char *text;
  } floats[] = {{0.1, "0.1"}, {1e16, "1e+16"}, {1e15, "1000000000000000.0"}, {1e-5, "1e-05"}, {1e-4, "0.0001"},
                {-0.0, "-0.0"}, {2.5, "2.5"}, {1e100, "1e+100"}, {5e-324, "5e-324"}, {123.0, "123.0"}};
  for (size_t k = 0; k < sizeof floats / sizeof floats[0]; k++) {
    uint8_t buf[BCIR_PROM_FLOAT_MAX];
    size_t n = bcir_prom_float(floats[k].v, buf);
    CHECK(n == strlen(floats[k].text) && memcmp(buf, floats[k].text, n) == 0);
  }
  /* derive: NULLs, a negative value, the empty batch, a known batch */
  bcir_prom_derived d;
  memset(&d, 0, sizeof d);
  int64_t vals[4] = {3, 0, 0, 0};
  CHECK(bcir_prom_derive(NULL, 1, &d) == BCIR_PROM_ERR_ARG && bcir_prom_derive(vals, 4, NULL) == BCIR_PROM_ERR_ARG);
  vals[1] = -1;
  CHECK(bcir_prom_derive(vals, 4, &d) == BCIR_PROM_ERR_ARG);
  vals[1] = 0;
  CHECK(bcir_prom_derive(vals, 0, &d) == BCIR_PROM_OK && d.present == 1u && d.value[BCIR_PROM_COUNT] == 0);
  CHECK(bcir_prom_derive(vals, 4, &d) == BCIR_PROM_OK && d.present == 31u && d.value[BCIR_PROM_MAX] == 3 &&
        d.value[BCIR_PROM_AVG] == 1 && d.value[BCIR_PROM_RMS] == 2); /* sqrt(2.25) = 1.5: half to even, 2 */
  /* derived rows out of order, NULL */
  bcir_prom_derived rows[2];
  memset(rows, 0, sizeof rows);
  rows[0].field = T("b"), rows[1].field = T("a");
  size_t len = 0;
  uint8_t out[256];
  CHECK(bcir_prom_write_t3(NULL, 0, T("h"), rows, 2, NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_ORDER);
  CHECK(bcir_prom_write_t3(NULL, 0, T("h"), NULL, 1, NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_ARG);
}

/* The Redfish read: a report the writer wrote reads back to its readings; the oracle's refusals and the C ones. */
static void contracts_redfish_read(void) {
  static uint8_t workspace[1 << 20];
  bcir_prom_reading got[4];
  size_t n = 0;
  const bcir_prom_text units[] = {T("millicelsius"), T("percent")}, dims[] = {T("thermal"), T("energy")};
  const bcir_prom_text known[] = {T("thermal.die")};
  const char *report = "{\"MetricValues\":[{\"MetricId\":\"a\",\"MetricValue\":\"2.5\",\"Oem\":{\"BCIR\":{\"Provenance\":"
                       "\"modeled\",\"Unit\":\"percent\",\"CostDim\":\"energy\"}}},{\"MetricProperty\":\"thermal.die\","
                       "\"MetricId\":\"x\",\"MetricValue\":\" -5 \"},{\"MetricId\":\"skip\",\"MetricValue\":\"1_0\"},"
                       "{\"MetricProperty\":0,\"MetricId\":\"b\",\"MetricValue\":1e2}]}";
  size_t len = strlen(report);
  CHECK(bcir_prom_redfish_read((const uint8_t *)report, len, known, 1, units, 2, dims, 2, workspace, sizeof workspace,
                               got, 4, &n) == BCIR_PROM_OK);
  CHECK(n == 3);
  CHECK(got[0].name.n == 1 && got[0].is_float && got[0].fvalue == 2.5 && got[0].provenance == BCIR_PROM_MODELED &&
        got[0].known == -1 && got[0].unit == 1 && got[0].cost_dim == 1);
  CHECK(got[1].name.n == 11 && !got[1].is_float && got[1].value == -5 && got[1].known == 0 &&
        got[1].provenance == BCIR_PROM_MEASURED);
  CHECK(got[2].name.n == 1 && got[2].name.p[0] == 'b' && got[2].is_float && got[2].fvalue == 100.0);
  /* a short output: the count, nothing written; a short workspace; a member twice; not JSON; every NULL */
  got[0].value = 77;
  CHECK(bcir_prom_redfish_read((const uint8_t *)report, len, known, 1, units, 2, dims, 2, workspace, sizeof workspace,
                               got, 2, &n) == BCIR_PROM_ERR_SPACE && n == 3 && got[0].value == 77);
  CHECK(bcir_prom_redfish_read((const uint8_t *)report, len, known, 1, units, 2, dims, 2, workspace, 64, got, 4, &n) ==
        BCIR_PROM_ERR_WORKSPACE);
  CHECK(bcir_prom_redfish_workspace(len) > 64 && bcir_prom_redfish_workspace(BCIR_PROM_REDFISH_MAX_BYTES + 1u) == 0);
  const char *twice = "{\"MetricValues\":[],\"MetricValues\":[]}";
  CHECK(bcir_prom_redfish_read((const uint8_t *)twice, strlen(twice), NULL, 0, NULL, 0, NULL, 0, workspace,
                               sizeof workspace, got, 4, &n) == BCIR_PROM_ERR_JSON);
  const char *nan = "{\"MetricValues\":[{\"MetricId\":\"x\",\"MetricValue\":NaN}]}";
  CHECK(bcir_prom_redfish_read((const uint8_t *)nan, strlen(nan), NULL, 0, NULL, 0, NULL, 0, workspace, sizeof workspace,
                               got, 4, &n) == BCIR_PROM_ERR_JSON);
  const char *list = "[1, 2]"; /* no report: no readings */
  CHECK(bcir_prom_redfish_read((const uint8_t *)list, strlen(list), NULL, 0, NULL, 0, NULL, 0, workspace,
                               sizeof workspace, got, 4, &n) == BCIR_PROM_OK && n == 0);
  CHECK(bcir_prom_redfish_read(NULL, 4, NULL, 0, NULL, 0, NULL, 0, workspace, sizeof workspace, got, 4, &n) ==
        BCIR_PROM_ERR_ARG);
  CHECK(bcir_prom_redfish_read((const uint8_t *)list, strlen(list), NULL, 0, NULL, 0, NULL, 0, workspace,
                               sizeof workspace, got, 4, NULL) == BCIR_PROM_ERR_ARG);
  /* the doubles a correctly rounded reading gives: the least subnormal, the greatest double, past it, a tie to even */
  const struct {
    const char *text;
    uint64_t bits;
  } doubles[] = {{"\"5e-324\"", 1u}, {"\"2.4703282292062328e-324\"", 1u}, {"\"2.4703282292062327e-324\"", 0u},
                 {"\"1.7976931348623157e308\"", 0x7FEFFFFFFFFFFFFFull}, {"\"9007199254740993\"", 0},
                 {"\"9007199254740993.0\"", 0x4340000000000000ull}, {"\"0.1\"", 0x3FB999999999999Aull},
                 {"\"2.2250738585072011e-308\"", 0x000FFFFFFFFFFFFFull}};
  for (size_t k = 0; k < sizeof doubles / sizeof doubles[0]; ++k) {
    char doc[256];
    snprintf(doc, sizeof doc, "{\"MetricValues\":[{\"MetricId\":\"v\",\"MetricValue\":%s}]}", doubles[k].text);
    CHECK(bcir_prom_redfish_read((const uint8_t *)doc, strlen(doc), NULL, 0, NULL, 0, NULL, 0, workspace,
                                 sizeof workspace, got, 4, &n) == BCIR_PROM_OK && n == 1);
    if (n == 1 && got[0].is_float) {
      uint64_t bits;
      memcpy(&bits, &got[0].fvalue, sizeof bits);
      CHECK(bits == doubles[k].bits);
    } else {
      CHECK(k == 4 && !got[0].is_float && got[0].value == 9007199254740993ll); /* an integer literal stays an int */
    }
  }
}

static void contracts(void) {
  contracts_t3();
  contracts_redfish_read();
  bcir_prom_series s[2];
  memset(s, 0, sizeof s);
  s[0].name = T("thermal.die");
  s[0].available = s[0].has_definition = 1;
  s[0].definition_name = T("thermal.die");
  s[0].description = T("  die\ntemp\n ");
  s[0].cost_dim = T("thermal");
  s[0].provenance = T("measured");
  s[0].unit = T("millicelsius");
  s[0].value = -5;
  s[1].name = T("zz.absent");
  static uint8_t out[4096];
  size_t len = 0;
  CHECK(bcir_prom_write(s, 2, T("h\"1"), NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_OK);
  CHECK(len == strlen(known) && memcmp(out, known, len) == 0);
  /* a short output: the length it needs, nothing written */
  memset(out, 0xEE, sizeof out);
  CHECK(bcir_prom_write(s, 2, T("h\"1"), NULL, 0, NULL, out, len - 1u, &len) == BCIR_PROM_ERR_SPACE &&
        len == strlen(known) && out[0] == 0xEE);
  CHECK(bcir_prom_write(s, 2, T("h\"1"), NULL, 0, NULL, NULL, 0, &len) == BCIR_PROM_ERR_SPACE);
  /* the order, UTF-8, a reading without its definition */
  bcir_prom_series r[2] = {s[1], s[0]};
  CHECK(bcir_prom_write(r, 2, T("h"), NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_ORDER);
  r[0] = s[0];
  r[1] = s[0];
  CHECK(bcir_prom_write(r, 2, T("h"), NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_ORDER);
  r[1] = s[1];
  r[1].name = T("zz\xC0\xAF"); /* an overlong '/' */
  CHECK(bcir_prom_write(r, 2, T("h"), NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_UTF8);
  r[1].name = T("zz\xED\xA0\x80"); /* a surrogate */
  CHECK(bcir_prom_write(r, 2, T("h"), NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_UTF8);
  CHECK(bcir_prom_write(s, 2, T("\xFF"), NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_UTF8);
  r[1] = s[1];
  r[1].available = 1;
  CHECK(bcir_prom_write(r, 2, T("h"), NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_ARG);
  /* a NULL name of a nonzero length, after a name and before one: refused, never read */
  r[0] = s[0];
  r[1] = s[1];
  r[1].name.p = NULL;
  CHECK(bcir_prom_write(r, 2, T("h"), NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_ARG);
  r[1] = s[1];
  r[0].name.p = NULL;
  CHECK(bcir_prom_write(r, 2, T("h"), NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_ARG);
  /* every NULL */
  CHECK(bcir_prom_write(NULL, 2, T("h"), NULL, 0, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_ARG);
  CHECK(bcir_prom_write(s, 2, T("h"), NULL, 1, NULL, out, sizeof out, &len) == BCIR_PROM_ERR_ARG);
  CHECK(bcir_prom_write(s, 2, T("h"), NULL, 0, NULL, out, sizeof out, NULL) == BCIR_PROM_ERR_ARG);
  CHECK(bcir_prom_write(s, 2, T("h"), NULL, 0, NULL, NULL, 8, &len) == BCIR_PROM_ERR_ARG);
  /* counters past 2**63 print unsigned */
  bcir_prom_witness wit = {UINT64_MAX, 0, 0, 0, 0, 0, 0, 0};
  CHECK(bcir_prom_write(NULL, 0, T("h"), NULL, 0, &wit, out, sizeof out, &len) == BCIR_PROM_OK);
  out[len] = 0;
  CHECK(strstr((const char *)out, "bcir_telemetry_accepted{channel=\"h\"} 18446744073709551615\n") != NULL);
  CHECK(strstr((const char *)out, "frames") == NULL && strstr((const char *)out, "bcir_telemetry_blind{channel=\"h\"} 0"));
}

static uint8_t pool[1 << 22];
static size_t pool_used;

static int unhex(char **p, bcir_prom_text *t) {
  char *s = *p;
  while (*s == ' ') s++;
  char *e = s;
  while (*e && *e != ' ' && *e != '\n') e++;
  size_t n = (size_t)(e - s);
  *p = e;
  t->p = pool + pool_used;
  t->n = 0;
  if (n == 1 && *s == '-') return 1;
  if (n % 2u || pool_used + n / 2u > sizeof pool) return 0;
  for (size_t k = 0; k < n; k += 2) {
    unsigned v;
    if (sscanf(s + k, "%2x", &v) != 1) return 0;
    pool[pool_used++] = (uint8_t)v;
  }
  t->n = n / 2u;
  return 1;
}

static int num(char **p, long long *v) {
  char *end;
  *v = strtoll(*p, &end, 10);
  if (end == *p) return 0;
  *p = end;
  return 1;
}

static int fnum(char **p, int *is_float, long long *v, double *f) {
  while (**p == ' ') (*p)++;
  if ((*p)[0] == 'f' && (*p)[1] == ':') {
    char *end;
    unsigned long long bits = strtoull(*p + 2, &end, 16);
    if (end == *p + 2) return 0;
    memcpy(f, &bits, sizeof *f);
    *is_float = 1, *v = 0, *p = end;
    return 1;
  }
  *is_float = 0, *f = 0;
  return num(p, v);
}

static int unum(char **p, unsigned long long *v) {
  char *end;
  *v = strtoull(*p, &end, 10);
  if (end == *p) return 0;
  *p = end;
  return 1;
}

static bcir_prom_series series[4096];
static bcir_prom_sensitivity sens[1024];
static bcir_prom_derived derived[64];
static uint8_t out[1 << 22];

static int redfish_mode;
static bcir_prom_text redfish_id, redfish_ts;

static int request(char *p, int t3, int otlp) {
  bcir_prom_text channel;
  long long n, k, v, nd = 0;
  if (!unhex(&p, &channel) || !num(&p, &n) || n < 0 || n > 4096) return 0;
  for (long long i = 0; i < n; i++) {
    bcir_prom_series *s = &series[i];
    long long a, h, c;
    if (!unhex(&p, &s->name) || !num(&p, &a) || !num(&p, &h) || !num(&p, &c) || !unhex(&p, &s->definition_name) ||
        !unhex(&p, &s->description) || !unhex(&p, &s->cost_dim) || !unhex(&p, &s->provenance) ||
        !unhex(&p, &s->unit) || !fnum(&p, &s->is_float, &v, &s->fvalue))
      return 0;
    s->available = (int)a;
    s->has_definition = (int)h;
    s->counter = (int)c;
    s->value = (int64_t)v;
    long long mono = 0;
    s->temporality.p = NULL, s->temporality.n = 0, s->monotonic = 0;
    if (otlp && (!unhex(&p, &s->temporality) || !num(&p, &mono))) return 0;
    s->monotonic = (int)mono;
  }
  if (!num(&p, &k) || k < 0 || k > 1024) return 0;
  for (long long i = 0; i < k; i++)
    if (!unhex(&p, &sens[i].signal) || !fnum(&p, &sens[i].is_float, &v, &sens[i].fvalue)) return 0;
    else sens[i].abs_delta = (int64_t)v;
  if (t3) {
    long long present, floats;
    if (!num(&p, &nd) || nd < 0 || nd > 64) return 0;
    for (long long i = 0; i < nd; i++) {
      bcir_prom_derived *d = &derived[i];
      memset(d, 0, sizeof *d);
      if (!unhex(&p, &d->field) || !num(&p, &present) || !num(&p, &floats)) return 0;
      d->present = (unsigned)present, d->floats = (unsigned)floats;
      for (int s = 0; s < 5; s++) {
        while (*p == ' ') p++;
        if (*p == '-' && (p[1] == ' ' || p[1] == '\n' || !p[1])) { /* absent (a negative value is a number) */
          p++;
          continue;
        }
        int isf = 0;
        if (!fnum(&p, &isf, &v, &d->fvalue[s])) return 0;
        d->value[s] = (int64_t)v;
      }
    }
  }
  while (*p == ' ') p++;
  bcir_prom_witness wit, *w = NULL;
  if (*p != '-') {
    unsigned long long c[8];
    for (int j = 0; j < 8; j++)
      if (!unum(&p, &c[j])) return 0;
    wit.accepted = c[0], wit.rejected = c[1], wit.dropped = c[2], wit.frames_accepted = c[3];
    wit.frames_rejected = c[4], wit.frames_missing = c[5], wit.frames_reordered = c[6], wit.frames_duplicated = c[7];
    w = &wit;
  }
  size_t len = 0;
  int r = redfish_mode ? bcir_prom_redfish(series, (size_t)n, redfish_id, redfish_ts, out, sizeof out, &len)
         : otlp ? bcir_prom_otlp(series, (size_t)n, channel, derived, (size_t)nd, sens, (size_t)k, w, out, sizeof out,
                                &len)
         : t3 ? bcir_prom_write_t3(series, (size_t)n, channel, derived, (size_t)nd, sens, (size_t)k, w, out, sizeof out,
                                  &len)
             : bcir_prom_write(series, (size_t)n, channel, sens, (size_t)k, w, out, sizeof out, &len);
  if (r) {
    printf("ERR %d\n", r);
    return 1;
  }
  printf("ok ");
  for (size_t j = 0; j < len; j++) printf("%02x", out[j]);
  printf("\n");
  return 1;
}

/* The Redfish read's tables (`redtable K|U|D hex...`: the known definitions' names, Unit.ALL, DIMS), kept across
 * lines, and its answer for one report (`redread hex`): `redread <n>` and each reading as
 * `<name hex>,<i decimal | f double bits hex>,<provenance>,<known>,<unit>,<cost_dim>`, or `redread ERR <status>`. */
static uint8_t table_bytes[1 << 16];
static size_t table_used;
static bcir_prom_text tables[3][512];
static size_t table_n[3];

static int redtable(char *p) {
  int which = *p == 'K' ? 0 : *p == 'U' ? 1 : *p == 'D' ? 2 : -1;
  if (which < 0) return 0;
  ++p;
  table_n[which] = 0;
  for (;;) {
    while (*p == ' ') p++;
    if (!*p || *p == '\n') return 1;
    bcir_prom_text t;
    if (!unhex(&p, &t) || table_n[which] >= 512 || table_used + t.n > sizeof table_bytes) return 0;
    memcpy(table_bytes + table_used, t.p, t.n);
    tables[which][table_n[which]].p = table_bytes + table_used;
    tables[which][table_n[which]++].n = t.n;
    table_used += t.n;
    pool_used = 0;
  }
}

static void redread(const bcir_prom_text *json) {
  static uint8_t workspace[1 << 26];
  static bcir_prom_reading readings[1 << 16];
  size_t n = 0;
  int r = bcir_prom_redfish_read(json->p, json->n, tables[0], table_n[0], tables[1], table_n[1], tables[2], table_n[2],
                                 workspace, sizeof workspace, readings, sizeof readings / sizeof readings[0], &n);
  if (r) {
    printf("redread ERR %d\n", r);
    return;
  }
  printf("redread %lu", (unsigned long)n);
  for (size_t k = 0; k < n; ++k) {
    const bcir_prom_reading *x = &readings[k];
    printf(" ");
    for (size_t j = 0; j < x->name.n; ++j) printf("%02x", x->name.p[j]);
    if (x->is_float) {
      unsigned long long bits;
      memcpy(&bits, &x->fvalue, sizeof bits);
      printf(",f%016llx", bits);
    } else {
      printf(",i%lld", (long long)x->value);
    }
    printf(",%u,%ld,%ld,%ld", x->provenance, x->known, x->unit, x->cost_dim);
  }
  printf("\n");
}

static int drive(const char *path) {
  FILE *f = fopen(path, "r");
  if (!f) { printf("TOOL cannot read the file\n"); return 2; }
  static char line[1 << 22];
  int rc = 0;
  while (fgets(line, sizeof line, f)) {
    pool_used = 0;
    if (!strncmp(line, "float ", 6)) {
      unsigned long long bits = strtoull(line + 6, NULL, 16);
      double d;
      memcpy(&d, &bits, sizeof d);
      uint8_t buf[BCIR_PROM_FLOAT_MAX];
      size_t n = bcir_prom_float(d, buf);
      fwrite(buf, 1, n, stdout);
      printf("\n");
      continue;
    }
    if (!strncmp(line, "derive ", 7)) {
      char *p = line + 7;
      long long n, v;
      static int64_t vals[1 << 16];
      if (!num(&p, &n) || n < 0 || n > (1 << 16)) { rc = 2; break; }
      for (long long i = 0; i < n && !rc; i++) {
        if (!num(&p, &v)) rc = 2;
        vals[i] = (int64_t)v;
      }
      if (rc) break;
      bcir_prom_derived d;
      memset(&d, 0, sizeof d);
      int r = bcir_prom_derive(vals, (size_t)n, &d);
      if (r) printf("derive ERR %d\n", r);
      else {
        printf("derive %u", d.present);
        for (int s = 0; s < 5; s++)
          if ((d.present >> s) & 1u) printf(" %lld", (long long)d.value[s]);
          else printf(" -");
        printf("\n");
      }
      continue;
    }
    if (!strncmp(line, "redtable ", 9)) {
      if (!redtable(line + 9)) { rc = 2; break; }
      continue;
    }
    if (!strncmp(line, "redread ", 8)) {
      char *p = line + 8;
      bcir_prom_text json;
      if (!unhex(&p, &json)) { rc = 2; break; }
      redread(&json);
      continue;
    }
    redfish_mode = 0;
    if (!strncmp(line, "redfish ", 8)) {
      char *p = line + 8;
      if (!unhex(&p, &redfish_id) || !unhex(&p, &redfish_ts)) { rc = 2; break; }
      while (*p == ' ') p++;
      redfish_mode = 1;
      if (strncmp(p, "prom ", 5) || !request(p + 5, 0, 0)) { rc = 2; break; }
      continue;
    }
    int t3 = !strncmp(line, "promt3 ", 7), otlp = !strncmp(line, "otlp ", 5);
    if ((!t3 && !otlp && strncmp(line, "prom ", 5)) ||
        !request(line + (t3 ? 7 : 5), t3 || otlp, otlp)) {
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
  if (failures) { printf("test_prom: %d FAILED\n", failures); return 1; }
  printf("test_prom: OK\n");
  return 0;
}
