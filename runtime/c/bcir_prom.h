/*===- bcir_prom.h - the telemetry export's Prometheus text exposition --------------------------------------===
 *
 * N13 of the native port audit (docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md): the C twin of
 * bcir/telemetry_export.py's `to_prometheus`, the body a native telemetry or ledger service returns to
 * `GET /metrics` -- octet for octet the oracle's for the same snapshot, so a scrape cannot tell the two rails
 * apart.
 *
 * What it writes, in the oracle's order: the availability block (`bcir_signal_up`, one series a signal, 1 when it
 * reads and 0 when it does not, labelled from its definition when one is known); then for each signal that reads
 * a HELP line (its description, newlines folded and Python's whitespace stripped, or its definition's name), a
 * TYPE line (`counter` for a counter definition, else `gauge`) and its value; then the sensitivity ranking's
 * gauges; then the integrity witness -- the record counters, the frame counters and the frame-order gauge when
 * any frame counter is nonzero, and the `blind` gauge. Metric names are mapped to Prometheus's charset as
 * `sanitize_metric_name` maps them, one `_` a code point outside it; label values escape a backslash, a quote
 * and a newline.
 *
 * bcir_prom_otlp writes the same snapshot as the OTLP push payload, `otlp_to_json`'s bytes.
 *
 * A value is an integer, written as `str(int)` writes it, or a double, written as Python's `repr(float)` writes it
 * (bcir_prom_float: the shortest digits that read back, Gay's mode 0, the oracle's layout). bcir_prom_write_t3 adds
 * the T3 derived gauges (`derived`, one row a DataDNA field, its figures of merit) between the values and the
 * sensitivity ranking, as the oracle does; bcir_prom_derive computes a row from a batch's values as
 * `derive_field_metrics` does. The signals and the derived fields come in the oracle's order: names strictly
 * ascending by octet (code point order), each valid UTF-8; anything else is refused (C only).
 *
 * bcir_prom_redfish_read (runtime/c/bcir_redfish.c) is the other direction: a BMC's Redfish MetricReport read back into
 * readings as `parse_redfish_metric_report` reads it, through the bounded JSON reader both rails share (bcir_jer).
 * Freestanding: <stddef.h> and <stdint.h>, no heap, no libc, no recursion. The caller owns the output; a short one
 * says how long the text is and writes nothing.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_PROM_H
#define BCIR_PROM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  BCIR_PROM_OK = 0,
  BCIR_PROM_ERR_ARG = 1,   /* a NULL, a reading without its definition */
  BCIR_PROM_ERR_ORDER = 2, /* the signals' names not strictly ascending (C only) */
  BCIR_PROM_ERR_UTF8 = 3,  /* a text that is not UTF-8 (C only) */
  BCIR_PROM_ERR_SPACE = 4, /* the output is short: *len is the text's length, nothing written */
  BCIR_PROM_ERR_RANGE = 5, /* bcir_prom_derive: a figure past int64 (an RMS rounded up to 2^63; C only) */
  BCIR_PROM_ERR_JSON = 6,  /* bcir_prom_redfish_read: the oracle's ValueError -- the bounded reader's refusal, not
                              UTF-8, not ECMA-404, a member name twice in one object */
  BCIR_PROM_ERR_WORKSPACE = 7 /* bcir_prom_redfish_read: the workspace is short (C only) */
};

typedef struct bcir_prom_text {
  const uint8_t *p;
  size_t n;
} bcir_prom_text;

/* One signal of the snapshot: its name (the snapshot's key), whether it read, and its definition. */
typedef struct bcir_prom_series {
  bcir_prom_text name;
  int available;      /* a reading exists: value and provenance are the reading's */
  int has_definition; /* the definition is known (always when available) */
  int counter;        /* metric_kind == counter */
  bcir_prom_text definition_name, description, cost_dim, provenance, unit; /* cost_dim empty: "none" */
  int64_t value;
  int is_float;  /* the reading's value is a float: fvalue, written as repr writes it */
  double fvalue;
  bcir_prom_text temporality; /* OTLP: a counter's definition's temporality ("cumulative", "delta", ...) */
  int monotonic;              /* OTLP: a counter's definition's monotonicity */
} bcir_prom_series;

typedef struct bcir_prom_sensitivity {
  bcir_prom_text signal;
  int64_t abs_delta;
  int is_float; /* abs_delta a float: fvalue */
  double fvalue;
} bcir_prom_sensitivity;

/* One DataDNA field's T3 figures of merit (`FieldMetrics.as_dict()`), in the oracle's order: count, min, max, avg,
 * rms. A figure is present when its bit (1 << index) is set in `present` -- None is absent, and writes nothing --
 * and a float when its bit is set in `floats`. */
enum { BCIR_PROM_COUNT = 0, BCIR_PROM_MIN = 1, BCIR_PROM_MAX = 2, BCIR_PROM_AVG = 3, BCIR_PROM_RMS = 4 };
typedef struct bcir_prom_derived {
  bcir_prom_text field;
  unsigned present, floats;
  int64_t value[5];
  double fvalue[5];
} bcir_prom_derived;

/* The integrity witness's counters; frame order and blindness follow from them, as the oracle derives them. */
typedef struct bcir_prom_witness {
  uint64_t accepted, rejected, dropped;
  uint64_t frames_accepted, frames_rejected, frames_missing, frames_reordered, frames_duplicated;
} bcir_prom_witness;

/* Python's repr of a double: its shortest round-trip digits, laid out as `repr(float)` lays them out ('0.1', '1e+16',
 * '1.5e-05', '-0.0', 'inf', 'nan'), into out; its length returned. */
#define BCIR_PROM_FLOAT_MAX 32u
size_t bcir_prom_float(double v, uint8_t out[BCIR_PROM_FLOAT_MAX]);

/* derive_field_metrics over a batch's values of one field: count, min, max, the half-up integer mean
 * `(sum + n // 2) // n` and `round(sqrt(sum_x2 / n))` -- the quotient and the root each correctly rounded to a double,
 * as Python's true division and math.sqrt are, then rounded half to even -- into *out (its field the caller's). An
 * empty batch is the oracle's empty metrics: count 0, nothing else present. The values are the RT3-sanitized
 * records' (non-negative; a negative one is refused, BCIR_PROM_ERR_ARG, C only); an RMS that rounds past int64 is
 * BCIR_PROM_ERR_RANGE (C only). Exact: the sums are integers of 1,280 bits, no float until the two roundings. */
int bcir_prom_derive(const int64_t *values, size_t n, bcir_prom_derived *out);

/* The exposition with the T3 derived rows derived[0 .. n_derived) (fields strictly ascending), as below. */
int bcir_prom_write_t3(const bcir_prom_series *series, size_t n, bcir_prom_text channel,
                       const bcir_prom_derived *derived, size_t n_derived, const bcir_prom_sensitivity *sensitivity,
                       size_t n_sensitivity, const bcir_prom_witness *witness, uint8_t *out, size_t cap,
                       size_t *len);

/* The OTLP push payload (`otlp_to_json` of `to_otlp`): the same snapshot, derived rows, sensitivity and witness as
 * one compact JSON document -- the availability gauge, a metric per reading (a counter a cumulative sum carrying its
 * definition's temporality and monotonicity, anything else a gauge), the derived and sensitivity gauges and the
 * witness's sums and gauges -- each string with json.dumps's ASCII escapes, an integer `asInt` as a string, a float
 * `asDouble` as repr writes it (NaN, Infinity and -Infinity as json.dumps writes them). The same refusals as below. */
int bcir_prom_otlp(const bcir_prom_series *series, size_t n, bcir_prom_text channel, const bcir_prom_derived *derived,
                   size_t n_derived, const bcir_prom_sensitivity *sensitivity, size_t n_sensitivity,
                   const bcir_prom_witness *witness, uint8_t *out, size_t cap, size_t *len);

/* The Redfish MetricReport (`to_redfish_metric_report`) of the snapshot as compact JSON (json.dumps with the compact
 * separators, ASCII escapes), its keys in the oracle's order: a MetricValues entry per reading, its value a string as
 * the exposition writes it, the provenance, cost dimension and unit under Oem.BCIR. `report_id` and `timestamp` are
 * the caller's (the oracle's defaults: "BCIRTelemetry" and "1970-01-01T00:00:00Z"). */
int bcir_prom_redfish(const bcir_prom_series *series, size_t n, bcir_prom_text report_id, bcir_prom_text timestamp,
                      uint8_t *out, size_t cap, size_t *len);

/* ---- the out-of-band read: a BMC's Redfish MetricReport back into readings (`parse_redfish_metric_report`) ---- */

#define BCIR_PROM_REDFISH_MAX_BYTES (4u * 1024u * 1024u) /* the oracle's _MAX_REDFISH_JSON_BYTES */

enum { BCIR_PROM_MEASURED = 0, BCIR_PROM_MODELED = 1, BCIR_PROM_SIMULATED = 2 };

/* One reading of the report, in MetricValues order. `name` points into the caller's workspace. `known` is the
 * name's index in the caller's table of definitions it knows (`_definition_only_labels`, the default registry's),
 * or -1, when the reading's definition is the one the oracle synthesizes from Oem.BCIR: `unit` an index into the
 * caller's units (Unit.ALL) or -1 for `none`, `cost_dim` an index into its dimensions (DIMS) or -1 for None. The
 * provenance is the reading's and, when synthesized, the definition's. */
typedef struct bcir_prom_reading {
  bcir_prom_text name;
  int is_float;
  int64_t value;
  double fvalue;
  unsigned provenance; /* BCIR_PROM_MEASURED, _MODELED or _SIMULATED */
  long known, unit, cost_dim;
} bcir_prom_reading;

/* The bounded reader's limits for a report: the oracle's REDFISH_LIMITS, figure for figure. */
struct bcir_jer_limits;
void bcir_prom_redfish_limits(struct bcir_jer_limits *out);

/* The workspace a report of `len` octets needs (0 past BCIR_PROM_REDFISH_MAX_BYTES). */
size_t bcir_prom_redfish_workspace(size_t len);

/* `parse_redfish_metric_report(data)` (runtime/c/bcir_redfish.c): the report read through the bounded reader both
 * rails share (bcir_jer: the scan, UTF-8, ECMA-404) and held to strict JSON, then each MetricValues entry kept as the
 * oracle keeps it: a value (a string by ECMA-404's number grammar between JSON white space, or a number token; an
 * integer literal within int64, any other the double nearest it and finite), a name (MetricProperty when Python
 * finds it true, else MetricId; a nonempty string of at most 1,024 octets), and Oem.BCIR's provenance, unit and cost
 * dimension. A report that is no object, or whose MetricValues is no array, has no readings. *n is how many there
 * are; a short `out` is BCIR_PROM_ERR_SPACE with *n the count and nothing written. */
int bcir_prom_redfish_read(const uint8_t *data, size_t len, const bcir_prom_text *known, size_t n_known,
                           const bcir_prom_text *units, size_t n_units, const bcir_prom_text *dims, size_t n_dims,
                           void *workspace, size_t workspace_cap, bcir_prom_reading *out, size_t cap, size_t *n);

/* The exposition of series[0 .. n) for `channel`, with the sensitivity rows and the witness (either may be
 * absent: n_sensitivity 0, witness NULL), into out[0 .. cap); its length in *len. */
int bcir_prom_write(const bcir_prom_series *series, size_t n, bcir_prom_text channel,
                    const bcir_prom_sensitivity *sensitivity, size_t n_sensitivity, const bcir_prom_witness *witness,
                    uint8_t *out, size_t cap, size_t *len);

#ifdef __cplusplus
}
#endif

#endif
