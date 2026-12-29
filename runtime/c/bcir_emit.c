/*===- bcir_emit.c - freestanding plan-driven ASN.1 encoder (E2) -----------===
 *
 * See bcir_emit.h for the contract. The clause governing each spelling is named at the site:
 * a plan-driven encoder is only worth having if a reader can check it against the standard
 * without holding the Python oracle in their head at the same time.
 *
 * THE SHAPE THAT MAKES IMPLICIT TAGS WORK. Every X.690 emitter here is split in two:
 * `*_content` writes a node's CONTENT octets and `*_full` writes identifier + length +
 * content. X.690 8.14.4 says an implicit tag REPLACES the base tag, so a member with one
 * writes its own header and then the inner node's *content* -- there is no inner header to
 * strip and no bytes to shift. 8.14.3's explicit tag wraps instead, and calls `*_full`.
 * Getting this wrong is the single easiest way to produce a decoder-plausible document of
 * the wrong value.
 *===----------------------------------------------------------------------===*/
#include "bcir_emit.h"

/* --- small helpers, no libc -------------------------------------------------------------- */

static int emit_streq(const char *a, const char *b, size_t len) {
  size_t i;
  for (i = 0; i < len; i++)
    if (a[i] != b[i]) return 0;
  return 1;
}

static size_t emit_cstr_len(const char *s) {
  size_t n = 0;
  while (s[n] != '\0') n++;
  return n;
}

/* --- the descriptor reader ---------------------------------------------------------------- */

typedef struct plan_reader {
  const char *text;
  size_t len;
  size_t at;
} plan_reader;

static void plan_skip_spaces(plan_reader *r) {
  while (r->at < r->len && r->text[r->at] == ' ') r->at++;
}

static void plan_next_line(plan_reader *r) {
  while (r->at < r->len && r->text[r->at] != '\n') r->at++;
  if (r->at < r->len) r->at++;
}

static size_t plan_token(plan_reader *r, size_t *start) {
  plan_skip_spaces(r);
  *start = r->at;
  while (r->at < r->len && r->text[r->at] != ' ' && r->text[r->at] != '\n') r->at++;
  return r->at - *start;
}

/* `key=value`: checks the key and returns the value's span. */
static int plan_field(plan_reader *r, const char *key, size_t *start, size_t *len) {
  size_t tok_start, tok_len, key_len = emit_cstr_len(key);
  tok_len = plan_token(r, &tok_start);
  if (tok_len < key_len + 1) return 0;
  if (!emit_streq(r->text + tok_start, key, key_len)) return 0;
  if (r->text[tok_start + key_len] != '=') return 0;
  *start = tok_start + key_len + 1;
  *len = tok_len - key_len - 1;
  return 1;
}

static int plan_uint(const char *text, size_t len, uint32_t *out) {
  uint32_t value = 0;
  size_t i;
  if (len == 0) return 0;
  for (i = 0; i < len; i++) {
    if (text[i] < '0' || text[i] > '9') return 0;
    if (value > (0xFFFFFFFFu - (uint32_t)(text[i] - '0')) / 10u) return 0;
    value = value * 10u + (uint32_t)(text[i] - '0');
  }
  *out = value;
  return 1;
}

static int plan_kind(const char *text, size_t len, uint8_t *out) {
  static const struct {
    const char *name;
    uint8_t kind;
  } table[] = {{"boolean", BCIR_EMIT_BOOLEAN},         {"integer", BCIR_EMIT_INTEGER},
               {"enumerated", BCIR_EMIT_ENUMERATED},   {"null", BCIR_EMIT_NULL},
               {"octetstring", BCIR_EMIT_OCTETSTRING}, {"string", BCIR_EMIT_STRING},
               {"oid", BCIR_EMIT_OID},                 {"sequence", BCIR_EMIT_SEQUENCE},
               {"sequence-of", BCIR_EMIT_SEQUENCE_OF}, {"choice", BCIR_EMIT_CHOICE}};
  size_t i;
  for (i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
    size_t n = emit_cstr_len(table[i].name);
    if (n == len && emit_streq(text, table[i].name, n)) {
      *out = table[i].kind;
      return 1;
    }
  }
  return 0;
}

static int plan_tag_class(const char *text, size_t len, uint8_t *out) {
  if (len == 9 && emit_streq(text, "universal", 9)) { *out = 0x00; return 1; }
  if (len == 11 && emit_streq(text, "application", 11)) { *out = 0x40; return 1; }
  if (len == 7 && emit_streq(text, "context", 7)) { *out = 0x80; return 1; }
  if (len == 7 && emit_streq(text, "private", 7)) { *out = 0xC0; return 1; }
  return 0;
}

/* One bound: `-` for unbounded, else optional `-` sign and decimal magnitude. The magnitude
 * is unsigned 64-bit because X.696 10.3 d)'s widest fixed word is eight octets UNSIGNED --
 * see bcir_emit_bound. Overflow is a REFUSAL, never a wrap: a truncated bound names a
 * different type, and would pick a different OER field width. */
static int plan_bound(const char *text, size_t len, bcir_emit_bound *out) {
  uint64_t value = 0;
  size_t i = 0;
  out->present = 0;
  out->negative = 0;
  out->magnitude = 0;
  if (len == 0) return 0;
  if (len == 1 && text[0] == '-') return 1;         /* unbounded */
  if (text[0] == '-') {
    out->negative = 1;
    i = 1;
    if (len == 1) return 0;
  }
  for (; i < len; i++) {
    if (text[i] < '0' || text[i] > '9') return 0;
    if (value > (0xFFFFFFFFFFFFFFFFull - (uint64_t)(text[i] - '0')) / 10ull) return 0;
    value = value * 10ull + (uint64_t)(text[i] - '0');
  }
  out->present = 1;
  out->magnitude = value;
  if (value == 0) out->negative = 0;                /* one spelling for zero */
  return 1;
}

static int plan_hex_nibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;                                        /* the writer emits lower case only */
}

typedef struct plan_build {
  plan_reader r;
  bcir_emit_tables t;
  uint32_t node_count;
  uint32_t member_count;
  uint32_t constraint_count;
  uint32_t enum_count;
  bcir_emit_diag *diag;
} plan_build;

static bcir_emit_status plan_fail(plan_build *b, bcir_emit_status status) {
  if (b->diag) {
    b->diag->status = status;
    b->diag->offset = b->r.at;
  }
  return status;
}

/* The optional `constraint` line, which follows its node's line when there is one. Peeked
 * rather than counted: a node line's `members`/`element` counts exist so the reader needs no
 * path arithmetic, and a count of "constraints on this node" could only ever be 0 or 1. */
static bcir_emit_status plan_read_constraint(plan_build *b, uint32_t self) {
  static const char *const bound_keys[8] = {"vlo", "vhi", "slo", "shi",
                                            "rvlo", "rvhi", "rslo", "rshi"};
  size_t save = b->r.at, start = 0, len = 0, i;
  bcir_emit_constraint *k;
  bcir_emit_bound *slots[8];

  len = plan_token(&b->r, &start);
  if (len != 10 || !emit_streq(b->r.text + start, "constraint", 10)) {
    b->r.at = save;                                 /* not ours; leave the line alone */
    return BCIR_EMIT_OK;
  }
  if (b->constraint_count >= b->t.constraint_cap) return plan_fail(b, BCIR_EMIT_PLAN_TOO_BIG);
  k = &b->t.constraints[b->constraint_count];
  slots[0] = &k->value_low;      slots[1] = &k->value_high;
  slots[2] = &k->size_low;       slots[3] = &k->size_high;
  slots[4] = &k->root_value_low; slots[5] = &k->root_value_high;
  slots[6] = &k->root_size_low;  slots[7] = &k->root_size_high;

  (void)plan_token(&b->r, &start);                  /* the path, as on a node line */
  for (i = 0; i < 8; i++) {
    if (!plan_field(&b->r, bound_keys[i], &start, &len) ||
        !plan_bound(b->r.text + start, len, slots[i]))
      return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  }
  if (!plan_field(&b->r, "vext", &start, &len) || len != 1)
    return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  k->value_extensible = (uint8_t)(b->r.text[start] == '1');
  if (!plan_field(&b->r, "sext", &start, &len) || len != 1)
    return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  k->size_extensible = (uint8_t)(b->r.text[start] == '1');
  if (!plan_field(&b->r, "alpha", &start, &len)) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  k->alphabet_len = 0;
  if (!(len == 1 && b->r.text[start] == '-')) {
    if ((len & 1u) != 0) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    if (len / 2 > BCIR_EMIT_ALPHABET_MAX) return plan_fail(b, BCIR_EMIT_PLAN_TOO_BIG);
    for (i = 0; i < len; i += 2) {
      int hi = plan_hex_nibble(b->r.text[start + i]);
      int lo = plan_hex_nibble(b->r.text[start + i + 1]);
      if (hi < 0 || lo < 0) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
      k->alphabet[i / 2] = (char)((hi << 4) | lo);
    }
    k->alphabet_len = (uint8_t)(len / 2);
  }
  plan_next_line(&b->r);
  b->t.nodes[self].constraint = (int32_t)b->constraint_count++;
  return BCIR_EMIT_OK;
}

/* The node line's `enum=` field: `-`, or `name:number|name:number|...`, with the items an
 * ENUMERATED has after its `...` behind a `+`. Parsed into the caller's enum table, whose slots
 * are contiguous per node so a node needs only a first index and two counts. */
static bcir_emit_status plan_read_enum(plan_build *b, uint32_t self, const char *text,
                                       size_t len) {
  size_t at = 0;
  int added = 0;

  b->t.nodes[self].first_enum = b->enum_count;
  b->t.nodes[self].enum_count = 0;
  b->t.nodes[self].enum_root = 0;
  if (len == 1 && text[0] == '-') return BCIR_EMIT_OK;
  while (at < len) {
    size_t name_start = at, name_len, number_len, i;
    bcir_emit_enum_item *item;
    bcir_emit_bound number;

    while (at < len && text[at] != ':') at++;
    if (at == len) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    name_len = at - name_start;
    if (name_len == 0) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    if (name_len > BCIR_EMIT_NAME_MAX) return plan_fail(b, BCIR_EMIT_PLAN_TOO_BIG);
    at++;                                             /* the ':' */
    number_len = at;
    while (at < len && text[at] != '|' && text[at] != '+') at++;
    number_len = at - number_len;
    /* A bound rather than a plain integer: an enumeration number is signed, and X.680
     * 20.1 puts no ceiling on it. `plan_bound` refuses overflow instead of wrapping. */
    if (!plan_bound(text + at - number_len, number_len, &number) || !number.present)
      return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    if (number.magnitude > 0x7FFFFFFFFFFFFFFFull) return plan_fail(b, BCIR_EMIT_PLAN_TOO_BIG);
    if (b->enum_count >= b->t.enum_cap) return plan_fail(b, BCIR_EMIT_PLAN_TOO_BIG);
    item = &b->t.enums[b->enum_count++];
    for (i = 0; i < name_len; i++) item->name[i] = text[name_start + i];
    item->name_len = (uint8_t)name_len;
    item->number = number.negative ? -(int64_t)number.magnitude : (int64_t)number.magnitude;
    b->t.nodes[self].enum_count++;
    if (!added) b->t.nodes[self].enum_root++;
    if (at < len) {                                   /* the '|', or the one '+' */
      if (text[at] == '+') {
        if (added || at + 1 == len) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
        added = 1;
      }
      at++;
    }
  }
  return BCIR_EMIT_OK;
}

/* One node of the plan being read: its index, its member count and the members read so far, and whether its
 * SEQUENCE OF element is still to be read. */
typedef struct plan_frame {
  uint32_t self, members, i, element;
} plan_frame;

/* A node line, the node it opens and its optional `constraint` line; `f` receives the node's index and counts. */
static bcir_emit_status plan_read_header(plan_build *b, plan_frame *f) {
  size_t start = 0, len = 0, enum_start = 0, enum_len = 0;
  uint32_t self, members = 0, element = 0, universal = 0;
  uint8_t kind = 0, extensible = 0;

  len = plan_token(&b->r, &start);
  if (len != 4 || !emit_streq(b->r.text + start, "node", 4))
    return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  (void)plan_token(&b->r, &start); /* the path, which the counts make unnecessary */
  if (!plan_field(&b->r, "kind", &start, &len) || !plan_kind(b->r.text + start, len, &kind))
    return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  if (!plan_field(&b->r, "universal", &start, &len) ||
      !plan_uint(b->r.text + start, len, &universal))
    return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  if (!plan_field(&b->r, "members", &start, &len) ||
      !plan_uint(b->r.text + start, len, &members))
    return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  if (!plan_field(&b->r, "element", &start, &len) ||
      !plan_uint(b->r.text + start, len, &element))
    return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  if (!plan_field(&b->r, "enum", &enum_start, &enum_len))
    return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  if (!plan_field(&b->r, "ext", &start, &len) || len != 1)
    return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
  /* `type` follows and is deliberately NOT read: it is identity, and it is the only
   * free-text field on the line -- a type name may contain a space, and `SEQUENCE OF
   * INTEGER` is an ordinary one. It sits last so this reader can stop here. */
  extensible = (uint8_t)(b->r.text[start] == '1');
  plan_next_line(&b->r);

  if (b->node_count >= b->t.node_cap) return plan_fail(b, BCIR_EMIT_PLAN_TOO_BIG);
  self = b->node_count++;
  b->t.nodes[self].kind = kind;
  b->t.nodes[self].extensible = extensible;
  b->t.nodes[self].universal = universal;
  b->t.nodes[self].member_count = members;
  b->t.nodes[self].first_member = b->member_count;
  b->t.nodes[self].element = -1;
  b->t.nodes[self].constraint = -1;

  {
    /* `enum_start` points into the descriptor text, which outlives the parse. */
    bcir_emit_status status = plan_read_enum(b, self, b->r.text + enum_start, enum_len);
    if (status != BCIR_EMIT_OK) return status;
    status = plan_read_constraint(b, self);
    if (status != BCIR_EMIT_OK) return status;
  }

  if (members > 0) {
    if (members > b->t.member_cap - b->member_count) return plan_fail(b, BCIR_EMIT_PLAN_TOO_BIG);
    b->member_count += members;
  }
  f->self = self;
  f->members = members;
  f->i = 0;
  f->element = element;
  return BCIR_EMIT_OK;
}

/* Member `i`'s line of node `self`; the node it names follows it. */
static bcir_emit_status plan_read_member(plan_build *b, uint32_t self, uint32_t i) {
  size_t start = 0, len = 0;
  uint32_t slot = b->t.nodes[self].first_member + i, value = 0;
  bcir_emit_member *m = &b->t.members[slot];
  size_t n;

  {
    len = plan_token(&b->r, &start);
    if (len != 6 || !emit_streq(b->r.text + start, "member", 6))
      return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    (void)plan_token(&b->r, &start); /* path */
    (void)plan_token(&b->r, &start); /* index, positional here */
    if (!plan_field(&b->r, "name", &start, &len)) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    if (len > BCIR_EMIT_NAME_MAX) return plan_fail(b, BCIR_EMIT_PLAN_TOO_BIG);
    for (n = 0; n < len; n++) m->name[n] = b->r.text[start + n];
    m->name_len = (uint8_t)len;
    if (!plan_field(&b->r, "id", &start, &len)) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    if (!plan_field(&b->r, "opt", &start, &len) || len != 1)
      return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    m->optional = (uint8_t)(b->r.text[start] == '1');
    if (!plan_field(&b->r, "def", &start, &len) || len != 1)
      return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    m->has_default = (uint8_t)(b->r.text[start] == '1');
    if (!plan_field(&b->r, "tag", &start, &len)) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    if (len == 1 && b->r.text[start] == '-') {
      m->tag = -1;
    } else if (plan_uint(b->r.text + start, len, &value) && value <= 0xFFFFFFFFu) {
      m->tag = (int64_t)value;
    } else {
      return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    }
    if (!plan_field(&b->r, "class", &start, &len) ||
        !plan_tag_class(b->r.text + start, len, &m->tag_class))
      return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    if (!plan_field(&b->r, "exp", &start, &len) || len != 1)
      return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    m->explicit_tag = (uint8_t)(b->r.text[start] == '1');
    if (!plan_field(&b->r, "dval", &start, &len))
      return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
    m->default_len = 0;
    if (!(len == 1 && b->r.text[start] == '-')) {
      if ((len & 1u) != 0) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
      if (len / 2 > BCIR_EMIT_DEFAULT_MAX) return plan_fail(b, BCIR_EMIT_PLAN_TOO_BIG);
      for (n = 0; n < len; n += 2) {
        int hi = plan_hex_nibble(b->r.text[start + n]);
        int lo = plan_hex_nibble(b->r.text[start + n + 1]);
        if (hi < 0 || lo < 0) return plan_fail(b, BCIR_EMIT_PLAN_MALFORMED);
        m->default_stream[n / 2] = (uint8_t)((hi << 4) | lo);
      }
      m->default_len = (uint8_t)(len / 2);
    }
    plan_next_line(&b->r);
  }
  return BCIR_EMIT_OK;
}

/* The plan's nodes, depth first: a node, then each member's line and the node it names, then its SEQUENCE OF
 * element. A recursion per node once; on an explicit stack now, a frame per depth (`f[depth]`), and refused one
 * past BCIR_EMIT_MAX_PLAN_DEPTH as it was -- the subset's R18 refuses a call cycle, and this unit reads a
 * descriptor that may come from anywhere (bcir_emit.h). A node's index reaches its parent's member or element
 * when the node is whole, as the recursion's return did. */
static bcir_emit_status plan_read_tree(plan_build *b, uint32_t *root) {
  plan_frame f[BCIR_EMIT_MAX_PLAN_DEPTH + 1];
  uint32_t depth = 0, done;
  int open = 1;                                     /* a node line is next, at `depth` */
  bcir_emit_status status;

  for (;;) {
    plan_frame *t;
    if (open) {
      if (depth > BCIR_EMIT_MAX_PLAN_DEPTH) return plan_fail(b, BCIR_EMIT_TOO_DEEP);
      status = plan_read_header(b, &f[depth]);
      if (status != BCIR_EMIT_OK) return status;
      open = 0;
    }
    t = &f[depth];
    if (t->i < t->members) {                        /* the next member's line, then its node */
      status = plan_read_member(b, t->self, t->i);
      if (status != BCIR_EMIT_OK) return status;
      depth++;
      open = 1;
      continue;
    }
    if (t->element) {                               /* the element, once */
      t->element = 0;
      depth++;
      open = 1;
      continue;
    }
    done = t->self;                                 /* the node is whole */
    if (depth == 0) {
      *root = done;
      return BCIR_EMIT_OK;
    }
    depth--;
    t = &f[depth];
    if (t->i < t->members) {
      b->t.members[b->t.nodes[t->self].first_member + t->i].node = done;
      t->i++;
    } else {
      b->t.nodes[t->self].element = (int32_t)done;
    }
  }
}

bcir_emit_status bcir_emit_parse_plan(const char *text, size_t len,
                                      const bcir_emit_tables *tables, bcir_emit_plan *out,
                                      bcir_emit_diag *diag) {
  plan_build b;
  size_t start = 0, tok;
  uint32_t version = 0, root = 0;
  bcir_emit_status status;
  int i;

  if (diag) { diag->status = BCIR_EMIT_OK; diag->offset = 0; diag->needed = 0; }
  if (!text || !tables || !out) return BCIR_EMIT_PLAN_MALFORMED;
  if (!tables->nodes || !tables->members) return BCIR_EMIT_PLAN_MALFORMED;
  /* A null table with a nonzero capacity is a caller error that would otherwise surface
   * only on the first schema needing it, so it is refused up front rather than trusted. */
  if (!tables->constraints && tables->constraint_cap != 0) return BCIR_EMIT_PLAN_MALFORMED;
  if (!tables->enums && tables->enum_cap != 0) return BCIR_EMIT_PLAN_MALFORMED;
  b.r.text = text; b.r.len = len; b.r.at = 0;
  b.t = *tables;
  b.node_count = 0;
  b.member_count = 0;
  b.constraint_count = 0;
  b.enum_count = 0;
  b.diag = diag;

  tok = plan_token(&b.r, &start);
  if (tok != 12 || !emit_streq(text + start, "plan-version", 12))
    return plan_fail(&b, BCIR_EMIT_PLAN_MALFORMED);
  tok = plan_token(&b.r, &start);
  if (!plan_uint(text + start, tok, &version)) return plan_fail(&b, BCIR_EMIT_PLAN_MALFORMED);
  if (version != BCIR_EMIT_PLAN_VERSION) return plan_fail(&b, BCIR_EMIT_PLAN_VERSION_BAD);
  plan_next_line(&b.r);
  /* compiler, module, type, source-sha256: identity, not structure. */
  for (i = 0; i < 4; i++) plan_next_line(&b.r);

  status = plan_read_tree(&b, &root);
  if (status != BCIR_EMIT_OK) return status;
  out->nodes = b.t.nodes;
  out->node_count = b.node_count;
  out->members = b.t.members;
  out->member_count = b.member_count;
  out->constraints = b.t.constraints;
  out->constraint_count = b.constraint_count;
  out->enums = b.t.enums;
  out->enum_count = b.enum_count;
  out->root = root;
  return BCIR_EMIT_OK;
}

/* --- the emitter context ------------------------------------------------------------------ */

typedef struct emit_ctx {
  const bcir_emit_plan *plan;
  const uint8_t *stream;
  size_t stream_len;
  size_t at;
  uint8_t *out;
  size_t out_cap;
  size_t written;
  uint32_t *scratch;
  size_t scratch_cap;
  size_t visits;
  uint32_t max_depth;
  bcir_emit_status status;
  size_t fail_offset;
  /* PER only. The unit of composition is a FIELD-LIST of bit-fields (X.691 10.5), not an
   * octet stream, so the cursor is a bit count; `written` is kept as its octet ceiling so
   * the OUT_SHORT contract still reports a capacity a caller can retry with. `aligned`
   * is 11.1.4 vs 11.1.3, and `canonical` is 19.5's DEFAULT rule. */
  size_t bit_count;
  int per_aligned;
  int per_canonical;
} emit_ctx;

static int ctx_fail(emit_ctx *c, bcir_emit_status status) {
  if (c->status == BCIR_EMIT_OK) {
    c->status = status;
    c->fail_offset = c->at;
  }
  return 0;
}

static int rd_u8(emit_ctx *c, uint8_t *out) {
  if (c->stream_len - c->at < 1) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
  *out = c->stream[c->at++];
  return 1;
}

static int rd_u32(emit_ctx *c, uint32_t *out) {
  if (c->stream_len - c->at < 4) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
  *out = ((uint32_t)c->stream[c->at] << 24) | ((uint32_t)c->stream[c->at + 1] << 16) |
         ((uint32_t)c->stream[c->at + 2] << 8) | (uint32_t)c->stream[c->at + 3];
  c->at += 4;
  return 1;
}

static int rd_take(emit_ctx *c, size_t count, const uint8_t **out) {
  if (count > c->stream_len - c->at) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
  *out = c->stream + c->at;
  c->at += count;
  return 1;
}

/* Always counts; writes only where there is room. A short buffer therefore yields a
 * complete, accurate `written` rather than a partial write the caller has to unpick. */
static void put(emit_ctx *c, uint8_t byte) {
  if (c->out && c->written < c->out_cap) c->out[c->written] = byte;
  c->written++;
}

static void put_bytes(emit_ctx *c, const uint8_t *data, size_t len) {
  size_t i;
  for (i = 0; i < len; i++) put(c, data[i]);
}


/* --- the DEFAULT omission rule, which is per-candidate ------------------------------------- */

static int emit_memeq(const uint8_t *a, const uint8_t *b, size_t len) {
  size_t i;
  for (i = 0; i < len; i++)
    if (a[i] != b[i]) return 0;
  return 1;
}

/* Advance past exactly one node's value, emitting nothing -- the mirror of the flattener.
 *
 * `limit` is an absolute stream offset past which it stops early. This is only ever called
 * to compare against a DEFAULT of at most BCIR_EMIT_DEFAULT_MAX octets, so a value that has
 * already outrun the default cannot match it and there is nothing to gain by walking the
 * rest. That also bounds a SEQUENCE OF whose elements consume NO stream octets -- the same
 * unbounded-count shape the fuzzer found once already. */
/* The frames of an explicit walk over the plan's tree: one per constructed node open, so at most one per depth.
 * bcir_emit clamps max_depth to BCIR_EMIT_MAX_PLAN_DEPTH and every descent is checked against it, so a walk from
 * depth 0 opens at most BCIR_EMIT_MAX_PLAN_DEPTH + 1 frames; each walk checks that bound before it opens one. */
#define EMIT_FRAMES (BCIR_EMIT_MAX_PLAN_DEPTH + 1u)

typedef struct skip_frame {
  uint32_t node, i, count, depth;
} skip_frame;

/* A recursion per constructed node once; on an explicit stack now (the subset's R18 refuses a call cycle). A node
 * that reaches `limit`, or whose subtree does, ends the whole skip with 1, as each level of the recursion did. */
static int skip_node(emit_ctx *c, uint32_t node_index, uint32_t depth, size_t limit) {
  skip_frame f[EMIT_FRAMES];
  uint32_t n = 0;
  int open = 1;                                     /* `node_index` at `depth` is next; else the top frame resumes */

  for (;;) {
    skip_frame *t;
    if (open) {
      const bcir_emit_node *node = &c->plan->nodes[node_index];
      uint8_t byte = 0;
      uint32_t count = 0;
      const uint8_t *data = NULL;

      if (depth > c->max_depth || n == EMIT_FRAMES) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
      open = 0;
      if (c->at < limit) {
        switch ((bcir_emit_kind)node->kind) {
          case BCIR_EMIT_BOOLEAN:
            if (!rd_u8(c, &byte)) return 0;
            break;
          case BCIR_EMIT_INTEGER:
          case BCIR_EMIT_ENUMERATED:
            if (!rd_u8(c, &byte) || !rd_take(c, byte, &data)) return 0;
            break;
          case BCIR_EMIT_NULL:
            break;
          case BCIR_EMIT_OCTETSTRING:
          case BCIR_EMIT_STRING:
          case BCIR_EMIT_OID:
            if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
            break;
          case BCIR_EMIT_SEQUENCE:
          case BCIR_EMIT_SEQUENCE_OF:
            if (node->kind == BCIR_EMIT_SEQUENCE) {
              count = node->member_count;
            } else {
              if (!rd_u32(c, &count)) return 0;
              if (node->element < 0) return ctx_fail(c, BCIR_EMIT_PLAN_MALFORMED);
            }
            f[n].node = node_index;
            f[n].i = 0;
            f[n].count = count;
            f[n].depth = depth;
            n++;
            continue;
          case BCIR_EMIT_CHOICE:                    /* the alternative, in the CHOICE's place */
            if (!rd_u32(c, &count)) return 0;
            if (count >= node->member_count) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            node_index = c->plan->members[node->first_member + count].node;
            depth++;
            open = 1;
            continue;
          default:
            return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
        }
      }
      /* skipped, or at the limit already: its parent resumes, or stops with it at the limit */
      if (n == 0 || c->at >= limit) return 1;
      f[n - 1].i++;
      continue;
    }
    t = &f[n - 1];
    if (t->i < t->count) {
      const bcir_emit_node *node = &c->plan->nodes[t->node];
      if (node->kind == BCIR_EMIT_SEQUENCE) {
        const bcir_emit_member *m = &c->plan->members[node->first_member + t->i];
        if (m->optional || m->has_default) {
          uint8_t byte = 0;
          if (!rd_u8(c, &byte)) return 0;
          if (!byte) {
            t->i++;
            continue;
          }
        }
        node_index = m->node;
      } else {
        node_index = (uint32_t)node->element;
      }
      depth = t->depth + 1;
      open = 1;
      continue;
    }
    n--;                                            /* the frame's components are skipped */
    if (n == 0 || c->at >= limit) return 1;
    f[n - 1].i++;
  }
}

/* Read a component's presence octet and apply the candidate's DEFAULT rule.
 *
 * X.690 11.5 forbids DER an encoding for a component whose value equals its default; X.696
 * 31.9 has the same for CANONICAL-OER, and BCIR's canonical profile for JER, where X.697 has
 * no rule. PLAIN BER DOES NOT: X.690's clause 11 restricts CER and DER, so the freedom is
 * BER's, which is why `omit_default` is a parameter rather than a constant. The rule is
 * therefore per-CANDIDATE and cannot live in the format-neutral value stream, which carries
 * only a presence flag.
 *
 * When the rule applies and the value matches, the component's octets are CONSUMED and
 * discarded: the stream still describes it, and leaving it unread would leave a suffix
 * `bcir_emit` correctly refuses as STREAM_LONG. */
static int member_present(emit_ctx *c, const bcir_emit_member *m, int omit_default,
                          uint32_t depth, int *present) {
  size_t start;
  uint8_t byte = 0;

  *present = 1;
  if (!(m->optional || m->has_default)) return 1;
  if (!rd_u8(c, &byte)) return 0;
  if (!byte) { *present = 0; return 1; }
  if (!omit_default || !m->has_default) return 1;  /* a DEFAULT of no stream octets (NULL's) is one too */
  start = c->at;
  if (!skip_node(c, m->node, depth, start + (size_t)m->default_len + 1)) return 0;
  if (c->at - start == (size_t)m->default_len &&
      emit_memeq(c->stream + start, m->default_stream, m->default_len)) {
    *present = 0;
    return 1;
  }
  c->at = start;
  return 1;
}

/* --- X.691 bit-level output ------------------------------------------------------------------
 *
 * Same discipline as `put`: count always, write only where there is room, so a short buffer
 * yields an accurate `written` rather than a partial write the caller has to unpick.
 *
 * An octet is zeroed when its FIRST bit is written rather than relying on the caller's
 * buffer being clean. 11.1.4's padding is zero, and inheriting whatever was in the buffer
 * would make the padding -- and therefore the document -- depend on the caller's memory. */

static void put_bit(emit_ctx *c, int bit) {
  size_t index = c->bit_count++;
  size_t octet = index >> 3;
  if (c->out && octet < c->out_cap) {
    if ((index & 7u) == 0) c->out[octet] = 0;
    if (bit) c->out[octet] |= (uint8_t)(0x80u >> (index & 7u));
  }
  c->written = (c->bit_count + 7u) >> 3;
}

/* Set an ALREADY-RESERVED bit. 19.2's presence bitmap precedes the components while the
 * value stream interleaves a presence octet with each value, so the bits cannot be
 * collected first -- the slots are reserved as zeroes and patched as each flag is read.
 * Only ones are written, because a reserved slot is already zero. */
static void patch_bit(emit_ctx *c, size_t index, int bit) {
  size_t octet = index >> 3;
  if (bit && c->out && octet < c->out_cap)
    c->out[octet] |= (uint8_t)(0x80u >> (index & 7u));
}

/* 11.3: a non-negative-binary-integer into a bit-field of `width` bits, most significant
 * first. A value that does not fit is REFUSED rather than masked: a truncated field is a
 * well-formed document of a different value. */
static int put_bits(emit_ctx *c, uint64_t value, unsigned width) {
  unsigned i;
  if (width > 64) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  if (width < 64 && (value >> width) != 0) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  for (i = width; i > 0; i--) put_bit(c, (int)((value >> (i - 1)) & 1u));
  return 1;
}

static void put_bit_octets(emit_ctx *c, const uint8_t *data, size_t len) {
  size_t i;
  unsigned k;
  for (i = 0; i < len; i++)
    for (k = 8; k > 0; k--) put_bit(c, (int)((data[i] >> (k - 1)) & 1u));
}

/* 11.1.4: in ALIGNED, zero bits are inserted so an octet-aligned bit-field starts on an
 * octet boundary. 11.1.3 makes it a no-op in UNALIGNED -- "all fields shall be concatenated
 * without padding" -- which is the whole difference between the two variants. */
static void per_align(emit_ctx *c) {
  if (c->per_aligned)
    while ((c->bit_count & 7u) != 0) put_bit(c, 0);
}

/* 11.5.6: the minimum number of bits that can represent `range` distinct values, i.e.
 * ceil(log2(range)); 11.5.4 makes a range of 1 an empty bit-field. */
static unsigned bits_for_range(uint64_t range) {
  unsigned bits = 0;
  uint64_t span;
  if (range == 0) return 64;              /* the 2^64 sentinel; see `per_constrained` */
  if (range == 1) return 0;
  span = range - 1;
  while (span != 0) { bits++; span >>= 1; }
  return bits;
}

/* --- X.690 primitives ---------------------------------------------------------------------- */

static size_t identifier_size(uint32_t number) {
  size_t n = 1;
  uint32_t value = number;
  if (number < 31) return 1;
  do {
    n++;
    value >>= 7;
  } while (value != 0);
  return n;
}

/* A tag number in as few base-128 groups as hold it, bit 8 set on every one but the last: 8.1.2.4.2's octets
 * after the first, and X.696 8.7.2.3's. */
static void put_tag_number(emit_ctx *c, uint32_t number) {
  uint8_t group[5];
  int n = 0, i;
  do {
    group[n++] = (uint8_t)(number & 0x7F);
    number >>= 7;
  } while (number != 0);
  for (i = n - 1; i >= 0; i--) put(c, (uint8_t)(group[i] | (i > 0 ? 0x80 : 0)));
}

/* 8.1.2, with 8.1.2.4's high-tag-number form above 30. */
static void put_identifier(emit_ctx *c, uint8_t tag_class, int constructed, uint32_t number) {
  put(c, (uint8_t)(tag_class | (constructed ? 0x20 : 0) | (number < 31 ? number : 0x1F)));
  if (number >= 31) put_tag_number(c, number);
}

static size_t definite_length_size(size_t count) {
  size_t n = 1, value = count;
  if (count < 0x80) return 1;
  while (value != 0) {
    n++;
    value >>= 8;
  }
  return n;
}

/* 8.1.3.3-8.1.3.5, restricted by 10.1 to the minimal form. */
static void put_definite_length(emit_ctx *c, size_t count) {
  uint8_t body[8];
  int n = 0, i;
  size_t value = count;
  if (count < 0x80) {
    put(c, (uint8_t)count);
    return;
  }
  while (value != 0) {
    body[n++] = (uint8_t)(value & 0xFF);
    value >>= 8;
  }
  put(c, (uint8_t)(0x80 | (unsigned)n));
  for (i = n - 1; i >= 0; i--) put(c, body[i]);
}

static int node_is_constructed(const bcir_emit_node *node) {
  return node->kind == BCIR_EMIT_SEQUENCE || node->kind == BCIR_EMIT_SEQUENCE_OF;
}

/* 8.19.4: the first two arcs share a subidentifier; the rest are base 128. `measure_only`
 * counts without writing, which is what the DER measure pass needs. */
static int oid_octets(emit_ctx *c, const uint8_t *text, size_t len, int measure_only,
                      size_t *size) {
  size_t i = 0, produced = 0;
  uint32_t arc = 0, first = 0;
  int arcs_seen = 0, have_digit = 0;

  for (;;) {
    if (i < len && text[i] >= '0' && text[i] <= '9') {
      if (arc > (0xFFFFFFFFu - (uint32_t)(text[i] - '0')) / 10u)
        return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      arc = arc * 10u + (uint32_t)(text[i] - '0');
      have_digit = 1;
      i++;
      continue;
    }
    if (!have_digit) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
    arcs_seen++;
    if (arcs_seen == 1) {
      /* X.690 8.19.4 NOTE: the first arc is 0, 1 or 2. Past it, 40 * first + second reads back
       * as another identifier (3.1 as 2.41), the oracle's values.encode_oid refuses it, and so
       * does this. */
      if (arc > 2u) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      first = arc;
    } else {
      uint32_t value;
      if (arcs_seen == 2) {
        /* Under arc 0 or 1 the second arc is 0..39 (8.19.4 NOTE); under arc 2 the combined
         * subidentifier must still fit 32 bits. `40u * first + arc` wrapped silently: 2.4294967295
         * came out as 06 01 4f, another identifier (found by IF-3's differential). */
        if ((first < 2u && arc > 39u) || arc > 0xFFFFFFFFu - 40u * first)
          return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
        value = 40u * first + arc;
      } else {
        value = arc;
      }
      uint32_t rest = value;
      uint8_t group[5];
      int n = 0, k;
      do {
        group[n++] = (uint8_t)(rest & 0x7F);
        rest >>= 7;
      } while (rest != 0);
      produced += (size_t)n;
      if (!measure_only)
        for (k = n - 1; k >= 0; k--) put(c, (uint8_t)(group[k] | (k > 0 ? 0x80 : 0)));
    }
    arc = 0;
    have_digit = 0;
    if (i >= len) break;
    if (text[i] != '.') return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
    i++;
  }
  if (arcs_seen < 2) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED); /* 8.19.3 */
  if (size) *size = produced;
  return 1;
}


/* --- bounding a SEQUENCE OF's element count ------------------------------------------------ */
/*
 * A fuzzer found this: the element count is a 32-bit field in the value stream, and a
 * SEQUENCE OF whose element consumes NO stream octets -- a NULL, or a SEQUENCE of only
 * NULLs -- turns four attacker-chosen bytes into four billion iterations that produce
 * output and read nothing. A few octets in, gigabytes out.
 *
 * The bound comes from the PLAN, which is trusted, rather than from the stream, which is
 * not. `min_stream_octets` is the fewest octets any value of a node can consume; when it is
 * positive the count is checked against what the remaining stream could possibly supply,
 * and when it is zero the count is checked against an explicit ceiling. An element that
 * costs nothing to declare must not cost unboundedly to emit.
 */
#define BCIR_EMIT_MAX_ZERO_COST_ELEMENTS 65536u

typedef struct min_frame {
  uint32_t node, i, depth;
} min_frame;

/* A SEQUENCE's minimum is its components' sum, so the walk adds each leaf's minimum to one total as it meets it --
 * the sum the recursion per SEQUENCE this was had returned, on an explicit stack (R18), a frame per SEQUENCE open. */
static size_t min_stream_octets(const bcir_emit_plan *plan, uint32_t node_index) {
  min_frame f[EMIT_FRAMES];
  uint32_t n = 0, depth = 0;
  size_t total = 0;
  int open = 1;

  for (;;) {
    min_frame *t;
    if (open) {
      const bcir_emit_node *node = &plan->nodes[node_index];
      open = 0;
      if (depth > BCIR_EMIT_MAX_PLAN_DEPTH) {
        total += 1;
      } else {
        switch ((bcir_emit_kind)node->kind) {
          case BCIR_EMIT_BOOLEAN: total += 1; break;
          case BCIR_EMIT_INTEGER:
          case BCIR_EMIT_ENUMERATED: total += 1; break;  /* the length octet, at least */
          case BCIR_EMIT_NULL: break;                    /* nothing at all -- the whole problem */
          case BCIR_EMIT_OCTETSTRING:
          case BCIR_EMIT_STRING:
          case BCIR_EMIT_OID:
          case BCIR_EMIT_SEQUENCE_OF:
          case BCIR_EMIT_CHOICE: total += 4; break;
          case BCIR_EMIT_SEQUENCE:                       /* depth <= MAX here, so n < EMIT_FRAMES */
            f[n].node = node_index;
            f[n].i = 0;
            f[n].depth = depth;
            n++;
            break;
          default: total += 1; break;
        }
      }
    }
    if (n == 0) return total;
    t = &f[n - 1];
    if (t->i < plan->nodes[t->node].member_count) {
      const bcir_emit_member *m = &plan->members[plan->nodes[t->node].first_member + t->i];
      t->i++;
      if (m->optional || m->has_default) {
        total += 1;                                       /* the presence octet */
      } else {
        node_index = m->node;
        depth = t->depth + 1;
        open = 1;
      }
      continue;
    }
    n--;
  }
}

static int bound_elements(emit_ctx *c, uint32_t element_node, uint32_t count) {
  size_t minimum = min_stream_octets(c->plan, element_node);
  if (minimum == 0)
    return count > BCIR_EMIT_MAX_ZERO_COST_ELEMENTS
               ? ctx_fail(c, BCIR_EMIT_UNSUPPORTED)
               : 1;
  return (size_t)count > (c->stream_len - c->at) / minimum
             ? ctx_fail(c, BCIR_EMIT_STREAM_SHORT)
             : 1;
}

/* --- DER: measure, then write ------------------------------------------------------------- */
/*
 * Each pass walks the tree on an explicit stack, where it had recursed through three functions (the subset's R18
 * refuses a call cycle): a node's FULL encoding (identifier, length, content), its CONTENT, and a MEMBER's encoding
 * under its tag are the three roles a frame plays. A call among them is a push, a call in tail position takes the
 * caller's place, and a return is delivered to the frame below, which resumes where it called -- so each pass reads
 * the stream, claims its scratch slots and refuses in the order the recursion did.
 *
 * The measure pass holds, per depth, a content frame and the full or member frame of the child it called; the
 * child's full or member frame one past the depth bound is pushed before its content refuses the depth. Hence
 * DER_FRAMES. The write pass holds only content frames (its full and member roles are all tail calls), one per depth.
 */
#define DER_FRAMES (2u * (BCIR_EMIT_MAX_PLAN_DEPTH + 1u) + 1u)

typedef enum der_role { DER_FULL = 0, DER_CONTENT = 1, DER_MEMBER = 2 } der_role;

typedef struct der_frame {
  uint8_t role;
  uint32_t node, depth, i, count;
  const bcir_emit_member *m;
  size_t slot, content;
} der_frame;

typedef enum der_mode { DER_CALL = 0, DER_RESUME = 1, DER_RETURN = 2 } der_mode;

/* The measure pass: every visited node's content length into its scratch slot, in visiting order, and the root's
 * full length returned. A SCRATCH_SHORT is recorded and the walk goes on, so `needed` counts every visit. */
static size_t der_measure_full(emit_ctx *c, uint32_t root) {
  der_frame f[DER_FRAMES];
  uint32_t n = 0, node = root, depth = 0;
  const bcir_emit_member *m = NULL;
  uint8_t role = DER_FULL;
  der_mode mode = DER_CALL;
  size_t ret = 0;

  for (;;) {
    der_frame *t;
    if (mode == DER_CALL) {
      const bcir_emit_node *nd;
      uint8_t byte = 0;
      uint32_t count = 0;
      const uint8_t *data = NULL;
      size_t slot, content = 0;

      if (role == DER_MEMBER) {
        if (m->tag < 0) {                           /* an untagged member is its node's full encoding */
          role = DER_FULL;
          node = m->node;
          continue;
        }
        /* Both tagged forms need the inner CONTENT length, and the inner node's own slot is the one its content
         * is about to claim -- so no slot is consumed here, and the write pass peeks the same slot. */
        if (n == DER_FRAMES) { ctx_fail(c, BCIR_EMIT_TOO_DEEP); ret = 0; mode = DER_RETURN; continue; }
        f[n].role = DER_MEMBER;
        f[n].m = m;
        n++;
        role = DER_CONTENT;
        node = m->node;
        continue;
      }
      nd = &c->plan->nodes[node];
      if (role == DER_FULL) {
        /* A CHOICE has no tag of its own (X.680 29.1), so its "full" size IS its content size -- there is no
         * header to add. */
        if (nd->kind != BCIR_EMIT_CHOICE) {
          if (n == DER_FRAMES) { ctx_fail(c, BCIR_EMIT_TOO_DEEP); ret = 0; mode = DER_RETURN; continue; }
          f[n].role = DER_FULL;
          f[n].node = node;
          n++;
        }
        role = DER_CONTENT;
        continue;
      }
      if (depth > c->max_depth) { ctx_fail(c, BCIR_EMIT_TOO_DEEP); ret = 0; mode = DER_RETURN; continue; }
      /* The slot is claimed even when the scratch is short, so `needed` ends up being the total number of visits
       * rather than the point where counting stopped. */
      slot = c->visits++;
      if (slot >= c->scratch_cap) ctx_fail(c, BCIR_EMIT_SCRATCH_SHORT);
      mode = DER_RETURN;
      ret = 0;
      switch ((bcir_emit_kind)nd->kind) {
        case BCIR_EMIT_BOOLEAN:
          if (!rd_u8(c, &byte)) continue;
          content = 1;
          break;
        case BCIR_EMIT_INTEGER:
        case BCIR_EMIT_ENUMERATED:
          if (!rd_u8(c, &byte) || !rd_take(c, byte, &data)) continue;
          content = byte;
          break;
        case BCIR_EMIT_NULL:
          content = 0;
          break;
        case BCIR_EMIT_OCTETSTRING:
        case BCIR_EMIT_STRING:
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) continue;
          content = count;
          break;
        case BCIR_EMIT_OID: {
          size_t size = 0;
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) continue;
          if (!oid_octets(c, data, count, 1, &size)) continue;
          content = size;
          break;
        }
        case BCIR_EMIT_SEQUENCE:
        case BCIR_EMIT_SEQUENCE_OF:
        case BCIR_EMIT_CHOICE:
          if (nd->kind == BCIR_EMIT_SEQUENCE_OF) {
            if (!rd_u32(c, &count)) continue;
            if (nd->element < 0) { ctx_fail(c, BCIR_EMIT_PLAN_MALFORMED); continue; }
            if (!bound_elements(c, (uint32_t)nd->element, count)) continue;
          } else if (nd->kind == BCIR_EMIT_CHOICE) {
            if (!rd_u32(c, &count)) continue;
            if (count >= nd->member_count) { ctx_fail(c, BCIR_EMIT_UNSUPPORTED); continue; }
          }
          if (n == DER_FRAMES) { ctx_fail(c, BCIR_EMIT_TOO_DEEP); continue; }
          f[n].role = DER_CONTENT;
          f[n].node = node;
          f[n].depth = depth;
          f[n].i = 0;
          f[n].count = count;
          f[n].slot = slot;
          f[n].content = 0;
          n++;
          if (nd->kind == BCIR_EMIT_CHOICE) {       /* the chosen alternative's member encoding */
            m = &c->plan->members[nd->first_member + count];
            role = DER_MEMBER;
            depth++;
            mode = DER_CALL;
          } else {
            mode = DER_RESUME;
          }
          continue;
        default:
          ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
          continue;
      }
      if (slot < c->scratch_cap) c->scratch[slot] = (uint32_t)content;
      ret = content;
      continue;
    }
    if (mode == DER_RETURN) {                       /* `ret` delivered to the frame below */
      if (n == 0) return ret;
      t = &f[n - 1];
      if (t->role == DER_FULL) {
        const bcir_emit_node *nd = &c->plan->nodes[t->node];
        n--;
        ret = c->status != BCIR_EMIT_OK
                  ? 0
                  : identifier_size(nd->universal) + definite_length_size(ret) + ret;
        continue;
      }
      if (t->role == DER_MEMBER) {
        const bcir_emit_member *tm = t->m;
        const bcir_emit_node *inner = &c->plan->nodes[tm->node];
        size_t inner_content = ret;
        n--;
        if (c->status != BCIR_EMIT_OK && c->status != BCIR_EMIT_SCRATCH_SHORT) {
          ret = 0;
        } else if (tm->explicit_tag) {
          /* 8.14.3: the tag WRAPS the base encoding, so the inner header is inside. */
          size_t inner_total = (inner->kind == BCIR_EMIT_CHOICE)
                                   ? inner_content
                                   : identifier_size(inner->universal) +
                                         definite_length_size(inner_content) + inner_content;
          ret = identifier_size((uint32_t)tm->tag) + definite_length_size(inner_total) + inner_total;
        } else {
          /* 8.14.4: the tag REPLACES the base tag, so the content is carried unchanged. */
          ret = identifier_size((uint32_t)tm->tag) + definite_length_size(inner_content) + inner_content;
        }
        continue;
      }
      if (c->plan->nodes[t->node].kind == BCIR_EMIT_CHOICE) {
        t->content = ret;                           /* the alternative is the CHOICE's content */
      } else {
        t->content += ret;
        if (c->status != BCIR_EMIT_OK && c->status != BCIR_EMIT_SCRATCH_SHORT) {
          n--;
          ret = 0;
          continue;
        }
        t->i++;
        mode = DER_RESUME;
        continue;
      }
    } else {                                        /* DER_RESUME: a SEQUENCE's or SEQUENCE OF's next component */
      const bcir_emit_node *nd;
      t = &f[n - 1];
      nd = &c->plan->nodes[t->node];
      if (nd->kind == BCIR_EMIT_SEQUENCE) {
        int refused = 0;
        while (t->i < nd->member_count) {
          const bcir_emit_member *mm = &c->plan->members[nd->first_member + t->i];
          int present = 1;
          if (!member_present(c, mm, 1, t->depth + 1, &present)) {
            refused = 1;
            break;
          }
          if (present) break;
          t->i++;
        }
        if (refused) {                              /* the content returns 0, its slot unwritten */
          n--;
          ret = 0;
          mode = DER_RETURN;
          continue;
        }
        if (t->i < nd->member_count) {
          m = &c->plan->members[nd->first_member + t->i];
          role = DER_MEMBER;
          depth = t->depth + 1;
          mode = DER_CALL;
          continue;
        }
      } else if (t->i < t->count) {
        role = DER_FULL;
        node = (uint32_t)nd->element;
        depth = t->depth + 1;
        mode = DER_CALL;
        continue;
      }
    }
    /* the content frame is whole: its length into its slot, and returned */
    if (t->slot < c->scratch_cap) c->scratch[t->slot] = (uint32_t)t->content;
    ret = t->content;
    n--;
    mode = DER_RETURN;
  }
}

/* The write pass, over the lengths the measure pass left in the scratch. Its full and member roles are tail calls,
 * so only a SEQUENCE's or SEQUENCE OF's content holds a frame; a 0 from anywhere is the pass's 0. */
static int der_write_full(emit_ctx *c, uint32_t root) {
  der_frame f[EMIT_FRAMES];
  uint32_t n = 0, node = root, depth = 0;
  const bcir_emit_member *m = NULL;
  uint8_t role = DER_FULL;
  int call = 1;

  for (;;) {
    der_frame *t;
    const bcir_emit_node *nd;
    if (call) {
      uint8_t byte = 0;
      uint32_t count = 0;
      const uint8_t *data = NULL;

      if (role == DER_MEMBER) {
        const bcir_emit_node *inner = &c->plan->nodes[m->node];
        size_t inner_content;
        if (m->tag < 0) {
          role = DER_FULL;
          node = m->node;
          continue;
        }
        if (c->visits >= c->scratch_cap) return ctx_fail(c, BCIR_EMIT_SCRATCH_SHORT);
        inner_content = c->scratch[c->visits]; /* the inner node's own slot, not yet consumed */
        if (m->explicit_tag) {
          size_t inner_total = (inner->kind == BCIR_EMIT_CHOICE)
                                   ? inner_content
                                   : identifier_size(inner->universal) +
                                         definite_length_size(inner_content) + inner_content;
          put_identifier(c, m->tag_class, 1, (uint32_t)m->tag);
          put_definite_length(c, inner_total);
          role = DER_FULL;
        } else {
          put_identifier(c, m->tag_class, node_is_constructed(inner), (uint32_t)m->tag);
          put_definite_length(c, inner_content);
          role = DER_CONTENT;
        }
        node = m->node;
        continue;
      }
      nd = &c->plan->nodes[node];
      if (role == DER_FULL) {
        if (nd->kind != BCIR_EMIT_CHOICE) {
          size_t content;
          if (c->visits >= c->scratch_cap) return ctx_fail(c, BCIR_EMIT_SCRATCH_SHORT);
          content = c->scratch[c->visits]; /* peek the slot the content is about to consume */
          put_identifier(c, 0, node_is_constructed(nd), nd->universal);
          put_definite_length(c, content);
        }
        role = DER_CONTENT;
        continue;
      }
      if (depth > c->max_depth) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
      if (c->visits >= c->scratch_cap) return ctx_fail(c, BCIR_EMIT_SCRATCH_SHORT);
      c->visits++;
      switch ((bcir_emit_kind)nd->kind) {
        case BCIR_EMIT_BOOLEAN:
          if (!rd_u8(c, &byte)) return 0;
          /* 11.1: DER's TRUE is 0xFF exactly, not "any non-zero octet". */
          put(c, byte ? 0xFF : 0x00);
          break;
        case BCIR_EMIT_INTEGER:
        case BCIR_EMIT_ENUMERATED:
          if (!rd_u8(c, &byte) || !rd_take(c, byte, &data)) return 0;
          put_bytes(c, data, byte);
          break;
        case BCIR_EMIT_NULL:
          break;
        case BCIR_EMIT_OCTETSTRING:
        case BCIR_EMIT_STRING:
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          put_bytes(c, data, count);
          break;
        case BCIR_EMIT_OID:
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          if (!oid_octets(c, data, count, 0, NULL)) return 0;
          break;
        case BCIR_EMIT_SEQUENCE:
        case BCIR_EMIT_SEQUENCE_OF:
          if (nd->kind == BCIR_EMIT_SEQUENCE_OF) {
            if (!rd_u32(c, &count)) return 0;
            if (nd->element < 0) return ctx_fail(c, BCIR_EMIT_PLAN_MALFORMED);
          }
          if (n == EMIT_FRAMES) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
          f[n].node = node;
          f[n].depth = depth;
          f[n].i = 0;
          f[n].count = count;
          n++;
          call = 0;
          continue;
        case BCIR_EMIT_CHOICE:
          if (!rd_u32(c, &count)) return 0;
          if (count >= nd->member_count) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
          m = &c->plan->members[nd->first_member + count];
          role = DER_MEMBER;
          depth++;
          continue;
        default:
          return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      }
      if (n == 0) return 1;                         /* the node written: the frame below resumes */
      f[n - 1].i++;
      call = 0;
    }
    t = &f[n - 1];
    nd = &c->plan->nodes[t->node];
    if (nd->kind == BCIR_EMIT_SEQUENCE) {
      while (t->i < nd->member_count) {
        const bcir_emit_member *mm = &c->plan->members[nd->first_member + t->i];
        int present = 1;
        if (!member_present(c, mm, 1, t->depth + 1, &present)) return 0;
        if (present) break;
        t->i++;
      }
      if (t->i < nd->member_count) {
        m = &c->plan->members[nd->first_member + t->i];
        role = DER_MEMBER;
        depth = t->depth + 1;
        call = 1;
        continue;
      }
    } else if (t->i < t->count) {
      role = DER_FULL;
      node = (uint32_t)nd->element;
      depth = t->depth + 1;
      call = 1;
      continue;
    }
    n--;                                            /* the frame's components written */
    if (n == 0) return 1;
    f[n - 1].i++;
  }
}

/* --- BER: one pass, indefinite lengths ---------------------------------------------------- */
/*
 * 8.1.3.6 lets a CONSTRUCTED encoding leave its length open and close with an end-of-contents
 * pair. That is exactly why BER needs no measure pass and no scratch, and it is the whole
 * difference between this candidate and DER -- so the cost gap between the two rows is a
 * property of the encodings rather than of this file.
 */

/* A primitive's content length, read from the stream without descending: every primitive's size is there, ahead of
 * its value. A node's own primitive encoding and an implicitly tagged one (8.14.4) both write it definite -- what the
 * Python reference does and what 8.1.3.2 requires, the indefinite form being available to constructed encodings
 * only -- and differ only in the identifier, so the two read it here alike. */
static int ber_primitive_length(emit_ctx *c, const bcir_emit_node *node, size_t *content) {
  switch ((bcir_emit_kind)node->kind) {
    case BCIR_EMIT_BOOLEAN: *content = 1; return 1;
    case BCIR_EMIT_INTEGER:
    case BCIR_EMIT_ENUMERATED:
      if (c->stream_len - c->at < 1) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
      *content = c->stream[c->at];
      return 1;
    case BCIR_EMIT_NULL: *content = 0; return 1;
    case BCIR_EMIT_OCTETSTRING:
    case BCIR_EMIT_STRING: {
      uint32_t n;
      if (c->stream_len - c->at < 4) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
      n = ((uint32_t)c->stream[c->at] << 24) | ((uint32_t)c->stream[c->at + 1] << 16) |
          ((uint32_t)c->stream[c->at + 2] << 8) | (uint32_t)c->stream[c->at + 3];
      *content = n;
      return 1;
    }
    case BCIR_EMIT_OID: {
      uint32_t n;
      size_t size = 0;
      if (c->stream_len - c->at < 4) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
      n = ((uint32_t)c->stream[c->at] << 24) | ((uint32_t)c->stream[c->at + 1] << 16) |
          ((uint32_t)c->stream[c->at + 2] << 8) | (uint32_t)c->stream[c->at + 3];
      if ((size_t)n > c->stream_len - c->at - 4) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
      if (!oid_octets(c, c->stream + c->at + 4, n, 1, &size)) return 0;
      *content = size;
      return 1;
    }
    default: return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  }
}

/* One pass on an explicit stack, where three functions had recursed (R18): a node's FULL encoding, its CONTENT and a
 * MEMBER's encoding under its tag, as in DER. A constructed encoding left open pushes the frame that closes it --
 * the end-of-contents pair once its content is written -- and a SEQUENCE's or SEQUENCE OF's content holds the frame
 * that walks its components; every other call is in tail position and takes its caller's place. A 0 from anywhere
 * is the pass's 0, as each level's `return 0` was. Per depth: a content frame and its child's open encoding. */
typedef enum ber_frame_kind { BER_COMPONENTS = 0, BER_CLOSE = 1 } ber_frame_kind;   /* a der_frame's role, here */

static int ber_full(emit_ctx *c, uint32_t root) {
  der_frame f[DER_FRAMES];
  uint32_t n = 0, node = root, depth = 0;
  const bcir_emit_member *m = NULL;
  uint8_t role = DER_FULL;
  int call = 1;

  for (;;) {
    der_frame *t;
    const bcir_emit_node *nd;
    if (call) {
      uint8_t byte = 0;
      uint32_t count = 0;
      const uint8_t *data = NULL;
      size_t content = 0;

      if (role == DER_MEMBER) {
        const bcir_emit_node *inner = &c->plan->nodes[m->node];
        node = m->node;
        if (m->tag < 0) {
          role = DER_FULL;
          continue;
        }
        if (m->explicit_tag || node_is_constructed(inner)) {
          /* 8.14.3's explicit tag wraps the full encoding; an implicitly tagged constructed one is its content */
          if (n == DER_FRAMES) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
          put_identifier(c, m->tag_class, 1, (uint32_t)m->tag);
          put(c, 0x80);
          f[n].role = BER_CLOSE;
          n++;
          role = m->explicit_tag ? DER_FULL : DER_CONTENT;
          continue;
        }
        /* An implicitly tagged PRIMITIVE: definite length, its identifier the member's tag (8.14.4). */
        if (!ber_primitive_length(c, inner, &content)) return 0;
        put_identifier(c, m->tag_class, 0, (uint32_t)m->tag);
        put_definite_length(c, content);
        role = DER_CONTENT;
        continue;
      }
      nd = &c->plan->nodes[node];
      if (role == DER_FULL) {
        if (nd->kind != BCIR_EMIT_CHOICE) {
          if (node_is_constructed(nd)) {
            if (n == DER_FRAMES) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
            put_identifier(c, 0, 1, nd->universal);
            put(c, 0x80);
            f[n].role = BER_CLOSE;
            n++;
          } else {
            if (!ber_primitive_length(c, nd, &content)) return 0;
            put_identifier(c, 0, 0, nd->universal);
            put_definite_length(c, content);
          }
        }
        role = DER_CONTENT;
        continue;
      }
      if (depth > c->max_depth) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
      switch ((bcir_emit_kind)nd->kind) {
        case BCIR_EMIT_BOOLEAN:
          if (!rd_u8(c, &byte)) return 0;
          put(c, byte ? 0xFF : 0x00);
          break;
        case BCIR_EMIT_INTEGER:
        case BCIR_EMIT_ENUMERATED:
          if (!rd_u8(c, &byte) || !rd_take(c, byte, &data)) return 0;
          put_bytes(c, data, byte);
          break;
        case BCIR_EMIT_NULL:
          break;
        case BCIR_EMIT_OCTETSTRING:
        case BCIR_EMIT_STRING:
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          put_bytes(c, data, count);
          break;
        case BCIR_EMIT_OID:
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          if (!oid_octets(c, data, count, 0, NULL)) return 0;
          break;
        case BCIR_EMIT_SEQUENCE:
        case BCIR_EMIT_SEQUENCE_OF:
          if (nd->kind == BCIR_EMIT_SEQUENCE_OF) {
            if (!rd_u32(c, &count)) return 0;
            if (nd->element < 0) return ctx_fail(c, BCIR_EMIT_PLAN_MALFORMED);
            if (!bound_elements(c, (uint32_t)nd->element, count)) return 0;
          }
          if (n == DER_FRAMES) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
          f[n].role = BER_COMPONENTS;
          f[n].node = node;
          f[n].depth = depth;
          f[n].i = 0;
          f[n].count = count;
          n++;
          call = 0;
          continue;
        case BCIR_EMIT_CHOICE:
          if (!rd_u32(c, &count)) return 0;
          if (count >= nd->member_count) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
          m = &c->plan->members[nd->first_member + count];
          role = DER_MEMBER;
          depth++;
          continue;
        default:
          return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      }
      call = 0;
      /* the node written, so 1: delivered below */
      for (;;) {
        if (n == 0) return 1;
        if (f[n - 1].role != BER_CLOSE) break;
        put(c, 0x00);                               /* 8.1.5: the end-of-contents octets close it */
        put(c, 0x00);
        n--;
      }
      f[n - 1].i++;
    }
    t = &f[n - 1];
    nd = &c->plan->nodes[t->node];
    if (nd->kind == BCIR_EMIT_SEQUENCE) {
      while (t->i < nd->member_count) {
        const bcir_emit_member *mm = &c->plan->members[nd->first_member + t->i];
        int present = 1;
        if (!member_present(c, mm, 0, t->depth + 1, &present)) return 0;
        if (present) break;
        t->i++;
      }
      if (t->i < nd->member_count) {
        m = &c->plan->members[nd->first_member + t->i];
        role = DER_MEMBER;
        depth = t->depth + 1;
        call = 1;
        continue;
      }
    } else if (t->i < t->count) {
      role = DER_FULL;
      node = (uint32_t)nd->element;
      depth = t->depth + 1;
      call = 1;
      continue;
    }
    n--;                                            /* the components written: 1, delivered below */
    for (;;) {
      if (n == 0) return 1;
      if (f[n - 1].role != BER_CLOSE) break;
      put(c, 0x00);
      put(c, 0x00);
      n--;
    }
    f[n - 1].i++;
  }
}

/* --- X.697 JER: one pass of text ----------------------------------------------------------- */

/* The abstract integer arrives as minimal two's complement, of ANY width; JER needs it in
 * decimal. The first version accumulated into a uint64_t and silently truncated above 64
 * bits -- 2^64+7 came out as 7, which is a perfectly well-formed JER document of a
 * different value. That is the failure mode this whole harness exists to avoid, so the
 * conversion is long division on the magnitude octets and a width past the buffer is a
 * refusal rather than a wrap. */
static int put_int_decimal(emit_ctx *c, const uint8_t *octets, size_t len) {
  uint8_t mag[64];
  char digits[160];
  size_t i, start = 0;
  int d = 0;

  if (len > sizeof(mag)) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  if (len > 0 && (octets[0] & 0x80) != 0) {
    unsigned carry = 1;
    for (i = len; i-- > 0;) {
      unsigned value = (unsigned)((uint8_t)(~octets[i] & 0xFFu)) + carry;
      mag[i] = (uint8_t)(value & 0xFFu);
      carry = value >> 8;
    }
    put(c, '-');
  } else {
    for (i = 0; i < len; i++) mag[i] = octets[i];
  }

  while (start < len && mag[start] == 0) start++;
  if (start == len) {
    put(c, '0');
    return 1;
  }
  while (start < len) {
    unsigned remainder = 0;
    for (i = start; i < len; i++) {
      unsigned current = (remainder << 8) | mag[i];
      mag[i] = (uint8_t)(current / 10u);
      remainder = current % 10u;
    }
    if (d >= (int)sizeof(digits)) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
    digits[d++] = (char)('0' + (int)remainder);
    while (start < len && mag[start] == 0) start++;
  }
  for (i = (size_t)d; i-- > 0;) put(c, (uint8_t)digits[i]);
  return 1;
}

static void put_json_string(emit_ctx *c, const uint8_t *data, size_t len) {
  static const char hex[] = "0123456789abcdef";
  size_t i;
  put(c, '"');
  for (i = 0; i < len; i++) {
    uint8_t ch = data[i];
    if (ch == '"' || ch == '\\') { put(c, '\\'); put(c, ch); }
    else if (ch == '\n') { put(c, '\\'); put(c, 'n'); }
    else if (ch == '\r') { put(c, '\\'); put(c, 'r'); }
    else if (ch == '\t') { put(c, '\\'); put(c, 't'); }
    else if (ch == '\b') { put(c, '\\'); put(c, 'b'); }
    else if (ch == '\f') { put(c, '\\'); put(c, 'f'); }
    else if (ch < 0x20) {
      put(c, '\\'); put(c, 'u'); put(c, '0'); put(c, '0');
      put(c, (uint8_t)hex[ch >> 4]);
      put(c, (uint8_t)hex[ch & 0x0F]);
    } else {
      put(c, ch);
    }
  }
  put(c, '"');
}

/* A SEQUENCE's, SEQUENCE OF's or CHOICE's value being written: the next component, and whether one was. */
typedef struct jer_frame {
  uint32_t node, depth, i, count;
  int first;
} jer_frame;

/* One pass of text on an explicit stack, where it had recursed per constructed value (R18): a frame per open
 * SEQUENCE, SEQUENCE OF or CHOICE, one per depth, whose closing bracket is written when its last component returns. A
 * 0 from anywhere is the pass's 0. */
static int jer_node(emit_ctx *c, uint32_t root) {
  static const char upper[] = "0123456789ABCDEF";
  jer_frame f[EMIT_FRAMES];
  uint32_t n = 0, node = root, depth = 0;
  int call = 1;

  for (;;) {
    jer_frame *t;
    const bcir_emit_node *nd;
    if (call) {
      const bcir_emit_node *node_p = &c->plan->nodes[node];
      uint8_t byte = 0;
      uint32_t count = 0, i;
      const uint8_t *data = NULL;

      if (depth > c->max_depth) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
      switch ((bcir_emit_kind)node_p->kind) {
        case BCIR_EMIT_BOOLEAN:
          if (!rd_u8(c, &byte)) return 0;
          if (byte) { put(c, 't'); put(c, 'r'); put(c, 'u'); put(c, 'e'); }
          else { put(c, 'f'); put(c, 'a'); put(c, 'l'); put(c, 's'); put(c, 'e'); }
          break;
        case BCIR_EMIT_INTEGER:
          if (!rd_u8(c, &byte) || !rd_take(c, byte, &data)) return 0;
          if (!put_int_decimal(c, data, byte)) return 0;
          break;
        case BCIR_EMIT_ENUMERATED: {
          /* 22.2: the JSON string is the identifier of the item.
           * NOT the number -- X.690 8.4 encodes the number and X.697 deliberately does not,
           * which is why the plan carries the identifiers at all. Sharing this branch with
           * INTEGER emitted `4` where the standard requires `"red"`. */
          int64_t value = 0;
          uint32_t k;
          if (!rd_u8(c, &byte) || !rd_take(c, byte, &data)) return 0;
          if (byte == 0 || byte > 8) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
          value = (data[0] & 0x80u) ? -1 : 0;              /* sign-extend, then shift in */
          for (i = 0; i < byte; i++) value = (int64_t)(((uint64_t)value << 8) | data[i]);
          for (k = 0; k < node_p->enum_count; k++)
            if (c->plan->enums[node_p->first_enum + k].number == value) break;
          /* 22.1 gives an enumerated value no numeric spelling, so there is nothing to fall
           * back to: a number outside the enumeration has no JER document at all. */
          if (k == node_p->enum_count) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
          put(c, '"');
          put_bytes(c, (const uint8_t *)c->plan->enums[node_p->first_enum + k].name,
                    c->plan->enums[node_p->first_enum + k].name_len);
          put(c, '"');
          break;
        }
        case BCIR_EMIT_NULL:
          put(c, 'n'); put(c, 'u'); put(c, 'l'); put(c, 'l');
          break;
        case BCIR_EMIT_OCTETSTRING:
          /* 25.3: an OCTET STRING is an upper-case hexadecimal string. */
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          put(c, '"');
          for (i = 0; i < count; i++) {
            put(c, (uint8_t)upper[data[i] >> 4]);
            put(c, (uint8_t)upper[data[i] & 0x0F]);
          }
          put(c, '"');
          break;
        case BCIR_EMIT_STRING:
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          put_json_string(c, data, count);
          break;
        case BCIR_EMIT_OID:
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          put_json_string(c, data, count);
          break;
        case BCIR_EMIT_SEQUENCE:
        case BCIR_EMIT_SEQUENCE_OF:
        case BCIR_EMIT_CHOICE:
          if (node_p->kind == BCIR_EMIT_SEQUENCE_OF) {
            if (!rd_u32(c, &count)) return 0;
            if (node_p->element < 0) return ctx_fail(c, BCIR_EMIT_PLAN_MALFORMED);
            if (!bound_elements(c, (uint32_t)node_p->element, count)) return 0;
            put(c, '[');
          } else if (node_p->kind == BCIR_EMIT_CHOICE) {
            const bcir_emit_member *m;
            if (!rd_u32(c, &count)) return 0;
            if (count >= node_p->member_count) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            m = &c->plan->members[node_p->first_member + count];
            put(c, '{');
            put_json_string(c, (const uint8_t *)m->name, m->name_len);
            put(c, ':');
          } else {
            put(c, '{');
          }
          if (n == EMIT_FRAMES) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
          f[n].node = node;
          f[n].depth = depth;
          f[n].i = 0;
          f[n].count = count;
          f[n].first = 1;
          n++;
          if (node_p->kind == BCIR_EMIT_CHOICE) {   /* the alternative's value, then the closing brace */
            node = c->plan->members[node_p->first_member + count].node;
            depth++;
            continue;
          }
          call = 0;
          continue;
        default:
          return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      }
      if (n == 0) return 1;                         /* the value written: its frame resumes */
      f[n - 1].i++;
      call = 0;
    }
    t = &f[n - 1];
    nd = &c->plan->nodes[t->node];
    if (nd->kind == BCIR_EMIT_SEQUENCE) {
      while (t->i < nd->member_count) {
        const bcir_emit_member *m = &c->plan->members[nd->first_member + t->i];
        int present = 1;
        if (!member_present(c, m, 1, t->depth + 1, &present)) return 0;
        if (present) {
          if (!t->first) put(c, ',');
          t->first = 0;
          /* 27.3.2: the member's IDENTIFIER is what a JER document carries -- the reason this emitter
           * cannot be schema-free. */
          put_json_string(c, (const uint8_t *)m->name, m->name_len);
          put(c, ':');
          node = m->node;
          depth = t->depth + 1;
          call = 1;
          break;
        }
        t->i++;
      }
      if (call) continue;
      put(c, '}');
    } else if (nd->kind == BCIR_EMIT_SEQUENCE_OF) {
      if (t->i < t->count) {
        if (t->i) put(c, ',');
        node = (uint32_t)nd->element;
        depth = t->depth + 1;
        call = 1;
        continue;
      }
      put(c, ']');
    } else {
      put(c, '}');                                  /* a CHOICE's one alternative written */
    }
    n--;
    if (n == 0) return 1;
    f[n - 1].i++;
  }
}

/* --- X.696 CANONICAL-OER: one pass --------------------------------------------------------- */

static void put_oer_length(emit_ctx *c, size_t count) { put_definite_length(c, count); }

/* 8.7.2: the class, then the number in the other six bits, or above 62 in octets of its own. */
static void put_oer_tag(emit_ctx *c, uint8_t tag_class, uint32_t number) {
  put(c, (uint8_t)(tag_class | (number < 63 ? number : 0x3F)));
  if (number >= 63) put_tag_number(c, number);
}

/* 10.3 / 10.4: the fixed word width the constraint selects, and its sign. Width 0 is
 * 10.3 e) / 10.4 e), the length-prefixed variable-size form.
 *
 * The split between the two clauses is whether a lower bound EXISTS and is non-negative --
 * not whether the bounds happen to be small -- so a type with no lower bound is signed
 * however tight its upper bound is. This mirrors the Python `_oer_integer_form` clause for
 * clause; both read the plan, and the oracle reads the live constraint. */
static void oer_integer_form(const emit_ctx *c, const bcir_emit_node *node, unsigned *width,
                             int *is_signed) {
  static const uint64_t unsigned_limit[4] = {0xFFull, 0xFFFFull, 0xFFFFFFFFull,
                                             0xFFFFFFFFFFFFFFFFull};
  static const unsigned widths[4] = {1, 2, 4, 8};
  const bcir_emit_constraint *k;
  int i;

  *width = 0;
  *is_signed = 1;
  if (node->constraint < 0) return;
  k = &c->plan->constraints[node->constraint];
  if (k->value_low.present && !k->value_low.negative) {   /* 10.2 a) -> 10.3, unsigned */
    *is_signed = 0;
    if (!k->value_high.present || k->value_high.negative) return;      /* 10.3 e) */
    for (i = 0; i < 4; i++)
      if (k->value_high.magnitude <= unsigned_limit[i]) { *width = widths[i]; return; }
    return;                                                           /* 10.3 e) */
  }
  if (!k->value_low.present || !k->value_high.present) return;         /* 10.4 e) */
  for (i = 0; i < 4; i++) {
    /* `top` is 2^(bits-1): the magnitude of the most negative value the word holds, and one
     * past the largest positive one. Written this way because 8 octets makes 2^63 the
     * boundary and computing `1 << 64` to get the limit would be undefined. */
    uint64_t top = 1ull << (widths[i] * 8u - 1u);
    int low_ok = k->value_low.negative ? (k->value_low.magnitude <= top)
                                       : (k->value_low.magnitude < top);
    int high_ok = k->value_high.negative || k->value_high.magnitude < top;
    if (low_ok && high_ok) { *width = widths[i]; return; }
  }
}

/* Write a value the stream carries as minimal two's complement into the fixed `width`-octet
 * word the constraint selected. REFUSES rather than truncates: a value outside its own
 * constraint is a well-formed document of a different value, which is the failure this
 * whole constraint-carrying plan version exists to stop. */
static int oer_fixed_word(emit_ctx *c, const uint8_t *data, size_t n, unsigned width,
                          int is_signed) {
  uint8_t fill;
  size_t i;

  if (n == 0) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
  /* A non-negative value's minimal two's-complement form always has its top bit clear, so
   * a set one here means the value is negative -- and an unsigned field cannot hold it. */
  fill = (uint8_t)((data[0] & 0x80u) ? 0xFFu : 0x00u);
  if (!is_signed && fill == 0xFFu) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  if (n > width) {
    for (i = 0; i < n - width; i++)
      if (data[i] != fill) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
    if (is_signed && (((data[n - width] ^ fill) & 0x80u) != 0))
      return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
    put_bytes(c, data + (n - width), width);
    return 1;
  }
  for (i = n; i < width; i++) put(c, fill);
  put_bytes(c, data, n);
  return 1;
}

/* 14.1 / 27.2: whether a SIZE constraint fixes a single length. A RANGE is not enough -- only an
 * exact length lets a decoder find the end of the field without a determinant. */
static int oer_fixed_size(const emit_ctx *c, const bcir_emit_node *node) {
  const bcir_emit_constraint *k;
  if (node->constraint < 0) return 0;
  k = &c->plan->constraints[node->constraint];
  if (!k->size_low.present || !k->size_high.present) return 0;
  if (k->size_low.negative || k->size_high.negative) return 0;
  return k->size_low.magnitude == k->size_high.magnitude;
}

/* X.696 8.2.8: a string of `count` octets or characters inside the range of sizes that its OER encoding is shaped by
 * -- emit.py's `_oer_hold_size`, as oer.py's `_size_held`: what no decoder of the type reads is not written. */
static int oer_hold_size(emit_ctx *c, const bcir_emit_node *node, uint64_t count) {
  const bcir_emit_constraint *k;
  if (node->constraint < 0) return 1;
  k = &c->plan->constraints[node->constraint];
  if (k->size_low.present && !k->size_low.negative && count < k->size_low.magnitude)
    return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  if (k->size_high.present && (k->size_high.negative || count > k->size_high.magnitude))
    return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  return 1;
}

/* 27.2's known-multiplier character types, restricted to the ones this plan compiles as
 * `string`. UTF8String is deliberately absent: 27.1 keeps it out because a character costs
 * 1..4 octets there, so its length is never implied by a character count. */
static int oer_known_multiplier(uint32_t universal) {
  return universal == 18u || universal == 19u || universal == 22u || universal == 26u;
}

/* A SEQUENCE's or SEQUENCE OF's components being written, and for a SEQUENCE its preamble's place and the presence
 * bits patched into it so far. */
typedef struct oer_frame {
  uint32_t node, depth, i, count;
  size_t preamble_at, seen;
} oer_frame;

/* One pass on an explicit stack, where it had recursed per constructed value (R18): a frame per open SEQUENCE or
 * SEQUENCE OF, one per depth; a CHOICE's alternative takes the CHOICE's place. A 0 from anywhere is the pass's 0. */
static int per_int_magnitude(emit_ctx *c, const uint8_t *data, size_t len, int *negative,
                             uint64_t *magnitude);
static int per_compare(int a_neg, uint64_t a_mag, int b_neg, uint64_t b_mag);

/* X.696 10 and 11: the value an OER encoding is shaped by -- an INTEGER inside its effective
 * value bounds (the extensible ones excluded, as `value_low`/`value_high` record them), a
 * non-extensible ENUMERATED one of its enumerators -- emit.py's `_oer_hold`, as oer.py's
 * `_value_violation`. This wrote 21 as `INTEGER (10..20)` and 3 as a three-item ENUMERATED,
 * octets the oracle's OER decoder refuses. */
static int oer_hold(emit_ctx *c, const bcir_emit_node *node, const uint8_t *data, size_t len) {
  int negative = 0;
  uint64_t magnitude = 0;
  if (node->kind == BCIR_EMIT_ENUMERATED) {
    uint32_t k;
    int64_t value;
    if (node->extensible || node->enum_count == 0) return 1; /* none listed: no set to hold */
    if (!per_int_magnitude(c, data, len, &negative, &magnitude)) return 0;
    if (magnitude > (negative ? (uint64_t)INT64_MAX + 1u : (uint64_t)INT64_MAX))
      return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
    value = negative ? (int64_t)(0u - magnitude) : (int64_t)magnitude;
    for (k = 0; k < node->enum_count; k++)
      if (c->plan->enums[node->first_enum + k].number == value) return 1;
    return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  }
  if (node->constraint < 0) return 1;
  {
    const bcir_emit_constraint *k = &c->plan->constraints[node->constraint];
    if (!k->value_low.present && !k->value_high.present) return 1;
    if (len == 0) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
    /* A value past 64 bits is past every bound the plan can record, on its own side only:
     * `INTEGER (0..MAX)` holds 2^70 (IF-3's differential found it refused). */
    if (len > 9 || (len == 9 && data[0] != ((data[0] & 0x80u) ? 0xFFu : 0x00u)) ||
        (len == 9 && data[0] == 0xFFu && data[1] == 0x00u && (data[2] | data[3] | data[4] |
         data[5] | data[6] | data[7] | data[8]) == 0u)) {
      int below = (data[0] & 0x80u) != 0u;
      if (below ? k->value_low.present : k->value_high.present)
        return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      return 1;
    }
    if (!per_int_magnitude(c, data, len, &negative, &magnitude)) return 0;
    if (k->value_low.present &&
        per_compare(negative, magnitude, k->value_low.negative, k->value_low.magnitude) < 0)
      return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
    if (k->value_high.present &&
        per_compare(negative, magnitude, k->value_high.negative, k->value_high.magnitude) > 0)
      return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  }
  return 1;
}

static int oer_node(emit_ctx *c, uint32_t root) {
  oer_frame f[EMIT_FRAMES];
  uint32_t n = 0, node = root, depth = 0;
  int call = 1;

  for (;;) {
    oer_frame *t;
    const bcir_emit_node *nd;
    if (call) {
      const bcir_emit_node *node_p = &c->plan->nodes[node];
      uint8_t byte = 0;
      uint32_t count = 0, i;
      const uint8_t *data = NULL;

      if (depth > c->max_depth) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
      switch ((bcir_emit_kind)node_p->kind) {
        case BCIR_EMIT_BOOLEAN:
          if (!rd_u8(c, &byte)) return 0;
          /* 9: any non-zero octet is TRUE, and CANONICAL-OER fixes it at 0xFF. */
          put(c, byte ? 0xFF : 0x00);
          break;
        case BCIR_EMIT_INTEGER: {
          /* 10.3 / 10.4. A constrained integer is a FIXED-WIDTH word with no length
           * determinant; only the unbounded cases 10.3 e) / 10.4 e) are length-prefixed. */
          unsigned width = 0;
          int is_signed = 1;
          if (!rd_u8(c, &byte) || !rd_take(c, byte, &data)) return 0;
          if (!oer_hold(c, node_p, data, byte)) return 0;
          oer_integer_form(c, node_p, &width, &is_signed);
          if (width != 0) {
            if (!oer_fixed_word(c, data, byte, width, is_signed)) return 0;
            break;
          }
          if (!is_signed) {
            /* 10.3 e) is UNSIGNED, and the stream carries the minimal SIGNED form -- which
             * gives a value at or above 0x80 a leading zero octet the unsigned form drops. A
             * NEGATIVE value is the one whose signed form has its top bit set, so that is read
             * before the zero is dropped: read after it, every value whose magnitude fills its
             * top octet (128, 32768, 2^55) was refused as negative (IF-3's differential). */
            if ((data[0] & 0x80u) != 0) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            while (byte > 1 && data[0] == 0x00) { data++; byte--; }
          }
          put_oer_length(c, byte);
          put_bytes(c, data, byte);
          break;
        }
        case BCIR_EMIT_ENUMERATED:
          /* 11 gives ENUMERATED its own form and reads NO constraint: the short form below 128,
           * else a long form whose count octet has its top bit set and whose body is SIGNED.
           * It is not 10's integer, and sharing a branch with one emitted `01 05` where the
           * standard says `05` -- a well-formed document of a different value for every
           * enumerated ever encoded through this plan. */
          if (!rd_u8(c, &byte) || !rd_take(c, byte, &data)) return 0;
          if (byte == 0) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
          if (!oer_hold(c, node_p, data, byte)) return 0;
          if (byte == 1 && data[0] < 0x80u) { put(c, data[0]); break; }      /* 11.3 */
          if (byte > 0x7Fu) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);       /* 11.4 */
          put(c, (uint8_t)(0x80u | byte));
          put_bytes(c, data, byte);
          break;
        case BCIR_EMIT_NULL:
          break; /* 15: no octets at all */
        case BCIR_EMIT_OCTETSTRING: /* 14 */
        case BCIR_EMIT_STRING: {    /* 27 */
          /* OER does not see the SIZE of another character string (8.2.2 h). Every repertoire that
           * `oer_known_multiplier` admits is single-octet, so the stream's octet count IS the
           * character count 27.2 is about. */
          const int sized =
              node_p->kind == BCIR_EMIT_OCTETSTRING || oer_known_multiplier(node_p->universal);
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          if (sized && !oer_hold_size(c, node_p, count)) return 0;
          /* 14.1 and 27.2 drop the length determinant when the size is pinned to one value. */
          if (sized && oer_fixed_size(c, node_p)) {
            put_bytes(c, data, count);
            break;
          }
          put_oer_length(c, count);
          put_bytes(c, data, count);
          break;
        }
        case BCIR_EMIT_OID: {       /* 21 */
          size_t size = 0;
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          if (!oid_octets(c, data, count, 1, &size)) return 0;
          put_oer_length(c, size);
          if (!oid_octets(c, data, count, 0, NULL)) return 0;
          break;
        }
        case BCIR_EMIT_SEQUENCE: {
          /* 16.2: a preamble of one bit per OPTIONAL/DEFAULT component, MSB first, zero-padded to an octet
           * boundary (16.2.4).
           *
           * The preamble precedes the components on the wire, but the presence octets are INTERLEAVED with values in
           * the stream, so it cannot simply be written first. The first version walked the members twice, once to
           * collect the bits and once to emit; a fuzzer found the hang that implies, because every nested SEQUENCE
           * then re-walks its whole subtree and the cost is exponential in depth.
           *
           * The preamble's SIZE, though, comes from the PLAN -- it is the number of optional components, which no
           * value can change. So the space is reserved, the body is emitted in one pass, and the bits are patched
           * into the reserved octets as each presence flag is read.
           *
           * 16.2.2: an extensible type's preamble LEADS with the extension bit. The plan refuses extension
           * additions, so the bit is always zero and needs no patch -- but it occupies the first position, so the
           * presence bits start at position one. Without it every presence bit sat one position early, which a
           * conforming decoder reads as the extension bit and the bits of the wrong components. */
          size_t optional_count = 0, preamble_octets, preamble_at;
          for (i = 0; i < node_p->member_count; i++) {
            const bcir_emit_member *m = &c->plan->members[node_p->first_member + i];
            if (m->optional || m->has_default) optional_count++;
          }
          preamble_octets = (optional_count + (node_p->extensible ? 1u : 0u) + 7u) / 8u;
          preamble_at = c->written;
          for (i = 0; i < preamble_octets; i++) put(c, 0x00);
          if (n == EMIT_FRAMES) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
          f[n].node = node;
          f[n].depth = depth;
          f[n].i = 0;
          f[n].count = node_p->member_count;
          f[n].preamble_at = preamble_at;
          f[n].seen = node_p->extensible ? 1u : 0u;
          n++;
          call = 0;
          continue;
        }
        case BCIR_EMIT_SEQUENCE_OF: {
          /* 17.2: the quantity is itself a length-prefixed unsigned integer, NOT a fixed word. An empty SEQUENCE
           * OF is `01 00`; four zero octets instead produce a document a conforming decoder reads as a
           * three-element sequence. */
          uint8_t quantity[4];
          int q = 0, k;
          uint32_t value;
          if (!rd_u32(c, &count)) return 0;
          if (node_p->element < 0) return ctx_fail(c, BCIR_EMIT_PLAN_MALFORMED);
          if (!bound_elements(c, (uint32_t)node_p->element, count)) return 0;
          value = count;
          do {
            quantity[q++] = (uint8_t)(value & 0xFFu);
            value >>= 8;
          } while (value != 0);
          put_oer_length(c, (size_t)q);
          for (k = q - 1; k >= 0; k--) put(c, quantity[k]);
          if (n == EMIT_FRAMES) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
          f[n].node = node;
          f[n].depth = depth;
          f[n].i = 0;
          f[n].count = count;
          n++;
          call = 0;
          continue;
        }
        case BCIR_EMIT_CHOICE: {
          /* 20.1: the alternative's TAG identifies it -- a CHOICE is the one place OER puts a tag on the wire
           * (8.7.1). An untagged alternative shows its type's universal tag -- never its index, which made
           * `CHOICE { a INTEGER, ... }` under EXPLICIT TAGS `80 01 03` where the oracle writes `02 01 03`.
           *
           * An untagged CHOICE has no tag of its own, and NOTE 3 gives it that of the alternative chosen in IT,
           * which the stream names next: the cursor reads ahead to the one that shows a tag and comes back. */
          const bcir_emit_member *m, *shown;
          size_t resume;
          if (!rd_u32(c, &count)) return 0;
          if (count >= node_p->member_count) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
          m = shown = &c->plan->members[node_p->first_member + count];
          resume = c->at;
          for (i = depth; shown->tag < 0 && c->plan->nodes[shown->node].kind == BCIR_EMIT_CHOICE; i++) {
            const bcir_emit_node *inner = &c->plan->nodes[shown->node];
            if (i == c->max_depth) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
            if (!rd_u32(c, &count)) return 0;
            if (count >= inner->member_count) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            shown = &c->plan->members[inner->first_member + count];
          }
          c->at = resume;
          if (shown->tag >= 0) put_oer_tag(c, shown->tag_class, (uint32_t)shown->tag);
          else put_oer_tag(c, 0x00u, c->plan->nodes[shown->node].universal);
          node = m->node;                           /* the alternative, in the CHOICE's place */
          depth++;
          continue;
        }
        default:
          return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      }
      if (n == 0) return 1;                         /* the value written: its frame resumes */
      f[n - 1].i++;
      call = 0;
    }
    t = &f[n - 1];
    nd = &c->plan->nodes[t->node];
    if (nd->kind == BCIR_EMIT_SEQUENCE) {
      while (t->i < nd->member_count) {
        const bcir_emit_member *m = &c->plan->members[nd->first_member + t->i];
        int present = 1;
        /* 31.9: a DEFAULT component equal to its default is ABSENT, and the PREAMBLE bit must say so too --
         * writing a 1 and then no field would misalign every component after it. */
        if (!member_present(c, m, 1, t->depth + 1, &present)) return 0;
        if (m->optional || m->has_default) {
          if (present && c->out) {
            /* Guarded exactly as `put` is: count always, write only where there is room. A short buffer drops
             * these bits along with everything else past the cap, and `written` still reports the true total so
             * the caller can retry. */
            size_t at = t->preamble_at + (t->seen >> 3);
            if (at < c->out_cap) c->out[at] |= (uint8_t)(0x80u >> (t->seen & 7u));
          }
          t->seen++;
          if (!present) {
            t->i++;
            continue;
          }
        }
        node = m->node;
        depth = t->depth + 1;
        call = 1;
        break;
      }
      if (call) continue;
    } else if (t->i < t->count) {
      node = (uint32_t)nd->element;
      depth = t->depth + 1;
      call = 1;
      continue;
    }
    n--;                                            /* the components written */
    if (n == 0) return 1;
    f[n - 1].i++;
  }
}

/* --- X.691 PER: the field encoders of clause 11 -----------------------------------------------
 *
 * These read no schema at all -- an integer and a pair of bounds go in, bits come out --
 * which is exactly why the Python rail IMPORTS them from the oracle instead of retyping
 * them. This rail has no such option: it is the second implementation, and the differential
 * against E1 is what makes it worth having.
 *
 * ARITHMETIC RANGE. A bound is at most 2^64-1 by the plan format's own limit, so an offset
 * within a finite range fits a uint64 except at the extremes; those are REFUSED. The
 * unconstrained form of 13.2.4 is exempt and handles any width, because it passes the
 * stream's own minimal two's-complement octets straight through -- which is how the corpus's
 * 400-bit integer encodes without a bignum anywhere in this file. */

#define PER_64K (64u * 1024u)
#define PER_2_OCTET_MAX (16u * 1024u)
#define PER_FRAG_UNIT (16u * 1024u)

/* 11.9.3.6 / 11.9.3.7: the one- and two-octet unconstrained length forms. The fragmented
 * form of 11.9.3.8 belongs to the payload loop, which is the only place that can split. */
static int per_unconstrained_length(emit_ctx *c, uint64_t count) {
  per_align(c);
  if (count <= 127u) return put_bits(c, count, 8);
  if (count < PER_2_OCTET_MAX) {
    put_bit(c, 1);
    put_bit(c, 0);
    return put_bits(c, count, 14);
  }
  return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
}

/* 11.5: a constrained whole number, in whichever of the five cases applies. `offset` is
 * already value - lower, and `range` is upper - lower + 1.
 *
 * `range == 0` SPELLS 2^64, which is a real case rather than a defensive one:
 * `INTEGER (0..18446744073709551615)` and `INTEGER (-2^63..2^63-1)` both have exactly that
 * many values, and both are ordinary ASN.1. Refusing them would leave the C rail unable to
 * encode two types the Python rail encodes, which the differential would report as a gap in
 * the twin rather than as the arithmetic limit it actually is. Every such range lands in
 * 11.5.7.4 anyway, so the sentinel only has to survive as far as `bits_for_range` and the
 * span computation below. */
static int per_constrained(emit_ctx *c, uint64_t offset, uint64_t range) {
  if (range == 1) return 1;                          /* 11.5.4: empty bit-field */
  if (range != 0 && offset >= range) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  if (!c->per_aligned) return put_bits(c, offset, bits_for_range(range));   /* 11.5.6 */
  if (range != 0) {
    if (range <= 255u) return put_bits(c, offset, bits_for_range(range));   /* 11.5.7.1 */
    if (range == 256u) { per_align(c); return put_bits(c, offset, 8); }     /* 11.5.7.2 */
    if (range <= PER_64K) { per_align(c); return put_bits(c, offset, 16); } /* 11.5.7.3 */
  }
  {
    /* 11.5.7.4: the indefinite-length case. 13.2.6 a) makes the length itself a constrained
     * whole number with lb=1 and ub=the octet count the range needs. */
    uint8_t body[8];
    unsigned octets = 0, length_upper = 0, i;
    /* `range - 1` is the largest offset, and for the 2^64 sentinel that is 0xFF..FF -- which
     * is what `0 - 1` produces in unsigned arithmetic, so the sentinel needs no branch. */
    uint64_t value = offset, span = range - 1u;
    do { octets++; value >>= 8; } while (value != 0);
    do { length_upper++; span >>= 8; } while (span != 0);
    /* That length's range is at most 8, which 11.5.7.1 writes in the bits the range needs (none for a range of 1,
     * 11.5.4, a reach this branch never makes: its ranges exceed 64K, so the length's range is at least 3) -- the
     * write this function would make of it, made here so it never calls itself (R18), as bcir_per.c's reader
     * reads it (read_length_octets). */
    if (length_upper != 1u && !put_bits(c, (uint64_t)(octets - 1u), bits_for_range((uint64_t)length_upper)))
      return 0;
    per_align(c);
    for (i = 0; i < octets; i++)
      body[i] = (uint8_t)((offset >> (8u * (octets - 1u - i))) & 0xFFu);
    put_bit_octets(c, body, octets);
    return 1;
  }
}

/* 11.7: the offset from `lower` in the minimum octets, behind a length determinant. */
static int per_semi_constrained(emit_ctx *c, uint64_t offset) {
  uint8_t body[8];
  unsigned octets = 0, i;
  uint64_t value = offset;
  do { octets++; value >>= 8; } while (value != 0);
  if (!per_unconstrained_length(c, (uint64_t)octets)) return 0;
  per_align(c);
  for (i = 0; i < octets; i++)
    body[i] = (uint8_t)((offset >> (8u * (octets - 1u - i))) & 0xFFu);
  put_bit_octets(c, body, octets);
  return 1;
}

/* 11.8: two's complement in the minimum octets, behind a length determinant. The stream
 * already carries exactly that spelling, so this is a passthrough and therefore the one
 * integer path with no width ceiling at all. */
static int per_unconstrained_int(emit_ctx *c, const uint8_t *octets, size_t len) {
  if (len == 0) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
  if (!per_unconstrained_length(c, (uint64_t)len)) return 0;
  per_align(c);
  put_bit_octets(c, octets, len);
  return 1;
}

/* The stream's minimal two's complement as sign and magnitude, refusing anything past 64
 * bits. Only the paths that must do ARITHMETIC on the value call this; 13.2.4 does not. */
static int per_int_magnitude(emit_ctx *c, const uint8_t *data, size_t len, int *negative,
                             uint64_t *magnitude) {
  uint64_t value = 0;
  size_t i;
  if (len == 0) return ctx_fail(c, BCIR_EMIT_STREAM_SHORT);
  *negative = (data[0] & 0x80u) != 0;
  if (len > 9 || (len == 9 && ((*negative ? (uint8_t)0xFF : (uint8_t)0x00) != data[0])))
    return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  for (i = 0; i < len; i++) value = (value << 8) | data[i];
  if (*negative) {
    /* Two's complement to magnitude, within the width the octets actually occupy. */
    uint64_t mask = (len >= 8) ? 0xFFFFFFFFFFFFFFFFull : ((1ull << (8u * len)) - 1u);
    value = ((~value) & mask) + 1u;
    /* -2^64 (`FF` and eight zero octets) has a magnitude one past uint64_t, which wrapped to
     * 0: a constrained PER integer then wrote the offset of 0 for it, where the Python rail
     * refuses the value. */
    if (value == 0u) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  }
  *magnitude = value;
  return 1;
}

/* Bound arithmetic in sign and magnitude, because the plan records bounds that way and
 * X.691 needs differences a signed 64-bit word cannot always hold. `INTEGER (0..2^64-1)` has
 * a bound past int64 and `INTEGER (-2^63..2^63-1)` has a SPAN past uint64 by one, and both
 * are ordinary ASN.1 -- so converting to int64 first, which the first version did, refused
 * two types the Python rail encodes.
 *
 * `a - b` for a >= b, as a magnitude. Returns 0 and sets `*overflow` when the difference
 * does not fit, which is the honest boundary for a rail with no bignum. */
static uint64_t per_difference(int a_neg, uint64_t a_mag, int b_neg, uint64_t b_mag,
                               int *overflow) {
  *overflow = 0;
  if (a_mag == 0) a_neg = 0;
  if (b_mag == 0) b_neg = 0;
  if (a_neg == b_neg) {
    /* Same sign: the magnitudes subtract, and a >= b makes the result non-negative. */
    return a_neg ? (b_mag - a_mag) : (a_mag - b_mag);
  }
  /* a >= b with different signs means b is the negative one, so the magnitudes ADD. */
  if (a_mag > 0xFFFFFFFFFFFFFFFFull - b_mag) { *overflow = 1; return 0; }
  return a_mag + b_mag;
}

/* Order two sign-and-magnitude numbers. -1, 0 or 1 as `a` is below, equal to or above `b`. */
static int per_compare(int a_neg, uint64_t a_mag, int b_neg, uint64_t b_mag) {
  if (a_mag == 0) a_neg = 0;
  if (b_mag == 0) b_neg = 0;
  if (a_neg != b_neg) return a_neg ? -1 : 1;
  if (a_mag == b_mag) return 0;
  if (a_neg) return (a_mag > b_mag) ? -1 : 1;
  return (a_mag > b_mag) ? 1 : -1;
}
/* 13.1's extension root bounds and 17.3/20.4/30.4's size bounds, read off the plan. */
static void per_value_bounds(const emit_ctx *c, const bcir_emit_node *node,
                             const bcir_emit_bound **low, const bcir_emit_bound **high,
                             int *extensible) {
  static const bcir_emit_bound absent = {0, 0, 0};
  const bcir_emit_constraint *k;
  *low = *high = &absent;
  *extensible = 0;
  if (node->constraint < 0) return;
  k = &c->plan->constraints[node->constraint];
  *low = &k->root_value_low;
  *high = &k->root_value_high;
  *extensible = k->value_extensible;
}

/* 11.9.1 makes a length's lower bound default to ZERO rather than to "unknown": a length is
 * a count, and a count has a floor whether or not the schema wrote one down. */
static void per_size_bounds(const emit_ctx *c, const bcir_emit_node *node, uint64_t *lower,
                            int *has_upper, uint64_t *upper, int *extensible) {
  const bcir_emit_constraint *k;
  *lower = 0;
  *has_upper = 0;
  *upper = 0;
  *extensible = 0;
  if (node->constraint < 0) return;
  k = &c->plan->constraints[node->constraint];
  if (k->root_size_low.present && !k->root_size_low.negative) *lower = k->root_size_low.magnitude;
  if (k->root_size_high.present && !k->root_size_high.negative) {
    *has_upper = 1;
    *upper = k->root_size_high.magnitude;
  }
  *extensible = k->size_extensible;
}

/* 11.9.1 with 16.6, 17.3, 20.4 and 30.4, per.py's `_size_extension_bit` and emit.py's `_per_size_hold`: the count held
 * to the SIZE's own root -- an extensible SIZE writes its bit, zero inside the root and one outside it, and then reads
 * as unconstrained; a count outside a SIZE with no marker is refused -- and then the length's range made one 11.9 can
 * use: an upper bound at or past 64K is none (11.9.3.3's constrained form is for one below it). This passed every
 * upper bound to the constrained form, so `SIZE (0..65536)` wrote a 17-bit length where the oracle writes the
 * unconstrained one; and it held no count below the lower bound on the unconstrained path. */
static int per_size_hold(emit_ctx *c, uint64_t count, uint64_t *lower, int *has_upper, uint64_t *upper,
                         int extensible) {
  int inside = count >= *lower && (!*has_upper || count <= *upper);
  if (extensible) {
    put_bit(c, inside ? 0 : 1);
    if (!inside) { *lower = 0; *has_upper = 0; }
  } else if (!inside) {
    return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
  }
  if (*has_upper && *upper >= PER_64K) *has_upper = 0;
  return 1;
}

/* 23.2's sort key for one CHOICE alternative: its outer tag, class first. An untagged alternative uses its type's own
 * tag, and 23.3 gives an untagged nested CHOICE the smallest tag among ITS alternatives -- the smallest key of the
 * alternatives it reaches, so the walk takes the least of every tagged or non-CHOICE alternative it meets below one,
 * on an explicit stack (a frame per nested CHOICE, as deep as BCIR_EMIT_MAX_PLAN_DEPTH: R18), where it had recursed. */
static uint64_t per_member_key(const emit_ctx *c, const bcir_emit_member *m, uint32_t depth, int *nested) {
  const bcir_emit_node *node;
  *nested = 0;
  if (m->tag >= 0) {
    /* The plan spells a class as the X.690 Table 1 bits; shifting them above the tag number
     * makes one comparison sort by class first, which is what 23.2 asks for. */
    return ((uint64_t)(m->tag_class >> 6) << 32) | (uint64_t)(uint32_t)m->tag;
  }
  node = &c->plan->nodes[m->node];
  if (node->kind != BCIR_EMIT_CHOICE || node->member_count == 0 ||
      depth > BCIR_EMIT_MAX_PLAN_DEPTH)
    return (uint64_t)node->universal;             /* UNIVERSAL sorts as class 0 */
  *nested = 1;
  return 0;
}

typedef struct key_frame {
  uint32_t node, i;
} key_frame;

static uint64_t per_alternative_key(const emit_ctx *c, const bcir_emit_member *m) {
  key_frame f[EMIT_FRAMES];
  uint32_t n = 0;
  uint64_t best = 0;
  int nested = 0, any = 0;
  uint64_t key = per_member_key(c, m, 0, &nested);
  if (!nested) return key;
  f[n].node = m->node;
  f[n].i = 0;
  n++;
  while (n > 0) {
    key_frame *t = &f[n - 1];
    const bcir_emit_node *node = &c->plan->nodes[t->node];
    const bcir_emit_member *mm;
    if (t->i == node->member_count) {
      n--;
      continue;
    }
    mm = &c->plan->members[node->first_member + t->i];
    t->i++;
    key = per_member_key(c, mm, n, &nested);      /* a member of the frame at depth n - 1 sits at depth n */
    if (nested) {
      f[n].node = mm->node;                       /* depth n <= MAX, so n + 1 frames fit */
      f[n].i = 0;
      n++;
    } else if (!any || key < best) {
      best = key;
      any = 1;
    }
  }
  return best;
}

/* The chosen alternative's position in 23.2's canonical order, and how many there are.
 * Computed by counting alternatives that sort BEFORE it rather than by sorting the table:
 * the plan is the caller's memory and a scan has no scratch to ask for. */
static void per_choice_position(const emit_ctx *c, const bcir_emit_node *node,
                                uint32_t chosen, uint64_t *position) {
  uint64_t key = per_alternative_key(c, &c->plan->members[node->first_member + chosen]);
  uint32_t i;
  *position = 0;
  for (i = 0; i < node->member_count; i++) {
    uint64_t other;
    if (i == chosen) continue;
    other = per_alternative_key(c, &c->plan->members[node->first_member + i]);
    /* Ties are impossible in a legal CHOICE -- X.680 26.3 requires distinct tags -- so the
     * index is well defined without a tiebreak on declaration order. */
    if (other < key) (*position)++;
  }
}

/* 17.8 / 30.5.7 / 20.6's length determinant plus its material, including 11.9.3.8's
 * fragmentation. One copy of the determinant, for three kinds of material, because the fragmenting loop is the same
 * for octets, characters and SEQUENCE OF components -- which is exactly the observation that lets the Python rail
 * pass a range rather than pre-built bytes. Octets and characters are written here; a SEQUENCE OF's components are
 * values, which the node walk writes segment by segment between the determinants `per_next_length` writes. */
typedef enum per_payload_kind {
  PER_PAY_OCTETS = 0,
  PER_PAY_CHARS = 1
} per_payload_kind;

typedef struct per_payload {
  per_payload_kind kind;
  const uint8_t *data;      /* octets or characters */
  unsigned char_bits;       /* 30.5's bits per character */
  const uint8_t *char_map;  /* 30.5.4 b)'s renumbering, or null for the natural code */
  unsigned char_map_len;
  /* The natural code's check: the type's range, then the effective alphabet when there is one
   * (a PrintableString's 74 characters, a FROM constraint's) -- per.py's `char_code`. The
   * natural path checked neither, so a VisibleString carried DEL and a PrintableString `!`. */
  unsigned char_low, char_high;
  const uint8_t *alphabet;
  unsigned alphabet_len;
  int align_chars;          /* 30.5.6/30.5.7's alignment decision, made by the caller */
} per_payload;

static int per_emit_payload(emit_ctx *c, const per_payload *pay, uint64_t start,
                            uint64_t stop) {
  uint64_t i;
  if (pay->kind == PER_PAY_OCTETS) {
    per_align(c);
    put_bit_octets(c, pay->data + start, (size_t)(stop - start));
    return 1;
  }
  if (pay->align_chars) per_align(c);
  for (i = start; i < stop; i++) {
    unsigned value = pay->data[i];
    if (pay->char_map) {
      unsigned k;
      unsigned found = pay->char_map_len;
      for (k = 0; k < pay->char_map_len; k++)
        if (pay->char_map[k] == pay->data[i]) { found = k; break; }
      if (found == pay->char_map_len) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      value = found;
    } else {
      if (value < pay->char_low || value > pay->char_high) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      if (pay->alphabet) {
        unsigned k;
        for (k = 0; k < pay->alphabet_len; k++)
          if (pay->alphabet[k] == pay->data[i]) break;
        if (k == pay->alphabet_len) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      }
    }
    if (!put_bits(c, (uint64_t)value, pay->char_bits)) return 0;
  }
  return 1;
}

/* The determinant of the next segment of the material [at, count): `*stop` is where that segment ends, and `*more`
 * whether another determinant follows it. A constrained length (11.9.3.3: ub < 64K, the length a constrained whole
 * number) is one segment, never fragmented; otherwise each whole run of 16K blocks, up to four, is a fragment
 * (11.9.3.8), and the remainder is one segment behind an unconstrained length -- an empty one when the fragments
 * filled the material exactly (11.9.3.8.3 NOTE: a final fragment that exactly fills the last block is still followed
 * by a zero length, so the loop always emits a terminating short form). */
static int per_next_length(emit_ctx *c, uint64_t count, uint64_t lower, int has_upper, uint64_t upper,
                           uint64_t at, uint64_t *stop, int *more) {
  uint64_t remaining = count - at;
  *more = 0;
  *stop = count;
  if (has_upper) {
    if (count < lower || count > upper) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
    return per_constrained(c, count - lower, upper - lower + 1u);
  }
  if (remaining >= PER_FRAG_UNIT) {
    uint64_t blocks = remaining / PER_FRAG_UNIT;                /* 11.9.3.8.1 */
    if (blocks > 4u) blocks = 4u;
    per_align(c);
    if (!put_bits(c, 0xC0u | blocks, 8)) return 0;              /* 11.9.3.8 */
    *stop = at + blocks * PER_FRAG_UNIT;
    *more = 1;
    return 1;
  }
  return per_unconstrained_length(c, remaining);
}

/* Octets or characters behind their determinants, each segment written after the determinant that counts it. */
static int per_length_and_payload(emit_ctx *c, uint64_t count, uint64_t lower,
                                  int has_upper, uint64_t upper, const per_payload *pay) {
  uint64_t start = 0, stop = 0;
  int more = 1;
  while (more) {
    if (!per_next_length(c, count, lower, has_upper, upper, start, &stop, &more)) return 0;
    if (stop > start && !per_emit_payload(c, pay, start, stop)) return 0;
    start = stop;
  }
  return 1;
}

/* X.680 43's canonical order for the two known-multiplier types whose full range is not
 * contiguous. Everything else 30.1 lists has a contiguous range `per_char_bits` derives. */
static const char per_numeric_alphabet[] = " 0123456789";
static const char per_printable_alphabet[] =
    " '()+,-./0123456789:=?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/* 30.1's known-multiplier types, restricted to the ones this plan compiles as `string`.
 * BMPString and UniversalString are known-multiplier too, but `_LEAF_KIND` has no rule for
 * them, so listing them would describe a case that cannot arise. */
static int per_known_multiplier(uint32_t universal, unsigned *low, unsigned *high) {
  switch (universal) {
    case 18u: *low = 32u; *high = 57u; return 1;   /* NumericString */
    case 19u: *low = 32u; *high = 122u; return 1;  /* PrintableString */
    case 22u: *low = 0u; *high = 127u; return 1;   /* IA5String */
    case 26u: *low = 32u; *high = 126u; return 1;  /* VisibleString */
    default: return 0;
  }
}

/* 30.5.2-30.5.4: bits per character, and 30.5.4 b)'s renumbering when it applies.
 *
 * a) keeps the natural code value when it fits in `b` bits; b) renumbers the permitted
 * characters 0..N-1 in canonical order. Doing the fit test explicitly is what makes
 * IA5String cost 7 bits unaligned while a FROM("0".."9") alphabet costs 4. */
static void per_char_bits(const emit_ctx *c, const bcir_emit_node *node, per_payload *pay) {
  unsigned low = 0, high = 0, count, widest = 0, i;
  const char *alphabet = 0;
  unsigned alphabet_len = 0;
  unsigned *bits = &pay->char_bits, *map_len = &pay->char_map_len;
  const uint8_t **map = &pay->char_map;

  *map = 0;
  *map_len = 0;
  (void)per_known_multiplier(node->universal, &low, &high);
  if (node->constraint >= 0 && c->plan->constraints[node->constraint].alphabet_len > 0) {
    alphabet = c->plan->constraints[node->constraint].alphabet;
    alphabet_len = c->plan->constraints[node->constraint].alphabet_len;
  } else if (node->universal == 18u) {
    alphabet = per_numeric_alphabet;
    alphabet_len = (unsigned)(sizeof(per_numeric_alphabet) - 1u);
  } else if (node->universal == 19u) {
    alphabet = per_printable_alphabet;
    alphabet_len = (unsigned)(sizeof(per_printable_alphabet) - 1u);
  }

  pay->char_low = low;
  pay->char_high = high;
  pay->alphabet = (const uint8_t *)alphabet;
  pay->alphabet_len = alphabet_len;
  count = alphabet ? alphabet_len : (high - low + 1u);
  *bits = bits_for_range((uint64_t)count);
  if (c->per_aligned) {
    /* 30.5.2's ALIGNED rounding: up to the next power of two, which for an alphabet of one is 1 bit. */
    unsigned rounded = 1u;
    while (rounded < *bits) rounded <<= 1;
    *bits = rounded;
  }
  if (!alphabet) {
    if (high <= ((*bits >= 32u) ? 0xFFFFFFFFu : ((1u << *bits) - 1u))) return;  /* 30.5.4 a) */
    /* The renumbering is the contiguous range itself, so it needs no table. Represented by
     * a null map with a base, which is why `per_emit_payload` subtracts rather than searches
     * when `map` is null and the range does not start at zero -- see the caller. */
    *map = 0;
    return;
  }
  for (i = 0; i < alphabet_len; i++)
    if ((uint8_t)alphabet[i] > widest) widest = (uint8_t)alphabet[i];
  if (widest <= ((*bits >= 32u) ? 0xFFFFFFFFu : ((1u << *bits) - 1u))) return;  /* 30.5.4 a) */
  *map = (const uint8_t *)alphabet;                                            /* 30.5.4 b) */
  *map_len = alphabet_len;
}

/* A SEQUENCE's or SEQUENCE OF's components being written. A SEQUENCE: the next member, where its presence bitmap
 * starts and how many of its bits are patched. A SEQUENCE OF: the next element, the end of the segment its last
 * determinant counted, whether another determinant follows, and the bounds that determinant reads. */
typedef struct per_frame {
  uint32_t node, depth, i, seen;
  size_t bitmap_at;
  uint64_t at, stop, count, lower, upper;
  int has_upper, more;
} per_frame;

/* The value walk on an explicit stack, where it had recursed per constructed value (R18): a frame per open SEQUENCE
 * or SEQUENCE OF, one per depth; a CHOICE's alternative takes the CHOICE's place. A SEQUENCE OF's elements are
 * written segment by segment, each after the determinant that counts it, as the payload loop wrote them. A 0 from
 * anywhere is the walk's 0. */
static int per_node(emit_ctx *c, uint32_t root) {
  per_frame f[EMIT_FRAMES];
  uint32_t n = 0, node = root, depth = 0;
  int call = 1;

  for (;;) {
    per_frame *t;
    const bcir_emit_node *nd;
    if (call) {
      const bcir_emit_node *node_p = &c->plan->nodes[node];
      uint8_t byte = 0;
      uint32_t count = 0, i;
      const uint8_t *data = NULL;

      if (depth > c->max_depth) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
      switch ((bcir_emit_kind)node_p->kind) {
        case BCIR_EMIT_BOOLEAN:                              /* 12: one bit, no alignment */
          if (!rd_u8(c, &byte)) return 0;
          put_bit(c, byte ? 1 : 0);
          break;
        case BCIR_EMIT_NULL:
          break;                                          /* 18: no encoding at all */
        case BCIR_EMIT_INTEGER: {
          const bcir_emit_bound *low, *high;
          int extensible = 0, negative = 0, inside = 1, overflow = 0;
          uint64_t magnitude = 0;

          if (!rd_u8(c, &byte) || !rd_take(c, byte, &data)) return 0;
          per_value_bounds(c, node_p, &low, &high, &extensible);
          if (low->present || high->present) {
            if (!per_int_magnitude(c, data, byte, &negative, &magnitude)) return 0;
          }
          if (extensible) {
            /* 13.1: one bit saying whether the value is inside the extension root. Outside,
             * 13.2's constrained forms do not apply and the value goes unconstrained. */
            if (low->present &&
                per_compare(negative, magnitude, low->negative, low->magnitude) < 0)
              inside = 0;
            if (high->present &&
                per_compare(negative, magnitude, high->negative, high->magnitude) > 0)
              inside = 0;
            put_bit(c, inside ? 0 : 1);
            if (!inside) { if (!per_unconstrained_int(c, data, byte)) return 0; break; }
          }
          if (low->present && high->present) {                       /* 13.2.2 */
            uint64_t offset, span;
            if (per_compare(negative, magnitude, low->negative, low->magnitude) < 0 ||
                per_compare(negative, magnitude, high->negative, high->magnitude) > 0)
              return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            offset = per_difference(negative, magnitude, low->negative, low->magnitude,
                                    &overflow);
            if (overflow) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            span = per_difference(high->negative, high->magnitude, low->negative,
                                  low->magnitude, &overflow);
            if (overflow) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            /* `span + 1` wrapping to zero IS the 2^64 range sentinel, not an error. */
            { if (!per_constrained(c, offset, span + 1u)) return 0; break; }
          }
          if (low->present) {                                        /* 13.2.3 */
            uint64_t offset;
            if (per_compare(negative, magnitude, low->negative, low->magnitude) < 0)
              return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            offset = per_difference(negative, magnitude, low->negative, low->magnitude,
                                    &overflow);
            if (overflow) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            { if (!per_semi_constrained(c, offset)) return 0; break; }
          }
          { if (!per_unconstrained_int(c, data, byte)) return 0; break; }                /* 13.2.4 */
        }
        case BCIR_EMIT_ENUMERATED: {
          /* 14.1: an ENUMERATED encodes its INDEX into the root sorted ascending -- not its
           * value (X.690 8.4) and not its identifier (X.697 22.2). Three rules, three readings
           * of one field, which is why the plan carries the numbers as well as the names. */
          int negative = 0;
          uint64_t magnitude = 0;
          int64_t value;
          uint32_t position = 0, k;
          int found = 0;

          if (!rd_u8(c, &byte) || !rd_take(c, byte, &data)) return 0;
          if (!per_int_magnitude(c, data, byte, &negative, &magnitude)) return 0;
          value = negative ? -(int64_t)magnitude : (int64_t)magnitude;
          /* The index is the count of DISTINCT numbers below this one. Counted rather than
           * sorted for the same reason the CHOICE index is: a scan needs no scratch. */
          for (k = 0; k < node_p->enum_root; k++) {
            int64_t other = c->plan->enums[node_p->first_enum + k].number;
            if (other == value) { found = 1; continue; }
            if (other < value) {
              uint32_t j;
              int duplicate = 0;
              for (j = 0; j < k; j++)
                if (c->plan->enums[node_p->first_enum + j].number == other) { duplicate = 1; break; }
              if (!duplicate) position++;
            }
          }
          if (!found) {        /* 14.3: an addition, by its index among them, normally small */
            for (k = node_p->enum_root; k < node_p->enum_count; k++)
              if (c->plan->enums[node_p->first_enum + k].number == value) break;
            if (k == node_p->enum_count) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            k -= node_p->enum_root;
            put_bit(c, 1);
            if (k < 64u) {                                     /* 11.6.1: a 0 bit, then six */
              if (!put_bits(c, k, 7)) return 0;
              break;
            }
            put_bit(c, 1);
            if (!per_semi_constrained(c, k)) return 0;         /* 11.6.2 */
            break;
          }
          if (node_p->extensible) put_bit(c, 0);               /* 14.3 */
          {
            uint32_t distinct = 0;
            for (k = 0; k < node_p->enum_root; k++) {
              uint32_t j;
              int duplicate = 0;
              for (j = 0; j < k; j++)
                if (c->plan->enums[node_p->first_enum + j].number ==
                    c->plan->enums[node_p->first_enum + k].number) { duplicate = 1; break; }
              if (!duplicate) distinct++;
            }
            { if (!per_constrained(c, position, distinct)) return 0; break; }   /* 14.2 */
          }
        }
        case BCIR_EMIT_OCTETSTRING: {
          uint64_t lower = 0, upper = 0;
          int has_upper = 0, extensible = 0;
          per_payload pay;
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          per_size_bounds(c, node_p, &lower, &has_upper, &upper, &extensible);
          if (!per_size_hold(c, count, &lower, &has_upper, &upper, extensible)) return 0;   /* 17.3, 11.9.1 */
          if (has_upper && lower == upper) {
            if (count != upper) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            if (upper == 0) break;                        /* 17.5 */
            if (upper <= 2u) { put_bit_octets(c, data, count); break; }   /* 17.6: unaligned */
            if (upper < PER_64K) { per_align(c); put_bit_octets(c, data, count); break; }
          }
          pay.kind = PER_PAY_OCTETS;
          pay.data = data;
          pay.char_bits = 0; pay.char_map = 0; pay.char_map_len = 0; pay.align_chars = 0;
          pay.char_low = 0; pay.char_high = 0; pay.alphabet = 0; pay.alphabet_len = 0;
          { if (!per_length_and_payload(c, count, lower, has_upper, upper, &pay)) return 0; break; }   /* 17.8 */
        }
        case BCIR_EMIT_STRING: {
          uint64_t lower = 0, upper = 0;
          int has_upper = 0, extensible = 0;
          unsigned low = 0, high = 0;
          per_payload pay;
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          if (!per_known_multiplier(node_p->universal, &low, &high)) {
            /* 30.6: everything else is its X.690 octets behind an unconstrained length. The
             * stream already carries UTF-8, which is UTF8String's X.690 spelling. */
            pay.kind = PER_PAY_OCTETS;
            pay.data = data;
            pay.char_bits = 0; pay.char_map = 0; pay.char_map_len = 0; pay.align_chars = 0;
          pay.char_low = 0; pay.char_high = 0; pay.alphabet = 0; pay.alphabet_len = 0;
            { if (!per_length_and_payload(c, count, 0, 0, 0, &pay)) return 0; break; }
          }
          per_size_bounds(c, node_p, &lower, &has_upper, &upper, &extensible);
          /* 30.4. The permitted ALPHABET still applies outside the root: 10.3.11 makes an extensible alphabet not
           * PER-visible at all, and a non-extensible one is unaffected by a SIZE marker. */
          if (!per_size_hold(c, count, &lower, &has_upper, &upper, extensible)) return 0;
          pay.kind = PER_PAY_CHARS;
          pay.data = data;
          per_char_bits(c, node_p, &pay);
          /* "aub" times "b" against 16, and the two subclauses part at exactly 16: one fixed length under 64K
           * aligns when the product is greater (30.5.6), a length before the characters when it is greater or
           * equal (30.5.7 and its NOTE). `per.characters_aligned` is this predicate. */
          pay.align_chars = !has_upper || (lower == upper && upper < PER_64K ? upper * pay.char_bits > 16u
                                                                             : upper * pay.char_bits >= 16u);
          if (has_upper && lower == upper && upper < PER_64K) {
            if (count != upper) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            if (count) { if (!per_emit_payload(c, &pay, 0, count)) return 0; break; }   /* 30.5.6 */
            break;
          }
          { if (!per_length_and_payload(c, count, lower, has_upper, upper, &pay)) return 0; break; }   /* 30.5.7 */
        }
        case BCIR_EMIT_OID: {
          size_t size = 0;
          per_payload pay;
          if (!rd_u32(c, &count) || !rd_take(c, count, &data)) return 0;
          if (!oid_octets(c, data, count, 1, &size)) return 0;
          /* 24's payload is the X.690 body, which `oid_octets` writes to the OUTPUT rather than
           * to a buffer. Encoding it through the bit writer therefore needs it materialized,
           * and the plan states no bound on an OID's length -- so it is built into a fixed
           * scratch and a longer one is refused rather than silently truncated. */
          {
            uint8_t body[128];
            emit_ctx sub = *c;
            size_t k;
            if (size > sizeof(body)) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
            sub.out = body;
            sub.out_cap = sizeof(body);
            sub.written = 0;
            sub.bit_count = 0;
            if (!oid_octets(&sub, data, count, 0, NULL)) return ctx_fail(c, sub.status);
            for (k = sub.written; k < size; k++) body[k] = 0;
            pay.kind = PER_PAY_OCTETS;
            pay.data = body;
            pay.char_bits = 0; pay.char_map = 0; pay.char_map_len = 0; pay.align_chars = 0;
          pay.char_low = 0; pay.char_high = 0; pay.alphabet = 0; pay.alphabet_len = 0;
            { if (!per_length_and_payload(c, (uint64_t)size, 0, 0, 0, &pay)) return 0; break; }
          }
        }
        case BCIR_EMIT_SEQUENCE: {
          /* 19.1's extension bit, then 19.2's presence bitmap, then 19.4's components.
           *
           * The bitmap precedes ALL the components while the value stream INTERLEAVES a presence octet with each
           * value, so the bits cannot be collected first: after reading component 0's flag the next stream octet is
           * its value. Same shape as OER's preamble and the same answer -- the width comes from the plan and no
           * value can change it, so the slots are reserved and each bit is patched as its flag is read. */
          size_t bitmap_at;
          if (node_p->extensible) put_bit(c, 0);
          bitmap_at = c->bit_count;
          for (i = 0; i < node_p->member_count; i++) {
            const bcir_emit_member *m = &c->plan->members[node_p->first_member + i];
            if (m->optional || m->has_default) put_bit(c, 0);
          }
          if (n == EMIT_FRAMES) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
          f[n].node = node;
          f[n].depth = depth;
          f[n].i = 0;
          f[n].seen = 0;
          f[n].bitmap_at = bitmap_at;
          n++;
          call = 0;
          continue;
        }
        case BCIR_EMIT_SEQUENCE_OF: {
          uint64_t lower = 0, upper = 0, stop = 0;
          int has_upper = 0, extensible = 0, more = 0;
          if (!rd_u32(c, &count)) return 0;
          if (node_p->element < 0) return ctx_fail(c, BCIR_EMIT_PLAN_MALFORMED);
          if (!bound_elements(c, (uint32_t)node_p->element, count)) return 0;
          per_size_bounds(c, node_p, &lower, &has_upper, &upper, &extensible);
          if (!per_size_hold(c, count, &lower, &has_upper, &upper, extensible)) return 0;   /* 20.4, 11.9.1 */
          if (has_upper && lower == upper && upper < PER_64K) {
            if (count != upper) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);   /* 20.5: no determinant */
            stop = count;
          } else if (!per_next_length(c, count, lower, has_upper, upper, 0, &stop, &more)) {
            return 0;                                         /* 20.6 */
          }
          if (n == EMIT_FRAMES) return ctx_fail(c, BCIR_EMIT_TOO_DEEP);
          f[n].node = node;
          f[n].depth = depth;
          f[n].at = 0;
          f[n].stop = stop;
          f[n].more = more;
          f[n].count = count;
          f[n].lower = lower;
          f[n].upper = upper;
          f[n].has_upper = has_upper;
          n++;
          call = 0;
          continue;
        }
        case BCIR_EMIT_CHOICE: {
          uint64_t position = 0;
          if (!rd_u32(c, &count)) return 0;
          if (count >= node_p->member_count) return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
          per_choice_position(c, node_p, count, &position);
          if (node_p->extensible) put_bit(c, 0);               /* 23.5 */
          if (node_p->member_count > 1) {                      /* 23.4: one alternative, no index */
            if (!per_constrained(c, position, (uint64_t)node_p->member_count)) return 0;
          }
          node = c->plan->members[node_p->first_member + count].node;   /* in the CHOICE's place */
          depth++;
          continue;
        }
        default:
          return ctx_fail(c, BCIR_EMIT_UNSUPPORTED);
      }
      if (n == 0) return 1;                         /* the value written: its frame resumes */
      t = &f[n - 1];
      if (c->plan->nodes[t->node].kind == BCIR_EMIT_SEQUENCE) t->i++;
      else t->at++;
      call = 0;
    }
    t = &f[n - 1];
    nd = &c->plan->nodes[t->node];
    if (nd->kind == BCIR_EMIT_SEQUENCE) {
      while (t->i < nd->member_count) {
        const bcir_emit_member *m = &c->plan->members[nd->first_member + t->i];
        int present = 1;
        /* 19.5: a value equal to its DEFAULT is left out. BASIC-PER leaves the sender free with a composite type's
         * (3.7.5), and only with that: the one difference between the two profiles for the schemas this plan
         * compiles. */
        uint8_t held = c->plan->nodes[m->node].kind;
        int simple = held != BCIR_EMIT_SEQUENCE && held != BCIR_EMIT_SEQUENCE_OF && held != BCIR_EMIT_CHOICE;
        if (!member_present(c, m, simple || c->per_canonical, t->depth + 1, &present)) return 0;
        if (m->optional || m->has_default) {
          patch_bit(c, t->bitmap_at + t->seen, present);
          t->seen++;
          if (!present) {
            t->i++;
            continue;
          }
        }
        node = m->node;
        depth = t->depth + 1;
        call = 1;
        break;
      }
      if (call) continue;
    } else {
      if (t->at == t->stop && t->more) {            /* the segment written: the next determinant */
        if (!per_next_length(c, t->count, t->lower, t->has_upper, t->upper, t->at, &t->stop, &t->more))
          return 0;
      }
      if (t->at < t->stop) {
        node = (uint32_t)nd->element;
        depth = t->depth + 1;
        call = 1;
        continue;
      }
    }
    n--;                                            /* the components written */
    if (n == 0) return 1;
    t = &f[n - 1];
    if (c->plan->nodes[t->node].kind == BCIR_EMIT_SEQUENCE) t->i++;
    else t->at++;
  }
}

/* --- the entry point ------------------------------------------------------------------------ */

bcir_emit_status bcir_emit(const bcir_emit_plan *plan, bcir_emit_rules rules,
                           const uint8_t *stream, size_t stream_len, uint8_t *out,
                           size_t out_cap, size_t *written, uint32_t *scratch,
                           size_t scratch_cap, uint32_t max_depth, bcir_emit_diag *diag) {
  emit_ctx c;
  int ok;

  if (diag) { diag->status = BCIR_EMIT_OK; diag->offset = 0; diag->needed = 0; }
  if (!plan || !stream || !written) return BCIR_EMIT_PLAN_MALFORMED;
  if (max_depth > BCIR_EMIT_MAX_PLAN_DEPTH) max_depth = BCIR_EMIT_MAX_PLAN_DEPTH;
  *written = 0;

  c.plan = plan;
  c.stream = stream;
  c.stream_len = stream_len;
  c.at = 0;
  c.out = out;
  c.out_cap = out_cap;
  c.written = 0;
  c.scratch = scratch;
  c.scratch_cap = scratch ? scratch_cap : 0;
  c.visits = 0;
  c.max_depth = max_depth;
  c.status = BCIR_EMIT_OK;
  c.fail_offset = 0;
  c.bit_count = 0;
  c.per_aligned = (rules == BCIR_EMIT_CPER_ALIGNED || rules == BCIR_EMIT_BPER_ALIGNED);
  c.per_canonical = (rules == BCIR_EMIT_CPER_ALIGNED || rules == BCIR_EMIT_CPER_UNALIGNED);

  if (rules == BCIR_EMIT_DER) {
    /* Pass one: content lengths into the scratch, output suppressed. */
    emit_ctx measure = c;
    measure.out = NULL;
    measure.out_cap = 0;
    (void)der_measure_full(&measure, plan->root);
    if (measure.status == BCIR_EMIT_SCRATCH_SHORT) {
      if (diag) {
        diag->status = BCIR_EMIT_SCRATCH_SHORT;
        diag->needed = measure.visits;
      }
      return BCIR_EMIT_SCRATCH_SHORT;
    }
    if (measure.status != BCIR_EMIT_OK) {
      if (diag) { diag->status = measure.status; diag->offset = measure.fail_offset; }
      return measure.status;
    }
    if (measure.at != stream_len) {
      if (diag) { diag->status = BCIR_EMIT_STREAM_LONG; diag->offset = measure.at; }
      return BCIR_EMIT_STREAM_LONG;
    }
    c.visits = 0;
    ok = der_write_full(&c, plan->root);
  } else if (rules == BCIR_EMIT_BER) {
    ok = ber_full(&c, plan->root);
  } else if (rules == BCIR_EMIT_JER) {
    ok = jer_node(&c, plan->root);
  } else if (rules == BCIR_EMIT_COER) {
    ok = oer_node(&c, plan->root);
  } else if (rules == BCIR_EMIT_CPER_ALIGNED || rules == BCIR_EMIT_CPER_UNALIGNED ||
             rules == BCIR_EMIT_BPER_ALIGNED || rules == BCIR_EMIT_BPER_UNALIGNED) {
    ok = per_node(&c, plan->root);
    /* 11.1.3.1/11.1.4: only the OUTERMOST value is padded out to whole octets, which is why
     * this happens here rather than inside `per_node`. An empty field-list still occupies
     * ONE octet: a value carrying no information -- a NULL, or an INTEGER pinned to a single
     * value -- is still a value, and a zero-octet encoding would be indistinguishable from
     * no encoding at all. */
    if (ok && c.bit_count == 0) put(&c, 0x00);
    else if (ok) c.written = (c.bit_count + 7u) >> 3;
  } else {
    return BCIR_EMIT_UNSUPPORTED;
  }

  if (!ok || c.status != BCIR_EMIT_OK) {
    if (diag) { diag->status = c.status; diag->offset = c.fail_offset; }
    return c.status == BCIR_EMIT_OK ? BCIR_EMIT_UNSUPPORTED : c.status;
  }
  /* A leftover suffix means the plan and the stream describe different values, and the
   * encoding built from a prefix would be a VALID document of the wrong value. */
  if (c.at != stream_len) {
    if (diag) { diag->status = BCIR_EMIT_STREAM_LONG; diag->offset = c.at; }
    return BCIR_EMIT_STREAM_LONG;
  }
  *written = c.written;
  if (c.written > out_cap) {
    if (diag) { diag->status = BCIR_EMIT_OUT_SHORT; diag->needed = c.written; }
    return BCIR_EMIT_OUT_SHORT;
  }
  return BCIR_EMIT_OK;
}
