//===- fuzz_context_shard.cpp - context-shard documents and activation, under libFuzzer or replayed ---------------===//
//
// PORT-8 (bcir_context_shard.h). The input's octets decode to one of three questions, now and then with an allocation
// the allocator refuses. What `context_shard.py` defines, read with code of this file's own, must hold whatever the
// octets:
//
//   - a raw document, read as a manifest, a catalog or an activation: a status the header names (the JSON layer's
//     with one of its four kinds); an accepted document's canonical text printable ASCII, its digest SHA-256 over it,
//     and itself read back to the same text; a refusal leaves the out-parameter zeroed and the words NUL-terminated
//     in the buffer; a second read gives the same answer;
//   - a manifest built field by field (any kind, any revision written raw or escaped, any digest, any bound), with at
//     most one fault of a known kind: accepted with exactly the canonical text this file writes for it, or refused
//     with the status and words the fault calls for;
//   - a catalog and a manifest certified: accepted exactly when the oracle's conditions hold, read here in its order
//     (quiescence, the current shard, the generation, its staleness, the binding, the authoring generation, the
//     selector, the selection), the activation naming the catalog's digest, the manifest's and the rollback token
//     this file computes; and resolve's answer the first entry for its selector, LOOKUP exactly when none is;
//   - an allocation refused is NOMEM with nothing the allocator gave still live (or, past the call's allocations, the
//     answer unchanged), and a second run gives the same answer.
//
// Built with -DBCIR_LIBFUZZER under -fsanitize=fuzzer (tools/cpp/check_solver.sh) it is a libFuzzer target; built
// without, `fuzz_context_shard` replays the files it is given, or with none a fixed stream of generated inputs.
//===----------------------------------------------------------------------===//
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "bcir_context_shard.h"
#include "bcir_sha256.h"

namespace {

[[noreturn]] void violated(const char *what, int line) {
  std::fprintf(stderr, "fuzz_context_shard: invariant violated at line %d: %s\n", line, what);
  std::abort();
}
#define HOLD(cond) \
  do {             \
    if (!(cond)) violated(#cond, __LINE__); \
  } while (0)

struct Cursor {
  const uint8_t *p;
  size_t n;
  uint8_t next() {
    if (!n) return 0;
    n--;
    return *p++;
  }
  uint64_t word() {
    uint64_t w = 0;
    for (int k = 0; k < 8; k++) w = w << 8 | next();
    return w;
  }
};

struct Tally {
  size_t inputs = 0, read_ok = 0, built_ok = 0, faulted = 0, certified = 0, refused_certify = 0, nomem = 0;
  size_t status[16] = {0};
} tally;

// --- the allocator ------------------------------------------------------------------------------------------------

struct Counting {
  size_t attempts = 0, fail_at = 0, live = 0;
};
void *count_alloc(void *ctx, size_t n) {
  Counting *c = static_cast<Counting *>(ctx);
  if (++c->attempts == c->fail_at) return nullptr;
  void *q = std::malloc(n ? n : 1);
  if (q) c->live++;
  return q;
}
void *count_realloc(void *ctx, void *q, size_t n) {
  Counting *c = static_cast<Counting *>(ctx);
  if (++c->attempts == c->fail_at) return nullptr;
  if (!q) {
    void *r = std::malloc(n ? n : 1);
    if (r) c->live++;
    return r;
  }
  return std::realloc(q, n ? n : 1);
}
void count_free(void *ctx, void *q) {
  Counting *c = static_cast<Counting *>(ctx);
  if (q) {
    c->live--;
    std::free(q);
  }
}

// --- this file's own reading --------------------------------------------------------------------------------------

std::string sha_hex(const std::string &s) {
  uint8_t d[32];
  bcir_sha256_digest(reinterpret_cast<const uint8_t *>(s.data()), s.size(), d);
  static const char x[] = "0123456789abcdef";
  std::string out;
  for (uint8_t b : d) {
    out += x[b >> 4];
    out += x[b & 15];
  }
  return out;
}

bool lower_hex64(const char *s) {
  if (!s || std::strlen(s) != 64) return false;
  for (int k = 0; k < 64; k++)
    if (!((s[k] >= '0' && s[k] <= '9') || (s[k] >= 'a' && s[k] <= 'f'))) return false;
  return true;
}

bool printable_ascii(const std::string &s) {
  for (unsigned char c : s)
    if (c < 0x20 || c > 0x7e) return false;
  return true;
}

template <class T> bool all_zero(const T &v) {
  const unsigned char *p = reinterpret_cast<const unsigned char *>(&v);
  for (size_t k = 0; k < sizeof v; k++)
    if (p[k]) return false;
  return true;
}

bool known_status(bcir_cs_status s) { return s >= BCIR_CS_OK && s <= BCIR_CS_ERR_ARG; }

bool json_kind(const char *diag) {
  return !std::strcmp(diag, "json") || !std::strcmp(diag, "duplicate") || !std::strcmp(diag, "nonfinite") ||
         !std::strcmp(diag, "digits");
}

// `json.dumps`'s ASCII spelling of one string's UTF-8 (valid UTF-8 of scalar values, as every accepted name is).
std::string ascii_string(const std::string &utf8) {
  std::string out = "\"";
  char t[16];
  for (size_t k = 0; k < utf8.size();) {
    unsigned char c = static_cast<unsigned char>(utf8[k]);
    uint32_t cp;
    size_t len;
    if (c < 0x80) cp = c, len = 1;
    else if (c < 0xe0) cp = c & 0x1f, len = 2;
    else if (c < 0xf0) cp = c & 0x0f, len = 3;
    else cp = c & 0x07, len = 4;
    for (size_t j = 1; j < len; j++) cp = cp << 6 | (static_cast<unsigned char>(utf8[k + j]) & 0x3f);
    k += len;
    if (cp == '"') out += "\\\"";
    else if (cp == '\\') out += "\\\\";
    else if (cp >= 0x20 && cp < 0x7f) out += static_cast<char>(cp);
    else if (cp > 0xffff) {
      cp -= 0x10000;
      std::snprintf(t, sizeof t, "\\u%04x\\u%04x", 0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
      out += t;
    } else {
      std::snprintf(t, sizeof t, "\\u%04x", cp);
      out += t;
    }
  }
  return out + "\"";
}

std::string json_text(bcir_cs_status (*fn)(const void *, const bcir_host_allocator *, char *, size_t, size_t *),
                      const void *v) {
  size_t n = 0;
  HOLD(fn(v, nullptr, nullptr, 0, &n) == BCIR_CS_ERR_CAPACITY);
  std::string out(n + 1, '\0');
  HOLD(fn(v, nullptr, out.data(), out.size(), &n) == BCIR_CS_OK);
  out.resize(n);
  return out;
}
bcir_cs_status manifest_json(const void *v, const bcir_host_allocator *a, char *b, size_t c, size_t *n) {
  return bcir_cs_manifest_json(static_cast<const bcir_cs_manifest *>(v), a, b, c, n);
}
bcir_cs_status catalog_json(const void *v, const bcir_host_allocator *a, char *b, size_t c, size_t *n) {
  return bcir_cs_catalog_json(static_cast<const bcir_cs_catalog *>(v), a, b, c, n);
}
bcir_cs_status activation_json(const void *v, const bcir_host_allocator *a, char *b, size_t c, size_t *n) {
  return bcir_cs_activation_json(static_cast<const bcir_cs_activation *>(v), a, b, c, n);
}

// --- 1. a raw document --------------------------------------------------------------------------------------------

const uint8_t *u8(const std::string &s) { return reinterpret_cast<const uint8_t *>(s.data()); }

void raw_document(Cursor &c, const bcir_host_allocator *al, bool failing) {
  const uint8_t which = c.next() % 3;
  std::string doc(reinterpret_cast<const char *>(c.p), c.n);
  c.n = 0;
  char diag[256], diag2[256];
  std::memset(diag, 0x7f, sizeof diag);
  bcir_cs_status s, s2;
  std::string text, digest, again;
  if (which == 0) {
    bcir_cs_manifest m, m2;
    s = bcir_cs_manifest_read(u8(doc), doc.size(), al, &m, diag, sizeof diag);
    if (failing && s == BCIR_CS_ERR_NOMEM) return;
    s2 = bcir_cs_manifest_read(u8(doc), doc.size(), nullptr, &m2, diag2, sizeof diag2);
    HOLD(s == s2 && std::strcmp(diag, diag2) == 0);
    if (s != BCIR_CS_OK) {
      HOLD(all_zero(m));
    } else {
      HOLD(std::memcmp(&m, &m2, sizeof m) == 0);
      text = json_text(manifest_json, &m);
      char hex[65];
      HOLD(bcir_cs_manifest_digest(&m, nullptr, hex) == BCIR_CS_OK);
      digest = hex;
      bcir_cs_manifest back;
      HOLD(bcir_cs_manifest_read(u8(text), text.size(), nullptr, &back, diag2, sizeof diag2) == BCIR_CS_OK);
      again = json_text(manifest_json, &back);
    }
  } else if (which == 1) {
    bcir_cs_catalog k, k2;
    s = bcir_cs_catalog_read(u8(doc), doc.size(), al, &k, diag, sizeof diag);
    if (failing && s == BCIR_CS_ERR_NOMEM) return;
    s2 = bcir_cs_catalog_read(u8(doc), doc.size(), nullptr, &k2, diag2, sizeof diag2);
    HOLD(s == s2 && std::strcmp(diag, diag2) == 0);
    if (s != BCIR_CS_OK) {
      HOLD(k.entries == nullptr && k.n_entries == 0);
    } else {
      HOLD(k.n_entries == k2.n_entries &&
           std::memcmp(k.entries, k2.entries, k.n_entries * sizeof *k.entries) == 0);
      text = json_text(catalog_json, &k);
      char hex[65];
      HOLD(bcir_cs_catalog_digest(&k, nullptr, hex) == BCIR_CS_OK);
      digest = hex;
      bcir_cs_catalog back;
      HOLD(bcir_cs_catalog_read(u8(text), text.size(), nullptr, &back, diag2, sizeof diag2) == BCIR_CS_OK);
      again = json_text(catalog_json, &back);
      bcir_cs_catalog_free(nullptr, &back);
      bcir_cs_catalog_free(al, &k);
    }
    bcir_cs_catalog_free(nullptr, &k2);
  } else {
    bcir_cs_activation a, a2;
    s = bcir_cs_activation_read(u8(doc), doc.size(), al, &a, diag, sizeof diag);
    if (failing && s == BCIR_CS_ERR_NOMEM) return;
    s2 = bcir_cs_activation_read(u8(doc), doc.size(), nullptr, &a2, diag2, sizeof diag2);
    HOLD(s == s2 && std::strcmp(diag, diag2) == 0);
    if (s != BCIR_CS_OK) {
      HOLD(all_zero(a));
    } else {
      HOLD(std::memcmp(&a, &a2, sizeof a) == 0);
      text = json_text(activation_json, &a);
      char hex[65];
      HOLD(bcir_cs_activation_digest(&a, nullptr, hex) == BCIR_CS_OK);
      digest = hex;
      bcir_cs_activation back;
      HOLD(bcir_cs_activation_read(u8(text), text.size(), nullptr, &back, diag2, sizeof diag2) == BCIR_CS_OK);
      again = json_text(activation_json, &back);
    }
  }
  HOLD(known_status(s) && s != BCIR_CS_ERR_ARG && s != BCIR_CS_ERR_CAPACITY && s != BCIR_CS_ERR_LOOKUP &&
       s != BCIR_CS_ERR_PAYLOAD);
  HOLD(std::memchr(diag, 0, sizeof diag) != nullptr);  // the words NUL-terminated in the buffer
  tally.status[s]++;
  if (s == BCIR_CS_ERR_JSON) HOLD(json_kind(diag));
  if (s == BCIR_CS_OK) {
    tally.read_ok++;
    HOLD(diag[0] == 0);
    HOLD(printable_ascii(text) && digest == sha_hex(text) && again == text);
  } else {
    HOLD(diag[0] != 0);
  }
}

// --- 2. a manifest built field by field -----------------------------------------------------------------------------

const char *const kKinds[] = {"bcirq8", "q8-table", "lora", "weight-delta", "execution-plan"};
const char *const kFormats[] = {"bcirq8-v1", "bcir-q8-table", "safetensors", "safetensors", "bcir-streampack"};
const char *const kClasses[] = {"exact", "quantized", "approximate"};
// one character of a revision: its UTF-8, and its spelling escaped in a document
const char *const kRevChars[][2] = {
    {"a", "\\u0061"}, {"Z", "\\u005A"}, {" ", "\\u0020"}, {"\"", "\\\""}, {"\\", "\\\\"}, {"/", "\\/"},
    {"\x7f", "\\u007f"}, {"\xc3\xa9", "\\u00e9"}, {"\xe2\x82\xac", "\\u20AC"}, {"\xef\xbf\xbf", "\\uffff"},
    {"\xf0\x9f\x98\x80", "\\ud83d\\ude00"}, {"\xf4\x8f\xbf\xbf", "\\udbff\\udfff"}};

std::string hex64(Cursor &c) {
  static const char x[] = "0123456789abcdef";
  std::string s;
  for (int k = 0; k < 32; k++) {
    uint8_t b = c.next();
    s += x[b >> 4];
    s += x[b & 15];
  }
  return s;
}

void built_manifest(Cursor &c, const bcir_host_allocator *al, bool failing) {
  const int kind = c.next() % 5;
  int cls = kind == 0 ? 1 : (kind == 1 || kind == 4) ? 0 : c.next() % 3;
  int64_t rank = kind == 2 ? 1 + static_cast<int64_t>(c.word() % (1u << 20)) : 0;
  int64_t bytes = 1 + static_cast<int64_t>(c.word() % (uint64_t{1} << 50));
  int64_t generation = 1 + static_cast<int64_t>(c.word() % static_cast<uint64_t>(INT64_MAX));
  std::string digests[6];
  for (auto &d : digests) d = hex64(c);
  std::string revision_utf8, revision_doc = "\"";
  for (int n = 1 + c.next() % 24, k = 0; k < n; k++) {
    uint8_t pick = c.next();
    const auto &ch = kRevChars[pick % (sizeof kRevChars / sizeof kRevChars[0])];
    revision_utf8 += ch[0];
    // a quote or a backslash must be escaped; anything else, either way
    revision_doc += (pick & 0x80 || ch[0][0] == '"' || ch[0][0] == '\\') ? ch[1] : ch[0];
  }
  revision_doc += "\"";
  const uint8_t fault_byte = c.next();
  const int fault = fault_byte % 4 == 0 ? 1 + (fault_byte >> 2) % 8 : 0;
  std::string kind_s = kKinds[kind], digest0 = digests[0], rev_doc = revision_doc;
  int64_t rank_doc = rank, bytes_doc = bytes;
  std::string extra, drop;
  bcir_cs_status want = BCIR_CS_OK;
  std::string words;
  const std::string pre = "malformed context-shard manifest: ";
  switch (fault) {
    case 1: rank_doc = kind == 2 ? 0 : 3; want = BCIR_CS_ERR_INVALID; words = pre + "only LoRA context shards carry a positive lora_rank"; break;
    case 2: drop = "certificate_sha256"; want = BCIR_CS_ERR_FIELDS; words = "context-shard manifest has missing or unknown fields"; break;
    case 3: extra = ",\"lora\":0"; want = BCIR_CS_ERR_FIELDS; words = "context-shard manifest has missing or unknown fields"; break;
    case 4: digest0[c.next() % 64] = 'A'; want = BCIR_CS_ERR_INVALID; words = pre + "context shard payload_sha256 must be lowercase SHA-256"; break;
    case 5: rev_doc.insert(1, "\\u001f"); want = BCIR_CS_ERR_INVALID; words = pre + "context shard source_revision must be a bounded, control-free string"; break;
    case 6: bytes_doc = 0; want = BCIR_CS_ERR_INVALID; words = pre + "context shard payload_bytes must be an integer in [1, 1125899906842624]"; break;
    case 7: rev_doc.insert(1, "\\udc00"); want = BCIR_CS_ERR_INVALID; words = pre + "'utf-8' codec can't encode character '\\udc00' in position 0: surrogates not allowed"; break;
    case 8: extra = ",\"generation\":1"; want = BCIR_CS_ERR_JSON; words = "duplicate"; break;
    default: break;
  }
  auto q = [](const std::string &s) { return "\"" + s + "\""; };
  std::string fields[][2] = {
      {"schema", q("bcir.context_shard.v1")}, {"shard_kind", q(kind_s)}, {"tensor_format", q(kFormats[kind])},
      {"classification", q(kClasses[cls])}, {"payload_sha256", q(digest0)},
      {"payload_bytes", std::to_string(bytes_doc)}, {"base_model_sha256", q(digests[1])},
      {"target_hardware_sha256", q(digests[2])}, {"selector_sha256", q(digests[3])},
      {"provenance_sha256", q(digests[4])}, {"certificate_sha256", q(digests[5])}, {"source_revision", rev_doc},
      {"generation", std::to_string(generation)}, {"lora_rank", std::to_string(rank_doc)}};
  // the fields in an order the octets choose: rotate, then swap pairs
  const int n = sizeof fields / sizeof fields[0];
  int order[n];
  const int rotate = c.next() % n;
  for (int k = 0; k < n; k++) order[k] = (k + rotate) % n;
  for (int s = c.next() % 6; s > 0; s--) {
    int a = c.next() % n, b = c.next() % n;
    int t = order[a];
    order[a] = order[b];
    order[b] = t;
  }
  std::string doc = "{";
  bool first = true;
  for (int k = 0; k < n; k++) {
    const auto &f = fields[order[k]];
    if (f[0] == drop) continue;
    doc += (first ? "" : ",") + q(f[0]) + ":" + f[1];
    first = false;
  }
  doc += extra + "}";

  bcir_cs_manifest m;
  char diag[512];
  bcir_cs_status s = bcir_cs_manifest_read(u8(doc), doc.size(), al, &m, diag, sizeof diag);
  if (failing && s == BCIR_CS_ERR_NOMEM) return;
  HOLD(s == want);
  if (want != BCIR_CS_OK) {
    HOLD(words == diag);
    tally.faulted++;
    return;
  }
  tally.built_ok++;
  // the canonical text, as this file writes it: the keys sorted, ASCII escapes
  std::string mine = "{\"base_model_sha256\":" + q(digests[1]) + ",\"certificate_sha256\":" + q(digests[5]) +
                     ",\"classification\":" + q(kClasses[cls]) + ",\"generation\":" + std::to_string(generation) +
                     ",\"lora_rank\":" + std::to_string(rank) + ",\"payload_bytes\":" + std::to_string(bytes) +
                     ",\"payload_sha256\":" + q(digests[0]) + ",\"provenance_sha256\":" + q(digests[4]) +
                     ",\"schema\":\"bcir.context_shard.v1\",\"selector_sha256\":" + q(digests[3]) +
                     ",\"shard_kind\":" + q(kKinds[kind]) + ",\"source_revision\":" + ascii_string(revision_utf8) +
                     ",\"target_hardware_sha256\":" + q(digests[2]) + ",\"tensor_format\":" + q(kFormats[kind]) + "}";
  HOLD(json_text(manifest_json, &m) == mine);
  HOLD(std::string(m.source_revision) == revision_utf8);
  char hex[65];
  HOLD(bcir_cs_manifest_digest(&m, nullptr, hex) == BCIR_CS_OK && sha_hex(mine) == hex);
}

// --- 3. certify and resolve -----------------------------------------------------------------------------------------

std::string manifest_doc_of(Cursor &c, const std::string &base, const std::string &hw, const std::string &selector,
                            int64_t generation) {
  std::string q = "\"";
  return "{\"schema\":\"bcir.context_shard.v1\",\"shard_kind\":\"weight-delta\",\"tensor_format\":\"safetensors\","
         "\"classification\":\"approximate\",\"payload_sha256\":" + q + hex64(c) + q + ",\"payload_bytes\":" +
         std::to_string(1 + c.next()) + ",\"base_model_sha256\":" + q + base + q + ",\"target_hardware_sha256\":" + q +
         hw + q + ",\"selector_sha256\":" + q + selector + q + ",\"provenance_sha256\":" + q + hex64(c) + q +
         ",\"certificate_sha256\":" + q + hex64(c) + q + ",\"source_revision\":\"r\",\"generation\":" +
         std::to_string(generation) + ",\"lora_rank\":0}";
}

void certify(Cursor &c, const bcir_host_allocator *al, bool failing) {
  // a pool of four selectors and two models: collisions are the point
  std::string sel[4], base[2], hw = hex64(c);
  for (auto &s : sel) s = hex64(c);
  for (auto &b : base) b = hex64(c);
  const int64_t cat_gen = 1 + c.next() % 8;
  bcir_cs_manifest m;
  char diag[512];
  const uint8_t bind = c.next();  // mostly bound to the catalog's model and hardware, authored no later than it
  std::string mdoc = manifest_doc_of(c, base[bind % 8 ? 0 : 1], (bind & 0xe0) == 0xe0 ? hex64(c) : hw, sel[c.next() % 4],
                                     bind & 0x40 ? 1 + c.next() % 9 : 1 + c.next() % cat_gen);
  HOLD(bcir_cs_manifest_read(u8(mdoc), mdoc.size(), nullptr, &m, diag, sizeof diag) == BCIR_CS_OK);
  char mdig[65];
  HOLD(bcir_cs_manifest_digest(&m, nullptr, mdig) == BCIR_CS_OK);
  // entries: (selector, priority, shard), some of them the manifest's own digest, sorted here into canonical order
  struct Row {
    std::string s, h;
    int p;
  };
  std::vector<Row> rows;
  for (int n = 1 + c.next() % 6, k = 0; k < n; k++) {
    uint8_t b = c.next();
    rows.push_back({sel[b % 4], (b & 0x10) ? std::string(mdig) : hex64(c), static_cast<int>(c.next())});
  }
  if (c.next() % 4)  // the manifest's own selection, at the highest priority (or tied with one there)
    rows.push_back({m.selector_sha256, mdig, 255});
  for (size_t i = 1; i < rows.size(); i++)  // insertion sort by (selector, -priority, shard)
    for (size_t j = i; j > 0; j--) {
      const Row &a = rows[j - 1], &b = rows[j];
      bool later = a.s != b.s ? a.s > b.s : a.p != b.p ? a.p < b.p : a.h > b.h;
      if (!later) break;
      std::swap(rows[j - 1], rows[j]);
    }
  std::vector<Row> unique;
  for (const Row &r : rows) {
    bool seen = false;
    for (const Row &u : unique) seen = seen || (u.s == r.s && u.h == r.h);
    if (!seen) unique.push_back(r);
  }
  std::string cdoc = "{\"schema\":\"bcir.context_shard_catalog.v1\",\"base_model_sha256\":\"" + base[0] +
                     "\",\"target_hardware_sha256\":\"" + hw + "\",\"generation\":" + std::to_string(cat_gen) +
                     ",\"entries\":[";
  for (size_t k = 0; k < unique.size(); k++)
    cdoc += std::string(k ? "," : "") + "{\"selector_sha256\":\"" + unique[k].s + "\",\"shard_sha256\":\"" +
            unique[k].h + "\",\"priority\":" + std::to_string(unique[k].p) + "}";
  cdoc += "]}";
  bcir_cs_catalog cat;
  HOLD(bcir_cs_catalog_read(u8(cdoc), cdoc.size(), nullptr, &cat, diag, sizeof diag) == BCIR_CS_OK);
  HOLD(cat.n_entries == unique.size());

  // the question
  const uint8_t how = c.next();
  std::string selector = (how & 3) == 3 ? hex64(c) : (how & 3) == 2 ? sel[(how >> 2) % 4] : m.selector_sha256;
  if ((how & 0x30) == 0x30) selector[c.next() % 64] = 'G';
  const char *current = (how & 0xc0) == 0 ? nullptr : (how & 0xc0) == 0x40 ? "" : (how & 0xc0) == 0x80 ? "x" : nullptr;
  std::string cur_digest;
  if ((how & 0xc0) == 0xc0) {
    cur_digest = hex64(c);
    current = cur_digest.c_str();
  }
  const uint8_t g = c.next();
  int64_t act = g < 16 ? static_cast<int64_t>(c.word()) : g < 32 ? INT64_MAX : g < 64 ? cat_gen - 1 + g % 3 : cat_gen + 1 + g % 5;
  int quiescent = c.next() % 10 ? 1 : static_cast<int>(c.next() % 3);

  // resolve, as this file reads it
  size_t index = 0;
  bcir_cs_status rs = bcir_cs_resolve(&cat, selector.c_str(), &index, diag, sizeof diag);
  long first = -1;
  for (size_t k = 0; k < unique.size() && first < 0; k++)
    if (unique[k].s == selector) first = static_cast<long>(k);
  if (!lower_hex64(selector.c_str())) HOLD(rs == BCIR_CS_ERR_INVALID);
  else if (first < 0) HOLD(rs == BCIR_CS_ERR_LOOKUP && diag == "no context shard for selector " + selector);
  else HOLD(rs == BCIR_CS_OK && static_cast<long>(index) == first);

  // certify, as this file reads the oracle's order
  const char *cur = current ? current : "";
  bcir_cs_status want = BCIR_CS_OK;
  if (quiescent != 1) want = BCIR_CS_ERR_INVALID;
  else if (*cur && !lower_hex64(cur)) want = BCIR_CS_ERR_INVALID;
  else if (act < 1) want = BCIR_CS_ERR_INVALID;
  else if (act - 1 < cat_gen) want = BCIR_CS_ERR_INVALID;
  else if (std::strcmp(m.base_model_sha256, cat.base_model_sha256) || std::strcmp(m.target_hardware_sha256, cat.target_hardware_sha256))
    want = BCIR_CS_ERR_INVALID;
  else if (m.generation > cat_gen) want = BCIR_CS_ERR_INVALID;
  else if (rs != BCIR_CS_OK) want = rs;
  else if (unique[index].h != mdig || unique[index].s != m.selector_sha256) want = BCIR_CS_ERR_INVALID;
  bcir_cs_activation a;
  bcir_cs_status s = bcir_cs_certify(&cat, &m, selector.c_str(), current, act, quiescent, al, &a, diag, sizeof diag);
  bcir_cs_catalog_free(nullptr, &cat);
  if (failing && s == BCIR_CS_ERR_NOMEM) return;
  HOLD(s == want);
  if (s != BCIR_CS_OK) {
    tally.refused_certify++;
    HOLD(diag[0] != 0);
    return;
  }
  tally.certified++;
  // the activation: the catalog's digest, the manifest's, and the rollback token this file computes
  bcir_cs_catalog cat2;
  HOLD(bcir_cs_catalog_read(u8(cdoc), cdoc.size(), nullptr, &cat2, diag, sizeof diag) == BCIR_CS_OK);
  std::string ctext = json_text(catalog_json, &cat2);
  bcir_cs_catalog_free(nullptr, &cat2);
  HOLD(sha_hex(ctext) == a.catalog_sha256 && std::string(a.shard_sha256) == mdig);
  HOLD(std::string(a.selector_sha256) == selector && std::string(a.previous_shard_sha256) == cur);
  std::string rollback = "{\"catalog\":\"" + sha_hex(ctext) + "\",\"generation\":" + std::to_string(act) +
                      ",\"next\":\"" + mdig + "\",\"previous\":\"" + cur + "\",\"selector\":\"" + selector + "\"}";
  HOLD(sha_hex(rollback) == a.rollback_token_sha256 && a.activation_generation == act);
  std::string atext = json_text(activation_json, &a);
  bcir_cs_activation back;
  HOLD(bcir_cs_activation_read(u8(atext), atext.size(), nullptr, &back, diag, sizeof diag) == BCIR_CS_OK);
  HOLD(std::memcmp(&back, &a, sizeof a) == 0);
}

int one_input(const uint8_t *data, size_t size) {
  Cursor c{data, size};
  tally.inputs++;
  const uint8_t shape = c.next(), fail = c.next();
  Counting counting;
  counting.fail_at = (fail & 7) == 7 ? 1 + (fail >> 3) % 8 : 0;
  bcir_host_allocator al{&counting, count_alloc, count_realloc, count_free};
  const size_t before = tally.nomem;
  switch (shape % 3) {
    case 0: raw_document(c, &al, counting.fail_at != 0); break;
    case 1: built_manifest(c, &al, counting.fail_at != 0); break;
    default: certify(c, &al, counting.fail_at != 0); break;
  }
  if (counting.fail_at && counting.attempts >= counting.fail_at) tally.nomem = before + 1;
  HOLD(counting.live == 0);
  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return one_input(data, size); }

#ifndef BCIR_LIBFUZZER
int main(int argc, char **argv) {
  if (argc > 1) {
    for (int k = 1; k < argc; k++) {
      std::FILE *f = std::fopen(argv[k], "rb");
      if (!f) {
        std::fprintf(stderr, "fuzz_context_shard: cannot read %s\n", argv[k]);
        return 2;
      }
      std::vector<uint8_t> bytes;
      int ch;
      while ((ch = std::fgetc(f)) != EOF) bytes.push_back(static_cast<uint8_t>(ch));
      std::fclose(f);
      one_input(bytes.data(), bytes.size());
    }
  } else {
    // a fixed stream: the same inputs on every host. Raw documents are seeded from fragments of real ones, so the
    // stream reaches past the grammar into the schema.
    static const char *const kSeeds[] = {
        "{\"schema\":\"bcir.context_shard_activation.v1\",\"catalog_sha256\":\"",
        "{\"schema\":\"bcir.context_shard_catalog.v1\",\"entries\":[{\"priority\":1}],\"generation\":",
        "{\"a\":1,\"a\":2}", "[NaN]", "[[[[[[[[", "{\"source_revision\":\"\\ud800\"}", "\xef\xbb\xbf{}", "{}",
        "{\"schema\":\"bcir.context_shard.v1\",\"lora_rank\":-0,\"generation\":1e3}",
        // whole documents, so a few mutations leave many accepted
        "{\"schema\":\"bcir.context_shard.v1\",\"shard_kind\":\"lora\",\"tensor_format\":\"safetensors\","
        "\"classification\":\"approximate\",\"payload_sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\","
        "\"payload_bytes\":4096,\"base_model_sha256\":\"2222222222222222222222222222222222222222222222222222222222222222\","
        "\"target_hardware_sha256\":\"3333333333333333333333333333333333333333333333333333333333333333\","
        "\"selector_sha256\":\"4444444444444444444444444444444444444444444444444444444444444444\","
        "\"provenance_sha256\":\"5555555555555555555555555555555555555555555555555555555555555555\","
        "\"certificate_sha256\":\"6666666666666666666666666666666666666666666666666666666666666666\","
        "\"source_revision\":\"r\\u00e9v\",\"generation\":2,\"lora_rank\":8}",
        "{\"schema\":\"bcir.context_shard_catalog.v1\","
        "\"base_model_sha256\":\"2222222222222222222222222222222222222222222222222222222222222222\","
        "\"target_hardware_sha256\":\"3333333333333333333333333333333333333333333333333333333333333333\","
        "\"generation\":5,\"entries\":[{\"selector_sha256\":\"4444444444444444444444444444444444444444444444444444444444444444\","
        "\"shard_sha256\":\"8888888888888888888888888888888888888888888888888888888888888888\",\"priority\":3},"
        "{\"selector_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\","
        "\"shard_sha256\":\"9999999999999999999999999999999999999999999999999999999999999999\"}]}",
        "{\"schema\":\"bcir.context_shard_activation.v1\","
        "\"catalog_sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\","
        "\"selector_sha256\":\"2222222222222222222222222222222222222222222222222222222222222222\","
        "\"shard_sha256\":\"3333333333333333333333333333333333333333333333333333333333333333\","
        "\"previous_shard_sha256\":\"\",\"activation_generation\":7,"
        "\"rollback_token_sha256\":\"5555555555555555555555555555555555555555555555555555555555555555\"}"};
    uint64_t state = 0x9E3779B97F4A7C15ull;
    auto rnd = [&state]() {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      return static_cast<uint8_t>(state >> 24);
    };
    std::vector<uint8_t> bytes;
    for (size_t k = 0; k < 6000; k++) {
      bytes.clear();
      for (size_t j = 0; j < 1200; j++) bytes.push_back(rnd());  // enough for a certify question with six entries
      if (bytes[0] % 3 == 0 && bytes[2] % 4 != 0) {  // a raw document from a seed, mutated (or not)
        const size_t n_seeds = sizeof kSeeds / sizeof kSeeds[0];
        const size_t pick = bytes[3] % 2 ? n_seeds - 3 + bytes[3] % 3 : bytes[3] % n_seeds;  // whole ones half the time
        const char *seed = kSeeds[pick];
        if (pick >= n_seeds - 3) bytes[2] = static_cast<uint8_t>(pick - (n_seeds - 3));  // read as its own kind
        bytes.resize(3);
        for (const char *p = seed; *p; p++) bytes.push_back(static_cast<uint8_t>(*p));
        for (int m = rnd() % 4; m > 0 && bytes.size() > 3; m--) bytes[3 + rnd() % (bytes.size() - 3)] = rnd();
      }
      one_input(bytes.data(), bytes.size());
    }
  }
  std::printf("fuzz_context_shard: %zu inputs; %zu documents read and held to their canonical text (%zu SIZE, %zu "
              "TEXT, %zu JSON, %zu FIELDS, %zu INVALID, %zu ENTRY refused); %zu built manifests written as this file "
              "writes them, %zu faulted ones refused for their fault; %zu activations certified, %zu refused; %zu "
              "refused an allocation\n",
              tally.inputs, tally.read_ok, tally.status[BCIR_CS_ERR_SIZE], tally.status[BCIR_CS_ERR_TEXT],
              tally.status[BCIR_CS_ERR_JSON], tally.status[BCIR_CS_ERR_FIELDS], tally.status[BCIR_CS_ERR_INVALID],
              tally.status[BCIR_CS_ERR_ENTRY], tally.built_ok, tally.faulted, tally.certified, tally.refused_certify,
              tally.nomem);
  bool every = tally.built_ok && tally.faulted && tally.certified && tally.refused_certify && tally.nomem &&
               tally.status[BCIR_CS_ERR_JSON] && tally.status[BCIR_CS_ERR_FIELDS] && tally.status[BCIR_CS_ERR_TEXT];
  if (argc == 1 && !every) {
    std::printf("fuzz_context_shard: the generated stream left an outcome unexercised\n");
    return 1;
  }
  return 0;
}
#endif
