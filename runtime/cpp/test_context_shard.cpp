//===- test_context_shard.cpp - context-shard manifests and activation: contracts, and the text driver -----------===//
//
// PORT-8 (bcir_context_shard.h). With no argument: the contracts -- the oracle's own canonical octets and digests
// pinned (a manifest whose source revision needs every escape class, a catalog, a first activation and a rollback),
// every refusal with the oracle's words (and the JSON layer's kinds), the payload's stream, the facade's NULLs and
// short buffers, determinism and every allocation refused in turn. With FILE: each line of FILE is one case, answered
// on one line in the words of bcir/tests/test_cpp_context_shard.py, which holds them to `bcir/kbcir/context_shard.py`:
//
//   M <doc>                                  manifest:   OK <json> <digest>            | ERR <status> <diag>
//   C <doc>                                  catalog:    OK <json> <digest> <entries>  | ERR <status> <diag>
//   A <doc>                                  activation: OK <json> <digest>            | ERR <status> <diag>
//   R <catalog> <selector>                   resolve:    OK <index>                    | ERR <status> <diag>
//   X <catalog> <manifest> <selector> <current> <generation> <quiescent>
//                                            certify:    OK <json> <digest>            | ERR <status> <diag>
//   P <manifest> <path>                      payload:    OK                            | ERR <status> <diag>
//
// Every octet string is lowercase hex, `-` when empty; `~` is a NULL selector or current shard. A catalog or manifest
// a case needs and the facade refuses is answered `PRE <status>`.
//===----------------------------------------------------------------------===//
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "bcir_context_shard.h"

namespace {

int failures = 0;
#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      failures++;                                                                   \
    }                                                                               \
  } while (0)

const std::string h1(64, '1'), h2(64, '2'), h3(64, '3'), h4(64, '4'), h5(64, '5'), h6(64, '6'), h7(64, '7'),
    h8(64, '8'), h9(64, '9'), ha(64, 'a');

// --- the facade, as strings -----------------------------------------------------------------------------------------

struct Out {
  bcir_cs_status status;
  std::string diag;
};

const uint8_t *bytes(const std::string &s) { return reinterpret_cast<const uint8_t *>(s.data()); }

Out read_manifest(const std::string &doc, bcir_cs_manifest *m, const bcir_host_allocator *al = nullptr) {
  char diag[8192];
  bcir_cs_status s = bcir_cs_manifest_read(bytes(doc), doc.size(), al, m, diag, sizeof diag);
  return {s, diag};
}
Out read_catalog(const std::string &doc, bcir_cs_catalog *c, const bcir_host_allocator *al = nullptr) {
  char diag[8192];
  bcir_cs_status s = bcir_cs_catalog_read(bytes(doc), doc.size(), al, c, diag, sizeof diag);
  return {s, diag};
}
Out read_activation(const std::string &doc, bcir_cs_activation *a, const bcir_host_allocator *al = nullptr) {
  char diag[8192];
  bcir_cs_status s = bcir_cs_activation_read(bytes(doc), doc.size(), al, a, diag, sizeof diag);
  return {s, diag};
}

template <class Json> std::string text_of(Json &&json) {
  size_t n = 0;
  if (json(nullptr, 0, &n) != BCIR_CS_ERR_CAPACITY) return "<no capacity answer>";
  std::vector<char> buf(n + 1);
  if (json(buf.data(), buf.size(), &n) != BCIR_CS_OK) return "<refused>";
  return std::string(buf.data(), n);
}
std::string json_of(const bcir_cs_manifest &m) {
  return text_of([&](char *b, size_t c, size_t *n) { return bcir_cs_manifest_json(&m, nullptr, b, c, n); });
}
std::string json_of(const bcir_cs_catalog &k) {
  return text_of([&](char *b, size_t c, size_t *n) { return bcir_cs_catalog_json(&k, nullptr, b, c, n); });
}
std::string json_of(const bcir_cs_activation &a) {
  return text_of([&](char *b, size_t c, size_t *n) { return bcir_cs_activation_json(&a, nullptr, b, c, n); });
}
std::string digest_of(const bcir_cs_manifest &m) {
  char hex[65] = {0};
  return bcir_cs_manifest_digest(&m, nullptr, hex) == BCIR_CS_OK ? hex : "<refused>";
}
std::string digest_of(const bcir_cs_catalog &k) {
  char hex[65] = {0};
  return bcir_cs_catalog_digest(&k, nullptr, hex) == BCIR_CS_OK ? hex : "<refused>";
}
std::string digest_of(const bcir_cs_activation &a) {
  char hex[65] = {0};
  return bcir_cs_activation_digest(&a, nullptr, hex) == BCIR_CS_OK ? hex : "<refused>";
}

// --- documents --------------------------------------------------------------------------------------------------------

std::string q(const std::string &s) { return "\"" + s + "\""; }

// A manifest's document: its fields as written, `drop` left out, `extra` appended verbatim.
std::string manifest_doc(const std::string &kind = "lora", const std::string &format = "safetensors",
                         const std::string &cls = "approximate", const std::string &revision = q("rev"),
                         const std::string &generation = "2", const std::string &rank = "8",
                         const std::string &schema = q("bcir.context_shard.v1"), const std::string &bytes_ = "4096",
                         const std::string &payload = q(h1)) {
  return "{\"schema\":" + schema + ",\"shard_kind\":" + q(kind) + ",\"tensor_format\":" + q(format) +
         ",\"classification\":" + q(cls) + ",\"payload_sha256\":" + payload + ",\"payload_bytes\":" + bytes_ +
         ",\"base_model_sha256\":" + q(h2) + ",\"target_hardware_sha256\":" + q(h3) + ",\"selector_sha256\":" +
         q(h4) + ",\"provenance_sha256\":" + q(h5) + ",\"certificate_sha256\":" + q(h6) +
         ",\"source_revision\":" + revision + ",\"generation\":" + generation + ",\"lora_rank\":" + rank + "}";
}

std::string entry(const std::string &selector, const std::string &shard, int priority) {
  return "{\"selector_sha256\":" + q(selector) + ",\"shard_sha256\":" + q(shard) +
         ",\"priority\":" + std::to_string(priority) + "}";
}

std::string catalog_doc(const std::string &entries, const std::string &generation = "5",
                        const std::string &schema = q("bcir.context_shard_catalog.v1")) {
  return "{\"schema\":" + schema + ",\"base_model_sha256\":" + q(h2) + ",\"target_hardware_sha256\":" + q(h3) +
         ",\"generation\":" + generation + ",\"entries\":" + entries + "}";
}

// The pinned example: the oracle's octets and digests for it (bcir/tests/test_cpp_context_shard.py pins the same).
const char kRevision[] = "\"rev \\u00e9\\u007f\\ud83d\\ude00 \\\"q\\\\\"";
const char kManifestJson[] =
    "{\"base_model_sha256\":\"2222222222222222222222222222222222222222222222222222222222222222\",\"certificate_sha256\":"
    "\"6666666666666666666666666666666666666666666666666666666666666666\",\"classification\":\"approximate\","
    "\"generation\":2,\"lora_rank\":8,\"payload_bytes\":4096,\"payload_sha256\":"
    "\"1111111111111111111111111111111111111111111111111111111111111111\",\"provenance_sha256\":"
    "\"5555555555555555555555555555555555555555555555555555555555555555\",\"schema\":\"bcir.context_shard.v1\","
    "\"selector_sha256\":\"4444444444444444444444444444444444444444444444444444444444444444\",\"shard_kind\":\"lora\","
    "\"source_revision\":\"rev \\u00e9\\u007f\\ud83d\\ude00 \\\"q\\\\\",\"target_hardware_sha256\":"
    "\"3333333333333333333333333333333333333333333333333333333333333333\",\"tensor_format\":\"safetensors\"}";
const char kManifestDigest[] = "beabeb3240e88506110903c358e427f52518e6ebb85d2191421603d02f24ecf2";
const char kCatalogDigest[] = "3e7ee1ffb4e5be27739934c3ea067a2cc8632d0a5395875f96de4f1b20820477";
const char kRollbackActivation[] =
    "{\"activation_generation\":6,\"catalog_sha256\":"
    "\"3e7ee1ffb4e5be27739934c3ea067a2cc8632d0a5395875f96de4f1b20820477\",\"previous_shard_sha256\":"
    "\"7777777777777777777777777777777777777777777777777777777777777777\",\"rollback_token_sha256\":"
    "\"b73aa762c1f169eff35970b7352a04a1bbfe4201653de2dbe69d8085715f5056\",\"schema\":"
    "\"bcir.context_shard_activation.v1\",\"selector_sha256\":"
    "\"4444444444444444444444444444444444444444444444444444444444444444\",\"shard_sha256\":"
    "\"beabeb3240e88506110903c358e427f52518e6ebb85d2191421603d02f24ecf2\"}";
const char kRollbackDigest[] = "076ef1a7aa2c6977d15d3ef8ae180cae03f30ad63f26ec2fff38e585b470cc01";
const char kFirstToken[] = "d4e6feea140e502cfefc7fc1001ab67f7a13207b6a73d6d904a50d587b2115f9";
const char kPayloadDigest[] = "4a12b1810a1372005540c84ba00e0fbb8c3199892b475fb89594a6cceb8ec422";  // 4096 'p'
const char kFirstDigest[] = "bbb8808047ab3d2b1a88f63a95c33a3ba0b72a3bde6193af81c2fe93b5c68776";

std::string pinned_catalog_doc() {
  return catalog_doc("[" + entry(h4, kManifestDigest, 9) + "," + entry(h4, h8, 3) + "," + entry(ha, h9, 0) + "]");
}

// --- the contracts ----------------------------------------------------------------------------------------------------

void test_the_oracles_octets_and_digests() {
  bcir_cs_manifest m;
  Out r = read_manifest(manifest_doc("lora", "safetensors", "approximate", kRevision), &m);
  CHECK(r.status == BCIR_CS_OK);
  CHECK(json_of(m) == kManifestJson);
  CHECK(digest_of(m) == kManifestDigest);
  CHECK(std::string(m.source_revision) == "rev \xc3\xa9\x7f\xf0\x9f\x98\x80 \"q\\");
  // the canonical text reads back to itself
  bcir_cs_manifest again;
  CHECK(read_manifest(kManifestJson, &again).status == BCIR_CS_OK && json_of(again) == kManifestJson);

  bcir_cs_catalog c;
  CHECK(read_catalog(pinned_catalog_doc(), &c).status == BCIR_CS_OK);
  CHECK(c.n_entries == 3 && c.generation == 5 && c.entries[0].priority == 9);
  CHECK(digest_of(c) == kCatalogDigest);

  bcir_cs_activation a;
  char diag[512];
  CHECK(bcir_cs_certify(&c, &m, h4.c_str(), h7.c_str(), 6, 1, nullptr, &a, diag, sizeof diag) == BCIR_CS_OK);
  CHECK(json_of(a) == kRollbackActivation);
  CHECK(digest_of(a) == kRollbackDigest);
  bcir_cs_activation back;
  CHECK(read_activation(kRollbackActivation, &back).status == BCIR_CS_OK && json_of(back) == kRollbackActivation);

  // a first activation: no previous shard (NULL and "" alike)
  bcir_cs_activation first, first2;
  CHECK(bcir_cs_certify(&c, &m, h4.c_str(), nullptr, 9, 1, nullptr, &first, diag, sizeof diag) == BCIR_CS_OK);
  CHECK(bcir_cs_certify(&c, &m, h4.c_str(), "", 9, 1, nullptr, &first2, diag, sizeof diag) == BCIR_CS_OK);
  CHECK(std::string(first.rollback_token_sha256) == kFirstToken && digest_of(first) == kFirstDigest);
  CHECK(json_of(first) == json_of(first2) && first.previous_shard_sha256[0] == 0);
  bcir_cs_catalog_free(nullptr, &c);
  CHECK(c.entries == nullptr && c.n_entries == 0);
}

void expect(const Out &o, bcir_cs_status s, const std::string &diag, int line) {
  if (o.status != s || o.diag != diag) {
    std::fprintf(stderr, "%s:%d: got status %d '%s', wanted %d '%s'\n", __FILE__, line, o.status, o.diag.c_str(), s,
                 diag.c_str());
    failures++;
  }
}
#define EXPECT(o, s, diag) expect((o), (s), (diag), __LINE__)

void test_the_documents_refusals() {
  bcir_cs_manifest m;
  bcir_cs_catalog c;
  bcir_cs_activation a;
  const std::string pm = "malformed context-shard manifest: ";
  const std::string pc = "malformed context-shard catalog: ";
  // the document: its size, its text, its grammar
  std::string big(BCIR_CS_MAX_BYTES + 1, ' ');
  EXPECT(read_manifest(big, &m), BCIR_CS_ERR_SIZE, "context-shard manifest exceeds 16777216 bytes");
  EXPECT(read_catalog(big, &c), BCIR_CS_ERR_SIZE, "context-shard catalog exceeds 16777216 bytes");
  EXPECT(read_activation(big, &a), BCIR_CS_ERR_SIZE, "context-shard activation exceeds 16777216 bytes");
  EXPECT(read_manifest("{\"a\":\"\xc0\xaf\"}", &m), BCIR_CS_ERR_TEXT, "context-shard manifest is not UTF-8");
  EXPECT(read_manifest("\"\xed\xa0\x80\"", &m), BCIR_CS_ERR_TEXT, "context-shard manifest is not UTF-8");
  EXPECT(read_manifest("", &m), BCIR_CS_ERR_JSON, "json");
  EXPECT(read_manifest("\xef\xbb\xbf{}", &m), BCIR_CS_ERR_JSON, "json");  // a BOM is no JSON whitespace
  EXPECT(read_manifest("{} x", &m), BCIR_CS_ERR_JSON, "json");
  EXPECT(read_manifest("{\"a\":01}", &m), BCIR_CS_ERR_JSON, "json");
  EXPECT(read_manifest("{\"a\":\"\t\"}", &m), BCIR_CS_ERR_JSON, "json");  // a raw control character in a string
  EXPECT(read_manifest("{\"a\":1,\"a\":2}", &m), BCIR_CS_ERR_JSON, "duplicate");
  EXPECT(read_manifest("{\"a\":1,\"\\u0061\":2}", &m), BCIR_CS_ERR_JSON, "duplicate");  // the same key, escaped
  EXPECT(read_manifest("{\"a\":NaN}", &m), BCIR_CS_ERR_JSON, "nonfinite");
  EXPECT(read_manifest("[-Infinity]", &m), BCIR_CS_ERR_JSON, "nonfinite");
  EXPECT(read_manifest("{\"a\":" + std::string(4301, '7') + "}", &m), BCIR_CS_ERR_JSON, "digits");
  EXPECT(read_manifest("[" + std::string(4300, '7') + "]", &m), BCIR_CS_ERR_FIELDS,
         "context-shard manifest has missing or unknown fields");
  EXPECT(read_manifest(std::string(BCIR_CS_MAX_DEPTH + 1, '[') + std::string(BCIR_CS_MAX_DEPTH + 1, ']'), &m),
         BCIR_CS_ERR_JSON, "json");
  EXPECT(read_manifest(std::string(BCIR_CS_MAX_DEPTH, '[') + std::string(BCIR_CS_MAX_DEPTH, ']'), &m),
         BCIR_CS_ERR_FIELDS, "context-shard manifest has missing or unknown fields");
  // the schema's fields
  EXPECT(read_manifest("[]", &m), BCIR_CS_ERR_FIELDS, "context-shard manifest has missing or unknown fields");
  std::string doc = manifest_doc();
  EXPECT(read_manifest(doc.substr(0, doc.size() - 1) + ",\"x\":1}", &m), BCIR_CS_ERR_FIELDS,
         "context-shard manifest has missing or unknown fields");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("r"), "2", "8", q("v2")), &m),
         BCIR_CS_ERR_INVALID, pm + "unsupported context-shard schema");
  // each field's law, in the oracle's order
  EXPECT(read_manifest(manifest_doc("LoRA"), &m), BCIR_CS_ERR_INVALID,
         pm + "context shard kind must be one of ['bcirq8', 'execution-plan', 'lora', 'q8-table', 'weight-delta']");
  EXPECT(read_manifest(manifest_doc("lora", ""), &m), BCIR_CS_ERR_INVALID,
         pm + "context shard tensor_format must be a bounded, control-free string");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "close"), &m), BCIR_CS_ERR_INVALID,
         pm + "context shard classification must be one of ['approximate', 'exact', 'quantized']");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("r"), "2", "8", q("bcir.context_shard.v1"),
                                    "4096", q(std::string(64, 'A'))),
                       &m),
         BCIR_CS_ERR_INVALID, pm + "context shard payload_sha256 must be lowercase SHA-256");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("r"), "2", "8", q("bcir.context_shard.v1"),
                                    "1125899906842625"),
                       &m),
         BCIR_CS_ERR_INVALID, pm + "context shard payload_bytes must be an integer in [1, 1125899906842624]");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("r"), "2", "8", q("bcir.context_shard.v1"),
                                    "4096.0"),
                       &m),
         BCIR_CS_ERR_INVALID, pm + "context shard payload_bytes must be an integer in [1, 1125899906842624]");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("a\\u001fb")), &m), BCIR_CS_ERR_INVALID,
         pm + "context shard source_revision must be a bounded, control-free string");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q(std::string(4097, 'r'))), &m),
         BCIR_CS_ERR_INVALID, pm + "context shard source_revision must be a bounded, control-free string");
  CHECK(read_manifest(manifest_doc("lora", "safetensors", "approximate", q(std::string(4096, 'r'))), &m).status ==
        BCIR_CS_OK);
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("ab\\ud800c")), &m), BCIR_CS_ERR_INVALID,
         pm + "'utf-8' codec can't encode character '\\ud800' in position 2: surrogates not allowed");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("\\ude00\\ud83d\\u0001")), &m),
         BCIR_CS_ERR_INVALID, pm + "'utf-8' codec can't encode characters in position 0-1: surrogates not allowed");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("r"), "0"), &m), BCIR_CS_ERR_INVALID,
         pm + "context shard generation must be an integer in [1, 9223372036854775807]");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("r"), "true"), &m), BCIR_CS_ERR_INVALID,
         pm + "context shard generation must be an integer in [1, 9223372036854775807]");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("r"), "2", "1048577"), &m),
         BCIR_CS_ERR_INVALID, pm + "context shard lora_rank must be an integer in [0, 1048576]");
  EXPECT(read_manifest(manifest_doc("lora", "bcirq8-v1"), &m), BCIR_CS_ERR_INVALID,
         pm + "context shard 'lora' requires tensor_format 'safetensors'");
  EXPECT(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("r"), "2", "0"), &m), BCIR_CS_ERR_INVALID,
         pm + "only LoRA context shards carry a positive lora_rank");
  EXPECT(read_manifest(manifest_doc("bcirq8", "bcirq8-v1", "exact", q("r"), "2", "0"), &m), BCIR_CS_ERR_INVALID,
         pm + "BCIRQ8 context shards must be classified as quantized");
  EXPECT(read_manifest(manifest_doc("q8-table", "bcir-q8-table", "quantized", q("r"), "2", "0"), &m),
         BCIR_CS_ERR_INVALID, pm + "Q8-table and execution-plan context shards must be exact");
  CHECK(read_manifest(manifest_doc("execution-plan", "bcir-streampack", "exact", q("r"), "2", "0"), &m).status ==
        BCIR_CS_OK);

  // a catalog: its inventory, then each entry in turn, then the catalog's own laws
  EXPECT(read_catalog(catalog_doc("[]"), &c), BCIR_CS_ERR_FIELDS,
         "context-shard catalog has missing, unknown, or unbounded fields");
  EXPECT(read_catalog(catalog_doc("{}"), &c), BCIR_CS_ERR_FIELDS,
         "context-shard catalog has missing, unknown, or unbounded fields");
  CHECK(read_catalog(catalog_doc("[[]]"), &c).status == BCIR_CS_ERR_ENTRY);
  CHECK(read_catalog(catalog_doc("[{\"selector_sha256\":" + q(h4) + "}]"), &c).status == BCIR_CS_ERR_ENTRY);
  CHECK(read_catalog(catalog_doc("[{\"selector_sha256\":" + q(h4) + ",\"shard_sha256\":" + q(h5) + ",\"x\":0}]"), &c)
            .status == BCIR_CS_ERR_ENTRY);
  CHECK(read_catalog(catalog_doc("[{\"selector_sha256\":" + q(h4) + ",\"shard_sha256\":" + q(h5) + "}]"), &c).status ==
        BCIR_CS_OK);  // the priority has its default
  CHECK(c.n_entries == 1 && c.entries[0].priority == 0);
  bcir_cs_catalog_free(nullptr, &c);
  EXPECT(read_catalog(catalog_doc("[" + entry(h4, "", 0) + "]", "5", q("other")), &c), BCIR_CS_ERR_INVALID,
         pc + "context entry shard_sha256 must be lowercase SHA-256");  // an entry before the catalog's schema
  EXPECT(read_catalog(catalog_doc("[" + entry(h4, h5, 256) + "]"), &c), BCIR_CS_ERR_INVALID,
         pc + "context entry priority must be an integer in [0, 255]");
  EXPECT(read_catalog(catalog_doc("[" + entry(h4, h5, 0) + "]", "5", q("other")), &c), BCIR_CS_ERR_INVALID,
         pc + "unsupported context-shard catalog schema");
  EXPECT(read_catalog(catalog_doc("[" + entry(h4, h5, 0) + "]", "0"), &c), BCIR_CS_ERR_INVALID,
         pc + "context catalog generation must be an integer in [1, 9223372036854775807]");
  EXPECT(read_catalog(catalog_doc("[" + entry(h4, h5, 0) + "," + entry(h4, h6, 1) + "]"), &c), BCIR_CS_ERR_INVALID,
         pc + "context catalog entries must use canonical selector/priority order");
  EXPECT(read_catalog(catalog_doc("[" + entry(h4, h5, 1) + "," + entry(h4, h5, 0) + "]"), &c), BCIR_CS_ERR_INVALID,
         pc + "context catalog contains a duplicate selector/shard entry");
  CHECK(c.entries == nullptr);  // a refusal returns nothing to free

  // an activation
  const std::string pa = "malformed context-shard activation: ";
  auto act = [](const std::string &prev, const std::string &gen) {
    return "{\"schema\":\"bcir.context_shard_activation.v1\",\"catalog_sha256\":" + q(h1) + ",\"selector_sha256\":" +
           q(h2) + ",\"shard_sha256\":" + q(h3) + ",\"previous_shard_sha256\":" + prev +
           ",\"activation_generation\":" + gen + ",\"rollback_token_sha256\":" + q(h5) + "}";
  };
  CHECK(read_activation(act(q(""), "1"), &a).status == BCIR_CS_OK && a.previous_shard_sha256[0] == 0);
  EXPECT(read_activation(act("null", "1"), &a), BCIR_CS_ERR_INVALID,
         pa + "activation previous_shard_sha256 must be lowercase SHA-256");
  EXPECT(read_activation(act(q(""), "9223372036854775808"), &a), BCIR_CS_ERR_INVALID,
         pa + "activation generation must be an integer in [1, 9223372036854775807]");
  EXPECT(read_activation("{}", &a), BCIR_CS_ERR_FIELDS, "context-shard activation has missing or unknown fields");
}

void test_resolve_and_certify() {
  bcir_cs_manifest m;
  bcir_cs_catalog c;
  CHECK(read_manifest(manifest_doc("lora", "safetensors", "approximate", kRevision), &m).status == BCIR_CS_OK);
  CHECK(read_catalog(pinned_catalog_doc(), &c).status == BCIR_CS_OK);
  char diag[512];
  size_t k = 99;
  CHECK(bcir_cs_resolve(&c, h4.c_str(), &k, diag, sizeof diag) == BCIR_CS_OK && k == 0);  // the higher priority
  CHECK(bcir_cs_resolve(&c, ha.c_str(), &k, diag, sizeof diag) == BCIR_CS_OK && k == 2);
  CHECK(bcir_cs_resolve(&c, h5.c_str(), &k, diag, sizeof diag) == BCIR_CS_ERR_LOOKUP &&
        std::string(diag) == "no context shard for selector " + h5);
  CHECK(bcir_cs_resolve(&c, "4444", &k, diag, sizeof diag) == BCIR_CS_ERR_INVALID &&
        std::string(diag) == "context selector must be lowercase SHA-256");
  CHECK(bcir_cs_resolve(&c, nullptr, &k, diag, sizeof diag) == BCIR_CS_ERR_INVALID);

  auto certify = [&](const bcir_cs_manifest &mm, const char *sel, const char *cur, int64_t gen, int quiescent) {
    bcir_cs_activation a;
    char d[512];
    bcir_cs_status s = bcir_cs_certify(&c, &mm, sel, cur, gen, quiescent, nullptr, &a, d, sizeof d);
    return Out{s, d};
  };
  // each refusal, in the oracle's order: a value with two faults meets the first
  EXPECT(certify(m, "x", "x", 0, 0), BCIR_CS_ERR_INVALID,
         "context-shard activation requires a quiescent generation boundary");
  EXPECT(certify(m, h4.c_str(), h7.c_str(), 6, 2), BCIR_CS_ERR_INVALID,
         "context-shard activation requires a quiescent generation boundary");
  EXPECT(certify(m, "x", "x", 0, 1), BCIR_CS_ERR_INVALID, "current context shard must be lowercase SHA-256");
  EXPECT(certify(m, "x", "", 0, 1), BCIR_CS_ERR_INVALID,
         "activation generation must be an integer in [1, 9223372036854775807]");
  EXPECT(certify(m, "x", "", 5, 1), BCIR_CS_ERR_INVALID,
         "activation generation must advance beyond the catalog generation");
  bcir_cs_manifest other = m;
  other.target_hardware_sha256[0] = 'f';
  EXPECT(certify(other, "x", "", 6, 1), BCIR_CS_ERR_INVALID, "context shard is not bound to the catalog model/hardware");
  bcir_cs_manifest later = m;
  later.generation = 6;
  EXPECT(certify(later, "x", "", 6, 1), BCIR_CS_ERR_INVALID, "context shard was authored after the catalog generation");
  EXPECT(certify(m, "x", "", 6, 1), BCIR_CS_ERR_INVALID, "context selector must be lowercase SHA-256");
  EXPECT(certify(m, h5.c_str(), "", 6, 1), BCIR_CS_ERR_LOOKUP, "no context shard for selector " + h5);
  EXPECT(certify(m, ha.c_str(), "", 6, 1), BCIR_CS_ERR_INVALID,
         "context catalog selection does not match the shard manifest");
  bcir_cs_manifest renamed = m;
  renamed.lora_rank = 9;  // another shard: its digest is no longer the catalog's
  EXPECT(certify(renamed, h4.c_str(), "", 6, 1), BCIR_CS_ERR_INVALID,
         "context catalog selection does not match the shard manifest");
  CHECK(certify(m, h4.c_str(), "", INT64_MAX, 1).status == BCIR_CS_OK);
  bcir_cs_catalog_free(nullptr, &c);
}

std::string temp_path(const char *tag) {
  const char *dir = std::getenv("TMPDIR");
  if (!dir || !*dir) dir = std::getenv("TEMP");
  if (!dir || !*dir) dir = "/tmp";
  int local = 0;
  return std::string(dir) + "/bcir_cs_" + tag + "_" + std::to_string(reinterpret_cast<uintptr_t>(&local)) + "_" +
         std::to_string(static_cast<long long>(std::time(nullptr)));
}

void write_file(const std::string &path, const std::string &octets) {
  std::FILE *f = std::fopen(path.c_str(), "wb");
  CHECK(f != nullptr);
  if (!f) return;
  CHECK(std::fwrite(octets.data(), 1, octets.size(), f) == octets.size());
  std::fclose(f);
}

void test_the_payload() {
  std::string payload(4096, 'p');
  bcir_cs_manifest m;
  CHECK(read_manifest(manifest_doc("lora", "safetensors", "approximate", q("r"), "2", "8", q("bcir.context_shard.v1"),
                                   "4096", q(kPayloadDigest)),
                      &m)
            .status == BCIR_CS_OK);
  std::string path = temp_path("payload");
  write_file(path, payload);
  char diag[8192];
  CHECK(bcir_cs_verify_payload(&m, path.c_str(), nullptr, diag, sizeof diag) == BCIR_CS_OK);
  write_file(path, std::string(4095, 'p') + "q");  // one octet off
  CHECK(bcir_cs_verify_payload(&m, path.c_str(), nullptr, diag, sizeof diag) == BCIR_CS_ERR_PAYLOAD &&
        std::string(diag) == "context-shard payload size or SHA-256 does not match its manifest");
  write_file(path, std::string(4095, 'p'));  // one octet short
  CHECK(bcir_cs_verify_payload(&m, path.c_str(), nullptr, diag, sizeof diag) == BCIR_CS_ERR_PAYLOAD &&
        std::string(diag) == "context-shard payload size or SHA-256 does not match its manifest");
  write_file(path, payload + "x");
  CHECK(bcir_cs_verify_payload(&m, path.c_str(), nullptr, diag, sizeof diag) == BCIR_CS_ERR_PAYLOAD &&
        std::string(diag) == "context-shard payload is larger than its manifest");
  std::string missing = path + ".missing";
  CHECK(bcir_cs_verify_payload(&m, missing.c_str(), nullptr, diag, sizeof diag) == BCIR_CS_ERR_PAYLOAD &&
        std::string(diag).rfind("cannot read context-shard payload: [Errno ", 0) == 0 &&
        std::string(diag).find(": '" + missing + "'") != std::string::npos);
  std::remove(path.c_str());
}

void test_the_facade() {
  bcir_cs_manifest m;
  bcir_cs_catalog c;
  bcir_cs_activation a;
  char diag[16];
  std::string doc = manifest_doc();
  CHECK(bcir_cs_manifest_read(nullptr, 1, nullptr, &m, diag, sizeof diag) == BCIR_CS_ERR_ARG);
  CHECK(bcir_cs_manifest_read(bytes(doc), doc.size(), nullptr, nullptr, diag, sizeof diag) == BCIR_CS_ERR_ARG);
  CHECK(bcir_cs_manifest_read(nullptr, 0, nullptr, &m, diag, sizeof diag) == BCIR_CS_ERR_JSON);  // the empty text
  CHECK(bcir_cs_catalog_read(nullptr, 1, nullptr, &c, diag, sizeof diag) == BCIR_CS_ERR_ARG);
  CHECK(bcir_cs_activation_read(nullptr, 1, nullptr, &a, diag, sizeof diag) == BCIR_CS_ERR_ARG);
  // a short diagnostic buffer: the words truncated, NUL-terminated; none at all, the status alone
  CHECK(bcir_cs_manifest_read(bytes(std::string("[]")), 2, nullptr, &m, diag, sizeof diag) == BCIR_CS_ERR_FIELDS &&
        std::string(diag) == "context-shard m");
  CHECK(bcir_cs_manifest_read(bytes(std::string("[]")), 2, nullptr, &m, nullptr, 0) == BCIR_CS_ERR_FIELDS);
  // a short buffer: the length written, nothing else
  CHECK(read_manifest(doc, &m).status == BCIR_CS_OK);
  size_t n = 0;
  char small[8] = "unset";
  CHECK(bcir_cs_manifest_json(&m, nullptr, small, sizeof small, &n) == BCIR_CS_ERR_CAPACITY && n > 100);
  CHECK(std::string(small) == "unset");
  std::vector<char> exact(n + 1);
  CHECK(bcir_cs_manifest_json(&m, nullptr, exact.data(), n, &n) == BCIR_CS_ERR_CAPACITY);  // no room for the NUL
  CHECK(bcir_cs_manifest_json(&m, nullptr, exact.data(), n + 1, &n) == BCIR_CS_OK && std::strlen(exact.data()) == n);
  CHECK(bcir_cs_manifest_json(nullptr, nullptr, exact.data(), n + 1, &n) == BCIR_CS_ERR_ARG);
  CHECK(bcir_cs_manifest_digest(&m, nullptr, nullptr) == BCIR_CS_ERR_ARG);
  bcir_cs_catalog hollow{};
  hollow.n_entries = 1;
  char hex[65];
  CHECK(bcir_cs_catalog_digest(&hollow, nullptr, hex) == BCIR_CS_ERR_ARG);
  CHECK(bcir_cs_resolve(&hollow, h4.c_str(), &n, diag, sizeof diag) == BCIR_CS_ERR_ARG);
  CHECK(bcir_cs_certify(nullptr, &m, h4.c_str(), "", 6, 1, nullptr, &a, diag, sizeof diag) == BCIR_CS_ERR_ARG);
  CHECK(bcir_cs_verify_payload(&m, nullptr, nullptr, diag, sizeof diag) == BCIR_CS_ERR_ARG);
  bcir_cs_catalog_free(nullptr, nullptr);  // a no-op
  // an allocator that is not NULL but incomplete refuses every allocation: NOMEM, fail closed
  bcir_host_allocator broken{nullptr, nullptr, nullptr, nullptr};
  CHECK(bcir_cs_manifest_read(bytes(doc), doc.size(), &broken, &m, diag, sizeof diag) == BCIR_CS_ERR_NOMEM);
}

// --- every allocation refused in turn -------------------------------------------------------------------------------

struct Counting {
  size_t attempts = 0, fail_at = 0, live = 0;
};
void *count_alloc(void *ctx, size_t n) {
  Counting *c = static_cast<Counting *>(ctx);
  if (++c->attempts == c->fail_at) return nullptr;
  void *p = std::malloc(n ? n : 1);
  if (p) c->live++;
  return p;
}
void *count_realloc(void *ctx, void *p, size_t n) {
  Counting *c = static_cast<Counting *>(ctx);
  if (++c->attempts == c->fail_at) return nullptr;
  if (!p) {
    void *r = std::malloc(n ? n : 1);
    if (r) c->live++;
    return r;
  }
  return std::realloc(p, n ? n : 1);
}
void count_free(void *ctx, void *p) {
  Counting *c = static_cast<Counting *>(ctx);
  if (p) {
    c->live--;
    std::free(p);
  }
}

// `call` returns its status and leaves nothing of the allocator's live (a catalog it read, it frees).
template <class Call> void refused_in_turn(Call &&call) {
  Counting probe;
  bcir_host_allocator al{&probe, count_alloc, count_realloc, count_free};
  CHECK(call(&al) == BCIR_CS_OK && probe.live == 0);
  CHECK(probe.attempts > 0);
  for (size_t fail = 1; fail <= probe.attempts; fail++) {
    Counting c;
    c.fail_at = fail;
    bcir_host_allocator f{&c, count_alloc, count_realloc, count_free};
    CHECK(call(&f) == BCIR_CS_ERR_NOMEM && c.live == 0);
  }
}

void test_every_allocation_refused_in_turn() {
  std::string mdoc = manifest_doc("lora", "safetensors", "approximate", q(std::string(4000, 'r') + "\\u00e9"));
  std::string entries = "[";
  for (int k = 0; k < 600; k++) {  // past the arena's first blocks
    char sel[65];
    std::snprintf(sel, sizeof sel, "%064x", k);
    entries += (k ? "," : "") + entry(sel, h5, 0);
  }
  std::string cdoc = catalog_doc(entries + "]");
  refused_in_turn([&](const bcir_host_allocator *al) {
    bcir_cs_manifest m;
    char d[512];
    return bcir_cs_manifest_read(bytes(mdoc), mdoc.size(), al, &m, d, sizeof d);
  });
  refused_in_turn([&](const bcir_host_allocator *al) {
    bcir_cs_catalog c;
    char d[512];
    bcir_cs_status s = bcir_cs_catalog_read(bytes(cdoc), cdoc.size(), al, &c, d, sizeof d);
    if (s == BCIR_CS_OK) bcir_cs_catalog_free(al, &c);
    return s;
  });
  refused_in_turn([&](const bcir_host_allocator *al) {
    bcir_cs_activation a;
    char d[512];
    return bcir_cs_activation_read(bytes(std::string(kRollbackActivation)), std::strlen(kRollbackActivation), al, &a,
                                   d, sizeof d);
  });
  bcir_cs_manifest m;
  bcir_cs_catalog c, big;
  bcir_cs_activation a;
  CHECK(read_manifest(manifest_doc("lora", "safetensors", "approximate", kRevision), &m).status == BCIR_CS_OK);
  CHECK(read_catalog(pinned_catalog_doc(), &c).status == BCIR_CS_OK);
  CHECK(read_catalog(cdoc, &big).status == BCIR_CS_OK);
  CHECK(read_activation(kRollbackActivation, &a).status == BCIR_CS_OK);
  std::vector<char> buf(1 << 17);
  size_t n = 0;
  char hex[65];
  refused_in_turn([&](const bcir_host_allocator *al) { return bcir_cs_manifest_json(&m, al, buf.data(), buf.size(), &n); });
  refused_in_turn([&](const bcir_host_allocator *al) { return bcir_cs_manifest_digest(&m, al, hex); });
  refused_in_turn([&](const bcir_host_allocator *al) { return bcir_cs_catalog_json(&big, al, buf.data(), buf.size(), &n); });
  refused_in_turn([&](const bcir_host_allocator *al) { return bcir_cs_catalog_digest(&big, al, hex); });
  refused_in_turn([&](const bcir_host_allocator *al) { return bcir_cs_activation_json(&a, al, buf.data(), buf.size(), &n); });
  refused_in_turn([&](const bcir_host_allocator *al) { return bcir_cs_activation_digest(&a, al, hex); });
  refused_in_turn([&](const bcir_host_allocator *al) {
    bcir_cs_activation out;
    char d[512];
    return bcir_cs_certify(&c, &m, h4.c_str(), h7.c_str(), 6, 1, al, &out, d, sizeof d);
  });
  // the payload: 4096 'p' octets under their own SHA-256
  std::string path = temp_path("alloc");
  write_file(path, std::string(4096, 'p'));
  bcir_cs_manifest pm = m;
  std::memcpy(pm.payload_sha256, kPayloadDigest, 65);
  pm.payload_bytes = 4096;
  refused_in_turn([&](const bcir_host_allocator *al) {
    char d[512];
    return bcir_cs_verify_payload(&pm, path.c_str(), al, d, sizeof d);
  });
  std::remove(path.c_str());
  bcir_cs_catalog_free(nullptr, &c);
  bcir_cs_catalog_free(nullptr, &big);
}

void test_determinism() {
  bcir_cs_manifest m1, m2;
  CHECK(read_manifest(manifest_doc("lora", "safetensors", "approximate", kRevision), &m1).status == BCIR_CS_OK);
  CHECK(read_manifest(manifest_doc("lora", "safetensors", "approximate", kRevision), &m2).status == BCIR_CS_OK);
  CHECK(json_of(m1) == json_of(m2) && digest_of(m1) == digest_of(m2) && digest_of(m1) == digest_of(m1));
  // a refusal leaves the out-parameter as the call found it zeroed, never half-written
  bcir_cs_manifest bad;
  std::memset(&bad, 0x5a, sizeof bad);
  CHECK(read_manifest(manifest_doc("lora", "bcirq8-v1"), &bad).status == BCIR_CS_ERR_INVALID);
  bcir_cs_manifest zero;
  std::memset(&zero, 0, sizeof zero);
  CHECK(std::memcmp(&bad, &zero, sizeof bad) == 0);
}

// --- the driver -------------------------------------------------------------------------------------------------------

std::string hex(const std::string &s) {
  if (s.empty()) return "-";
  static const char d[] = "0123456789abcdef";
  std::string out;
  for (unsigned char c : s) {
    out += d[c >> 4];
    out += d[c & 15];
  }
  return out;
}
int nibble(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; }
bool unhex(const std::string &t, std::string *out) {
  out->clear();
  if (t == "-") return true;
  if (t.size() % 2) return false;
  for (size_t k = 0; k < t.size(); k += 2) {
    int a = nibble(t[k]), b = nibble(t[k + 1]);
    if (a < 0 || b < 0) return false;
    out->push_back(static_cast<char>(a * 16 + b));
  }
  return true;
}
std::string err(bcir_cs_status s, const char *diag) { return "ERR " + std::to_string(s) + " " + hex(diag); }

std::string answer(const std::string &line) {
  std::istringstream in(line);
  std::string op;
  std::vector<std::string> args;
  in >> op;
  for (std::string w; in >> w;) args.push_back(w);
  // the octet strings: every argument but certify's generation and quiescence
  std::vector<std::string> raw(args.size());
  for (size_t k = 0; k < args.size(); k++)
    if (!(op == "X" && k >= 4) && args[k] != "~" && !unhex(args[k], &raw[k])) return "BAD hex";
  static char diag[1 << 14];
  diag[0] = 0;
  if (op == "M" && args.size() == 1) {
    bcir_cs_manifest m;
    bcir_cs_status s = bcir_cs_manifest_read(bytes(raw[0]), raw[0].size(), nullptr, &m, diag, sizeof diag);
    return s ? err(s, diag) : "OK " + hex(json_of(m)) + " " + digest_of(m);
  }
  if (op == "C" && args.size() == 1) {
    bcir_cs_catalog c;
    bcir_cs_status s = bcir_cs_catalog_read(bytes(raw[0]), raw[0].size(), nullptr, &c, diag, sizeof diag);
    if (s) return err(s, diag);
    std::string out = "OK " + hex(json_of(c)) + " " + digest_of(c) + " " + std::to_string(c.n_entries);
    bcir_cs_catalog_free(nullptr, &c);
    return out;
  }
  if (op == "A" && args.size() == 1) {
    bcir_cs_activation a;
    bcir_cs_status s = bcir_cs_activation_read(bytes(raw[0]), raw[0].size(), nullptr, &a, diag, sizeof diag);
    return s ? err(s, diag) : "OK " + hex(json_of(a)) + " " + digest_of(a);
  }
  if (op == "R" && args.size() == 2) {
    bcir_cs_catalog c;
    bcir_cs_status s = bcir_cs_catalog_read(bytes(raw[0]), raw[0].size(), nullptr, &c, diag, sizeof diag);
    if (s) return "PRE " + std::to_string(s);
    size_t k = 0;
    s = bcir_cs_resolve(&c, args[1] == "~" ? nullptr : raw[1].c_str(), &k, diag, sizeof diag);
    bcir_cs_catalog_free(nullptr, &c);
    return s ? err(s, diag) : "OK " + std::to_string(k);
  }
  if (op == "X" && args.size() == 6) {
    bcir_cs_catalog c;
    bcir_cs_manifest m;
    bcir_cs_status s = bcir_cs_catalog_read(bytes(raw[0]), raw[0].size(), nullptr, &c, diag, sizeof diag);
    if (s) return "PRE " + std::to_string(s);
    s = bcir_cs_manifest_read(bytes(raw[1]), raw[1].size(), nullptr, &m, diag, sizeof diag);
    if (s) {
      bcir_cs_catalog_free(nullptr, &c);
      return "PRE " + std::to_string(s);
    }
    bcir_cs_activation a;
    long long gen = std::strtoll(args[4].c_str(), nullptr, 10);
    int quiescent = std::atoi(args[5].c_str());
    s = bcir_cs_certify(&c, &m, args[2] == "~" ? nullptr : raw[2].c_str(), args[3] == "~" ? nullptr : raw[3].c_str(),
                        gen, quiescent, nullptr, &a, diag, sizeof diag);
    bcir_cs_catalog_free(nullptr, &c);
    return s ? err(s, diag) : "OK " + hex(json_of(a)) + " " + digest_of(a);
  }
  if (op == "P" && args.size() == 2) {
    bcir_cs_manifest m;
    bcir_cs_status s = bcir_cs_manifest_read(bytes(raw[0]), raw[0].size(), nullptr, &m, diag, sizeof diag);
    if (s) return "PRE " + std::to_string(s);
    s = bcir_cs_verify_payload(&m, raw[1].c_str(), nullptr, diag, sizeof diag);
    return s ? err(s, diag) : "OK";
  }
  return "BAD case";
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1) {
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
      std::fprintf(stderr, "test_context_shard: cannot read %s\n", argv[1]);
      return 2;
    }
    std::string line;
    while (std::getline(in, line))
      if (!line.empty()) std::printf("%s\n", answer(line).c_str());
    return 0;
  }
  test_the_oracles_octets_and_digests();
  test_the_documents_refusals();
  test_resolve_and_certify();
  test_the_payload();
  test_the_facade();
  test_every_allocation_refused_in_turn();
  test_determinism();
  if (failures) {
    std::printf("test_context_shard: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_context_shard: OK\n");
  return 0;
}
