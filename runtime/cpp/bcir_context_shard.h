/*===- bcir_context_shard.h - context-shard manifests and quiescent activation, behind a C ABI -----------------===
 *
 * PORT-8 (the native port audit's N9, CXX6): the hosted C++ library's `kbcir.context_shard`, at parity with the
 * oracle's `bcir/kbcir/context_shard.py`. A context shard references an existing BCIR or Safetensors artifact by its
 * SHA-256; a catalog maps a selector to the shard it activates; an activation binds one catalog decision at a
 * quiescent generation boundary and keeps the identity it rolls back to.
 *
 *   - `bcir_cs_manifest_read`, `bcir_cs_catalog_read` and `bcir_cs_activation_read` are the oracle's `from_json`:
 *     the document read as `strict_json_loads` reads it (16 MiB at most, UTF-8, Python's JSON grammar, no key twice
 *     in one object, no NaN or Infinity), then exactly the schema's fields, then each field's law in the oracle's order;
 *   - `..._json` writes the canonical JSON the oracle's `to_json` writes (`json.dumps` with sorted keys, the compact
 *     separators and ASCII escapes), and `..._digest` is its SHA-256, over the runtime's one `bcir_sha256`;
 *   - `bcir_cs_resolve` is `ContextShardCatalog.resolve`, and `bcir_cs_certify` is `certify_context_activation`: the
 *     quiescent boundary, the generation advanced past the catalog's (`gem.control.is_stale`), the shard bound to the
 *     catalog's model and hardware, authored no later than the catalog, selected by the catalog, and the rollback
 *     token over the decision;
 *   - `bcir_cs_verify_payload` is `verify_context_payload`: the artifact streamed and held to its size and SHA-256.
 *
 * A refusal is a status and, in `diag`, the oracle's message for it, word for word: the field and the law, the
 * `malformed ...:` prefix `from_json` gives, and for a name holding a lone surrogate the message Python's UTF-8 codec
 * gives. The JSON layer's refusals are BCIR_CS_ERR_JSON, `diag` naming the kind (the oracle's message there carries
 * Python's own positions and spellings): `json` (the grammar, and nesting past BCIR_CS_MAX_DEPTH), `duplicate` (a key
 * twice), `nonfinite` (NaN, Infinity), `digits` (an integer of more digits than Python converts, 4300). What
 * `ContextShardEntry(**row)` refuses as a TypeError -- an entry that is no object, or that names a field the entry
 * has not or lacks one it needs -- is BCIR_CS_ERR_ENTRY, its `diag` this ABI's own words after the oracle's prefix.
 *
 * Every call is noexcept and returns a status. Every call that allocates takes the caller's `bcir_host_allocator`
 * (NULL is libc): a catalog's entries come from it (bcir_cs_catalog_free returns them); everything else is the
 * caller's buffers and the call's own arena over it, released before the call returns.
 *===----------------------------------------------------------------------===*/
#ifndef BCIR_CONTEXT_SHARD_H
#define BCIR_CONTEXT_SHARD_H

#include <stddef.h>
#include <stdint.h>

#include "bcir_host_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BCIR_CS_MAX_BYTES (16u * 1024u * 1024u)  /* `_MAX_JSON`: a document's octets */
#define BCIR_CS_MAX_PAYLOAD (UINT64_C(1) << 50)   /* `_MAX_PAYLOAD_BYTES` */
#define BCIR_CS_MAX_NAME 4096                     /* a name's UTF-8 octets (`_name`) */
#define BCIR_CS_MAX_ENTRIES 65536                 /* a catalog's entries */
#define BCIR_CS_MAX_DEPTH 512                     /* a document's nesting: deeper is refused as `json` (the oracle's
                                                   * strict_json_loads(max_depth=512), the same on every host) */
#define BCIR_CS_MAX_DIGITS 4300                   /* Python's `int` conversion limit (`sys.int_info`) */

typedef enum bcir_cs_status {
  BCIR_CS_OK = 0,
  BCIR_CS_ERR_SIZE = 1,      /* a document past BCIR_CS_MAX_BYTES (`... exceeds 16777216 bytes`) */
  BCIR_CS_ERR_TEXT = 2,      /* a document that is not UTF-8 (`... is not UTF-8`) */
  BCIR_CS_ERR_JSON = 3,      /* the JSON layer refused it: `diag` names the kind (above) */
  BCIR_CS_ERR_FIELDS = 4,    /* missing or unknown fields, a root that is no object, a catalog's entries no bounded
                              * non-empty list */
  BCIR_CS_ERR_INVALID = 5,   /* a field's law, or one of `certify_context_activation`'s: the oracle's ValueError */
  BCIR_CS_ERR_ENTRY = 6,     /* `ContextShardEntry(**row)`'s TypeError */
  BCIR_CS_ERR_LOOKUP = 7,    /* `resolve`: no entry for the selector (the oracle's LookupError) */
  BCIR_CS_ERR_PAYLOAD = 8,   /* `verify_context_payload`: unreadable, larger than, or not the manifest's payload */
  BCIR_CS_ERR_NOMEM = 9,     /* the allocator refused: nothing returned */
  BCIR_CS_ERR_CAPACITY = 10, /* a buffer shorter than the text: its length written, nothing else */
  BCIR_CS_ERR_ARG = 11       /* a malformed call: a NULL where something is needed */
} bcir_cs_status;

/* A context-shard manifest (`ContextShardManifest`), its schema implied. Every string is NUL-terminated; the
 * source revision is UTF-8 of Unicode scalar values with no control character, so it holds no NUL. */
typedef struct bcir_cs_manifest {
  char shard_kind[16];         /* bcirq8, q8-table, lora, weight-delta, execution-plan */
  char tensor_format[16];      /* bcirq8-v1, bcir-q8-table, safetensors, bcir-streampack */
  char classification[16];     /* exact, quantized, approximate */
  char payload_sha256[65];
  int64_t payload_bytes;       /* 1 .. 2^50 */
  char base_model_sha256[65];
  char target_hardware_sha256[65];
  char selector_sha256[65];
  char provenance_sha256[65];
  char certificate_sha256[65];
  char source_revision[BCIR_CS_MAX_NAME + 1];
  int64_t generation;          /* >= 1 */
  int64_t lora_rank;           /* 0 .. 2^20, positive only for a LoRA shard */
} bcir_cs_manifest;

typedef struct bcir_cs_entry {   /* `ContextShardEntry` */
  char selector_sha256[65];
  char shard_sha256[65];
  int32_t priority;              /* 0 .. 255 */
} bcir_cs_entry;

typedef struct bcir_cs_catalog { /* `ContextShardCatalog`, its schema implied */
  char base_model_sha256[65];
  char target_hardware_sha256[65];
  int64_t generation;            /* >= 1 */
  size_t n_entries;              /* 1 .. BCIR_CS_MAX_ENTRIES, in canonical (selector, -priority, shard) order */
  bcir_cs_entry *entries;        /* the caller's allocator's; bcir_cs_catalog_free returns it */
} bcir_cs_catalog;

typedef struct bcir_cs_activation {   /* `ContextShardActivation`, its schema implied */
  char catalog_sha256[65];
  char selector_sha256[65];
  char shard_sha256[65];
  char previous_shard_sha256[65];     /* "" for a first activation */
  int64_t activation_generation;      /* >= 1 */
  char rollback_token_sha256[65];
} bcir_cs_activation;

/* --- reading (`from_json`) ----------------------------------------------------------------------------------------- */
bcir_cs_status bcir_cs_manifest_read(const uint8_t *text, size_t len, const bcir_host_allocator *allocator,
                                     bcir_cs_manifest *out, char *diag, size_t diag_cap);
bcir_cs_status bcir_cs_catalog_read(const uint8_t *text, size_t len, const bcir_host_allocator *allocator,
                                    bcir_cs_catalog *out, char *diag, size_t diag_cap);
void bcir_cs_catalog_free(const bcir_host_allocator *allocator, bcir_cs_catalog *catalog);
bcir_cs_status bcir_cs_activation_read(const uint8_t *text, size_t len, const bcir_host_allocator *allocator,
                                       bcir_cs_activation *out, char *diag, size_t diag_cap);

/* --- the canonical JSON (`to_json`, no newline) and its SHA-256 (`digest`, 64 lowercase hex digits and a NUL) ----- */
bcir_cs_status bcir_cs_manifest_json(const bcir_cs_manifest *m, const bcir_host_allocator *allocator, char *buf,
                                     size_t cap, size_t *len);
bcir_cs_status bcir_cs_manifest_digest(const bcir_cs_manifest *m, const bcir_host_allocator *allocator, char hex[65]);
bcir_cs_status bcir_cs_catalog_json(const bcir_cs_catalog *c, const bcir_host_allocator *allocator, char *buf,
                                    size_t cap, size_t *len);
bcir_cs_status bcir_cs_catalog_digest(const bcir_cs_catalog *c, const bcir_host_allocator *allocator, char hex[65]);
bcir_cs_status bcir_cs_activation_json(const bcir_cs_activation *a, const bcir_host_allocator *allocator, char *buf,
                                       size_t cap, size_t *len);
bcir_cs_status bcir_cs_activation_digest(const bcir_cs_activation *a, const bcir_host_allocator *allocator,
                                         char hex[65]);

/* --- `resolve` and `certify_context_activation` -------------------------------------------------------------------- */
/* The first entry for `selector` (the highest priority, canonical order): its index in *index. */
bcir_cs_status bcir_cs_resolve(const bcir_cs_catalog *c, const char *selector, size_t *index, char *diag,
                               size_t diag_cap);
/* `current` is "" (or NULL, the oracle's default) for a first activation; `quiescent` must be 1, the oracle's `True`
 * (any other value is its `False` or a value that is no bool). A NULL `selector` is the oracle's None: refused. */
bcir_cs_status bcir_cs_certify(const bcir_cs_catalog *c, const bcir_cs_manifest *m, const char *selector,
                               const char *current, int64_t activation_generation, int quiescent,
                               const bcir_host_allocator *allocator, bcir_cs_activation *out, char *diag,
                               size_t diag_cap);

/* --- `verify_context_payload` -------------------------------------------------------------------------------------- */
/* A file that cannot be opened or read is refused as the oracle's OSError is: `[Errno N] <strerror(N)>`, and for one
 * that cannot be opened `: '<path>'` after it (Python's own words for a plain path, on the same C library). */
bcir_cs_status bcir_cs_verify_payload(const bcir_cs_manifest *m, const char *path, const bcir_host_allocator *allocator,
                                      char *diag, size_t diag_cap);

#ifdef __cplusplus
}
#endif

#endif /* BCIR_CONTEXT_SHARD_H */
