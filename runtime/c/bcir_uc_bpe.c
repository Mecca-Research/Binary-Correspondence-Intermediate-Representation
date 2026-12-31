/* The compiled byte pair ranks are immutable across all training shards.
 * This is the BCIR v2 vocabulary, not the HF word-splitting tokenizer. */
#include "bcir_uc_bpe.h"
#include "bcir_unicode_internal.h"

int bcir_uc_bytes(const uint32_t *src, size_t count, uint8_t *out, size_t cap, size_t *written) {
  if ((!src && count) || !out || !written)
    return BCIR_UC_INVALID;
  *written = 0;
  size_t k = 0;
  for (size_t i = 0; i < count; i++) {
    uint32_t p = src[i];
    if (!uc_scalar(p))
      return BCIR_UC_INVALID;
    unsigned n = p < 128 ? 1 : p < 2048 ? 2 : p < 65536 ? 3 : 4;
    if (n > cap - k)
      return BCIR_UC_SPACE;
    for (unsigned j = n - 1; j > 0; j--) {
      out[k + j] = (uint8_t)(128 + (p & 63u));
      p >>= 6;
    }
    out[k] = (uint8_t)((n == 1 ? 0 : n == 2 ? 192 : n == 3 ? 224 : 240) + p);
    k += n;
  }
  *written = k;
  return 0;
}
static uint32_t slot(const bcir_uc_ranks *p, uint32_t a, uint32_t b) {
#ifdef BCIR_UC_COMPILED
  uint32_t h = bcir_uc_mix((a << 16) | b) & p->mask;
#else
  uint32_t h = ((a << 16) | b) * 0x9e3779b1u;
  h = (h ^ (h >> 16)) & p->mask;
#endif
  while (p->table[h]) {
    const uint32_t *pair = p->rules + 3 * (p->table[h] - 260);
    if (a == pair[0] && b == pair[1])
      break;
    h = (h + 1) & p->mask;
  }
  return h;
}
int bcir_uc_rank(bcir_uc_ranks *plan, const uint32_t *rules, size_t count, uint32_t *table,
                 size_t slots) {
  if (!plan || (!rules && count) || !table || count > 65535 - 260 || !slots || slots > 262144 ||
      (slots & (slots - 1)) || slots < 2 * count)
    return BCIR_UC_INVALID;
  for (size_t i = 0; i < slots; i++)
    table[i] = 0;
  bcir_uc_ranks result = {rules, table, (uint32_t)count, (uint32_t)slots - 1};
  for (uint32_t i = 0; i < count; i++) {
    const uint32_t *r = rules + i * 3;
    if (r[0] < 4 || r[1] < 4 || r[0] >= 260 + i || r[1] >= 260 + i || r[2] != 260 + i)
      return BCIR_UC_INVALID;
    uint32_t at = slot(&result, r[0], r[1]);
    if (!table[at])
      table[at] = r[2];
  }
  *plan = result;
  return 0;
}
typedef struct heap {
  uint32_t *prev, *next, *rank, *nodes, *pos, n;
} heap;
static int earlier(heap *q, uint32_t a, uint32_t b) {
  return q->rank[a] < q->rank[b] || (q->rank[a] == q->rank[b] && a < b);
}
static void place(heap *q, uint32_t i, uint32_t value) {
  q->nodes[i] = value;
  q->pos[value] = i;
}
static void repair(heap *q, uint32_t i, uint32_t value) {
  while (i && earlier(q, value, q->nodes[(i - 1) / 2])) {
    place(q, i, q->nodes[(i - 1) / 2]);
    i = (i - 1) / 2;
  }
  while (i * 2 + 1 < q->n) {
    uint32_t j = i * 2 + 1;
    if (j + 1 < q->n && earlier(q, q->nodes[j + 1], q->nodes[j]))
      j++;
    if (!earlier(q, q->nodes[j], value))
      break;
    place(q, i, q->nodes[j]);
    i = j;
  }
  place(q, i, value);
}
static void remove_pair(heap *q, uint32_t node) {
  uint32_t i = q->pos[node];
  if (i == UINT32_MAX)
    return;
  q->pos[node] = UINT32_MAX;
  q->n--;
  if (i != q->n)
    repair(q, i, q->nodes[q->n]);
}
static void refresh(heap *q, const bcir_uc_ranks *p, const uint32_t *ids, uint32_t node) {
  if (node == UINT32_MAX)
    return;
  uint32_t right = q->next[node];
  remove_pair(q, node);
  if (right == UINT32_MAX)
    return;
  uint32_t rank = p->table[slot(p, ids[node], ids[right])];
  if (rank) {
    q->rank[node] = rank;
    uint32_t i = q->n++;
    repair(q, i, node);
  }
}
int bcir_uc_encode(const bcir_uc_ranks *p, const uint8_t *s, size_t n, unsigned strategy,
                   uint32_t *work, uint32_t *out, size_t *written) {
  if (!p || (!s && n) || !work || !out || !written || n > BCIR_UC_MAX_WORDS || strategy > 1)
    return BCIR_UC_INVALID;
  *written = 0;
  uint32_t cp = 0, need = 0, min = 0;
  for (size_t i = 0; i < n; i++) {
    if (uc_decode(&cp, &need, &min, s[i]) < 0)
      return BCIR_UC_INVALID;
    out[i] = 4u + s[i];
  }
  if (need)
    return BCIR_UC_INVALID;
  return bcir_uc_merge_ids(p, n, strategy, work, out, written);
}

/* Both entry points produce the same byte IDs. Initialize the heap only
 * after the last input byte so merges may cross arbitrary chunk boundaries. */
int bcir_uc_merge_ids(const bcir_uc_ranks *p, size_t n, unsigned strategy, uint32_t *work,
                      uint32_t *out, size_t *written) {
  *written = 0;
  if (!n || !p->count) {
    *written = n;
    return 0;
  }
  if (strategy == 1) {
    for (uint32_t j = 0; j < p->count; j++) {
      const uint32_t *r = p->rules + 3 * j;
      size_t k = 0;
      for (size_t i = 0; i < n; i++) {
        if (out[i] == r[0] && i + 1 < n && out[i + 1] == r[1]) {
          out[k++] = r[2];
          i++;
        } else
          out[k++] = out[i];
      }
      n = k;
    }
    *written = n;
    return 0;
  }
  heap q = {work, work + n, work + 2 * n, work + 3 * n, work + 4 * n, 0};
  for (uint32_t i = 0; i < n; i++) {
    q.prev[i] = i ? i - 1 : UINT32_MAX;
    q.next[i] = i + 1 < n ? i + 1 : UINT32_MAX;
    q.pos[i] = UINT32_MAX;
    refresh(&q, p, out, i);
  }
  while (q.n) {
    uint32_t left = q.nodes[0], right = q.next[left], next = q.next[right];
    out[left] = q.rank[left];
    remove_pair(&q, right);
    q.next[left] = next;
    if (next != UINT32_MAX)
      q.prev[next] = left;
    refresh(&q, p, out, left);
    refresh(&q, p, out, q.prev[left]);
  }
  for (uint32_t i = 0; i != UINT32_MAX; i = q.next[i])
    out[(*written)++] = out[i];
  return 0;
}
int bcir_uc_decode(const bcir_uc_ranks *p, const uint32_t *ids, size_t n, uint32_t *stack,
                   uint8_t *out, size_t cap, size_t *written) {
  if (!p || (!ids && n) || !stack || !out || !written)
    return BCIR_UC_INVALID;
  uint32_t cp = 0, need = 0, min = 0;
  size_t k = 0;
  *written = 0;
  for (size_t i = 0; i < n; i++) {
    if (ids[i] < 3)
      continue;
    size_t depth = 1;
    stack[0] = ids[i];
    while (depth) {
      uint32_t t = stack[--depth];
      if (t < 4 || t >= 260 + p->count)
        return BCIR_UC_INVALID;
      if (t < 260) {
        if (k == cap)
          return BCIR_UC_SPACE;
        if (uc_decode(&cp, &need, &min, (uint8_t)(t - 4)) < 0)
          return BCIR_UC_INVALID;
        out[k++] = (uint8_t)(t - 4);
      } else {
        const uint32_t *r = p->rules + 3 * (t - 260);
        stack[depth++] = r[1];
        stack[depth++] = r[0];
      }
    }
  }
  if (need)
    return BCIR_UC_INVALID;
  *written = k;
  return 0;
}
