/* CSUB-7: an assignment and a step used as a value, behaviour-checked on both rails.
 *
 * A pointer member, element or `*pp` stepped as a value gives its sum, the pointer stored (CSUB-7a). An assignment to
 * device storage -- a volatile object, a member of one, storage a volatile member shares a struct with -- gives the
 * value stored, converted to the object's type, and accesses the object once: C allows a re-read of the object and
 * does not require one (C11 6.5.16p3 and its footnote), and Clang makes none (CSUB-7b). A prefix step that narrows
 * gives the value it stored the same way; a device bit-field steps as a compound assignment to it does; a pointer
 * member of device storage steps by its pointee (CSUB-7c). The storage is block statics, set at each call: the
 * harness runs the original and then the emit, and the escape corpus holds every local array private. */
#include <stdint.h>

struct regs {
  volatile uint32_t status;
  uint32_t shadow;
  volatile uint8_t ctl;
  uint32_t mode : 3;
  uint32_t *cursor;
};
struct cell {
  uint32_t n;
  uint8_t b;
  uint32_t f : 5;
  uint32_t *p;
};
struct hop {
  volatile struct cell *c;
};

static uint32_t buf[8];

/* a pointer member, element and `*pp` stepped as a value: the sum, stored (CSUB-7a) */
static uint32_t stepped(struct cell *c, uint32_t **v, uint32_t k) {
  uint32_t *a = (c->p += 1);
  uint32_t *b = (v[1] += (k & 3u));
  uint32_t **pp = v;
  uint32_t *d = (*pp -= 0);
  uint32_t *e = (c->p -= 1);
  return (uint32_t)(a - buf) + (uint32_t)(b - buf) * 3u + (uint32_t)(d - buf) * 5u + (uint32_t)(e - buf) * 7u;
}

/* a device struct's members, and a volatile struct's, assigned and stepped as values: the value stored (CSUB-7b, 7c) */
static uint32_t device(struct regs *p, volatile struct cell *q, uint32_t k) {
  uint32_t r = (p->status = k);
  r += (p->shadow = k * 3u);
  r += (p->ctl = (uint8_t)(k + 300u));
  r += (p->ctl += 7u);
  r += (p->mode = k);
  r += (p->mode += 3u);
  r += ++p->mode;
  r += p->mode--;
  r += (q->n = k ^ 5u);
  r += (q->b = (uint8_t)k);
  r += ++q->b;
  r += (q->f = k);
  r += --q->f;
  uint32_t *c = (p->cursor = buf + (k & 3u));
  uint32_t *e = p->cursor++;
  uint32_t *g = ++p->cursor;
  r += (uint32_t)(c - buf) + (uint32_t)(e - buf) * 3u + (uint32_t)(g - buf) * 5u;
  struct hop h = {q};
  r += (h.c->n = k + 11u);
  r += ++h.c->b;
  return r + p->status + p->ctl + p->mode + q->n + q->b + q->f;
}

/* through a pointer to volatile storage: an object, an element, a pointer sum (CSUB-7b, 7c) */
static uint32_t through(volatile uint8_t *c, uint32_t k) {
  uint32_t r = (*c = (uint8_t)(k + 1u));
  r += (c[1] += (uint8_t)k);
  r += ++c[2];
  r += (*(c + 3) = (uint8_t)(k * 9u));
  r += --*(c + 3);
  return r + c[0] + c[1] + c[2] + c[3];
}

/* named volatile objects, a scalar and an array (CSUB-7b, 7c) */
static uint32_t named(uint32_t k) {
  static volatile uint16_t h;
  static volatile uint8_t small[4];
  for (uint32_t i = 0; i < 4u; i++) small[i] = (uint8_t)(k + i * 77u);
  uint32_t r = (h = (uint16_t)(k * 4099u));
  r += (h += 0x8000u);
  r += ++h;
  r += (small[k & 3u] = (uint8_t)(k + 250u));
  r += ++small[(k + 1u) & 3u];
  r += (small[2] += 200u);
  return r + h + small[0] + small[2];
}

uint32_t csub7_values(uint32_t x, uint32_t y) {
  static struct regs dev;
  static volatile struct cell cells[2];
  static struct cell plain;
  static uint32_t *v[2];
  static volatile uint8_t bytes[4];
  for (uint32_t i = 0; i < 8u; i++) buf[i] = x + i * y;
  for (uint32_t i = 0; i < 4u; i++) bytes[i] = (uint8_t)(x * 5u + i);
  dev.status = y;
  dev.shadow = x ^ y;
  dev.ctl = (uint8_t)x;
  dev.mode = y;
  dev.cursor = buf;
  for (uint32_t i = 0; i < 2u; i++) {
    volatile struct cell *ci = &cells[i];
    ci->n = x + i;
    ci->b = (uint8_t)(y + i);
    ci->f = x ^ i;
    ci->p = buf;
  }
  plain.p = buf + 2;
  v[0] = buf + 4;
  v[1] = buf + 1;
  uint32_t r = stepped(&plain, v, x);
  r += device(&dev, cells, x ^ y);
  r += through(bytes, y);
  r += named(x + y);
  return r + dev.shadow + (uint32_t)(dev.cursor - buf) + cells[1].n;
}
