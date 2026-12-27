/* A PMU-free instruction-pointer sampler (this host's guest exposes no PMU, so perf cannot sample).
 * LD_PRELOAD=sampler.so SAMPLER_OUT=file SAMPLER_HZ=2000 program ...
 * Every thread gets its own CPU-time timer (timer_create on its thread CPU clock, SIGEV_THREAD_ID), so
 * each running thread is sampled at SAMPLER_HZ of its own CPU time. The handler writes the interrupted
 * RIP into a lock-free buffer; at exit the buffer and /proc/self/maps are written, and sym.py maps the
 * addresses to functions and to instructions in the disassembly (objdump) or to anonymous JIT regions. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#define CAP (1u << 24)
static uint64_t *buf;
static _Atomic uint32_t n;
static long hz = 2000;
static int armed;

static void on_prof(int sig, siginfo_t *si, void *uc) {
  (void)sig; (void)si;
  ucontext_t *u = (ucontext_t *)uc;
  uint32_t i = atomic_fetch_add_explicit(&n, 1, memory_order_relaxed);
  if (i < CAP) buf[i] = (uint64_t)u->uc_mcontext.gregs[REG_RIP];
}

static void arm_thread(void) {
  if (!armed) return;
  timer_t t;
  struct sigevent sev;
  memset(&sev, 0, sizeof sev);
  sev.sigev_notify = SIGEV_THREAD_ID;
  sev.sigev_signo = SIGPROF;
  sev._sigev_un._tid = (pid_t)syscall(SYS_gettid);
  if (timer_create(CLOCK_THREAD_CPUTIME_ID, &sev, &t)) return;
  struct itimerspec it;
  it.it_interval.tv_sec = 0;
  it.it_interval.tv_nsec = 1000000000L / hz;
  it.it_value = it.it_interval;
  timer_settime(t, 0, &it, NULL);
}

typedef struct { void *(*fn)(void *); void *arg; } tramp;
static void *start(void *p) {
  tramp t = *(tramp *)p;
  free(p);
  arm_thread();
  return t.fn(t.arg);
}

int pthread_create(pthread_t *th, const pthread_attr_t *at, void *(*fn)(void *), void *arg) {
  static int (*real)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
  if (!real) real = dlsym(RTLD_NEXT, "pthread_create");
  tramp *t = malloc(sizeof *t);
  t->fn = fn; t->arg = arg;
  return real(th, at, start, t);
}

static void dump(void) {
  const char *path = getenv("SAMPLER_OUT");
  if (!path || !buf) return;
  armed = 0;
  signal(SIGPROF, SIG_IGN);
  char p2[4096];
  snprintf(p2, sizeof p2, "%s.%d.rip", path, (int)getpid());
  FILE *f = fopen(p2, "wb");
  uint32_t k = atomic_load(&n);
  if (k > CAP) k = CAP;
  if (f) { fwrite(buf, 8, k, f); fclose(f); }
  snprintf(p2, sizeof p2, "%s.%d.maps", path, (int)getpid());
  FILE *in = fopen("/proc/self/maps", "r"), *out = fopen(p2, "w");
  if (in && out) { char line[8192]; while (fgets(line, sizeof line, in)) fputs(line, out); }
  if (in) fclose(in);
  if (out) fclose(out);
}

__attribute__((constructor)) static void init(void) {
  if (!getenv("SAMPLER_OUT")) return;
  if (getenv("SAMPLER_HZ")) hz = atol(getenv("SAMPLER_HZ"));
  buf = malloc((size_t)CAP * 8);
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_sigaction = on_prof;
  sa.sa_flags = SA_SIGINFO | SA_RESTART;
  sigaction(SIGPROF, &sa, NULL);
  armed = 1;
  arm_thread();
  atexit(dump);
}

/* sampling can be paused/resumed from the program: sampler_mark(0|1) via dlsym (optional) */
void sampler_reset(void) { atomic_store(&n, 0); }
