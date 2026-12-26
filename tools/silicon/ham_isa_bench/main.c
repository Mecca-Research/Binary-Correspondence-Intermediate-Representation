/* hambench: per-tier, per-ISA memory and compute probes for BCIR's HAM work.
   Usage: hambench <group> [quick]
   groups: survey tiers mt lat pf kv amx freq compute dispatch disk all
   Output: CSV rows "group,kernel,isa,threads,ws_bytes,param,unit,median,lo,hi,load1" and '#' comments. */
#define _GNU_SOURCE
#include <cpuid.h>
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>
#include "kern.h"

int amx_init(void);
void amx_loads(const void *base, size_t ntiles, size_t tile_step, size_t stride);
void amx_load_mul(const void *base, size_t ntiles, size_t tile_step, size_t stride, const void *bres, int do_load);
void amx_loads_pf(const void *base, size_t ntiles, size_t tile_step, size_t stride, size_t ahead);

static int QUICK = 0;
static int SAMPLES = 5;
static double TARGET_MS = 8.0;
static volatile double SINK;

/* ---------- utilities ---------- */
static inline double now_ns(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e9+t.tv_nsec; }
static void pin(int cpu){ cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu,&s); sched_setaffinity(0,sizeof s,&s); }
static double load1(void){ double l=0; FILE*f=fopen("/proc/loadavg","r"); if(f){ if(fscanf(f,"%lf",&l)!=1) l=-1; fclose(f);} return l; }
static void cpustat(unsigned long long *busy, unsigned long long *steal, unsigned long long *total){
  FILE*f=fopen("/proc/stat","r"); unsigned long long v[10]={0};
  if(f){ if(fscanf(f,"cpu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu",&v[0],&v[1],&v[2],&v[3],&v[4],&v[5],&v[6],&v[7],&v[8],&v[9])<8){} fclose(f);}
  *total=0; for(int i=0;i<8;i++) *total+=v[i]; *steal=v[7]; *busy=*total-v[3]-v[4];
}
static unsigned long long G_b0,G_s0,G_t0; static double G_l0; static const char *G_group;
/* port-share probe: 512-bit FMA rate on core 0 for ~20 ms. On a cloud vCPU this drops when the
   physical core's other hyperthread (another tenant) is busy, with no change in clock. */
static double noise_probe(void){ cpu_set_t old; sched_getaffinity(0,sizeof old,&old); pin(0); const kern_t *k=&KERN_avx512z;
  extern int isa_ok_pub(const kern_t*); if(!isa_ok_pub(k)) k=&KERN_avx2;
  double best=0; for(int r=0;r<4;r++){ double a=now_ns(); SINK+=k->fmapeak(50000); double t=now_ns()-a; double g=50000.0*k->nacc*k->w*2/t; if(g>best) best=g; }
  sched_setaffinity(0,sizeof old,&old); return best; }
static void group_begin(const char *g){ G_group=g; double np=noise_probe(); cpustat(&G_b0,&G_s0,&G_t0); G_l0=load1();
  printf("# group %s begin load1=%.2f port_probe_gflops=%.1f\n",g,G_l0,np); fflush(stdout); }
static void group_end(void){ unsigned long long b,s,t; cpustat(&b,&s,&t); double dt=(double)(t-G_t0); double np=noise_probe();
  printf("# group %s end port_probe_gflops=%.1f load1=%.2f busy=%.1f%% steal=%.2f%% (all cpus, includes this bench)\n",G_group,np,load1(),
    dt>0?100.0*(b-G_b0)/dt:0, dt>0?100.0*(s-G_s0)/dt:0); fflush(stdout); }

static void *alloc_mem(size_t bytes, int thp){
  void *p=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  if(p==MAP_FAILED){ perror("mmap"); exit(1); }
  madvise(p,bytes,thp?MADV_HUGEPAGE:MADV_NOHUGEPAGE);
  float *f=(float*)p; for(size_t i=0;i<bytes/4;i++) f[i]=1.0f+(float)(i&255)*1e-3f;
  return p;
}
static uint64_t rng_s=88172645463325252ULL;
static inline uint64_t rng(void){ rng_s^=rng_s<<13; rng_s^=rng_s>>7; rng_s^=rng_s<<17; return rng_s; }

typedef struct { double med, lo, hi; } st3;
static int cmpd(const void*a,const void*b){ double x=*(const double*)a,y=*(const double*)b; return x<y?-1:x>y; }
typedef void (*runfn)(void *ctx);
/* per-call time in ns: median/min/max over SAMPLES */
static st3 measure(runfn f, void *ctx){
  f(ctx); double t0=now_ns(); f(ctx); double t1=now_ns()-t0; if(t1<1) t1=1;
  long reps=(long)(TARGET_MS*1e6/t1); if(reps<1) reps=1;
  double s[32]; int ns=SAMPLES;
  for(int k=0;k<ns;k++){ double a=now_ns(); for(long r=0;r<reps;r++) f(ctx); s[k]=(now_ns()-a)/reps; }
  qsort(s,ns,sizeof(double),cmpd); st3 o={s[ns/2],s[0],s[ns-1]}; return o;
}
static void row(const char *kern,const char *isa,int thr,size_t ws,const char *param,const char *unit,double med,double lo,double hi){
  printf("%s,%s,%s,%d,%zu,%s,%s,%.6g,%.6g,%.6g,%.2f\n",G_group,kern,isa,thr,ws,param,unit,med,lo,hi,load1()); fflush(stdout);
}
/* bytes per call -> GB/s row (lo from slowest sample) */
static void row_bw(const char *kern,const char *isa,int thr,size_t ws,const char *param,double bytes,st3 t){
  row(kern,isa,thr,ws,param,"GB/s",bytes/t.med,bytes/t.hi,bytes/t.lo);
}

/* ---------- ISA availability (CPUID + XCR0, as a dispatcher should) ---------- */
static uint64_t xcr0(void){ unsigned a,b,c,d; __cpuid(1,a,b,c,d); if(!(c&(1u<<27))) return 0; uint32_t lo,hi; __asm__ volatile("xgetbv":"=a"(lo),"=d"(hi):"c"(0)); return ((uint64_t)hi<<32)|lo; }
static int isa_ok(const kern_t *k){
  unsigned a,b,c,d; uint64_t x=xcr0();
  if(k==&KERN_scalar) return 1;
  __cpuid(1,a,b,c,d); int sse42=(c>>20)&1, fma=(c>>12)&1, avx=(c>>28)&1;
  if(k==&KERN_sse42) return sse42;
  __cpuid_count(7,0,a,b,c,d); int avx2=(b>>5)&1, f=(b>>16)&1, dq=(b>>17)&1, bw=(b>>30)&1, vl=(b>>31)&1;
  int ymm_os=(x&6)==6, zmm_os=(x&0xe6)==0xe6;
  if(k==&KERN_avx2) return avx&&avx2&&fma&&ymm_os;
  return f&&dq&&bw&&vl&&zmm_os&&avx2&&fma;
}
int isa_ok_pub(const kern_t *k){ return isa_ok(k); }
static const kern_t *ALL[]={&KERN_avx512z,&KERN_avx512y,&KERN_avx2,&KERN_sse42,&KERN_scalar};
#define NISA 5

/* ---------- thread pool for multi-core rows ---------- */
typedef struct { runfn f; void *ctx[8]; int n; long reps; pthread_barrier_t bar; int quit; } pool_t;
static pool_t P;
typedef struct { int id; } targ_t;
static void *worker(void *v){ int id=((targ_t*)v)->id; pin(id);
  for(;;){ pthread_barrier_wait(&P.bar); if(P.quit) return NULL; for(long r=0;r<P.reps;r++) P.f(P.ctx[id]); pthread_barrier_wait(&P.bar); } }
static pthread_t TH[8]; static targ_t TA[8]; static int POOL_N=0;
static void pool_start(int n){ POOL_N=n; P.n=n; P.quit=0; pthread_barrier_init(&P.bar,NULL,n);
  for(int i=1;i<n;i++){ TA[i].id=i; pthread_create(&TH[i],NULL,worker,&TA[i]); } }
static void pool_stop(void){ P.quit=1; pthread_barrier_wait(&P.bar); for(int i=1;i<POOL_N;i++) pthread_join(TH[i],NULL); pthread_barrier_destroy(&P.bar); POOL_N=0; }
static double pool_round(runfn f, long reps){ P.f=f; P.reps=reps; double a=now_ns(); pthread_barrier_wait(&P.bar);
  for(long r=0;r<reps;r++) f(P.ctx[0]); pthread_barrier_wait(&P.bar); return (now_ns()-a)/reps; }
static st3 measure_mt(runfn f){
  pool_round(f,1); long reps=1; double t1; /* grow reps until one round spans the target, so barrier cost stays small */
  for(;;){ t1=pool_round(f,reps); if(t1*reps>=TARGET_MS*1e6||reps>(1L<<24)) break; reps*=2; }
  double s[32]; for(int k=0;k<SAMPLES;k++) s[k]=pool_round(f,reps);
  qsort(s,SAMPLES,sizeof(double),cmpd); st3 o={s[SAMPLES/2],s[0],s[SAMPLES-1]}; return o;
}

/* ---------- kernel contexts ---------- */
typedef struct { const kern_t *k; float *a,*b,*c; size_t n, m, p1, p2; const int *idx; int hint; } kc_t;
static void r_read(void*v){ kc_t*c=v; SINK+=c->k->read(c->a,c->n); }
static void r_write(void*v){ kc_t*c=v; c->k->write(c->a,c->n,1.5f); }
static void r_copy(void*v){ kc_t*c=v; c->k->copy(c->a,c->b,c->n); }
static void r_triad(void*v){ kc_t*c=v; c->k->triad(c->a,c->b,c->c,c->n,0.5f); }
static void r_dot(void*v){ kc_t*c=v; SINK+=c->k->dot(c->a,c->b,c->n); }
static void r_ntwrite(void*v){ kc_t*c=v; c->k->ntwrite(c->a,c->n,1.5f); }
static void r_ntcopy(void*v){ kc_t*c=v; c->k->ntcopy(c->a,c->b,c->n); }
static void r_gather(void*v){ kc_t*c=v; SINK+=c->k->gather(c->a,c->idx,c->m); }
static void r_stride(void*v){ kc_t*c=v; SINK+=c->k->stride(c->a,c->n*4,c->p1); }
static void r_pfread(void*v){ kc_t*c=v; SINK+=c->k->pfread(c->a,c->n,c->p1,c->hint); }
static void r_blockpf(void*v){ kc_t*c=v; SINK+=c->k->blockpf(c->a,c->idx,c->m,c->p1,c->hint); }
static void r_chunk(void*v){ kc_t*c=v; SINK+=c->k->chunkread(c->a,c->m,c->p1,c->p2); }
static void r_memcpy(void*v){ kc_t*c=v; memcpy(c->a,c->b,c->n*4); }
static void r_memset(void*v){ kc_t*c=v; memset(c->a,1,c->n*4); }
static void r_movsb(void*v){ kc_t*c=v; void*d=c->a; const void*s=c->b; size_t n=c->n*4; __asm__ volatile("rep movsb":"+D"(d),"+S"(s),"+c"(n)::"memory"); }
static void r_stosb(void*v){ kc_t*c=v; void*d=c->a; size_t n=c->n*4; __asm__ volatile("rep stosb":"+D"(d),"+c"(n):"a"(1):"memory"); }

#define MAXB (1ul<<30)
static float *A,*B,*C; static int *IDX;
#define OFF_B 272   /* floats: 1088 B, breaks 4 KiB aliasing between arrays */
#define OFF_C 544
static void bufs(void){ if(A) return; size_t extra=1<<20;
  A=alloc_mem(MAXB+extra,1); B=(float*)alloc_mem(MAXB+extra,1)+OFF_B; C=(float*)alloc_mem(MAXB+extra,1)+OFF_C;
  IDX=malloc(sizeof(int)*(8u<<20)); }
static size_t round64(size_t n){ return n&~(size_t)127; } /* kernels step up to 128 floats */
static const size_t TIERS[]={16<<10,32<<10,64<<10,128<<10,256<<10,512<<10,1<<20,1536<<10,2<<20,3<<20,4<<20,8<<20,16<<20,
  32<<20,64<<20,128<<20,192ul<<20,256ul<<20,384ul<<20,512ul<<20,1ul<<30};
#define NT (sizeof TIERS/sizeof TIERS[0])
static char *hsz(size_t b, char *buf){ if(b>=1ul<<30) sprintf(buf,"%zuG",b>>30); else if(b>=1<<20) sprintf(buf,"%gM",b/1048576.0); else sprintf(buf,"%zuK",b>>10); return buf; }

/* ---------- groups ---------- */
static double chain_ghz(long iters){ /* 8 dependent 1-cycle adds per iteration */
  uint64_t x=0; double a=now_ns();
  __asm__ volatile("1:\n\tadd $1,%0\n\tadd $1,%0\n\tadd $1,%0\n\tadd $1,%0\n\tadd $1,%0\n\tadd $1,%0\n\tadd $1,%0\n\tadd $1,%0\n\tdec %1\n\tjnz 1b":"+r"(x),"+r"(iters)::"cc");
  double t=now_ns()-a; SINK+=(double)x; return 0; (void)t; }
/* dependent imul chain: 3-cycle latency per imul on Intel P-cores (adds of an immediate can be folded at rename) */
static double ghz_now(void){ long it=1000000; uint64_t x=3; long i=it; double a=now_ns();
  __asm__ volatile("1:\n\timul %0,%0\n\timul %0,%0\n\timul %0,%0\n\timul %0,%0\n\tdec %1\n\tjnz 1b":"+r"(x),"+r"(i)::"cc");
  double t=now_ns()-a; SINK+=(double)x; return 12.0*it/t; }

static void g_survey(void){
  group_begin("survey");
  unsigned a,b,c,d; char brand[49]={0};
  for(unsigned i=0;i<3;i++){ __cpuid(0x80000002+i,a,b,c,d); memcpy(brand+16*i,&a,4); memcpy(brand+16*i+4,&b,4); memcpy(brand+16*i+8,&c,4); memcpy(brand+16*i+12,&d,4); }
  __cpuid(1,a,b,c,d); unsigned fam=((a>>8)&15)+((a>>20)&255), model=((a>>4)&15)|(((a>>16)&15)<<4), step=a&15;
  printf("# cpu brand=\"%s\" family=%u model=%u stepping=%u\n",brand,fam,model,step);
  uint64_t x=xcr0(); printf("# xcr0=0x%llx sse=%d avx(ymm)=%d opmask+zmm=%d amx_tilecfg+data=%d\n",(unsigned long long)x,(int)((x>>1)&1),(int)((x>>2)&1),(int)((x>>5)&7)==7,(int)((x>>17)&3)==3);
  __cpuid_count(7,0,a,b,c,d);
  printf("# leaf7 ebx avx2=%d avx512f=%d dq=%d ifma=%d cd=%d bw=%d vl=%d | ecx vbmi=%d vbmi2=%d vnni=%d bitalg=%d vpopcntdq=%d | edx fp16=%d amx_bf16=%d amx_tile=%d amx_int8=%d\n",
    (b>>5)&1,(b>>16)&1,(b>>17)&1,(b>>21)&1,(b>>28)&1,(b>>30)&1,(b>>31)&1,(c>>1)&1,(c>>6)&1,(c>>11)&1,(c>>12)&1,(c>>14)&1,(d>>23)&1,(d>>22)&1,(d>>24)&1,(d>>25)&1);
  for(int i=0;i<NISA;i++) printf("# isa %s usable=%d\n",ALL[i]->name,isa_ok(ALL[i]));
  printf("# amx_permission=%s\n",amx_init()==0?"granted":"refused");
  pin(0); for(int i=0;i<3;i++){ double g=ghz_now(); printf("# chain_ghz_core0=%.3f\n",g); row("chain_clock","scalar",1,0,"idle","GHz",g,g,g); }
  uint64_t t0=__rdtsc(); double n0=now_ns(); usleep(200000); double tsc=(__rdtsc()-t0)/(now_ns()-n0); printf("# tsc_ghz=%.4f\n",tsc);
  group_end();
}

static void g_tiers(void){
  bufs(); pin(0); group_begin("tiers");

  struct { const char *nm; runfn f; int narr; double bpe; } K[]={
    {"read",r_read,1,4},{"write",r_write,1,4},{"copy",r_copy,2,8},{"triad",r_triad,3,12},{"dot",r_dot,2,8},
    {"ntwrite",r_ntwrite,1,4},{"ntcopy",r_ntcopy,2,8},{"gather",r_gather,1,4}};
  for(size_t t=0;t<NT;t++){ size_t ws=TIERS[t]; if(QUICK && (t%4)) continue; char hb[32]; hsz(ws,hb);
    for(int ki=0;ki<8;ki++){
      size_t n=round64(ws/(4*K[ki].narr)); if(n<64) continue;
      size_t gm=ws/32; if(gm<4096) gm=4096; if(gm>(8u<<20)) gm=8u<<20; gm&=~(size_t)63; /* distinct random lines exceed the tier */
      if(ki==7){ for(size_t i=0;i<gm;i++) IDX[i]=(int)(rng()%n); }
      for(int ii=0;ii<NISA;ii++){ const kern_t *k=ALL[ii]; if(!isa_ok(k)) continue;
        kc_t c={k,A,B,C,n,gm,0,0,IDX,0};
        if(ki==1||ki==5){ c.a=A; }
        st3 s=measure(K[ki].f,&c);
        if(ki==7){ row(K[ki].nm,k->name,1,ws,hb,"Gelem/s",gm/s.med,gm/s.hi,gm/s.lo); }
        else row_bw(K[ki].nm,k->name,1,ws,hb,K[ki].bpe*n,s);
      }
      if(ki==2){ kc_t c={NULL,A,B,C,n}; row_bw("copy","libc_memcpy",1,ws,hb,8.0*n,measure(r_memcpy,&c)); row_bw("copy","rep_movsb",1,ws,hb,8.0*n,measure(r_movsb,&c)); }
      if(ki==1){ kc_t c={NULL,A,B,C,n}; row_bw("write","libc_memset",1,ws,hb,4.0*n,measure(r_memset,&c)); row_bw("write","rep_stosb",1,ws,hb,4.0*n,measure(r_stosb,&c)); }
    }
  }
  /* strided line touches */
  size_t ssz[]={32<<10,1<<20,64<<20,1ul<<30}; size_t str[]={64,128,256,512,1024,4096};
  for(int si=0;si<4;si++) for(int sj=0;sj<6;sj++){ size_t ws=ssz[si]; char hb[32],pb[64]; hsz(ws,hb); snprintf(pb,64,"%s_stride%zu",hb,str[sj]);
    for(int ii=0;ii<NISA;ii++){ const kern_t *k=ALL[ii]; if(!isa_ok(k)) continue;
      kc_t c={k,A,B,C,ws/4,0,str[sj]}; st3 s=measure(r_stride,&c); double lines=(double)(ws/str[sj]);
      row("stride_lines",k->name,1,ws,pb,"GB/s(lines*64)",lines*64/s.med,lines*64/s.hi,lines*64/s.lo); } }
  group_end();
}

static void g_mt(void){
  bufs(); group_begin("mt"); pin(0);
  size_t per[]={32<<10,1<<20,8<<20,64<<20,256ul<<20};
  struct { const char *nm; runfn f; int narr; double bpe; } K[]={{"read",r_read,1,4},{"write",r_write,1,4},{"ntwrite",r_ntwrite,1,4},{"copy",r_copy,2,8},{"triad",r_triad,3,12}};
  const kern_t *ks[]={&KERN_avx512z,&KERN_avx512y,&KERN_avx2,&KERN_sse42,&KERN_scalar};
  int thr[]={1,2,4}; long ncpu=sysconf(_SC_NPROCESSORS_ONLN);
  for(int ti=0;ti<3;ti++){ int n=thr[ti]; if(n>ncpu) continue; pool_start(n);
    for(int pi=0;pi<5;pi++) for(int ki=0;ki<5;ki++) for(int ii=0;ii<5;ii++){ const kern_t *k=ks[ii]; if(!isa_ok(k)) continue;
      size_t ws=per[pi]; size_t ne=round64(ws/(4*K[ki].narr)); static kc_t c[8];
      for(int t=0;t<n;t++){ size_t o=(size_t)t*(per[pi]/4); c[t]=(kc_t){k,A+o,B+o,C+o,ne}; P.ctx[t]=&c[t]; }
      st3 s=measure_mt(K[ki].f); char hb[32],pb[48]; snprintf(pb,48,"%s_per_thread",hsz(ws,hb));
      row_bw(K[ki].nm,k->name,n,ws*n,pb,K[ki].bpe*ne*n,s); }
    pool_stop(); }
  group_end();
}

static void make_chase(uint64_t *buf, size_t nlines){ /* Sattolo cycle over lines; 8 words per line */
  size_t *perm=malloc(nlines*sizeof(size_t)); for(size_t i=0;i<nlines;i++) perm[i]=i;
  for(size_t i=nlines-1;i>0;i--){ size_t j=rng()%i; size_t t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
  for(size_t i=0;i<nlines;i++) buf[perm[i]*8]=perm[(i+1)%nlines]*8;  /* perm as a cycle order */
  free(perm);
}
typedef struct { uint64_t *b; size_t steps; int k; size_t start[32]; } ch_t;
static void r_chase(void*v){ ch_t*c=v; uint64_t p=c->start[0]; const uint64_t *b=c->b; for(size_t i=0;i<c->steps;i++) p=b[p]; c->start[0]=p; } /* the walk continues across calls, so it covers the whole cycle */
static void r_chase_k(void*v){ ch_t*c=v; uint64_t p[32]; int k=c->k; for(int j=0;j<k;j++) p[j]=c->start[j]; const uint64_t *b=c->b;
  for(size_t i=0;i<c->steps;i++){ for(int j=0;j<k;j++) p[j]=b[p[j]]; } for(int j=0;j<k;j++) c->start[j]=p[j]; }
static void g_lat(void){
  group_begin("lat"); pin(0);
  const size_t sz[]={8<<10,16<<10,32<<10,48<<10,64<<10,128<<10,256<<10,512<<10,1<<20,1536<<10,2<<20,3<<20,4<<20,8<<20,16<<20,32<<20,64<<20,128<<20,256ul<<20,512ul<<20,1ul<<30};
  for(int thp=1;thp>=0;thp--){ uint64_t *buf=alloc_mem(1ul<<30,thp);
    for(size_t i=0;i<sizeof sz/sizeof sz[0];i++){ if(QUICK&&(i%3)) continue; size_t nl=sz[i]/64; make_chase(buf,nl);
      ch_t c={buf,200000,1,{0}}; st3 s=measure(r_chase,&c); char hb[32];
      row("chase",thp?"thp":"4k_pages",1,sz[i],hsz(sz[i],hb),"ns/load",s.med/c.steps,s.lo/c.steps,s.hi/c.steps); }
    /* memory-level parallelism at 1 GiB and 64 MiB */
    size_t mz[]={64<<20,1ul<<30};
    for(int mi=0;mi<2;mi++){ size_t nl=mz[mi]/64; make_chase(buf,nl);
      /* starts spaced along the cycle */
      uint64_t p=0; size_t gap=nl/32; size_t starts[32]; for(int j=0;j<32;j++){ starts[j]=p; for(size_t s=0;s<gap;s++) p=buf[p]; }
      int ks[]={1,2,4,8,12,16,24,32};
      for(int kj=0;kj<8;kj++){ ch_t c={buf,50000,ks[kj],{0}}; for(int j=0;j<ks[kj];j++) c.start[j]=starts[j];
        st3 s=measure(r_chase_k,&c); char hb[32],pb[48]; snprintf(pb,48,"%s_chains%d",hsz(mz[mi],hb),ks[kj]);
        double loads=(double)c.steps*ks[kj];
        row("chase_mlp",thp?"thp":"4k_pages",1,mz[mi],pb,"ns/load(effective)",s.med/loads,s.lo/loads,s.hi/loads); } }
    munmap(buf,1ul<<30); }
  group_end();
}

static void g_pf(void){
  bufs(); group_begin("pf"); pin(0);
  size_t wss[]={64<<20,512ul<<20}; size_t dist[]={0,64,128,256,512,1024,2048,4096,8192,16384};
  const kern_t *ks[]={&KERN_avx512z,&KERN_avx2,&KERN_sse42,&KERN_scalar};
  for(int wi=0;wi<2;wi++) for(int h=0;h<2;h++) for(int di=0;di<10;di++){ if(h&&!di) continue;
    for(int ii=0;ii<4;ii++){ const kern_t*k=ks[ii]; if(!isa_ok(k)) continue; size_t n=wss[wi]/4;
      kc_t c={k,A,B,C,n,0,dist[di]/4,0,NULL,h}; st3 s=measure(r_pfread,&c); char hb[32],pb[64];
      snprintf(pb,64,"%s_%s_dist%zu",hsz(wss[wi],hb),h?"nta":"t0",dist[di]); row_bw("pfread",k->name,1,wss[wi],pb,4.0*n,s); } }
  size_t bsz[]={1024,4096,16384,65536};
  for(int wi=0;wi<2;wi++) for(int bi=0;bi<4;bi++){ size_t bf=bsz[bi]/4, nb=wss[wi]/bsz[bi]; int *blk=malloc(sizeof(int)*nb);
    for(size_t i=0;i<nb;i++) blk[i]=(int)i; for(size_t i=nb-1;i>0;i--){ size_t j=rng()%(i+1); int t=blk[i]; blk[i]=blk[j]; blk[j]=t; }
    for(int pf=0;pf<2;pf++) for(int ii=0;ii<4;ii++){ const kern_t*k=ks[ii]; if(!isa_ok(k)) continue;
      kc_t c={k,A,B,C,0,nb,bf,0,blk,pf}; st3 s=measure(r_blockpf,&c); char hb[32],pb[64];
      snprintf(pb,64,"%s_block%zu_%s",hsz(wss[wi],hb),bsz[bi],pf?"swpf":"nopf"); row_bw("blockrand",k->name,1,wss[wi],pb,(double)wss[wi],s); }
    free(blk); }
  group_end();
}

/* KV-cache access patterns. H heads; one head's slice of each token is `chunk` bytes;
   token-major/tile-interleaved layout puts the next chunk of the same head H*chunk bytes later. */
typedef struct { const kern_t *k; float *base; size_t rowf, ntok; int nt, readback; size_t cap; size_t pos; } ap_t;
static void r_append(void*v){ ap_t*c=v; /* append ntok rows at the end, wrapping in cap */
  for(size_t t=0;t<c->ntok;t++){ float *p=c->base+c->pos; if(c->nt) c->k->ntwrite(p,c->rowf,1.0f); else c->k->write(p,c->rowf,1.0f);
    if(c->readback) SINK+=c->k->read(p,c->rowf); c->pos+=c->rowf; if(c->pos+c->rowf>c->cap) c->pos=0; } }
static void g_kv(void){
  bufs(); group_begin("kv"); pin(0);
  const int H=8; size_t wss[]={1<<20,16<<20,128<<20,512ul<<20}; size_t chunks[]={64,128,256,1024,4096,16384};
  const kern_t *ks[]={&KERN_avx512z,&KERN_avx512y,&KERN_avx2,&KERN_sse42,&KERN_scalar};
  for(int wi=0;wi<4;wi++){ size_t ws=wss[wi]; char hb[32]; hsz(ws,hb);
    for(int ii=0;ii<5;ii++){ const kern_t*k=ks[ii]; if(!isa_ok(k)) continue;
      /* head-major: one head = one contiguous ws/H region */
      { kc_t c={k,A,B,C,ws/(4*H)}; st3 s=measure(r_read,&c); char pb[64]; snprintf(pb,64,"%s_H%d_headmajor",hb,H);
        row_bw("kv_head_read",k->name,1,ws,pb,(double)ws/H,s); }
      for(int ci=0;ci<6;ci++){ size_t ch=chunks[ci]; size_t nch=ws/(ch*H);
        kc_t c={k,A,B,C,0,nch,ch/4,H*ch/4}; st3 s=measure(r_chunk,&c); char pb[64]; snprintf(pb,64,"%s_H%d_chunk%zu",hb,H,ch);
        row_bw("kv_head_read",k->name,1,ws,pb,(double)nch*ch,s); }
      /* all heads, one pass (decode reading every head) */
      { kc_t c={k,A,B,C,ws/4}; st3 s=measure(r_read,&c); char pb[64]; snprintf(pb,64,"%s_allheads",hb); row_bw("kv_all_read",k->name,1,ws,pb,(double)ws,s); }
    } }
  /* append-at-end: one token row of H heads x D values */
  size_t rows[]={256,512,1024,2048,4096};
  for(int ri=0;ri<5;ri++) for(int nt=0;nt<2;nt++) for(int rb=0;rb<2;rb++) for(int ii=0;ii<5;ii++){ const kern_t*k=ks[ii]; if(!isa_ok(k)) continue;
    ap_t c={k,A,rows[ri]/4,1024,nt,rb,(512ul<<20)/4,0}; st3 s=measure(r_append,&c); char pb[64];
    snprintf(pb,64,"row%zu_%s%s",rows[ri],nt?"ntstore":"store",rb?"_readback":"");
    row("kv_append",k->name,1,512ul<<20,pb,"ns/token",s.med/1024,s.lo/1024,s.hi/1024); }
  group_end();
}

typedef struct { const char *base; size_t nt, step, stride; const void *bres; int mode; } amx_t;
static void r_amx(void*v){ amx_t*c=v; if(c->mode==0) amx_loads(c->base,c->nt,c->step,c->stride); else if(c->mode==3) amx_loads_pf(c->base,c->nt,c->step,c->stride,4); else amx_load_mul(c->base,c->nt,c->step,c->stride,c->bres,c->mode==2); }
static void g_amx(void){
  bufs(); group_begin("amx"); pin(0);
  if(amx_init()){ printf("# amx unavailable\n"); group_end(); return; }
  /* layouts for one head, D=32 BF16 (64 B per token): packed tile = 16 tokens contiguous (stride 64);
     token-major = row stride H*64 B. step = bytes between successive tiles of that head. */
  size_t wss[]={32<<10,1<<20,16<<20,128<<20,512ul<<20}; int Hs[]={1,8,16,32};
  for(int wi=0;wi<5;wi++) for(int hi=0;hi<4;hi++) for(int lay=0;lay<2;lay++){ int H=Hs[hi]; if(H==1&&lay) continue;
    size_t ws=wss[wi]; size_t stride, step, nt;
    if(lay==0){ stride=64; step=(size_t)1024*H; nt=ws/(1024*(size_t)H); } /* packed blocks, heads interleaved per block */
    else { stride=(size_t)64*H; step=(size_t)16*64*H; nt=ws/(1024*(size_t)H); } /* token-major rows */
    if(nt<4) continue; nt&=~(size_t)3;
    char hb[32],pb[80]; snprintf(pb,80,"%s_H%d_%s",hsz(ws,hb),H,lay?"tokenmajor":"packed16x64");
    for(int mode=0;mode<4;mode++){ amx_t c={(const char*)A,nt,step,stride,B,mode}; st3 s=measure(r_amx,&c);
      const char *kn=mode==0?"tileload":mode==1?"tdpbf16_noload":mode==2?"tileload+tdpbf16":"tileload_swpf4";
      row_bw(kn,"amx",1,ws,pb,(double)nt*1024,s); } }
  group_end();
}

typedef struct { const kern_t *k; size_t it; } fp_t;
static void r_fma(void*v){ fp_t*c=v; SINK+=c->k->fmapeak(c->it); }
__attribute__((target("avx512f,avx512vl"),noinline)) static uint64_t clock_loop(int mode,long it,uint64_t x){
        if(mode==0) __asm__ volatile("1:\n\timul %0,%0\n\timul %0,%0\n\timul %0,%0\n\timul %0,%0\n\tdec %1\n\tjnz 1b":"+r"(x),"+r"(it)::"cc");
        else if(mode==1) __asm__ volatile("vxorps %%ymm8,%%ymm8,%%ymm8\n1:\n\timul %0,%0\n\t"
          "vfmadd231ps %%ymm8,%%ymm8,%%ymm0\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm1\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm2\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm3\n\t"
          "imul %0,%0\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm4\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm5\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm6\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm7\n\t"
          "imul %0,%0\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm0\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm1\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm2\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm3\n\t"
          "imul %0,%0\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm4\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm5\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm6\n\tvfmadd231ps %%ymm8,%%ymm8,%%ymm7\n\t"
          "dec %1\n\tjnz 1b\n\tvzeroupper":"+r"(x),"+r"(it)::"cc","xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8");
        else if(mode==2) __asm__ volatile("vxorps %%xmm24,%%xmm24,%%xmm24\n1:\n\timul %0,%0\n\t"
          "vfmadd231ps %%ymm24,%%ymm24,%%ymm16\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm17\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm18\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm19\n\t"
          "imul %0,%0\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm20\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm21\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm22\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm23\n\t"
          "imul %0,%0\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm16\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm17\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm18\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm19\n\t"
          "imul %0,%0\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm20\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm21\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm22\n\tvfmadd231ps %%ymm24,%%ymm24,%%ymm23\n\t"
          "dec %1\n\tjnz 1b\n\tvzeroupper":"+r"(x),"+r"(it)::"cc","xmm16","xmm17","xmm18","xmm19","xmm20","xmm21","xmm22","xmm23","xmm24");
        else __asm__ volatile("vxorps %%xmm8,%%xmm8,%%xmm8\n1:\n\timul %0,%0\n\t"
          "vfmadd231ps %%zmm8,%%zmm8,%%zmm0\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm1\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm2\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm3\n\t"
          "imul %0,%0\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm4\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm5\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm6\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm7\n\t"
          "imul %0,%0\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm0\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm1\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm2\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm3\n\t"
          "imul %0,%0\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm4\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm5\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm6\n\tvfmadd231ps %%zmm8,%%zmm8,%%zmm7\n\t"
          "dec %1\n\tjnz 1b\n\tvzeroupper":"+r"(x),"+r"(it)::"cc","xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8");
  return x; }
static volatile int SPIN_STOP; static const kern_t *SPIN_K;
static void *spinner(void *v){ pin((int)(intptr_t)v); while(!SPIN_STOP) SINK+=SPIN_K->fmapeak(10000); return NULL; }
static void g_freq(void){
  group_begin("freq"); pin(0); long ncpu=sysconf(_SC_NPROCESSORS_ONLN);
  for(int rep=0;rep<3;rep++){
    usleep(100000); double g=ghz_now(); row("clock_after","idle",1,0,"sleep100ms","GHz",g,g,g);
    for(int ii=NISA-1;ii>=0;ii--){ const kern_t*k=ALL[ii]; if(!isa_ok(k)) continue;
      double a=now_ns(); while(now_ns()-a<200e6) SINK+=k->fmapeak(20000); double g2=ghz_now();
      row("clock_after",k->name,1,0,"after200ms_fma_1core","GHz",g2,g2,g2); } }
  /* neighbours running each ISA's FMA loop, core 0 measures */
  for(int ii=NISA-1;ii>=0;ii--){ const kern_t*k=ALL[ii]; if(!isa_ok(k)||ncpu<2) continue; SPIN_K=k; SPIN_STOP=0; pthread_t t[8];
    for(long c=1;c<ncpu;c++) pthread_create(&t[c],NULL,spinner,(void*)(intptr_t)c); usleep(100000);
    double gs[3]; for(int r=0;r<3;r++) gs[r]=ghz_now(); qsort(gs,3,sizeof(double),cmpd);
    row("clock_neighbours",k->name,(int)ncpu,0,"others_fma","GHz",gs[1],gs[0],gs[2]);
    fp_t f={k,20000}; st3 s=measure(r_fma,&f); double fl=20000.0*k->nacc*k->w*2; double gg=ghz_now();
    row("fma_with_neighbours",k->name,(int)ncpu,0,"core0","GFLOP/s",fl/s.med,fl/s.hi,fl/s.lo);
    row("fma_with_neighbours",k->name,(int)ncpu,0,"core0_flop_per_cycle","FLOP/cyc",fl/s.med/gg,fl/s.hi/gg,fl/s.lo/gg);
    SPIN_STOP=1; for(long c=1;c<ncpu;c++) pthread_join(t[c],NULL); }
  /* warm-up after idle: per-chunk FMA time over ~0.6 ms; median of windows relative to the final window */
  for(int ii=0;ii<NISA;ii++){ const kern_t*k=ALL[ii]; if(!isa_ok(k)) continue;
    for(int rep=0;rep<3;rep++){ usleep(20000); static double t[2000]; for(int j=0;j<2000;j++){ uint64_t a=__rdtsc(); SINK+=k->fmapeak(200); t[j]=(double)(__rdtsc()-a); }
      double cum=0; double us_at[2000]; for(int j=0;j<2000;j++){ cum+=t[j]; us_at[j]=cum/2100.0; }
      int lo[]={0,10,100,1000,1500}, hi[]={10,100,1000,1500,2000}; double med[5];
      for(int w=0;w<5;w++){ int n=hi[w]-lo[w]; double tmp[1000]; for(int j=0;j<n;j++) tmp[j]=t[lo[w]+j]; qsort(tmp,n,sizeof(double),cmpd); med[w]=tmp[n/2]; }
      for(int w=0;w<4;w++){ char pb[64]; snprintf(pb,64,"rep%d_chunks%d-%d_until%.0fus",rep,lo[w],hi[w],us_at[hi[w]-1]);
        row("warmup_chunk_time_vs_final",k->name,1,0,pb,"ratio",med[w]/med[4],med[w]/med[4],med[w]/med[4]); } } }
  /* clock measured during vector work: 4 dependent imuls (12 cycles) per iteration beside 16 independent FMAs */
  for(int mode=0;mode<4;mode++){ const char *nm[]={"none","ymm_fma(vex)","ymm16_fma(evex)","zmm_fma"};
    if(mode>=2&&!isa_ok(&KERN_avx512z)) continue;
    for(int nb=0;nb<2;nb++){ if(nb&&ncpu<2) continue; pthread_t t[8];
      if(nb){ SPIN_K=mode==3?&KERN_avx512z:mode==2?&KERN_avx512y:mode==1?&KERN_avx2:&KERN_scalar; SPIN_STOP=0; for(long c=1;c<ncpu;c++) pthread_create(&t[c],NULL,spinner,(void*)(intptr_t)c); usleep(50000); }
      double gs[5]; for(int r=0;r<5;r++){ long it=2000000; uint64_t x=3; double a=now_ns();
        x=clock_loop(mode,it,x);
        gs[r]=12.0*2000000/(now_ns()-a); SINK+=(double)x; }
      qsort(gs,5,sizeof(double),cmpd);
      row("clock_during",nm[mode],nb?(int)ncpu:1,0,nb?"neighbours_same_isa_fma":"alone","GHz",gs[2],gs[0],gs[4]);
      if(nb){ SPIN_STOP=1; for(long c=1;c<ncpu;c++) pthread_join(t[c],NULL); } } }
  group_end();
}

typedef struct { const kern_t *k; float *a,*b,*c; int K; } gm_t;
static void r_gemm(void*v){ gm_t*g=v; g->k->gemm(g->a,g->b,g->c,g->K); }
typedef struct { const kern_t *k; const float *a; int masked; } ts_t;
static void r_tail(void*v){ ts_t*t=v; double s=0; for(size_t n=1;n<=64;n++) s+=t->masked?t->k->tailsum(t->a,n):t->k->tailsum_rem(t->a,n); SINK+=s; }
static void g_compute(void){
  bufs(); group_begin("compute"); pin(0); long ncpu=sysconf(_SC_NPROCESSORS_ONLN);
  for(int ii=0;ii<NISA;ii++){ const kern_t*k=ALL[ii]; if(!isa_ok(k)) continue;
    fp_t f={k,20000}; st3 s=measure(r_fma,&f); double fl=20000.0*k->nacc*k->w*2;
    row("fma_peak",k->name,1,0,"regs_only","GFLOP/s",fl/s.med,fl/s.hi,fl/s.lo);
    if(ncpu>1){ static fp_t ff[8]; pool_start((int)ncpu); for(int t=0;t<ncpu;t++){ ff[t]=f; P.ctx[t]=&ff[t]; }
      st3 m=measure_mt(r_fma); row("fma_peak",k->name,(int)ncpu,0,"regs_only","GFLOP/s",fl*ncpu/m.med,fl*ncpu/m.hi,fl*ncpu/m.lo); pool_stop(); }
    int Ks[]={128,1024,8192};
    for(int kj=0;kj<3;kj++){ int Kd=Ks[kj]; gm_t g={k,A,B,C,Kd}; st3 t=measure(r_gemm,&g); double gf=2.0*k->mr*k->nr*Kd;
      char pb[64]; snprintf(pb,64,"tile%dx%d_K%d_Bbytes%d",k->mr,k->nr,Kd,Kd*k->nr*4);
      row("gemm_microtile",k->name,1,(size_t)Kd*(k->mr+k->nr)*4,pb,"GFLOP/s",gf/t.med,gf/t.hi,gf/t.lo); }
    for(int m=0;m<2;m++){ ts_t t={k,A,m}; st3 s2=measure(r_tail,&t);
      row("tail_sum_n1to64",k->name,1,0,m?"isa_tail(mask)":"scalar_remainder","ns/call",s2.med/64,s2.lo/64,s2.hi/64); } }
  group_end();
}

/* dispatch overhead on small calls */
static double (*volatile G_READ)(const float*,size_t);
typedef struct { const float *a; size_t n; } dp_t;
__attribute__((noinline)) static double sel_cpuid(const float *a,size_t n){ unsigned x,b,c,d; __cpuid_count(7,0,x,b,c,d); return ((b>>16)&1)?read_avx512z(a,n):read_avx2(a,n); }
__attribute__((noinline)) static double sel_builtin(const float *a,size_t n){ return __builtin_cpu_supports("avx512f")?read_avx512z(a,n):read_avx2(a,n); }
__attribute__((target_clones("arch=x86-64-v4","arch=x86-64-v3","default"),noinline,optimize("O3")))
void tc_scale(float *restrict d,const float *restrict s,size_t n){ for(size_t i=0;i<n;i++) d[i]=s[i]*2.0f; }
__attribute__((target("arch=x86-64-v4"),noinline,optimize("O3")))
void dir_scale(float *restrict d,const float *restrict s,size_t n){ for(size_t i=0;i<n;i++) d[i]=s[i]*2.0f; }
static void r_direct(void*v){ dp_t*p=v; double s=0; for(int i=0;i<256;i++) s+=read_avx512z(p->a,p->n); SINK+=s; }
static void r_fptr(void*v){ dp_t*p=v; double s=0; for(int i=0;i<256;i++) s+=G_READ(p->a,p->n); SINK+=s; }
static void r_builtin(void*v){ dp_t*p=v; double s=0; for(int i=0;i<256;i++) s+=sel_builtin(p->a,p->n); SINK+=s; }
static void r_cpuid(void*v){ dp_t*p=v; double s=0; for(int i=0;i<256;i++) s+=sel_cpuid(p->a,p->n); SINK+=s; }
static void r_tc(void*v){ dp_t*p=v; for(int i=0;i<256;i++) tc_scale(C,p->a,p->n); }
static void r_dir(void*v){ dp_t*p=v; for(int i=0;i<256;i++) dir_scale(C,p->a,p->n); }
static void g_dispatch(void){
  bufs(); group_begin("dispatch"); pin(0);
  G_READ=isa_ok(&KERN_avx512z)?read_avx512z:read_avx2;
  size_t ns[]={64,256,1024,4096,16384};
  for(int i=0;i<5;i++){ dp_t d={A,ns[i]}; char pb[32]; snprintf(pb,32,"n%zu",ns[i]);
    struct { const char *nm; runfn f; } V[]={{"direct_call",r_direct},{"fnptr_set_once",r_fptr},{"builtin_cpu_supports_per_call",r_builtin},{"cpuid_per_call",r_cpuid},
      {"ifunc_target_clones_scale",r_tc},{"direct_target_scale",r_dir}};
    for(int v=0;v<6;v++){ st3 s=measure(V[v].f,&d); row("dispatch",V[v].nm,1,ns[i]*4,pb,"ns/call",s.med/256,s.lo/256,s.hi/256); } }
  group_end();
}

/* block device tier */
static void g_disk(const char *path){
  group_begin("disk"); pin(0); size_t fsz=2ul<<30, bs=1<<20; char *buf; if(posix_memalign((void**)&buf,4096,64<<20)) return; memset(buf,7,64<<20);
  int fd=open(path,O_CREAT|O_RDWR|O_DIRECT|O_TRUNC,0600); if(fd<0){ perror("open"); group_end(); return; }
  double a=now_ns(); for(size_t o=0;o<fsz;o+=bs) if(pwrite(fd,buf,bs,o)!=(ssize_t)bs){ perror("pwrite"); break; } fsync(fd); double t=now_ns()-a;
  row("seq_write_direct","virtio",1,fsz,"bs1M","GB/s",fsz/t,fsz/t,fsz/t);
  size_t bss[]={4096,65536,1<<20,8<<20,64<<20};
  for(int bi=0;bi<5;bi++){ double s[3]; for(int r=0;r<3;r++){ double a2=now_ns(); size_t tot=0; for(size_t o=0;o<fsz;o+=bss[bi]){ ssize_t g=pread(fd,buf,bss[bi],o); if(g<=0) break; tot+=g; if(bss[bi]==4096&&tot>=(256u<<20)) break; } s[r]=tot/(now_ns()-a2); }
    qsort(s,3,sizeof(double),cmpd); char pb[32]; snprintf(pb,32,"bs%zu",bss[bi]); row("seq_read_direct","virtio",1,fsz,pb,"GB/s",s[1],s[0],s[2]); }
  for(int qd=1;qd<=4;qd*=4){ /* random 4 KiB reads, qd threads */
    int iters=4000; double lat[3];
    for(int r=0;r<3;r++){ double a3=now_ns();
      if(qd==1){ for(int i=0;i<iters;i++){ off_t o=(off_t)(rng()%(fsz/4096))*4096; if(pread(fd,buf,4096,o)!=4096) break; } }
      else { pid_t kids[4]; for(int c=0;c<qd;c++){ kids[c]=fork(); if(!kids[c]){ rng_s^=(uint64_t)(c+1)*0x9E3779B97F4A7C15ULL; char *b2; if(posix_memalign((void**)&b2,4096,4096)) _exit(1);
            for(int i=0;i<iters;i++){ off_t o=(off_t)(rng()%(fsz/4096))*4096; if(pread(fd,b2,4096,o)!=4096) break; } _exit(0);} }
        for(int c=0;c<qd;c++){ int st; waitpid(kids[c],&st,0);} }
      lat[r]=(now_ns()-a3)/iters; }
    qsort(lat,3,sizeof(double),cmpd); char pb[32]; snprintf(pb,32,"qd%d",qd);
    row("rand_read_4k_direct","virtio",qd,fsz,pb,"kIOPS",qd*1e6/lat[1],qd*1e6/lat[2],qd*1e6/lat[0]);
    row("rand_read_4k_direct","virtio",qd,fsz,pb,"us/op(per thread)",lat[1]/1e3,lat[0]/1e3,lat[2]/1e3); }
  close(fd); unlink(path); free(buf); group_end();
}

int main(int argc,char**argv){
  setvbuf(stdout,NULL,_IOLBF,0);
  const char *g=argc>1?argv[1]:"all"; if(argc>2&&!strcmp(argv[2],"quick")){ QUICK=1; SAMPLES=3; TARGET_MS=2; }
  printf("group,kernel,isa,threads,ws_bytes,param,unit,median,lo,hi,load1\n");
  int all=!strcmp(g,"all");
  if(all||!strcmp(g,"survey")) g_survey();
  if(all||!strcmp(g,"freq")) g_freq();
  if(all||!strcmp(g,"compute")) g_compute();
  if(all||!strcmp(g,"dispatch")) g_dispatch();
  if(all||!strcmp(g,"tiers")) g_tiers();
  if(all||!strcmp(g,"lat")) g_lat();
  if(all||!strcmp(g,"pf")) g_pf();
  if(all||!strcmp(g,"kv")) g_kv();
  if(all||!strcmp(g,"amx")) g_amx();
  if(all||!strcmp(g,"mt")) g_mt();
  if(!strcmp(g,"disk")) g_disk(argc>3?argv[3]:"hambench-disk.bin");
  (void)chain_ghz;
  return 0;
}
