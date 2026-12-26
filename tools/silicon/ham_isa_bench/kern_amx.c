/* AMX tile loads from KV-style layouts, alone and feeding TDPBF16PS. */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA 18
typedef struct { uint8_t palette, start; uint8_t rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } tilecfg_t;
int amx_init(void){
  if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)) return -1;
  tilecfg_t c; memset(&c,0,sizeof c); c.palette=1;
  for(int i=0;i<8;i++){ c.colsb[i]=64; c.rows[i]=16; }
  _tile_loadconfig(&c); return 0;
}
/* ntiles loads of 16 rows x 64 B; row stride `stride` bytes; tile t starts at base + t*tile_step */
void amx_loads(const void *base, size_t ntiles, size_t tile_step, size_t stride){
  const char *p=(const char*)base;
  size_t t=0;
  for(;t+4<=ntiles;t+=4){
    _tile_loadd(0,p+(t+0)*tile_step,stride); _tile_loadd(1,p+(t+1)*tile_step,stride);
    _tile_loadd(2,p+(t+2)*tile_step,stride); _tile_loadd(3,p+(t+3)*tile_step,stride);
  }
}
/* tile loads feeding TDPBF16PS: A tiles double-buffered in tmm0/tmm1, two resident B tiles (tmm6, tmm7),
   four independent accumulators (tmm2..tmm5) so the multiply chain is not latency-bound.
   do_load=0: multiply only (tiles loaded once) = the compute ceiling. */
void amx_load_mul(const void *base, size_t ntiles, size_t tile_step, size_t stride, const void *bres, int do_load){
  const char *p=(const char*)base;
  _tile_loadd(6,bres,64); _tile_loadd(7,(const char*)bres+1024,64);
  _tile_zero(2); _tile_zero(3); _tile_zero(4); _tile_zero(5);
  _tile_loadd(0,p,stride); _tile_loadd(1,p+tile_step,stride);
  if(do_load){
    for(size_t t=0;t+2<=ntiles;t+=2){
      _tile_loadd(0,p+t*tile_step,stride);
      _tile_dpbf16ps(2,0,6); _tile_dpbf16ps(3,0,7);
      _tile_loadd(1,p+(t+1)*tile_step,stride);
      _tile_dpbf16ps(4,1,6); _tile_dpbf16ps(5,1,7);
    }
  } else {
    for(size_t t=0;t+2<=ntiles;t+=2){ _tile_dpbf16ps(2,0,6); _tile_dpbf16ps(3,0,7); _tile_dpbf16ps(4,1,6); _tile_dpbf16ps(5,1,7); }
  }
  float out[256]; _tile_stored(2,out,64); _tile_stored(3,out,64); _tile_stored(4,out,64); _tile_stored(5,out,64);
  __asm__ volatile(""::"r"(out):"memory");
}
/* tile loads with a software prefetch of the 16 rows of the tile `ahead` tiles later */
void amx_loads_pf(const void *base, size_t ntiles, size_t tile_step, size_t stride, size_t ahead){
  const char *p=(const char*)base;
  for(size_t t=0;t+4<=ntiles;t+=4){
    for(int u=0;u<4;u++){ size_t q=t+u+ahead; if(q<ntiles){ const char *r=p+q*tile_step;
      for(int row=0;row<16;row++) _mm_prefetch(r+row*stride,_MM_HINT_T0); } }
    _tile_loadd(0,p+(t+0)*tile_step,stride); _tile_loadd(1,p+(t+1)*tile_step,stride);
    _tile_loadd(2,p+(t+2)*tile_step,stride); _tile_loadd(3,p+(t+3)*tile_step,stride);
  }
}
void amx_release(void){ _tile_release(); }
