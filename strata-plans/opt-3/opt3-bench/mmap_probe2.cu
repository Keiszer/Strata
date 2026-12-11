#include <cuda_runtime.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <random>
__global__ void k(const uint16_t* t, const uint32_t* rows, float* o){
  int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32; int lane=threadIdx.x%32; if(warp>=16) return;
  const uint16_t* s=t+(size_t)rows[warp]*160; float* d=o+warp*160;
  for(int kk=0;kk<5;++kk){int j=lane+kk*32; uint32_t b=((uint32_t)s[j])<<16; d[j]=__uint_as_float(b);}
}
static long rss_kb(){ FILE* f=fopen("/proc/self/status","r"); char l[256]; long v=-1; while(fgets(l,sizeof l,f)) if(sscanf(l,"VmRSS: %ld",&v)==1) break; fclose(f); return v; }
int main(int argc,char**argv){
 cudaSetDevice(0); const char* p=argv[1];
 size_t len=2ull<<30; // 2 GiB window at table base
 int fd=open(p,O_RDONLY); void* m=mmap(nullptr,len,PROT_READ,MAP_PRIVATE,fd,0);
 printf("mmap %p rss_before_kb=%ld\n",m,rss_kb()); fflush(stdout);
 auto t0=std::chrono::steady_clock::now();
 cudaError_t e=cudaHostRegister(m,len,cudaHostRegisterReadOnly);
 double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
 printf("register err=%d %s time_ms=%.1f rss_after_kb=%ld\n",(int)e,cudaGetErrorString(e),ms,rss_kb()); fflush(stdout);
 if(e==cudaSuccess){
   uint32_t* dr=nullptr; float* d=nullptr; cudaMalloc(&dr,1<<16); cudaMalloc(&d,16*160*4);
   std::mt19937_64 rng(5); uint32_t rows[16]; uint32_t maxrow=(uint32_t)(len/320);
   for(auto&r:rows) r=(uint32_t)(rng()%maxrow);
   cudaMemcpy(dr,rows,sizeof rows,cudaMemcpyHostToDevice);
   // warm first touch (register may be lazy)
   k<<<1,512>>>((const uint16_t*)m,dr,d); printf("first kernel err=%d rss_kb=%ld\n",(int)cudaDeviceSynchronize(),rss_kb()); fflush(stdout);
   cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
   cudaEventRecord(a); const int N=200; for(int i=0;i<N;++i) k<<<1,512>>>((const uint16_t*)m,dr,d); cudaEventRecord(b); cudaDeviceSynchronize();
   float em=0; cudaEventElapsedTime(&em,a,b); printf("mmap-reg 16-row launches: %.3f us/launch over %d\n",em*1000.0/N,N);
   printf("rss_end_kb=%ld\n",rss_kb());
   cudaHostUnregister(m);
 }
 return 0;
}
