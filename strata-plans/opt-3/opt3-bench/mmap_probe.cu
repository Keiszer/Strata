#include <cuda_runtime.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
__global__ void k(const uint16_t* t, float* o){ int lane=threadIdx.x%32; uint32_t bits=((uint32_t)t[lane])<<16; o[lane]=__uint_as_float(bits); }
int main(int argc,char**argv){
 cudaSetDevice(0);
 const char* p=argv[1]; uint64_t base=strtoull(argv[2],0,10);
 int fd=open(p,O_RDONLY); if(fd<0){perror("open");return 1;}
 size_t len=16ull<<20;
 void* m=mmap(nullptr,len,PROT_READ,MAP_PRIVATE,fd,(off_t)(base/4096*4096));
 if(m==MAP_FAILED){perror("mmap");return 1;}
 printf("mmap ok %p len %zu\n",m,len); fflush(stdout);
 cudaError_t e=cudaHostRegister(m,len,cudaHostRegisterReadOnly);
 printf("cudaHostRegister err=%d %s\n",(int)e,cudaGetErrorString(e)); fflush(stdout);
 if(e==cudaSuccess){
   float* d=nullptr; cudaMalloc(&d,4096);
   const uint16_t* t=(const uint16_t*)((char*)m + (base%4096) + (size_t)12345*320);
   k<<<1,32>>>(t,d); cudaError_t e2=cudaDeviceSynchronize();
   printf("kernel err=%d %s\n",(int)e2,cudaGetErrorString(e2)); fflush(stdout);
   if(e2==cudaSuccess){ float h[32]; cudaMemcpy(h,d,128,cudaMemcpyDeviceToHost);
     bool ok=true; for(int i=0;i<32;++i){ uint32_t bits=((uint32_t)t[i])<<16; float f; memcpy(&f,&bits,4); ok &= (memcmp(&f,&h[i],4)==0);} printf("memcmp ok=%d\n",(int)ok); }
   cudaHostUnregister(m);
 }
 return 0;
}
