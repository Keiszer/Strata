// opt3_bench.cu - opt-3 BF16 PLE row gather bench (host arms + GPU rows160 prototype).
// Baseline arm A16/A64 use production PleTable::gather_batch (PleIo::Direct, cache off,
// max_inflight 256) with the fmt-bench metric: TOKENS=256 fresh random rows in ONE
// gather_batch call, us/token = total/256. Variant arms (buffered exact pread, O_DIRECT
// 512B-sector pread) use an independent thread-pool reader in this file but the SAME
// timing boundaries (submit..collect..dequant), SAME row sets per rep index seed, and
// the SAME outputs (bf16_dequant_row on gathered raw bytes, memcmp-verified first).
// Also measures T=1 intrinsic latency (16 rows, one token) - the fmt-bench batch
// number is throughput at 256-token batches, NOT T=1 latency; both are reported.
#include <cuda_runtime.h>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/ngram.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
namespace K = strata::kernels;
using Clock = std::chrono::steady_clock;
static double us_since(Clock::time_point a, Clock::time_point b){ return std::chrono::duration<double,std::micro>(b-a).count(); }
static double load1m(){ double v=0; FILE* f=fopen("/proc/loadavg","r"); if(f){ if(fscanf(f,"%lf",&v)!=1) v=-1; fclose(f);} return v; }
[[noreturn]] static void die(const char* w){ std::fprintf(stderr,"FATAL %s\n",w); std::exit(3); }
static std::string jesc(const std::string& s){ std::string o; for(char c:s){ if(c=='"'||c=='\\') o+='\\'; if(c!='\n') o+=c; } return o; }
static void emit(const std::string& s){ std::printf("%s\n",s.c_str()); std::fflush(stdout); }

// ---------------- independent pool reader (arms B/C) ----------------
struct Pool {
  struct Job { uint64_t off=0; uint32_t len=0; uint8_t* dst=nullptr; uint32_t skip=0; int mode=0; /*0 buffered exact,1 direct512*/ };
  int fd=-1; std::vector<std::thread> th; std::mutex mu; std::condition_variable cv_work, cv_done;
  std::deque<Job> q; bool stop=false; uint64_t done=0, submitted=0; uint64_t syscall_bytes=0;
  static constexpr int MAXLEN=4096;
  void worker(){
    uint8_t* scratch=nullptr; posix_memalign((void**)&scratch,4096,MAXLEN);
    std::unique_lock<std::mutex> lk(mu);
    for(;;){
      cv_work.wait(lk,[&]{ return stop || !q.empty(); });
      if(stop && q.empty()) break;
      Job j=q.front(); q.pop_front(); lk.unlock();
      ssize_t got;
      if(j.mode==1){ got=::pread(fd,scratch,j.len,(off_t)j.off); if(got==(ssize_t)j.len) memcpy(j.dst,scratch+j.skip,320); }
      else { got=::pread(fd,j.dst,320,(off_t)j.off); }
      (void)got;
      lk.lock(); ++done; cv_done.notify_all();
    }
    free(scratch);
  }
  void run_batch(std::vector<Job>& jobs){
    { std::lock_guard<std::mutex> lk(mu); for(auto&j:jobs){ q.push_back(j); } submitted=q.size()+done; syscall_bytes=0; for(auto&j:jobs) syscall_bytes+= (j.mode==1? j.len:320); }
    cv_work.notify_all();
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk,[&]{ return done>=submitted; });
  }
  void start(int fd_, int nthreads){ fd=fd_; for(int i=0;i<nthreads;++i) th.emplace_back([this]{ worker(); }); }
  void shutdown(){ { std::lock_guard<std::mutex> lk(mu); stop=true; } cv_work.notify_all(); for(auto&t:th) if(t.joinable()) t.join(); }
};

// ---------------- GPU rows160 kernel (warp per row) ----------------
__global__ void ple_rows160_kernel(const uint16_t* __restrict__ table, const uint32_t* __restrict__ rows, float* __restrict__ out, int n_rows){
  int warp = (blockIdx.x*blockDim.x+threadIdx.x)/32;
  int lane = threadIdx.x%32;
  if(warp>=n_rows) return;
  uint32_t row = rows[warp];
  const uint16_t* src = table + (size_t)row*160;
  float* dst = out + (size_t)warp*160;
  #pragma unroll
  for(int k=0;k<5;++k){ int j=lane+k*32; uint32_t bits=((uint32_t)src[j])<<16; dst[j]=__float_as_uint(bits)==0?0.0f:__uint_as_float(bits); }
}
__global__ void stream_read_kernel(const uint4* __restrict__ in, uint32_t* __restrict__ out, uint64_t n4){
  uint64_t i = blockIdx.x*(uint64_t)blockDim.x+threadIdx.x;
  uint64_t stride = gridDim.x*(uint64_t)blockDim.x;
  uint32_t acc=0;
  for(; i<n4; i+=stride){ uint4 v=in[i]; acc += v.x+v.y+v.z+v.w; }
  if(acc==0xdeadbeefu) *out=acc;
}

int main(int argc,char**argv){
  std::string ple_path; int reps=7; int tokens=256; bool do_gpu=true; bool quick=false; uint64_t seedoff=0;
  for(int i=1;i<argc;++i){ std::string a=argv[i];
    if(a=="--ple"&&i+1<argc) ple_path=argv[++i];
    else if(a=="--reps"&&i+1<argc) reps=atoi(argv[++i]);
    else if(a=="--tokens"&&i+1<argc) tokens=atoi(argv[++i]);
    else if(a=="--no-gpu") do_gpu=false;
    else if(a=="--seedoff"&&i+1<argc) seedoff=strtoull(argv[++i],0,10);
    else if(a=="--quick"){ quick=true; }
  }
  if(ple_path.empty()) die("no --ple");
  if(quick){ reps=5; tokens=64; }
  // sizes: rows are 160 bf16 = 320 B. TOKENS tokens = TOKENS*16 rows.
  const uint32_t RB=K::PLE_ROW_BYTES_BF16; // 320
  // table geometry proof
  strata::GgufFile gf(ple_path);
  const strata::TensorInfo* tt=gf.find("per_layer_token_embd.weight");
  if(!tt) die("tensor not found");
  uint64_t base = gf.data_start()+tt->offset;
  uint64_t n_rows_total = tt->elements()/160;
  std::fprintf(stderr,"[opt3] base=%llu base%%512=%llu base%%4096=%llu rows=%llu\n",(unsigned long long)base,(unsigned long long)(base%512),(unsigned long long)(base%4096),(unsigned long long)n_rows_total);
  { char b[512]; std::snprintf(b,sizeof b,"{\"type\":\"meta\",\"base\":%llu,\"base_mod512\":%llu,\"base_mod4096\":%llu,\"n_rows\":%llu,\"load_start\":%.2f}",(unsigned long long)base,(unsigned long long)(base%512),(unsigned long long)(base%4096),(unsigned long long)n_rows_total,load1m()); emit(b); }

  auto page_bytes_of=[&](const uint32_t* rows,size_t n)->uint64_t{
    uint64_t pb=0; const uint64_t PAGE=4096;
    for(size_t i=0;i<n;++i){ uint64_t at=base+(uint64_t)rows[i]*RB; uint64_t first=at/PAGE*PAGE; pb += (at+RB-1)/PAGE*PAGE-first+PAGE; }
    return pb; };
  auto sector_bytes_of=[&](const uint32_t* rows,size_t n)->uint64_t{
    uint64_t sb=0; for(size_t i=0;i<n;++i){ uint64_t at=base+(uint64_t)rows[i]*RB; uint64_t a0=at/512*512; sb += (at+RB-1)/512*512 - a0 + 512; } return sb; };

  // ---------- correctness oracle helpers ----------
  int bfd=::open(ple_path.c_str(),O_RDONLY); if(bfd<0) die("open buffered");
  auto ref_row=[&](uint32_t row,float* out160){
    std::vector<uint8_t> raw(RB); uint64_t at=base+(uint64_t)row*RB;
    ssize_t g=::pread(bfd,raw.data(),RB,(off_t)at); if(g!=(ssize_t)RB) die("ref pread");
    K::bf16_dequant_row(raw.data(),out160); return raw; };

  // ---------- Arm A tables (production) ----------
  auto open_table=[&](int iothreads)->K::PleTable*{
    setenv("STRATA_IO_THREADS",std::to_string(iothreads).c_str(),1);
    auto* t=new K::PleTable(); K::PleIoOptions io; io.mode=K::PleIo::Direct; io.max_inflight=256; io.cache_rows=0; io.io_thread=true;
    std::string e; if(!t->open(ple_path,e,io)) die(("PleTable open: "+e).c_str()); return t; };
  K::PleTable* tab16=open_table(16);
  std::fprintf(stderr,"[opt3] table format=%s rows=%llu bytes=%llu\n",tab16->format(),(unsigned long long)tab16->rows(),(unsigned long long)tab16->table_bytes());

  // variant pools/fds
  int dfd=::open(ple_path.c_str(),O_RDONLY|O_DIRECT); if(dfd<0) die("open direct512");
  Pool poolB,poolC16,poolC64; poolB.start(bfd,16); poolC16.start(dfd,16); poolC64.start(dfd,64);

  struct ArmCtx{ K::PleTable* tab=nullptr; Pool* pool=nullptr; int mode=-1; /*0=A,1=buffered,2=direct512*/ const char* name=""; double bytes_per_row_syscall=0; };
  std::vector<ArmCtx> arms = {
    {tab16,nullptr,0,"A16_direct4k_pool16",4096},
    {nullptr,nullptr,0,"A64_direct4k_pool64",4096}, // table opened lazily (env) on first use
    {nullptr,&poolB,1,"B_buffered320_pool16",320},
    {nullptr,&poolC16,2,"C_direct512_pool16",0},
    {nullptr,&poolC64,2,"C_direct512_pool64",0},
  };
  K::PleTable* tab64=nullptr;
  auto ensure_tab64=[&]{ if(!tab64) tab64=open_table(64); };

  // buffers
  const size_t NROWS_BATCH=(size_t)tokens*K::PLE_N_HEADS;
  std::vector<uint32_t> rows(NROWS_BATCH);
  std::vector<uint8_t> rawbuf(NROWS_BATCH*RB);
  std::vector<float> out((size_t)tokens*K::PLE_N_HEADS*K::PLE_HEAD_DIM);
  std::vector<std::vector<Pool::Job>> jobs_cache; jobs_cache.resize(5);

  auto run_arm_batch=[&](ArmCtx& arm,const uint32_t* rws,size_t nrows,uint8_t* raw,float* outf)->uint64_t /*syscall bytes*/{
    if(arm.mode==0){
      K::PleTable* t = (std::string(arm.name).rfind("A64",0)==0)? (ensure_tab64(),tab64) : tab16;
      std::string e; if(!t->gather_batch(rws,nrows/K::PLE_N_HEADS,outf,e)) die(("gather_batch "+e).c_str());
      return 0; // syscall bytes = page bytes, computed by caller
    }
    auto& jobs=jobs_cache[&arm-&arms[0]]; jobs.clear(); jobs.reserve(nrows);
    uint64_t sb=0;
    for(size_t i=0;i<nrows;++i){
      uint64_t at=base+(uint64_t)rws[i]*RB;
      Pool::Job j; j.dst=raw+i*RB;
      if(arm.mode==2){ uint64_t a0=at/512*512; j.off=a0; j.len=(uint32_t)((at+RB-1)/512*512-a0+512); j.skip=(uint32_t)(at-a0); j.mode=1; sb+=j.len; }
      else { j.off=at; j.len=RB; j.mode=0; sb+=RB; }
      jobs.push_back(j);
    }
    arm.pool->run_batch(jobs);
    for(size_t i=0;i<nrows;++i) K::bf16_dequant_row(raw+i*RB,outf+i*K::PLE_HEAD_DIM);
    return sb;
  };

  // correctness per arm (1 token, 16 rows, exact vs file)
  {
    std::mt19937_64 crng(4242); uint32_t crow[16]; for(auto&r:crow) r=(uint32_t)(crng()%n_rows_total);
    std::vector<float> ref(16*160); std::vector<std::vector<uint8_t>> refraw;
    for(int h=0;h<16;++h) refraw.push_back(ref_row(crow[h],ref.data()+h*160));
    for(auto& arm: arms){
      std::vector<float> o2(16*160); std::vector<uint8_t> r2(16*RB);
      run_arm_batch(arm,crow,16,r2.data(),o2.data());
      bool ok = (arm.mode==0)? (memcmp(o2.data(),ref.data(),16*160*4)==0)
                             : ({ bool q=true; for(int h=0;h<16;++h) q = q && memcmp(r2.data()+h*RB,refraw[h].data(),RB)==0 && memcmp(o2.data()+h*160,ref.data()+h*160,640)==0; q; });
      double sd=0; for(float v:o2) sd+=v*v; sd = o2.empty()?0:sd/o2.size();
      char b[1024]; std::snprintf(b,sizeof b,"{\"type\":\"check\",\"arm\":\"%s\",\"ok\":%s,\"mean_sq\":%.6g,\"detail\":\"%s\"}",arm.name,ok?"true":"false",sd, arm.mode==0?"gather_batch float memcmp vs file pread+bf16_dequant_row (exact)":"raw bytes memcmp vs file pread (exact) + dequant memcmp");
      emit(b); std::fprintf(stderr,"[check] %s ok=%d\n",arm.name,(int)ok); if(!ok) die("arm correctness failed");
    }
  }

  // dequant-only cost (no IO): bf16_dequant_row over one batch, 5 reps echoed type=dequant
  {
    std::mt19937_64 drng(7); for(auto&r:rows) r=(uint32_t)(drng()%n_rows_total);
    for(size_t i=0;i<rows.size();++i){ uint64_t at=base+(uint64_t)rows[i]*RB; ssize_t g=::pread(bfd,rawbuf.data()+i*RB,RB,(off_t)at); (void)g; }
    double l0=load1m(); auto t0=Clock::now();
    for(int rep=0;rep<5;++rep) for(size_t i=0;i<rows.size();++i) K::bf16_dequant_row(rawbuf.data()+i*RB,out.data()+i*160);
    double us=us_since(t0,Clock::now())/5.0; double l1=load1m();
    char b[512]; std::snprintf(b,sizeof b,"{\"type\":\"dequant_only\",\"us_per_batch\":%.3f,\"us_per_token\":%.3f,\"tokens\":%d,\"load_before\":%.2f,\"load_after\":%.2f}",us,us/tokens,tokens,l0,l1); emit(b);
    std::fprintf(stderr,"[dequant] %.3f us/batch %.3f us/token\n",us,us/tokens);
  }

  // ---------- counterbalanced batch + T1 reps ----------
  const int T1_TRIALS = quick?24:64;
  for(int rep=0;rep<reps;++rep){
    // rotate arm order by rep (counterbalance), same row set seed per rep across arms
    std::vector<int> order={0,1,2,3,4}; std::rotate(order.begin(),order.begin()+(rep%5),order.end());
    std::mt19937_64 rrng(20261211ULL+rep*7919ULL+seedoff);
    std::vector<uint32_t> rep_rows(NROWS_BATCH); for(auto&r:rep_rows) r=(uint32_t)(rrng()%n_rows_total);
    uint64_t pb=page_bytes_of(rep_rows.data(),rep_rows.size());
    uint64_t sby=sector_bytes_of(rep_rows.data(),rep_rows.size());
    for(int oi:order){
      ArmCtx& arm=arms[oi];
      // batch (tokens in one call, fmt-bench metric)
      double l0=load1m(); auto t0=Clock::now();
      uint64_t sb=run_arm_batch(arm,rep_rows.data(),rep_rows.size(),rawbuf.data(),out.data());
      double us=us_since(t0,Clock::now()); double l1=load1m();
      uint64_t sysb = arm.mode==0? pb : sb;
      char b[1600];
      std::snprintf(b,sizeof b,"{\"type\":\"rep\",\"arm\":\"%s\",\"rep\":%d,\"order_pos\":%d,\"kind\":\"batch\",\"tokens\":%d,\"rows\":%llu,\"us_total\":%.4f,\"us_per_token\":%.4f,\"useful_bytes_per_token\":%llu,\"page_bytes_per_token\":%.2f,\"sector512_bytes_per_token\":%.2f,\"syscall_bytes_per_token\":%.2f,\"page_bytes_total\":%llu,\"load_before\":%.2f,\"load_after\":%.2f}",
        arm.name,rep,oi,tokens,(unsigned long long)rep_rows.size(),us,us/tokens,(unsigned long long)(rep_rows.size()*RB/tokens),(double)pb/tokens,(double)sby/tokens,(double)sysb/tokens,(unsigned long long)pb,l0,l1);
      emit(b); std::fprintf(stderr,"[batch] %s rep%d oi%d %.2f us/token sysB/tok=%.0f load %.2f->%.2f\n",arm.name,rep,oi,us/tokens,(double)sysb/tokens,l0,l1);
      // T=1 intrinsic: T1_TRIALS sequential single-token gathers, fresh rows each
      std::mt19937_64 trng(555000ULL+rep*104729ULL+(uint64_t)oi*31ULL+seedoff);
      std::vector<double> trials; trials.reserve(T1_TRIALS);
      for(int t=0;t<T1_TRIALS;++t){
        uint32_t r1[16]; for(auto&r:r1) r=(uint32_t)(trng()%n_rows_total);
        double tl0=load1m(); auto tt0=Clock::now();
        run_arm_batch(arm,r1,16,rawbuf.data(),out.data());
        double tus=us_since(tt0,Clock::now()); double tl1=load1m();
        trials.push_back(tus);
        char bb[1024]; std::snprintf(bb,sizeof bb,"{\"type\":\"t1_trial\",\"arm\":\"%s\",\"rep\":%d,\"trial\":%d,\"us\":%.4f,\"load_before\":%.2f,\"load_after\":%.2f}",arm.name,rep,t,tus,tl0,tl1); emit(bb);
      }
      std::vector<double> sorted=trials; std::sort(sorted.begin(),sorted.end());
      double med=sorted[sorted.size()/2];
      std::fprintf(stderr,"[t1] %s rep%d median %.2f us (min %.2f max %.2f)\n",arm.name,rep,med,sorted.front(),sorted.back());
    }
  }
  poolB.shutdown(); poolC16.shutdown(); poolC64.shutdown();
  { std::string r16=tab16->io_report(); char b[2048]; std::snprintf(b,sizeof b,"{\"type\":\"ple_io_report_a16\",\"report\":\"%s\"}",jesc(r16).c_str()); emit(b); }
  if(tab64){ std::string r64=tab64->io_report(); char b[2048]; std::snprintf(b,sizeof b,"{\"type\":\"ple_io_report_a64\",\"report\":\"%s\"}",jesc(r64).c_str()); emit(b); }
  tab16->close(); if(tab64) tab64->close();
  ::close(bfd); ::close(dfd);

  // ---------- GPU arms ----------
  if(do_gpu){
    cudaSetDevice(0); cudaError_t ce=cudaGetLastError(); (void)ce;
    int dev=0; cudaDeviceProp prop; cudaGetDeviceProperties(&prop,0);
    std::fprintf(stderr,"[gpu] %s major%d minor%d\n",prop.name,prop.major,prop.minor);
    // positive control: 2 GiB streaming read
    {
      const uint64_t bytes=2ull<<30; const uint64_t n4=bytes/16;
      uint4* buf=nullptr; uint32_t* sink=nullptr;
      cudaMalloc(&buf,bytes); cudaMalloc(&sink,4); cudaMemset(buf,1,bytes);
      auto run_once=[&]{ stream_read_kernel<<<256,256>>>(buf,sink,n4); };
      run_once(); cudaDeviceSynchronize();
      std::vector<double> gbs;
      for(int r=0;r<3;++r){
        cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0); for(int it=0;it<20;++it) run_once(); cudaEventRecord(e1); cudaDeviceSynchronize();
        float ms=0; cudaEventElapsedTime(&ms,e0,e1); double gb=(double)bytes*20/ (ms*1e-3) /1e9; gbs.push_back(gb);
        char b[512]; std::snprintf(b,sizeof b,"{\"type\":\"gpu_control\",\"rep\":%d,\"gbs\":%.3f,\"bytes\":%llu,\"load\":%.2f}",r,gb,(unsigned long long)bytes,load1m()); emit(b);
        std::fprintf(stderr,"[control] rep%d %.2f GB/s\n",r,gb); cudaEventDestroy(e0); cudaEventDestroy(e1);
      }
      cudaFree(buf); cudaFree(sink);
    }
    // device-resident prototype table: 1<<20 rows x 320B = 320 MiB
    const uint32_t SUBROWS=1u<<20;
    std::vector<uint16_t> htab((size_t)SUBROWS*160);
    std::mt19937_64 frng(99); for(auto&v:htab){ float f=-1.0f+2.0f*((frng()>>11)*(1.0/9007199254740992.0)); uint32_t bits; memcpy(&bits,&f,4); v=(uint16_t)(bits>>16); } // finite bf16 pattern in [-1,1]
    uint16_t* dtab=nullptr; cudaMalloc(&dtab,(size_t)SUBROWS*160*2); cudaMemcpy(dtab,htab.data(),(size_t)SUBROWS*160*2,cudaMemcpyHostToDevice);
    uint32_t* drows=nullptr; float* dout=nullptr; cudaMalloc(&drows,1<<20); cudaMalloc(&dout,(size_t)tokens*16*160*4);
    auto launch_gpu=[&](const uint16_t* tbl,const uint32_t* rws,float* o,int nrows){
      int warps=nrows; int blocks=(warps+15)/16; ple_rows160_kernel<<<blocks,512>>>(tbl,rws,o,nrows); };
    // correctness vs CPU dequant of the same pattern bytes
    {
      std::mt19937_64 crng(31337); uint32_t rws[16]; for(auto&r:rws) r=(uint32_t)(crng()%SUBROWS);
      cudaMemcpy(drows,rws,sizeof rws,cudaMemcpyHostToDevice);
      launch_gpu(dtab,drows,dout,16); cudaError_t e2=cudaDeviceSynchronize();
      std::vector<float> ho(16*160); cudaMemcpy(ho.data(),dout,16*160*4,cudaMemcpyDeviceToHost);
      bool ok=(e2==cudaSuccess);
      for(int h=0;h<16 && ok;++h){ std::vector<float> ref(160); std::vector<uint8_t> rawb(320); memcpy(rawb.data(),htab.data()+(size_t)rws[h]*160,320); K::bf16_dequant_row(rawb.data(),ref.data()); ok = ok && memcmp(ref.data(),ho.data()+h*160,640)==0; }
      double sd=0; for(float v:ho) sd+=v*v; sd/=ho.size();
      char b[1024]; std::snprintf(b,sizeof b,"{\"type\":\"gpu_check\",\"arm\":\"gpu_device_resident\",\"ok\":%s,\"err\":%d,\"mean_sq\":%.6g,\"detail\":\"ple_rows160_kernel warp-per-row vs bf16_dequant_row exact memcmp, 16 rows\"}",ok?"true":"false",(int)e2,sd); emit(b);
      std::fprintf(stderr,"[gpucheck] ok=%d err=%d mean_sq=%.4g\n",(int)ok,(int)e2,sd); if(!ok) die("gpu kernel correctness");
    }
    // timing: T1 (16 rows/launch, back-to-back x200, sync once per rep) and batch tokens
    for(int rep=0;rep<reps;++rep){
      std::mt19937_64 grng(777000ULL+rep*31ULL);
      // T1: fresh rows each rep, launches sequential (launch latency included via events around 200)
      { uint32_t rws[16]; for(auto&r:rws) r=(uint32_t)(grng()%SUBROWS); cudaMemcpy(drows,rws,sizeof rws,cudaMemcpyHostToDevice); cudaDeviceSynchronize();
        double l0=load1m(); cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0); const int NIT=200; for(int it=0;it<NIT;++it) launch_gpu(dtab,drows,dout,16); cudaEventRecord(e1); cudaDeviceSynchronize();
        float ms=0; cudaEventElapsedTime(&ms,e0,e1); double l1=load1m();
        double us_per_launch = ms*1000.0/NIT;
        char b[1024]; std::snprintf(b,sizeof b,"{\"type\":\"gpu_rep\",\"arm\":\"gpu_device_resident\",\"rep\":%d,\"kind\":\"t1_16rows_x200\",\"us_per_launch\":%.4f,\"useful_bytes_per_launch\":5120,\"load_before\":%.2f,\"load_after\":%.2f}",rep,us_per_launch,l0,l1); emit(b);
        std::fprintf(stderr,"[gpu t1] rep%d %.3f us/launch (16 rows)\n",rep,us_per_launch); cudaEventDestroy(e0); cudaEventDestroy(e1);
      }
      // batch: tokens tokens per launch
      { std::vector<uint32_t> rws((size_t)tokens*16); for(auto&r:rws) r=(uint32_t)(grng()%SUBROWS); cudaMemcpy(drows,rws.data(),rws.size()*4,cudaMemcpyHostToDevice); cudaDeviceSynchronize();
        double l0=load1m(); cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0); const int NIT=100; for(int it=0;it<NIT;++it) launch_gpu(dtab,drows,dout,(int)rws.size()); cudaEventRecord(e1); cudaDeviceSynchronize();
        float ms=0; cudaEventElapsedTime(&ms,e0,e1); double l1=load1m();
        double us_per_launch=ms*1000.0/NIT;
        char b[1024]; std::snprintf(b,sizeof b,"{\"type\":\"gpu_rep\",\"arm\":\"gpu_device_resident\",\"rep\":%d,\"kind\":\"batch_tokens\",\"tokens\":%d,\"us_per_launch\":%.4f,\"us_per_token\":%.4f,\"useful_bytes_per_token\":5120,\"load_before\":%.2f,\"load_after\":%.2f}",rep,tokens,us_per_launch,us_per_launch/tokens,l0,l1); emit(b);
        std::fprintf(stderr,"[gpu batch] rep%d %.3f us/token\n",rep,us_per_launch/tokens); cudaEventDestroy(e0); cudaEventDestroy(e1);
      }
    }
    cudaFree(dtab); cudaFree(drows); cudaFree(dout);
    // pinned-host (zero-copy) prototype: same kernel, table in pinned host RAM (335MB subset)
    {
      uint16_t* ptab=nullptr; size_t pbytes=(size_t)SUBROWS*160*2;
      cudaError_t ae=cudaHostAlloc(&ptab,pbytes,cudaHostAllocDefault);
      char b0[512]; std::snprintf(b0,sizeof b0,"{\"type\":\"gpu_pinned_alloc\",\"ok\":%s,\"err\":%d,\"bytes\":%llu}",ae==cudaSuccess?"true":"false",(int)ae,(unsigned long long)pbytes); emit(b0);
      if(ae==cudaSuccess){
        memcpy(ptab,htab.data(),pbytes);
        uint32_t* drows2=nullptr; float* dout2=nullptr; cudaMalloc(&drows2,1<<20); cudaMalloc(&dout2,(size_t)tokens*16*160*4);
        // correctness
        { std::mt19937_64 crng(999); uint32_t rws[16]; for(auto&r:rws) r=(uint32_t)(crng()%SUBROWS); cudaMemcpy(drows2,rws,sizeof rws,cudaMemcpyHostToDevice);
          ple_rows160_kernel<<<(16+15)/16,512>>>(ptab,drows2,dout2,16); cudaError_t e2=cudaDeviceSynchronize();
          std::vector<float> ho(16*160); cudaMemcpy(ho.data(),dout2,16*160*4,cudaMemcpyDeviceToHost);
          bool ok=(e2==cudaSuccess);
          for(int h=0;h<16 && ok;++h){ std::vector<float> ref(160); std::vector<uint8_t> rawb(320); memcpy(rawb.data(),htab.data()+(size_t)rws[h]*160,320); K::bf16_dequant_row(rawb.data(),ref.data()); ok = ok && memcmp(ref.data(),ho.data()+h*160,640)==0; }
          char b[1024]; std::snprintf(b,sizeof b,"{\"type\":\"gpu_check\",\"arm\":\"gpu_pinned_host\",\"ok\":%s,\"err\":%d,\"detail\":\"ple_rows160_kernel over cudaHostAlloc table vs bf16_dequant_row exact memcmp\"}",ok?"true":"false",(int)e2); emit(b);
          std::fprintf(stderr,"[gpupinned check] ok=%d err=%d\n",(int)ok,(int)e2);
        }
        for(int rep=0;rep<reps;++rep){
          std::mt19937_64 grng(888000ULL+rep*17ULL); uint32_t rws[16]; for(auto&r:rws) r=(uint32_t)(grng()%SUBROWS); cudaMemcpy(drows2,rws,sizeof rws,cudaMemcpyHostToDevice); cudaDeviceSynchronize();
          double l0=load1m(); cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
          cudaEventRecord(e0); const int NIT=200; for(int it=0;it<NIT;++it) ple_rows160_kernel<<<(16+15)/16,512>>>(ptab,drows2,dout2,16); cudaEventRecord(e1); cudaDeviceSynchronize();
          float ms=0; cudaEventElapsedTime(&ms,e0,e1); double l1=load1m(); double uspl=ms*1000.0/NIT;
          char b[1024]; std::snprintf(b,sizeof b,"{\"type\":\"gpu_rep\",\"arm\":\"gpu_pinned_host\",\"rep\":%d,\"kind\":\"t1_16rows_x200\",\"us_per_launch\":%.4f,\"useful_bytes_per_launch\":5120,\"load_before\":%.2f,\"load_after\":%.2f}",rep,uspl,l0,l1); emit(b);
          std::fprintf(stderr,"[gpupinned t1] rep%d %.3f us/launch\n",rep,uspl); cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(drows2); cudaFree(dout2); cudaFreeHost(ptab);
      }
    }
  }
  { char b[512]; std::snprintf(b,sizeof b,"{\"type\":\"done\",\"load_end\":%.2f}",load1m()); emit(b); }
  std::fprintf(stderr,"opt3_bench done\n");
  return 0;
}
