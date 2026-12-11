// fmt_bench.cu - per-format achieved memory throughput at decode (batch 1), task-fmt-bench.
//
// Links the production kernel libraries from the live build-hip (libstrata_kernels.a /
// libstrata_core.a: the same .o files the engine links) and calls the same entry points the pinned
// (--native, --ple-io direct) decode path calls:
//   MXFP4-39 : strata::kernels::native_expert_grouped (iq_kernels.cu) - launch_gu<39> /
//              native_gu_multi_kernel<39,false,false>, swiglu_q8_1_entries_kernel,
//              launch_down<39> / native_down_multi_kernel<39,false>
//   Q8_0     : strata::kernels::native_mmvq(8,...) -> native_q8_0_mmvq -> small_mmvq<Q80Block,8>
//              -> native_small_mmvq_kernel<Q80Block,8,false> (native_mmvq.cu)
//   BF16     : strata::kernels::bf16_gemv_fp32_mmvf -> bf16_f32_mmvf_kernel<256> (native_bf16.cu)
//              (layer.cpp project_bf16 with native_bf16_projections=true, set by --native)
//   F32      : k_gemv_f32 VERBATIM from src/qwen35/q36_engine.cu:210-223 (the q36/split router
//              kernel; it lives in an anonymous namespace in libstrata_qwen35.a so it cannot be
//              called across TUs - the text below is byte-identical to the production kernel).
//   PLE      : strata::kernels::PleTable::gather_batch (ngram.cpp, host) with PleIo::Direct
//              (ple_reader.cpp) - there is no GPU row-gather kernel for the 160-wide BF16 PLE row
//              (iq_embed_rows requires n_embd % 256 == 0, iq_kernels.cu:5464).
//
// Every shape first runs ONE call and checks it against an independent CPU reference (scalar
// dequantizers in strata/artifact/dequant.hpp); a stub/degenerate kernel aborts the session.
// Timing uses CUDA events around HIP-graph replays where capture succeeds (production decode is
// graph-captured), else back-to-back launches. Output: one JSON object per line on stdout.
// Load (load1m) is recorded before/after every rep. Device 0 only; arch must be gfx1201.

#include <cuda_runtime.h>

#include "strata/artifact/dequant.hpp"      // strata::dequantize_mxfp4 / dequantize_q8_0 (CPU oracle)
#include "strata/artifact/gguf_reader.hpp"  // strata::GgufFile (PLE file-offset proof)
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace K = strata::kernels;

namespace {

[[noreturn]] void die(const char* what, const char* detail = "") {
  std::fprintf(stderr, "FATAL %s %s\n", what, detail);
  std::fflush(stderr);
  std::exit(3);
}
void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "%s: %s", what, cudaGetErrorString(e));
    die("cuda error", buf);
  }
}
double load1m() {
  FILE* f = std::fopen("/proc/loadavg", "r");
  if (!f) return -1;
  double v = -1;
  (void)std::fscanf(f, "%lf", &v);
  std::fclose(f);
  return v;
}
std::string jesc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o;
}
void emit(const std::string& json) {
  std::printf("%s\n", json.c_str());
  std::fflush(stdout);
}
// Fast xorshift64* byte filler (host weight patterns only; values are arbitrary codes).
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() {
    uint64_t x = s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    s = x;
    return x * 0x2545F4914F6CDD1Dull;
  }
  uint32_t u32() { return (uint32_t)(next() >> 32); }
  float uniform(float lo, float hi) { return lo + (hi - lo) * ((next() >> 40) * (1.0 / 16777216.0)); }
};
bool finite_nondegenerate(const std::vector<float>& v, double* mean_out, double* sd_out) {
  double m = 0;
  for (float f : v) {
    if (!std::isfinite(f)) return false;
    m += f;
  }
  if (!v.empty()) m /= (double)v.size();
  double s = 0;
  for (float f : v) s += ((double)f - m) * ((double)f - m);
  if (!v.empty()) s = std::sqrt(s / (double)v.size());
  if (mean_out) *mean_out = m;
  if (sd_out) *sd_out = s;
  return s > 0 && std::fabs(m) + s > 0;
}
// (CPU-oracle comparisons are done inline at each check site.)

// ---------- positive-control streaming read (peak_bw.cpp pattern) ----------
__global__ void ctrl_read_kernel(const float4* __restrict__ p, size_t n4, float* out) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  float4 acc = make_float4(0, 0, 0, 0);
  for (; i < n4; i += stride) {
    float4 v = p[i];
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  if (acc.x == 1234.5678f) out[0] = acc.x + acc.y + acc.z + acc.w;
}

// ---------- F32 router kernel, verbatim from src/qwen35/q36_engine.cu:208-223 ----------
// out[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row,
// float4 loads, 8 rows per block (grid (ceil(n_out / 8), T)).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int o = blockIdx.x * 8 + warp;
  if (o >= n_out) return;
  const float4* wr = (const float4*) (W + (size_t) o * n_in);
  const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
  float acc = 0.f;
  for (int i = lane; i < n_in / 4; i += 32) {
    const float4 a = wr[i], b = xr[i];
    acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
  if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}

// ---------- opt-2 F32 variants (env OPT2_F32 dispatch in the F32 section; n_in==2560, T==1 shapes) ----------
// V1: warp-per-row, preload batches of 5 float4 pairs, single accumulator (same FMA order as verbatim).
// V2: as V1 but dual accumulators (even/odd float4 iterations).
// V3: preload batches of 10, dual accumulators.
// V4: split-K2: 2 warps per row (block 256 = 4 rows), each warp half the row (10 float4 iters/lane), dual acc,
//     shared-memory pair reduction. Grid (n_out/4, 1).
// V5: as V2 but block 128 (4 rows/block, grid (n_out/4,1) with 128 threads).
// V6: block-per-row (256 threads/row, grid (n_out,1)): 640 float4s over 256 threads (3/2 iters), preload all.
template <int PRE, int NACC>
__global__ void k_gemv_f32_warp_opt2(const float* W, const float* x, float* y, int n_in, int n_out) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int o = blockIdx.x * (blockDim.x / 32) + warp;
  if (o >= n_out) return;
  const float4* wr = (const float4*) (W + (size_t) o * n_in);
  const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
  float acc[NACC];
#pragma unroll
  for (int a = 0; a < NACC; ++a) acc[a] = 0.f;
  constexpr int N4 = 640;  // n_in/4 for the opt-2 shape (2560)
#pragma unroll
  for (int b = 0; b < N4 / 32 / PRE; ++b) {
    float4 wv[PRE], xv[PRE];
#pragma unroll
    for (int q = 0; q < PRE; ++q) { const int i = lane + (b * PRE + q) * 32; wv[q] = wr[i]; xv[q] = xr[i]; }
#pragma unroll
    for (int q = 0; q < PRE; ++q) {
      float& a = acc[q % NACC];
      a += wv[q].x * xv[q].x; a += wv[q].y * xv[q].y; a += wv[q].z * xv[q].z; a += wv[q].w * xv[q].w;
    }
  }
  float s = acc[0];
#pragma unroll
  for (int a = 1; a < NACC; ++a) s += acc[a];
  for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
  if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = s;
}
__global__ void k_gemv_f32_split2_opt2(const float* W, const float* x, float* y, int n_in, int n_out) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int o = blockIdx.x * 4 + warp / 2, seg = warp % 2;
  if (o >= n_out) return;
  const float4* wr = (const float4*) (W + (size_t) o * n_in) + seg * 320;
  const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in) + seg * 320;
  __shared__ float part[8];
  float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    float4 wv[5], xv[5];
#pragma unroll
    for (int q = 0; q < 5; ++q) { const int i = lane + (b * 5 + q) * 32; wv[q] = wr[i]; xv[q] = xr[i]; }
#pragma unroll
    for (int q = 0; q < 5; ++q) {
      float& a = (q % 2 == 0) ? acc0 : acc1;
      a += wv[q].x * xv[q].x; a += wv[q].y * xv[q].y; a += wv[q].z * xv[q].z; a += wv[q].w * xv[q].w;
    }
  }
  float s = acc0 + acc1;
  for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
  if (lane == 0) part[warp] = s;
  __syncthreads();
  if (lane == 0 && seg == 0) y[(size_t) blockIdx.y * n_out + o] = part[warp] + part[warp + 1];
}
__global__ void k_gemv_f32_blockrow_opt2(const float* W, const float* x, float* y, int n_in, int n_out) {
  const int t = threadIdx.x;
  const int o = blockIdx.x;
  if (o >= n_out) return;
  const float4* wr = (const float4*) (W + (size_t) o * n_in);
  const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
  __shared__ float part[8];
  float acc0 = 0.f, acc1 = 0.f;
  float4 wv[3], xv[3];
#pragma unroll
  for (int q = 0; q < 3; ++q) { const int i = t + q * 256; if (i < 640) { wv[q] = wr[i]; xv[q] = xr[i]; } else { wv[q] = make_float4(0,0,0,0); xv[q] = make_float4(0,0,0,0); } }
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    float& a = (q % 2 == 0) ? acc0 : acc1;
    a += wv[q].x * xv[q].x; a += wv[q].y * xv[q].y; a += wv[q].z * xv[q].z; a += wv[q].w * xv[q].w;
  }
  float s = acc0 + acc1;
  for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
  if ((t & 31) == 0) part[t / 32] = s;
  __syncthreads();
  if (t < 32) { float v = t < 8 ? part[t] : 0.f; for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m); if (t == 0) y[o] = v; }
}
// V7: as V1 (preload 5, single acc) with nontemporal weight float4 loads.
typedef float opt2_f4 __attribute__((ext_vector_type(4)));
__global__ void k_gemv_f32_warp_nt_opt2(const float* W, const float* x, float* y, int n_in, int n_out) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int o = blockIdx.x * 8 + warp;
  if (o >= n_out) return;
  const float4* wr = (const float4*) (W + (size_t) o * n_in);
  const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
  const int n4 = n_in / 4;
  float acc = 0.f;
  int i = lane;
  while (i + 4 * 32 < n4) {
    float4 wv[5], xv[5];
#pragma unroll
    for (int q = 0; q < 5; ++q) { wv[q] = [&]{ const opt2_f4 tv = __builtin_nontemporal_load(reinterpret_cast<const opt2_f4*>(wr + i + q * 32)); return make_float4(tv.x, tv.y, tv.z, tv.w); }(); xv[q] = xr[i + q * 32]; }
#pragma unroll
    for (int q = 0; q < 5; ++q) { acc += wv[q].x * xv[q].x; acc += wv[q].y * xv[q].y; acc += wv[q].z * xv[q].z; acc += wv[q].w * xv[q].w; }
    i += 5 * 32;
  }
  for (; i < n4; i += 32) { const float4 a = wr[i], b = xr[i]; acc += a.x * b.x; acc += a.y * b.y; acc += a.z * b.z; acc += a.w * b.w; }
  for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
  if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
// V8: warp-per-row preload-5, activation staged in LDS once per block (8 rows share it).
__global__ void k_gemv_f32_lds_opt2(const float* W, const float* x, float* y, int n_in, int n_out) {
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int o = blockIdx.x * 8 + warp;
  __shared__ float4 xs[640];
  const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
  xs[t] = xr[t]; xs[t + 256] = xr[t + 256]; if (t < 128) xs[t + 512] = xr[t + 512];
  __syncthreads();
  if (o >= n_out) return;
  const float4* wr = (const float4*) (W + (size_t) o * n_in);
  float acc = 0.f;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    float4 wv[5];
#pragma unroll
    for (int q = 0; q < 5; ++q) wv[q] = wr[lane + (b * 5 + q) * 32];
#pragma unroll
    for (int q = 0; q < 5; ++q) { const float4 xv = xs[lane + (b * 5 + q) * 32]; acc += wv[q].x * xv.x; acc += wv[q].y * xv.y; acc += wv[q].z * xv.z; acc += wv[q].w * xv.w; }
  }
  for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
  if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}

cudaStream_t g_stream = nullptr;
cudaEvent_t g_ev0 = nullptr, g_ev1 = nullptr;
int g_reps = 7;
bool g_quick = false;
// opt-2 copy: --only bf16,f32 selects sections (default: all, as upstream). Execution-only guard;
// all section code (and thus all linked symbols) is unchanged.
std::string g_only;
bool opt2_want(const char* name) {
  if (g_only.empty()) return true;
  std::string hay = "," + g_only + ",";
  return hay.find(std::string(",") + name + ",") != std::string::npos;
}
void opt2_dump_y(const char* tag, const std::vector<float>& y) {
  const char* p = std::getenv("OPT2_DUMP_Y");
  if (!p) return;
  std::string path = std::string(p) + "_" + tag + ".bin";
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return;
  std::fwrite(y.data(), 4, y.size(), f);
  std::fclose(f);
}

struct ShapeInfo {
  std::string name;        // json "shape"
  uint64_t bytes = 0;      // weight bytes per call
  int T = 1;
  std::string kernel;      // kernel symbol(s)
  std::string grid;        // launch grid at this shape
  std::string entry;       // production entry point
};

// Time `launch(iter)` calls. Tries a captured graph of `calls_in_graph` launches replayed
// `replays` times per rep; falls back to back-to-back launches (method recorded).
void bench_gpu(const ShapeInfo& si, const std::function<void(long long)>& launch, long long calls_in_graph,
               long long replays_per_rep) {
  // warmup (also proves launch + leaves queues hot)
  for (long long i = 0; i < 3; ++i) launch(i);
  ck(cudaStreamSynchronize(g_stream), "warmup sync");
  ck(cudaGetLastError(), "warmup launch");

  cudaGraphExec_t exec = nullptr;
  std::string method = "backtoback";
  if (cudaStreamBeginCapture(g_stream, hipStreamCaptureModeGlobal) == cudaSuccess) {
    for (long long i = 0; i < calls_in_graph; ++i) launch(i);
    cudaGraph_t graph = nullptr;
    cudaError_t e = cudaStreamEndCapture(g_stream, &graph);
    if (e == cudaSuccess && graph) {
      e = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
      cudaGraphDestroy(graph);
    }
    if (e == cudaSuccess && exec) {
      method = "graph";
    } else {
      (void)cudaGetLastError();
      if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
      ck(cudaStreamSynchronize(g_stream), "capture fallback sync");
      std::fprintf(stderr, "[%s] graph capture unavailable (%s); back-to-back timing\n", si.name.c_str(), cudaGetErrorString(e));
    }
  } else {
    (void)cudaGetLastError();
    std::fprintf(stderr, "[%s] stream capture unsupported; back-to-back timing\n", si.name.c_str());
  }

  const long long total_calls = calls_in_graph * replays_per_rep;
  for (int rep = 0; rep < g_reps; ++rep) {
    double l0 = load1m();
    ck(cudaEventRecord(g_ev0, g_stream), "ev0");
    if (exec) {
      for (long long r = 0; r < replays_per_rep; ++r) ck(cudaGraphLaunch(exec, g_stream), "graph launch");
    } else {
      for (long long i = 0; i < total_calls; ++i) launch(i);
    }
    ck(cudaEventRecord(g_ev1, g_stream), "ev1");
    ck(cudaEventSynchronize(g_ev1), "rep sync");
    ck(cudaGetLastError(), "rep launch");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, g_ev0, g_ev1), "elapsed");
    double l1 = load1m();
    double us = 1000.0 * (double)ms / (double)total_calls;
    double gbs = (double)si.bytes / (us * 1e-6) / 1e9;
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "{\"type\":\"rep\",\"shape\":\"%s\",\"rep\":%d,\"T\":%d,\"method\":\"%s\","
                  "\"bytes_per_call\":%llu,\"us_per_call\":%.4f,\"gbs\":%.3f,\"calls_per_rep\":%lld,"
                  "\"load_before\":%.2f,\"load_after\":%.2f,\"kernel\":\"%s\",\"grid\":\"%s\",\"entry\":\"%s\"}",
                  si.name.c_str(), rep, si.T, method.c_str(), (unsigned long long)si.bytes, us, gbs, total_calls, l0,
                  l1, jesc(si.kernel).c_str(), jesc(si.grid).c_str(), jesc(si.entry).c_str());
    emit(buf);
    std::fprintf(stderr, "[%s] rep %d: %.3f us/call %.2f GB/s load %.2f->%.2f %s\n", si.name.c_str(), rep, us, gbs, l0,
                 l1, method.c_str());
  }
  if (exec) cudaGraphExecDestroy(exec);
  ck(cudaStreamSynchronize(g_stream), "post-bench sync");
}

void emit_check(const std::string& shape, bool ok, double metric, const std::string& note) {
  char buf[1024];
  std::snprintf(buf, sizeof buf, "{\"type\":\"check\",\"shape\":\"%s\",\"ok\":%s,\"metric\":%.6g,\"note\":\"%s\"}",
                shape.c_str(), ok ? "true" : "false", metric, jesc(note).c_str());
  emit(buf);
  std::fprintf(stderr, "[check %s] %s metric=%.6g %s\n", shape.c_str(), ok ? "OK" : "FAIL", metric, note.c_str());
  if (!ok) die("correctness check failed (possible stub kernel)", shape.c_str());
}

// CPU oracle helpers ----------------------------------------------------------
// Dequantize q8_1 activation blocks read back from the device (36 B/block: fp16 ds, fp16 sum, qs[32]).
void dequant_q8_1(const std::vector<uint8_t>& bytes, int n_blocks, std::vector<float>& out) {
  out.assign((size_t)n_blocks * 32, 0.f);
  for (int b = 0; b < n_blocks; ++b) {
    const uint8_t* p = bytes.data() + (size_t)b * 36;
    uint16_t ds_bits = (uint16_t)(p[0] | (p[1] << 8));
    float ds = strata::fp16_to_fp32(ds_bits);
    for (int j = 0; j < 32; ++j) out[(size_t)b * 32 + j] = ds * (float)(int8_t)p[4 + j];
  }
}
float bf16w(const uint8_t* p) {
  uint32_t bits = ((uint32_t)(p[0] | (p[1] << 8))) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

float* dev_alloc(size_t bytes, const char* what) {
  void* p = nullptr;
  ck(cudaMalloc(&p, bytes), what);
  return (float*)p;
}
void host_to_dev(void* dst, const void* src, size_t bytes) { ck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "h2d"); }
void dev_to_host(void* dst, const void* src, size_t bytes) { ck(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "d2h"); }

}  // namespace

int main(int argc, char** argv) {
  std::string ple_path;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--reps" && i + 1 < argc) g_reps = std::atoi(argv[++i]);
    else if (a == "--quick") g_quick = true;
    else if (a == "--only" && i + 1 < argc) g_only = argv[++i];
    else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
  }
  if (g_reps < 5 && !g_quick) g_reps = 5;

  ck(cudaSetDevice(0), "set device 0");
  cudaDeviceProp prop{};
  ck(cudaGetDeviceProperties(&prop, 0), "device props");
  std::fprintf(stderr, "device 0: %s arch=%s SMs=%d L2=%d KiB mem=%.1f GiB\n", prop.name, prop.gcnArchName,
               prop.multiProcessorCount, prop.l2CacheSize / 1024, (double)prop.totalGlobalMem / 1073741824.0);
  if (std::strcmp(prop.gcnArchName, "gfx1201") != 0) die("device 0 is not gfx1201; refusing to bench the wrong GPU", prop.gcnArchName);
  {
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "{\"type\":\"info\",\"device\":\"%s\",\"arch\":\"%s\",\"sms\":%d,\"l2_kib\":%d,\"total_bytes\":%llu,"
                  "\"mem_clock_khz\":%d,\"bus_width\":%d,\"load1m_start\":%.2f,"
                  "\"env_STRATA_Q8_PACKED\":\"%s\",\"env_STRATA_EXPDEC\":\"%s\",\"env_STRATA_GROUPED_V1\":\"%s\","
                  "\"env_STRATA_SMALL_UNR\":\"%s\",\"only\":\"%s\"}",
                  prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.l2CacheSize / 1024,
                  (unsigned long long)prop.totalGlobalMem, prop.memoryClockRate, prop.memoryBusWidth, load1m(),
                  std::getenv("STRATA_Q8_PACKED") ? std::getenv("STRATA_Q8_PACKED") : "",
                  std::getenv("STRATA_EXPDEC") ? std::getenv("STRATA_EXPDEC") : "",
                  std::getenv("STRATA_GROUPED_V1") ? std::getenv("STRATA_GROUPED_V1") : "",
                  std::getenv("STRATA_SMALL_UNR") ? std::getenv("STRATA_SMALL_UNR") : "", g_only.c_str());
    emit(buf);
  }
  ck(cudaStreamCreate(&g_stream), "stream");
  ck(cudaEventCreate(&g_ev0), "ev0");
  ck(cudaEventCreate(&g_ev1), "ev1");
  void* stream = (void*)g_stream;

  // ---- positive control: plain 2 GiB streaming read (must be >= 600 GB/s) ----
  {
    const size_t bytes = (size_t)2 << 30;
    const size_t n4 = bytes / 16;
    float* src = dev_alloc(bytes, "control src");
    float* out = dev_alloc(64, "control out");
    ck(cudaMemset(src, 1, bytes), "control memset");
    auto bench_ctrl = [&]() {
      ctrl_read_kernel<<<2048, 256, 0, g_stream>>>((const float4*)src, n4, out);
      ck(cudaStreamSynchronize(g_stream), "ctrl warm");
      double l0 = load1m();
      ck(cudaEventRecord(g_ev0, g_stream), "ctrl ev0");
      const int iters = 20;
      for (int i = 0; i < iters; ++i) ctrl_read_kernel<<<2048, 256, 0, g_stream>>>((const float4*)src, n4, out);
      ck(cudaEventRecord(g_ev1, g_stream), "ctrl ev1");
      ck(cudaEventSynchronize(g_ev1), "ctrl sync");
      ck(cudaGetLastError(), "ctrl launch");
      float ms = 0;
      ck(cudaEventElapsedTime(&ms, g_ev0, g_ev1), "ctrl elapsed");
      double l1 = load1m();
      double gbs = (double)bytes * iters / ((double)ms * 1e6);
      char buf[512];
      std::snprintf(buf, sizeof buf,
                    "{\"type\":\"control_rep\",\"rep_gbs\":%.3f,\"bytes\":%llu,\"iters\":20,\"load_before\":%.2f,\"load_after\":%.2f}",
                    gbs, (unsigned long long)bytes, l0, l1);
      emit(buf);
      std::fprintf(stderr, "[control] %.2f GB/s load %.2f->%.2f\n", gbs, l0, l1);
      return gbs;
    };
    std::vector<double> rs;
    for (int r = 0; r < 3; ++r) rs.push_back(bench_ctrl());
    std::sort(rs.begin(), rs.end());
    double med = rs[1];
    emit_check("positive_control_2gib_read", med >= 600.0, med,
               med >= 600.0 ? "control >=600 GB/s, session valid" : "CONTROL BELOW 600 GB/s: SESSION INVALID");
    cudaFree(src);
    cudaFree(out);
  }

  // Shared activation (n_embd 2560, T=1).
  const int NEMBD = 2560;
  std::vector<float> xh(NEMBD);
  {
    Rng rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::mt19937_64 g(1234);
    for (auto& v : xh) v = nd(g);
    (void)rng;
  }
  float* dx = dev_alloc((size_t)NEMBD * 4, "x");
  host_to_dev(dx, xh.data(), (size_t)NEMBD * 4);

  // ================= MXFP4-39 grouped experts =================
  if (opt2_want("mxfp4")) {
    const int n_ff = 640;
    K::NativeExpertLayout L = K::native_expert_layout(39, 39, NEMBD, n_ff);
    std::fprintf(stderr, "[mxfp4] layout gu_row=%zu d_row=%zu up_off=%zu down_off=%zu bytes=%zu\n", L.gu_row, L.d_row,
                 L.up_off, L.down_off, L.bytes);
    if (L.bytes != 2611200 || L.gu_row != 1360 || L.d_row != 340) die("unexpected MXFP4 layout", "");
    K::native_expert_set_expdec(1);  // gfx12 engine default (arch_defaults.cpp); 39 is not covered either way
    bool ed_gu = true, ed_down = true;
    bool ed_takes = K::native_expert_expdec_takes(L, ed_gu, ed_down);
    emit_check("mxfp4_expdec_takes", true, ed_takes ? 1 : 0,
               ed_takes ? "expdec takes 39 (unexpected)" : "EXPDEC does not cover type 39: default kernels run");

    const int P = g_quick ? 64 : 384;  // expert pool (>=320 distinct blobs for the ne=320 call)
    std::vector<uint8_t> pool((size_t)P * L.bytes);
    {
      Rng rng(777);
      uint64_t* w = (uint64_t*)pool.data();
      size_t nw = pool.size() / 8;
      for (size_t i = 0; i < nw; ++i) w[i] = rng.next();
      // sane E8M0 exponent at byte 0 of every 17-byte block (scales 2^-10..2^5)
      const size_t nblocks = (size_t)P * (2 * (size_t)n_ff * (NEMBD / 32) + (size_t)NEMBD * (n_ff / 32));
      size_t b = 0;
      for (int e = 0; e < P; ++e) {
        uint8_t* base = pool.data() + (size_t)e * L.bytes;
        for (int r = 0; r < 2 * n_ff; ++r) {
          uint8_t* row = base + (r < n_ff ? 0 : L.up_off) + (size_t)(r < n_ff ? r : r - n_ff) * L.gu_row;
          for (int k = 0; k < NEMBD / 32; ++k, ++b) row[(size_t)k * 17] = (uint8_t)(118 + (rng.u32() & 15));
        }
        for (int r = 0; r < NEMBD; ++r) {
          uint8_t* row = base + L.down_off + (size_t)r * L.d_row;
          for (int k = 0; k < n_ff / 32; ++k, ++b) row[(size_t)k * 17] = (uint8_t)(118 + (rng.u32() & 15));
        }
      }
      (void)nblocks;
    }
    uint8_t* dpool = (uint8_t*)dev_alloc((size_t)P * L.bytes, "mxfp4 pool");
    host_to_dev(dpool, pool.data(), pool.size());

    void* dxq = dev_alloc((size_t)(NEMBD / 32) * 36, "mxfp4 xq");
    K::quantize_q8_1_rows(dx, 1, NEMBD, dxq, stream);
    ck(cudaStreamSynchronize(g_stream), "mxfp4 quantize");

    // --- correctness on ONE expert (gate/up scratch + swiglu hq + down out vs CPU oracle) ---
    {
      const int capE = 1;
      void* scr = dev_alloc(K::native_expert_scratch_bytes(capE, n_ff), "mxfp4 scr");
      float* out1 = dev_alloc((size_t)NEMBD * 4, "mxfp4 out1");
      float* dptr1 = dev_alloc(8, "mxfp4 ptr1");
      unsigned long long p0 = (unsigned long long)(uintptr_t)dpool;
      host_to_dev(dptr1, &p0, 8);
      int32_t start[2] = {0, 1}, ng1 = 1, dst0 = 0, tok0 = 0;
      float* dstart = dev_alloc(8, "mxfp4 start"); host_to_dev(dstart, start, 8);
      float* dn = dev_alloc(4, "mxfp4 n"); host_to_dev(dn, &ng1, 4);
      float* ddst = dev_alloc(4, "mxfp4 dst"); host_to_dev(ddst, &dst0, 4);
      float* dtok = dev_alloc(4, "mxfp4 tok"); host_to_dev(dtok, &tok0, 4);
      ck(cudaMemset(out1, 0, (size_t)NEMBD * 4), "mxfp4 out1 zero");
      K::native_expert_set_mode(-1, 3);  // gate/up only
      K::native_expert_grouped(L, (const unsigned long long*)dptr1, (const int32_t*)dstart, (const int32_t*)dn,
                               (const int32_t*)ddst, (const int32_t*)dtok, 1, capE, dxq, scr, out1, stream, 0);
      ck(cudaStreamSynchronize(g_stream), "mxfp4 gu sync");
      ck(cudaGetLastError(), "mxfp4 gu launch");
      const size_t fa = (((size_t)capE * n_ff * 4) + 255) & ~(size_t)255;
      std::vector<float> gate_s((size_t)n_ff), up_s((size_t)n_ff);
      dev_to_host(gate_s.data(), scr, (size_t)n_ff * 4);
      dev_to_host(up_s.data(), (uint8_t*)scr + fa, (size_t)n_ff * 4);
      // CPU oracle
      std::vector<uint8_t> xqb((size_t)(NEMBD / 32) * 36);
      dev_to_host(xqb.data(), dxq, xqb.size());
      std::vector<float> act;
      dequant_q8_1(xqb, NEMBD / 32, act);
      const uint8_t* blob = pool.data();
      auto gu_dot = [&](bool is_up, int r) {
        const uint8_t* row = blob + (is_up ? L.up_off : 0) + (size_t)r * L.gu_row;
        double acc = 0;
        float tmp[32];
        for (int k = 0; k < NEMBD / 32; ++k) {
          strata::dequantize_mxfp4(row + (size_t)k * 17, tmp);
          for (int j = 0; j < 32; ++j) acc += (double)tmp[j] * act[(size_t)k * 32 + j];
        }
        return (float)acc;
      };
      double maxdiff = 0, ref_rms = 0;
      for (int r = 0; r < n_ff; ++r) {
        float g = gu_dot(false, r), u = gu_dot(true, r);
        ref_rms += (double)g * g + (double)u * u;
        maxdiff = std::max(maxdiff, (double)std::fabs(gate_s[r] - g));
        maxdiff = std::max(maxdiff, (double)std::fabs(up_s[r] - u));
      }
      ref_rms = std::sqrt(ref_rms / (2.0 * n_ff));
      double rel = ref_rms > 0 ? maxdiff / ref_rms : 1e9;
      emit_check("mxfp4_gu_vs_cpu", finite_nondegenerate(gate_s, nullptr, nullptr) && rel < 0.02, rel,
                 "gate/up scratch vs CPU MXFP4 oracle (maxdiff/rms)");
      // full call: down out vs CPU down from the hq the kernel itself produced
      K::native_expert_set_mode(-1, 0);
      ck(cudaMemset(out1, 0, (size_t)NEMBD * 4), "mxfp4 out1 zero2");
      K::native_expert_grouped(L, (const unsigned long long*)dptr1, (const int32_t*)dstart, (const int32_t*)dn,
                               (const int32_t*)ddst, (const int32_t*)dtok, 1, capE, dxq, scr, out1, stream, 0);
      ck(cudaStreamSynchronize(g_stream), "mxfp4 full sync");
      ck(cudaGetLastError(), "mxfp4 full launch");
      std::vector<float> out_h(NEMBD);
      dev_to_host(out_h.data(), out1, (size_t)NEMBD * 4);
      std::vector<uint8_t> hqb((size_t)(n_ff / 32) * 36);
      dev_to_host(hqb.data(), (uint8_t*)scr + 3 * fa, hqb.size());
      std::vector<float> hact;
      dequant_q8_1(hqb, n_ff / 32, hact);
      double md2 = 0, rr2 = 0;
      {
        float tmp[32];
        for (int r = 0; r < NEMBD; ++r) {
          const uint8_t* row = blob + L.down_off + (size_t)r * L.d_row;
          double acc = 0;
          for (int k = 0; k < n_ff / 32; ++k) {
            strata::dequantize_mxfp4(row + (size_t)k * 17, tmp);
            for (int j = 0; j < 32; ++j) acc += (double)tmp[j] * hact[(size_t)k * 32 + j];
          }
          rr2 += acc * acc;
          md2 = std::max(md2, (double)std::fabs((double)out_h[r] - acc));
        }
      }
      rr2 = std::sqrt(rr2 / NEMBD);
      double rel2 = rr2 > 0 ? md2 / rr2 : 1e9;
      emit_check("mxfp4_down_vs_cpu", finite_nondegenerate(out_h, nullptr, nullptr) && rel2 < 0.02, rel2,
                 "down out vs CPU MXFP4 oracle from kernel hq (maxdiff/rms)");
      cudaFree(scr); cudaFree(out1); cudaFree(dptr1); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
    }

    // --- timing: ne=320 (census chunk) and ne=8 (per-layer production), phases full/gu/down ---
    struct MxCfg { int ne; const char* tag; long long calls_in_graph; long long replays; };
    std::vector<MxCfg> cfgs = g_quick ? std::vector<MxCfg>{{320, "ne320", 1, 3}, {8, "ne8", 8, 10}}
                                      : std::vector<MxCfg>{{320, "ne320", 1, 25}, {8, "ne8", 16, 60}};
    for (auto cfg : cfgs) {
      const int NE = cfg.ne;
      std::vector<unsigned long long> hp(NE);
      for (int g = 0; g < NE; ++g) hp[g] = (unsigned long long)(uintptr_t)(dpool + (size_t)g * L.bytes);
      // rotating sets for the ne=8 graph: call i uses blobs starting at (i*8)%P - needs per-call ptr arrays
      const int nsets = (int)cfg.calls_in_graph;
      std::vector<unsigned long long> hpall((size_t)nsets * NE);
      for (int s = 0; s < nsets; ++s)
        for (int g = 0; g < NE; ++g) hpall[(size_t)s * NE + g] = (unsigned long long)(uintptr_t)(dpool + (((size_t)s * NE + g) % (size_t)P) * L.bytes);
      float* dptr = dev_alloc(hpall.size() * 8, "mxfp4 ptrs");
      host_to_dev(dptr, hpall.data(), hpall.size() * 8);
      std::vector<int32_t> start(NE + 1), dst(NE), tok(NE, 0);
      for (int g = 0; g < NE; ++g) { start[g] = g; dst[g] = g; }
      start[NE] = NE;
      float* dstart = dev_alloc(start.size() * 4, "mxfp4 start2"); host_to_dev(dstart, start.data(), start.size() * 4);
      float* dn = dev_alloc(4, "mxfp4 n2"); host_to_dev(dn, &NE, 4);
      float* ddst = dev_alloc(dst.size() * 4, "mxfp4 dst2"); host_to_dev(ddst, dst.data(), dst.size() * 4);
      float* dtok = dev_alloc(tok.size() * 4, "mxfp4 tok2"); host_to_dev(dtok, tok.data(), tok.size() * 4);
      void* scr = dev_alloc(K::native_expert_scratch_bytes(NE, n_ff), "mxfp4 scr2");
      float* out = dev_alloc((size_t)NE * NEMBD * 4, "mxfp4 out2");
      auto grouped = [&](long long iter, int phase) {
        K::native_expert_set_mode(-1, phase);
        const unsigned long long* pp = (const unsigned long long*)dptr + (size_t)(iter % nsets) * NE;
        K::native_expert_grouped(L, pp, (const int32_t*)dstart, (const int32_t*)dn, (const int32_t*)ddst,
                                 (const int32_t*)dtok, NE, NE, dxq, scr, out, stream, 0);
      };
      const uint64_t gu_bytes = (uint64_t)NE * 2 * n_ff * L.gu_row;
      const uint64_t down_bytes = (uint64_t)NE * (uint64_t)NEMBD * L.d_row;
      struct Ph { int phase; const char* tag; uint64_t bytes; const char* grid; const char* kern; };
      // grids: GU ((2*640+7)/8=160, cap_groups) x256; down ((2560+7)/8=320, cap_groups) x256 (iq_kernels.cu:6953,7081)
      std::vector<Ph> phases = {
          {0, "full", gu_bytes + down_bytes, "gu(160,NE)x256 + swiglu + down(320,NE)x256",
           "native_gu_multi_kernel<39,false,false>+swiglu_q8_1_entries+ native_down_multi_kernel<39,false>"},
          {3, "gu", gu_bytes, "(160,NE)x256", "native_gu_multi_kernel<39,false,false> via launch_gu<39>"},
          {2, "down", down_bytes, "(320,NE)x256", "native_down_multi_kernel<39,false> via launch_down<39>"},
      };
      for (auto& ph : phases) {
        if (ph.phase == 2) {  // populate hq with a full call on this window first
          grouped(0, 0);
          ck(cudaStreamSynchronize(g_stream), "mxfp4 pre-down full");
        }
        K::native_expert_set_mode(-1, ph.phase);
        ShapeInfo si;
        si.name = std::string("mxfp4_39_grouped_") + cfg.tag + "_" + ph.tag;
        si.bytes = ph.bytes;
        si.T = 1;
        si.kernel = ph.kern;
        si.grid = ph.grid;
        si.entry = "native_expert_grouped (gu39/dn39, n_embd2560 n_ff640)";
        bench_gpu(si, [&](long long i) { grouped(i, ph.phase); }, cfg.calls_in_graph, cfg.replays);
        K::native_expert_set_mode(-1, 0);
      }
      cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok); cudaFree(scr); cudaFree(out);
    }
    cudaFree(dpool);
    cudaFree(dxq);
  }

  // ================= Q8_0 dense GEMV (native_mmvq type 8) =================
  if (opt2_want("q8")) {
    struct QShape { const char* tag; int n_in, n_out; long long calls_in_graph; long long replays; };
    std::vector<QShape> shapes;
    if (g_quick) shapes = {{"attn_q", 2560, 12288, 4, 5}, {"head", 2560, 248320, 1, 3}};
    else shapes = {{"attn_q", 2560, 12288, 16, 20}, {"head", 2560, 248320, 1, 30}};
    for (auto& s : shapes) {
      const size_t bytes = (size_t)s.n_out * (s.n_in / 32) * 34;
      const int copies = (int)s.calls_in_graph;
      std::vector<uint8_t> host(bytes);
      {
        Rng rng(4242 + s.n_out);
        uint64_t* w = (uint64_t*)host.data();
        for (size_t i = 0; i < bytes / 8; ++i) w[i] = rng.next();
        for (size_t b = 0; b < bytes; b += 34) { host[b] = 0x00; host[b + 1] = 0x38; }  // d = fp16 ~0.000061*256? sane small scale
      }
      std::vector<float*> ws(copies);
      for (int c = 0; c < copies; ++c) {
        ws[c] = dev_alloc(bytes, "q8 w");
        host_to_dev(ws[c], host.data(), bytes);
      }
      void* xq = dev_alloc(K::native_q8_1_bytes(s.n_in, 1), "q8 xq");
      K::native_quantize_q8_1(dx, xq, s.n_in, 1, stream);
      float* y = dev_alloc((size_t)s.n_out * 4, "q8 y");
      // correctness: rows 0..63 vs CPU oracle (full for attn_q is cheap too, but 64 rows proves data+kernel)
      {
        K::native_mmvq(8, ws[0], xq, y, s.n_in, s.n_out, 1, stream);
        ck(cudaStreamSynchronize(g_stream), "q8 sync");
        ck(cudaGetLastError(), "q8 launch");
        std::vector<float> yh(std::min(s.n_out, 64));
        dev_to_host(yh.data(), y, yh.size() * 4);
        std::vector<uint8_t> xqb((size_t)(s.n_in / 32) * 36);
        dev_to_host(xqb.data(), xq, xqb.size());
        std::vector<float> act;
        dequant_q8_1(xqb, s.n_in / 32, act);
        double md = 0, rr = 0;
        float tmp[32];
        for (size_t r = 0; r < yh.size(); ++r) {
          double acc = 0;
          const uint8_t* row = host.data() + r * (s.n_in / 32) * 34;
          for (int k = 0; k < s.n_in / 32; ++k) {
            strata::dequantize_q8_0(row + (size_t)k * 34, tmp);
            for (int j = 0; j < 32; ++j) acc += (double)tmp[j] * act[(size_t)k * 32 + j];
          }
          rr += acc * acc;
          md = std::max(md, std::fabs((double)yh[r] - acc));
        }
        rr = std::sqrt(rr / yh.size());
        double rel = rr > 0 ? md / rr : 1e9;
        emit_check(std::string("q8_0_") + s.tag + "_vs_cpu", finite_nondegenerate(yh, nullptr, nullptr) && rel < 1e-3, rel,
                   "first 64 rows vs CPU Q8_0 oracle from device xq");
      }
      ShapeInfo si;
      si.name = std::string("q8_0_") + s.tag;
      si.bytes = bytes;
      si.T = 1;
      si.kernel = "native_small_mmvq_kernel<Q80Block,8,false>";
      char gb[128];
      std::snprintf(gb, sizeof gb, "(%d,1)x128", s.n_out);
      si.grid = gb;
      si.entry = "native_mmvq(8) -> native_q8_0_mmvq -> small_mmvq (ncols=1)";
      bench_gpu(si, [&](long long i) { K::native_mmvq(8, ws[i % copies], xq, y, s.n_in, s.n_out, 1, stream); },
                s.calls_in_graph, s.replays);
      for (auto p : ws) cudaFree(p);
      cudaFree(xq);
      cudaFree(y);
    }
  }

  // ================= BF16 dense GEMV (bf16_gemv_fp32_mmvf) =================
  if (opt2_want("bf16")) {
    struct BShape { const char* tag; int n_in, n_out; long long calls_in_graph; long long replays; };
    std::vector<BShape> shapes;
    if (g_quick) shapes = {{"indexer_q", 2560, 512, 16, 5}, {"router_bf16", 2560, 256, 16, 5}};
    else shapes = {{"indexer_q", 2560, 512, 128, 100}, {"router_bf16", 2560, 256, 256, 100}};
    for (auto& s : shapes) {
      const size_t bytes = (size_t)s.n_out * s.n_in * 2;
      const int copies = (int)s.calls_in_graph;  // graph footprint = copies*bytes >= 335 MB > LLC
      // distinct copies so total rotating footprint >= ~300 MB for the small shapes
      std::vector<uint16_t> host((size_t)s.n_out * s.n_in);
      {
        Rng rng(9000 + s.n_out);
        for (auto& v : host) {
          float f = rng.uniform(-0.05f, 0.05f);
          uint32_t u;
          std::memcpy(&u, &f, 4);
          v = (uint16_t)(u >> 16);
        }
      }
      std::vector<float*> ws(copies);
      for (int c = 0; c < copies; ++c) {
        ws[c] = dev_alloc(bytes, "bf16 w");
        host_to_dev(ws[c], host.data(), bytes);
      }
      float* y = dev_alloc((size_t)s.n_out * 4, "bf16 y");
      {
        K::bf16_gemv_fp32_mmvf(dx, (const uint16_t*)ws[0], y, s.n_in, s.n_out, stream);
        ck(cudaStreamSynchronize(g_stream), "bf16 sync");
        ck(cudaGetLastError(), "bf16 launch");
        std::vector<float> yh(s.n_out);
        dev_to_host(yh.data(), y, yh.size() * 4);
        opt2_dump_y(s.tag, yh);
        double md = 0, rr = 0;
        for (int r = 0; r < s.n_out; ++r) {
          double acc = 0;
          const uint16_t* row = host.data() + (size_t)r * s.n_in;
          for (int i = 0; i < s.n_in; ++i) acc += (double)bf16w((const uint8_t*)(row + i)) * xh[i];
          rr += acc * acc;
          md = std::max(md, std::fabs((double)yh[r] - acc));
        }
        rr = std::sqrt(rr / s.n_out);
        double rel = rr > 0 ? md / rr : 1e9;
        emit_check(std::string("bf16_") + s.tag + "_vs_cpu", finite_nondegenerate(yh, nullptr, nullptr) && rel < 1e-3, rel,
                   "full GEMV vs CPU BF16 oracle");
      }
      ShapeInfo si;
      si.name = std::string("bf16_") + s.tag;
      si.bytes = bytes;
      si.T = 1;
      si.kernel = "bf16_f32_mmvf_kernel<256>";
      char gb[128];
      std::snprintf(gb, sizeof gb, "(%d,1)x256", s.n_out);
      si.grid = gb;
      si.entry = "bf16_gemv_fp32_mmvf (layer.cpp project_bf16, native_bf16=true)";
      bench_gpu(si, [&](long long i) { K::bf16_gemv_fp32_mmvf(dx, (const uint16_t*)ws[i % copies], y, s.n_in, s.n_out, stream); },
                s.calls_in_graph, s.replays);
      for (auto p : ws) cudaFree(p);
      cudaFree(y);
    }
  }

  // ================= F32 router GEMV (k_gemv_f32, verbatim) =================
  if (opt2_want("f32")) {
    const int n_in = 2560, n_out = 256;
    const size_t bytes = (size_t)n_out * n_in * 4;
    const long long calls_in_graph = g_quick ? 16 : 128;
    const long long replays = g_quick ? 5 : 100;
    const int copies = (int)calls_in_graph;  // footprint 128*2.62MB = 335 MB > LLC
    std::vector<float> host((size_t)n_out * n_in);
    {
      Rng rng(31337);
      for (auto& v : host) v = rng.uniform(-0.05f, 0.05f);
    }
    std::vector<float*> ws(copies);
    for (int c = 0; c < copies; ++c) {
      ws[c] = dev_alloc(bytes, "f32 w");
      host_to_dev(ws[c], host.data(), bytes);
    }
    float* y = dev_alloc((size_t)n_out * 4, "f32 y");
    auto launch_one = [&](const float* w) {
      static const int opt2v = [] { const char* e = std::getenv("OPT2_F32"); return e ? std::atoi(e) : 0; }();
      switch (opt2v) {
        case 1: k_gemv_f32_warp_opt2<5, 1><<<dim3((n_out + 7) / 8, 1), 256, 0, g_stream>>>(w, dx, y, n_in, n_out); break;
        case 2: k_gemv_f32_warp_opt2<5, 2><<<dim3((n_out + 7) / 8, 1), 256, 0, g_stream>>>(w, dx, y, n_in, n_out); break;
        case 3: k_gemv_f32_warp_opt2<10, 2><<<dim3((n_out + 7) / 8, 1), 256, 0, g_stream>>>(w, dx, y, n_in, n_out); break;
        case 4: k_gemv_f32_split2_opt2<<<dim3((n_out + 3) / 4, 1), 256, 0, g_stream>>>(w, dx, y, n_in, n_out); break;
        case 5: k_gemv_f32_warp_opt2<5, 2><<<dim3((n_out + 3) / 4, 1), 128, 0, g_stream>>>(w, dx, y, n_in, n_out); break;
        case 6: k_gemv_f32_blockrow_opt2<<<dim3(n_out, 1), 256, 0, g_stream>>>(w, dx, y, n_in, n_out); break;
        case 7: k_gemv_f32_warp_nt_opt2<<<dim3((n_out + 7) / 8, 1), 256, 0, g_stream>>>(w, dx, y, n_in, n_out); break;
        case 8: k_gemv_f32_lds_opt2<<<dim3((n_out + 7) / 8, 1), 256, 0, g_stream>>>(w, dx, y, n_in, n_out); break;
        default: k_gemv_f32<<<dim3((n_out + 7) / 8, 1), 256, 0, g_stream>>>(w, dx, y, n_in, n_out); break;
      }
    };
    {
      launch_one(ws[0]);
      ck(cudaStreamSynchronize(g_stream), "f32 sync");
      ck(cudaGetLastError(), "f32 launch");
      std::vector<float> yh(n_out);
      dev_to_host(yh.data(), y, yh.size() * 4);
      opt2_dump_y("f32_router", yh);
      double md = 0, rr = 0;
      for (int r = 0; r < n_out; ++r) {
        double acc = 0;
        const float* row = host.data() + (size_t)r * n_in;
        for (int i = 0; i < n_in; ++i) acc += (double)row[i] * xh[i];
        rr += acc * acc;
        md = std::max(md, std::fabs((double)yh[r] - acc));
      }
      rr = std::sqrt(rr / n_out);
      double rel = rr > 0 ? md / rr : 1e9;
      emit_check("f32_router_vs_cpu", finite_nondegenerate(yh, nullptr, nullptr) && rel < 1e-3, rel,
                 "full GEMV vs CPU F32 oracle (k_gemv_f32 verbatim from q36_engine.cu:210)");
    }
    ShapeInfo si;
    si.name = "f32_router";
    si.bytes = bytes;
    si.T = 1;
    si.kernel = "(anonymous namespace)::k_gemv_f32 (verbatim q36_engine.cu:210-223)";
    si.grid = "(32,1)x256";
    si.entry = "q36 f32mm T=1 (q36_engine.cu:1536): k_gemv_f32 grid(rows8(256) blocks, T=1)";
    bench_gpu(si, [&](long long i) { launch_one(ws[i % copies]); }, calls_in_graph, replays);
    for (auto p : ws) cudaFree(p);
    cudaFree(y);
  }

  cudaFree(dx);

  // ================= PLE BF16 row gather (host, --ple-io direct) =================
  if (!ple_path.empty() && opt2_want("ple")) {
    K::PleTable table;
    K::PleIoOptions io;
    io.mode = K::PleIo::Direct;
    io.max_inflight = 256;
    io.cache_rows = 0;  // measurement: no row-cache hits
    io.io_thread = true;
    std::string err;
    if (!table.open(ple_path, err, io)) die("PleTable::open failed", err.c_str());
    std::fprintf(stderr, "[ple] open %s: format=%s rows=%llu table_bytes=%llu\n", ple_path.c_str(), table.format(),
                 (unsigned long long)table.rows(), (unsigned long long)table.table_bytes());
    const int TOKENS = g_quick ? 64 : 256;
    std::vector<uint32_t> rows((size_t)TOKENS * K::PLE_N_HEADS);
    std::vector<float> out((size_t)TOKENS * K::PLE_N_HEADS * K::PLE_HEAD_DIM);
    std::mt19937_64 rng(20261211);
    auto gen_rows = [&]() {
      for (auto& r : rows) r = (uint32_t)(rng() % table.rows());
    };
    // correctness: gather_batch vs read_row vs direct pread+bf16_dequant_row (exact)
    {
      gen_rows();
      std::string e2;
      if (!table.gather_batch(rows.data(), 1, out.data(), e2)) die("ple gather_batch warmup failed", e2.c_str());
      bool ok = true;
      std::vector<float> one(K::PLE_HEAD_DIM);
      table.read_row(rows[3], one.data());
      ok = ok && std::memcmp(one.data(), out.data() + 3 * K::PLE_HEAD_DIM, K::PLE_HEAD_DIM * 4) == 0;
      // file-offset proof
      strata::GgufFile gf(ple_path);
      const strata::TensorInfo* tt = gf.find("per_layer_token_embd.weight");
      if (!tt) die("ple tensor not found in shard", ple_path.c_str());
      uint64_t base = gf.data_start() + tt->offset;
      int fd = ::open(ple_path.c_str(), O_RDONLY);
      if (fd < 0) die("ple open fd failed", "");
      for (int h : {0, 3, 15}) {
        std::vector<uint8_t> raw(K::PLE_ROW_BYTES_BF16);
        uint64_t at = base + (uint64_t)rows[h] * K::PLE_ROW_BYTES_BF16;
        ssize_t got = ::pread(fd, raw.data(), raw.size(), (off_t)at);
        if (got != (ssize_t)raw.size()) die("ple pread short", "");
        std::vector<float> ref(K::PLE_HEAD_DIM);
        K::bf16_dequant_row(raw.data(), ref.data());
        ok = ok && std::memcmp(ref.data(), out.data() + (size_t)h * K::PLE_HEAD_DIM, K::PLE_HEAD_DIM * 4) == 0;
      }
      ::close(fd);
      double m = 0, sd = 0;
      std::vector<float> first(out.begin(), out.begin() + K::PLE_N_HEADS * K::PLE_HEAD_DIM);
      bool nd = finite_nondegenerate(first, &m, &sd);
      emit_check("ple_gather_vs_file", ok && nd, sd, "gather_batch == file bytes dequantized (exact) + read_row");
    }
    // timing: fresh random rows every rep; page bytes computed with ple_reader.cpp:454-456 formula
    for (int rep = 0; rep < g_reps; ++rep) {
      gen_rows();
      uint64_t page_bytes = 0;
      {
        const uint64_t PAGE = 4096;
        // table_offset unknown here; page length depends only on (row*320 mod PAGE) alignment class:
        // use the same relative formula with at = row*320 (table_offset is page-aligned in the file? data_start alignment
        // is 32B in GGUF, so straddle class may shift; report both useful bytes (exact) and an aligned-page estimate).
        for (uint32_t r : rows) {
          uint64_t at = (uint64_t)r * K::PLE_ROW_BYTES_BF16;
          uint64_t first = at / PAGE * PAGE;
          page_bytes += (at + K::PLE_ROW_BYTES_BF16 - 1) / PAGE * PAGE - first + PAGE;
        }
      }
      double l0 = load1m();
      auto t0 = std::chrono::steady_clock::now();
      std::string e2;
      if (!table.gather_batch(rows.data(), TOKENS, out.data(), e2)) die("ple gather_batch failed", e2.c_str());
      auto t1 = std::chrono::steady_clock::now();
      double l1 = load1m();
      double us_total = std::chrono::duration<double, std::micro>(t1 - t0).count();
      double us_tok = us_total / TOKENS;
      uint64_t useful = (uint64_t)TOKENS * K::PLE_N_HEADS * K::PLE_ROW_BYTES_BF16;
      double gbs_useful = (double)useful / (us_total * 1e-6) / 1e9;
      double gbs_page = (double)page_bytes / (us_total * 1e-6) / 1e9;
      char buf[1024];
      std::snprintf(buf, sizeof buf,
                    "{\"type\":\"rep\",\"shape\":\"ple_bf16_gather_direct\",\"rep\":%d,\"T\":1,\"method\":\"host_direct\","
                    "\"bytes_per_call\":%llu,\"page_bytes_per_call\":%llu,\"us_per_call\":%.4f,\"gbs\":%.6f,\"gbs_page\":%.6f,"
                    "\"tokens_per_rep\":%d,\"load_before\":%.2f,\"load_after\":%.2f,"
                    "\"kernel\":\"(none: host PleTable::gather_batch)\",\"grid\":\"16 rows/token, 256 inflight\","
                    "\"entry\":\"PleTable::gather_batch (PleIo::Direct, cache off)\"}",
                    rep, (unsigned long long)useful / TOKENS, (unsigned long long)(page_bytes / TOKENS), us_tok, gbs_useful,
                    gbs_page, TOKENS, l0, l1);
      emit(buf);
      std::fprintf(stderr, "[ple] rep %d: %.2f us/token useful=%.4f GB/s page=%.4f GB/s load %.2f->%.2f\n", rep, us_tok,
                   gbs_useful, gbs_page, l0, l1);
    }
    std::string rep_str = table.io_report();
    char buf[2048];
    std::snprintf(buf, sizeof buf, "{\"type\":\"ple_io_report\",\"report\":\"%s\"}", jesc(rep_str).c_str());
    emit(buf);
    table.close();
  }

  std::fprintf(stderr, "fmt_bench done\n");
  return 0;
}
