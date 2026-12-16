#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sstream>
#include <vector>

#define CUDA(x) do { auto e=(x); if(e!=cudaSuccess) throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(e)); } while(0)
#define BLAS(x) do { auto e=(x); if(e!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(#x)+": cublas "+std::to_string(int(e))); } while(0)
using BF = __nv_bfloat16;
inline cudaStream_t bench_stream=nullptr;
__global__ void warm_kernel(float* sink) {
  unsigned long long begin,now;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
  float v=threadIdx.x*0.001f;
  do {for(int j=0;j<64;j++)asm volatile("fma.rn.f32 %0,%0,0f3f800001,0f3a83126f;" : "+f"(v));
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));}while(now-begin<100000000ULL);
  if(!threadIdx.x)sink[blockIdx.x]=v;
}
struct Args {
  std::map<std::string,std::string> kv;
  Args(int argc,char**argv) { for(int i=1;i<argc;i+=2) { if(i+1==argc) throw std::runtime_error("expected --key value"); kv[argv[i]]=argv[i+1]; } }
  std::string s(std::string k,std::string d="") const { auto i=kv.find("--"+k); return i==kv.end()?d:i->second; }
  int i(std::string k,int d=0) const { return std::stoi(s(k,std::to_string(d))); }
};
template<class T> struct Buffer {
  T* p=nullptr; size_t n;
  explicit Buffer(size_t count):n(count) { CUDA(cudaMalloc(&p,std::max(size_t(1),n)*sizeof(T))); }
  ~Buffer() { if(p) cudaFree(p); }
  Buffer(Buffer const&)=delete;
};
inline void warm_gpu() {
  static bool warmed=false;if(warmed)return;warmed=true;
  cudaDeviceProp prop;CUDA(cudaGetDeviceProperties(&prop,0));Buffer<float>sink(prop.multiProcessorCount*2);
  warm_kernel<<<prop.multiProcessorCount*2,128,0,bench_stream>>>(sink.p);CUDA(cudaDeviceSynchronize());
}
inline int worker_main(int argc,char**argv,int (*request)(int,char**)) {
  if(argc<2 || std::string(argv[1])!="--server")return request(argc,argv);
  std::string line;
  while(std::getline(std::cin,line)) {
    std::istringstream input(line);std::vector<std::string>words{"worker"};std::string word;
    while(input>>word)words.push_back(word);
    std::vector<char*>args;for(auto&w:words)args.push_back(w.data());
    std::ostringstream result;auto* old=std::cout.rdbuf(result.rdbuf());
    int code=request(int(args.size()),args.data());std::cout.rdbuf(old);
    if(result.str().empty())std::cout<<"{\"server_error\":"<<code<<"}\n";
    else std::cout<<result.str();
    std::cout<<std::flush;
  }
  return 0;
}
inline void array_json(std::vector<double> const& v) {
  std::cout<<'['; for(size_t i=0;i<v.size();i++) { if(i)std::cout<<','; std::cout<<v[i]; } std::cout<<']';
}
__global__ void initialize_bf(BF* p,size_t n,uint32_t seed) {
  for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) {
    uint32_t x=uint32_t(i)^seed; x^=x>>16; x*=0x7feb352d; x^=x>>15; x*=0x846ca68b; x^=x>>16;
    p[i]=__float2bfloat16((int(x&1023)-512)/512.f);
  }
}
__global__ void evict_kernel(float const* p,size_t n,float* sink) {
  float sum=0;
  for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n/4;i+=size_t(gridDim.x)*blockDim.x) {
    float a,b,c,d;
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(a),"=f"(b),"=f"(c),"=f"(d) : "l"(p+i*4) : "memory");
    sum+=a+b+c+d;
  }
  for(int delta=16;delta;delta>>=1)sum+=__shfl_down_sync(0xffffffff,sum,delta);
  __shared__ float warp_sums[8];
  if((threadIdx.x&31)==0)warp_sums[threadIdx.x/32]=sum;
  __syncthreads();
  if(!threadIdx.x){float total=0;for(int j=0;j<8;j++)total+=warp_sums[j];sink[blockIdx.x]=total;}
}
struct Timing {
  std::vector<double> samples;
  int repeats=1; bool adaptive=false; std::string boundary;
  void json() const {
    std::cout<<"\"samples_us\":"; array_json(samples);
    std::cout<<",\"repeats\":"<<repeats<<",\"adaptive_window\":"<<(adaptive?"true":"false")<<",\"boundary\":\""<<boundary<<"\"";
  }
};
inline Timing measure(std::function<void()> const& launch,int warmup,int samples,int repeats,
                      std::function<void()> const& prepare={}) {
  for(int i=0;i<warmup;i++) { if(prepare)prepare(); launch(); } CUDA(cudaDeviceSynchronize());
  cudaEvent_t a,b; CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b));
  Timing t;t.adaptive=!prepare && repeats<=0;t.repeats=prepare?1:std::max(1,repeats);
  t.boundary=prepare?"graph_single_kernel_after_eviction_device_events":"graph_repeated_kernel_device_events_per_launch_mean";
  cudaGraph_t graph=nullptr; cudaGraphExec_t exec=nullptr;
  auto build=[&](int count){
    CUDA(cudaStreamBeginCapture(bench_stream,cudaStreamCaptureModeGlobal));
    if(prepare)prepare();
    CUDA(cudaEventRecordWithFlags(a,bench_stream,cudaEventRecordExternal));
    for(int j=0;j<count;j++)launch();
    CUDA(cudaEventRecordWithFlags(b,bench_stream,cudaEventRecordExternal));
    CUDA(cudaStreamEndCapture(bench_stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
  };
  if(t.adaptive){
    build(1);CUDA(cudaGraphLaunch(exec,bench_stream));CUDA(cudaStreamSynchronize(bench_stream));
    float ms;CUDA(cudaEventElapsedTime(&ms,a,b));
    t.repeats=std::clamp(int(std::ceil(1000/std::max(0.001,double(ms)*1000))),1,32);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));exec=nullptr;graph=nullptr;
  }
  build(t.repeats);
  CUDA(cudaGraphLaunch(exec,bench_stream)); CUDA(cudaStreamSynchronize(bench_stream));
  for(int i=0;i<samples;i++) {
    CUDA(cudaGraphLaunch(exec,bench_stream)); CUDA(cudaStreamSynchronize(bench_stream));
    float ms; CUDA(cudaEventElapsedTime(&ms,a,b)); t.samples.push_back(double(ms)*1000/t.repeats);
  }
  if(exec)CUDA(cudaGraphExecDestroy(exec)); if(graph)CUDA(cudaGraphDestroy(graph));
  CUDA(cudaEventDestroy(a));CUDA(cudaEventDestroy(b)); return t;
}
inline void reference(cublasHandle_t h,BF const* a,BF const* b,float* out,int m,int n,int k,int lda=0) {
  BLAS(cublasSetStream(h,bench_stream));
  float alpha=1,beta=0; if(!lda)lda=k;
  BLAS(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,b,CUDA_R_16BF,lda,
    a,CUDA_R_16BF,lda,&beta,out,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
__global__ void error_kernel(BF const* out,float const* ref,size_t n,double* sums) {
  double e=0,r=0,mx=0,rr=0; int bad=0;
  for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) {
    double a=__bfloat162float(out[i]),b=ref[i],d=a-b; if(!isfinite(a)||!isfinite(b))bad=1;
    e+=d*d; r+=b*b; mx=fmax(mx,fabs(d)); rr=fmax(rr,fabs(b));
  }
  __shared__ double buf[5][256]; int t=threadIdx.x;
  buf[0][t]=e;buf[1][t]=r;buf[2][t]=mx;buf[3][t]=rr;buf[4][t]=bad; __syncthreads();
  for(int d=128;d;d>>=1) { if(t<d) {buf[0][t]+=buf[0][t+d];buf[1][t]+=buf[1][t+d];
    buf[2][t]=fmax(buf[2][t],buf[2][t+d]);buf[3][t]=fmax(buf[3][t],buf[3][t+d]);buf[4][t]+=buf[4][t+d];} __syncthreads(); }
  if(!t)for(int j=0;j<5;j++)sums[blockIdx.x*5+j]=buf[j][0];
}
struct Error { double nrms,max_relative; bool correct; };
inline Error check(BF const* out,float const* ref,size_t n) {
  Buffer<double> sums(256*5); error_kernel<<<256,256>>>(out,ref,n,sums.p);
  std::vector<double> v(sums.n);CUDA(cudaMemcpy(v.data(),sums.p,v.size()*sizeof(double),cudaMemcpyDeviceToHost));
  double e=0,r=0,mx=0,rr=0,bad=0;for(int b=0;b<256;b++){e+=v[b*5];r+=v[b*5+1];mx=std::max(mx,v[b*5+2]);rr=std::max(rr,v[b*5+3]);bad+=v[b*5+4];}
  double nrms=std::sqrt(e/std::max(r,1e-30)),maxr=mx/std::max(rr,1e-30);
  return {nrms,maxr,bad==0 && nrms<=0.01 && maxr<=0.02};
}
inline void inventory() {
 cudaDeviceProp p; CUDA(cudaGetDeviceProperties(&p,0)); int driver,runtime;CUDA(cudaDriverGetVersion(&driver));CUDA(cudaRuntimeGetVersion(&runtime));
 std::cout<<"{\"role\":\"inventory\",\"name\":\""<<p.name<<"\",\"sm_count\":"<<p.multiProcessorCount
 <<",\"compute_major\":"<<p.major<<",\"compute_minor\":"<<p.minor<<",\"l2_bytes\":"<<p.l2CacheSize
 <<",\"smem_per_sm\":"<<p.sharedMemPerMultiprocessor<<",\"smem_per_block\":"<<p.sharedMemPerBlockOptin
 <<",\"registers_per_sm\":"<<p.regsPerMultiprocessor<<",\"max_threads_per_sm\":"<<p.maxThreadsPerMultiProcessor
 <<",\"max_blocks_per_sm\":"<<p.maxBlocksPerMultiProcessor<<",\"memory_bytes\":"<<p.totalGlobalMem
 <<",\"driver\":"<<driver<<",\"runtime\":"<<runtime<<"}\n";
}
