#include "common.cuh"

// CUDA Graph node latency and the incremental cost of one CTA-group-1
// TMEM allocation/free, with matching synchronization in the control.
__global__ void empty_node() {}
template<bool Allocate>
__global__ void trial(float* sink,int rounds) {
  __shared__ uint32_t address;
  for(int i=0;i<rounds;++i) {
    if constexpr(Allocate) {
      if(threadIdx.x<32) {
        uint32_t p=uint32_t(__cvta_generic_to_shared(&address));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;"::"r"(p):"memory");
      }
    }
    __syncthreads();
    if constexpr(Allocate) {
      if(threadIdx.x<32)asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;"::"r"(address):"memory");
    }
    __syncthreads();
  }
  if constexpr(Allocate) {
    if(threadIdx.x<32)asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;":::"memory");
  }
  if(threadIdx.x==0)sink[blockIdx.x]=rounds;
}
int main(int argc,char**argv) {try {
  Args args(argc,argv); std::string mode=args.s("mode","empty");
  int rounds=args.i("rounds",1),blocks=args.i("blocks",1);
  if(blocks<=0||rounds<=0)throw std::runtime_error("invalid trial size");
  CUDA(cudaStreamCreate(&bench_stream));warm_gpu();Buffer<float> sink(blocks);
  CUDA(cudaMemset(sink.p,0,blocks*sizeof(float)));
  auto launch=[&](){
    if(mode=="empty")empty_node<<<blocks,256,0,bench_stream>>>();
    else if(mode=="barriers")trial<false><<<blocks,256,0,bench_stream>>>(sink.p,rounds);
    else if(mode=="alloc_free")trial<true><<<blocks,256,0,bench_stream>>>(sink.p,rounds);
    else throw std::runtime_error("unknown trial");
  };
  auto t=measure(launch,8,21,32);CUDA(cudaGetLastError());
  float value;CUDA(cudaMemcpy(&value,sink.p+(blocks-1),sizeof(value),cudaMemcpyDeviceToHost));
  bool ok=value==(mode=="empty"?0:rounds);
  std::cout<<"{\"role\":\"primitive\",\"correct\":"<<(ok?"true":"false")<<',';t.json();std::cout<<"}\n";
  return ok?0:3;
}catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 2;}}
