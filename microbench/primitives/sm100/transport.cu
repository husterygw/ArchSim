// Reuse the exact frozen transport kernels, vary packet and window independently.
#define main original_sweep
#include "kv_bandwidth.cu"
#undef main

template<int width>
__global__ void __cluster_dims__(width,1,1) placement(unsigned* output){
  unsigned sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if(!threadIdx.x) output[blockIdx.x]=sm;
}

int main(int argc,char**argv){
  cudaDeviceProp gpu;
  CHECK(cudaGetDeviceProperties(&gpu,0));
  unsigned *src,*sink;
  constexpr size_t bytes=512ull<<20;
  CHECK(cudaMalloc(&src,bytes));
  CHECK(cudaMalloc(&sink,gpu.multiProcessorCount*sizeof(unsigned)));
  if(argc==1){
    cudaFuncAttributes attr;
    CHECK(cudaFuncGetAttributes(&attr,placement<2>));
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3(gpu.multiProcessorCount);
    cfg.blockDim=dim3(128);
    int active;
    CHECK(cudaOccupancyMaxActiveClusters(&active,placement<2>,&cfg));
    placement<2><<<cfg.gridDim,cfg.blockDim>>>(sink);
    std::vector<unsigned> ids(gpu.multiProcessorCount);
    CHECK(cudaMemcpy(ids.data(),sink,ids.size()*4,cudaMemcpyDeviceToHost));
    printf("{\"cluster_width\":2,\"threads\":128,\"registers\":%d,\"active_cluster_limit\":%d,\"sm_ids\":[",attr.numRegs,active);
    for(size_t i=0;i<ids.size();++i) printf("%s%u",i?",":"",ids[i]);
    puts("]}");
    return 0;
  }
  initialize<<<512,256>>>(src,bytes/4);
  CHECK(cudaDeviceSynchronize());
  puts("transport,blocks,packet_bytes,outstanding,streaming,window,bytes_per_us");
  bool test = strcmp(argv[1],"holdout")==0;
#define RUN(P,S,T) sweep<P,S,T>(src,sink,gpu.multiProcessorCount,gpu.l2CacheSize,test,false)
  RUN(16384,1,true);
  RUN(16384,2,true);
  RUN(16384,3,true);
  RUN(32768,2,true);
  RUN(16384,2,false);
  RUN(16384,4,false);
  if(test){
    RUN(32768,3,true);
    RUN(32768,1,true);
    RUN(16384,8,false);
    RUN(16384,1,false);
  }
  CHECK(cudaFree(src));
  CHECK(cudaFree(sink));
}
