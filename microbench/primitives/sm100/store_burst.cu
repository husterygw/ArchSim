// A 64-KiB BF16 tile issued as four independent TMA stores before waiting.
// Reuse the pinned service harness, never a full operator.
#include "common.cuh"
#include <cuda.h>

__global__ void burst(CUtensorMap const __grid_constant__ desc, int rounds) {
  extern __shared__ __align__(128) BF tile[];
  for (int i=threadIdx.x;i<32768;i+=blockDim.x)
    tile[i]=__float2bfloat16(0.125f*(i/8192+1));
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;":::"memory");
  for (int i=0;i<rounds;++i) {
    if(!threadIdx.x) {
      #pragma unroll
      for(int j=0;j<4;j++){
        uint32_t p=uint32_t(__cvta_generic_to_shared(tile+j*8192));
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1,%2}], [%3];"::"l"(&desc),"r"(0),"r"(int(blockIdx.x)*256+j*64),"r"(p):"memory");
      }
      asm volatile("cp.async.bulk.commit_group;":::"memory");
      asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");
    }
    __syncthreads();
  }
}

int request(int argc,char**argv){
  Args arg(argc,argv);
  if(!bench_stream)CUDA(cudaStreamCreate(&bench_stream));
  warm_gpu();
  int blocks=arg.i("blocks",148),rounds=arg.i("rounds",64);
  Buffer<BF> output(blocks*32768);
  CUtensorMap desc{};
  uint64_t dims[]={128,uint64_t(blocks)*256},strides[]={256};
  uint32_t box[]={128,64},elem[]={1,1};
  if(cuTensorMapEncodeTiled(&desc,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,output.p,dims,strides,box,elem,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS)return 2;
  CUDA(cudaFuncSetAttribute(burst,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
  auto launch=[&](){burst<<<blocks,256,65536,bench_stream>>>(desc,rounds);};
  auto t=measure(launch,5,30,0);
  CUDA(cudaGetLastError());
  for(int i=0;i<4;i++){
    BF value;
    CUDA(cudaMemcpy(&value,output.p+32768*(blocks-1)+i*8192,sizeof(BF),cudaMemcpyDeviceToHost));
    if(__bfloat162float(value)!=.125f*(i+1))return 3;
  }
  std::cout<<"{\"correct\":true,";t.json();std::cout<<"}\n";
  return 0;
}
int main(int argc,char**argv){return worker_main(argc,argv,request);}
