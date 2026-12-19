// Single-CTA-group SM100 issue/dependency control, K-major operands in SMEM.
// Build with nvcc -std=c++17 -O3 -gencode arch=compute_100a,code=sm_100a -I<cutlass/include>.
#include <cuda_runtime.h>
#include <cutlass/arch/barrier.h>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cstdio>
#include <cstdlib>
using namespace cute;
#define CHECK(x) do { auto err = (x); if (err != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(err)); exit(1); } } while (0)

using B = cutlass::bfloat16_t;
using F = cutlass::float_e4m3_t;
using N = cutlass::float_e2m1_t;
using U = cutlass::float_ue4m3_t;
using MXOperand = cute::detail::float_e2m1_unpacksmem_t;
using MXScale = cutlass::float_ue8m0_t;
constexpr auto K = UMMA::Major::K;

template<int Kind, int Width>
__device__ void issue(uint64_t a, uint64_t b, uint32_t t, uint32_t dst, int accumulate) {
  if constexpr (Kind == 0) {
    auto desc = UMMA::make_runtime_instr_desc<B,B,float,128,Width,K,K>();
    SM100_MMA_F16BF16_SS<B,B,float,128,Width,K,K>::fma(a,b,dst,accumulate,desc);
  } else if constexpr (Kind == 1) {
    auto desc = UMMA::make_runtime_instr_desc<F,F,float,128,Width,K,K>();
    SM100_MMA_F8F6F4_SS::fma(a,b,dst,accumulate,desc);
  } else if constexpr (Kind == 2) {
    auto desc = UMMA::make_runtime_instr_desc_block_scaled<N,N,float,U,128,Width,K,K>(t,t+4);
    SM100_MMA_MXF4_SS<N,N,float,U,128,Width,16,K,K>::fma(a,b,dst,accumulate,desc,t,t+4);
  } else {
    auto desc = UMMA::make_runtime_instr_desc_block_scaled<MXOperand,F,float,MXScale,128,Width,K,K>(t,t+4);
    SM100_MMA_MXF8F6F4_SS<MXOperand,F,float,MXScale,128,Width,K,K>::fma(a,b,dst,accumulate,desc,t,t+4);
  }
}

__device__ void scales(uint32_t addr, uint64_t desc) {
  if (elect_one_sync()) {
    asm volatile("tcgen05.cp.cta_group::1.128x128b [%0], %1;"::"r"(addr),"l"(desc):"memory");
    asm volatile("tcgen05.cp.cta_group::1.128x128b [%0], %1;"::"r"(addr+4),"l"(desc):"memory");
  }
}

template<int Kind, int Width, int count, int mode>
__global__ void burst(int groups) {
  __shared__ __align__(128) uint32_t data[4096];
  __shared__ uint32_t base;
  __shared__ __align__(16) uint64_t done;
  for(int i=threadIdx.x;i<4096;i+=32) data[i] = i>=3072 ? 0x38383838u : 0;
  TMEM::Allocator1Sm allocator;
  allocator.allocate(256,&base);
  if(elect_one_sync()) initialize_barrier(done,1);
  __syncthreads();
  UMMA::SmemDescriptor desc{};
  desc.version_=1;
  desc.start_address_=__cvta_generic_to_shared(data)>>4;
  desc.leading_byte_offset_=128;
  desc.stride_byte_offset_=8;
  uint64_t a=desc.desc_, b=a+384, sf=a+768;
  if constexpr(Kind>=2) scales(base,sf);
  for(int g=0;g<groups;++g) {
    if constexpr(Kind>=2) if(mode==2) scales(base,sf);
    // One election and loop branch per burst would contaminate narrow MMA slopes.
    #pragma unroll
    for(int j=0;j<count;++j) {
      uint32_t dst=base+16+(mode==1 ? (j&1)*Width:0);
      issue<Kind,Width>(a,b,base,dst,j>=(mode==1 ? 2:1));
    }
    cutlass::arch::umma_arrive(&done);
    wait_barrier(done,g&1);
  }
  allocator.release_allocation_lock();
  allocator.free(base,256);
}

template<int Kind, int Width, int mode,int count>
void measure() {
  cudaEvent_t a,b;
  CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
  constexpr int groups=256;
  {
    burst<Kind,Width,count,mode><<<148,32>>>(groups);
    CHECK(cudaDeviceSynchronize());
    for(int i=0;i<11;i++) {
      CHECK(cudaEventRecord(a));
      burst<Kind,Width,count,mode><<<148,32>>>(groups);
      CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
      float ms; CHECK(cudaEventElapsedTime(&ms,a,b));
      printf("%d,%d,%d,%d,%.7f\n",Kind,Width,mode,count,ms*1e6/groups);
    }
  }
  CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
}
template<int Kind,int Width,int mode>
void series(){
  measure<Kind,Width,mode,1>(); measure<Kind,Width,mode,4>();
  measure<Kind,Width,mode,16>(); measure<Kind,Width,mode,64>();
}
template<int Kind,int Width>
void sweep(){
  series<Kind,Width,0>(); series<Kind,Width,1>();
  if constexpr(Kind>=2) series<Kind,Width,2>();
}
int main(){
  sweep<0,64>(); sweep<1,64>(); sweep<2,64>(); sweep<3,64>();
  sweep<0,16>(); sweep<1,16>(); sweep<2,16>(); sweep<3,16>();
  sweep<0,8>(); sweep<1,8>(); sweep<2,8>(); sweep<3,8>();
  sweep<0,32>(); sweep<1,32>(); sweep<2,32>(); sweep<3,32>();
}
