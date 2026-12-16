// Device-event windows. One 16-byte vector per lane, aligned contiguous requests.
// Different portions of the working set are selected by the bank index.
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(op) do { auto rc = (op); if(rc != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #op, cudaGetErrorString(rc)); exit(2); } } while (0)

__global__ void initialize(uint4* data, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    data[i] = make_uint4(i * 2654435761u, i ^ 12345, ~i, i);
}

template<int mode>
__global__ void stream_probe(const uint4* src, uint4* dst, unsigned* sink, int n) {
  int lane = threadIdx.x + blockDim.x * blockIdx.x;
  unsigned sum = 0;
  for (int i = lane; i < n; i += blockDim.x * gridDim.x) {
    uint4 v;
    if constexpr (mode == 1) v = make_uint4(i * 2654435761u, i ^ 12345, ~i, i);
    else asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(src+i) : "memory");
    if constexpr (mode != 0) dst[i] = v;
    else sum += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (mode == 0 && threadIdx.x == 0) sink[blockIdx.x] = sum;
}

template<int mode>
void sample(uint4* src, uint4* dst, unsigned* sink, int blocks, int mib, int banks, bool counter) {
  const int n = mib * 65536;
  auto launch = [&](int bank) {
    stream_probe<mode><<<blocks,256>>>(src + bank*n, dst, sink, n);
  };
  for (int j = 0; j < 8; ++j) launch(j % banks);
  CHECK(cudaDeviceSynchronize());
  if (counter) {
    CHECK(cudaProfilerStart());
    launch(0);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaProfilerStop());
    return;
  }
  cudaEvent_t start, end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&end));
  constexpr int repeats = 16;
  for (int w = 0; w < 11; ++w) {
    CHECK(cudaEventRecord(start));
    for (int j = 0; j < repeats; ++j) launch(j % banks);
    CHECK(cudaEventRecord(end));
    CHECK(cudaEventSynchronize(end));
    float ms;
    CHECK(cudaEventElapsedTime(&ms,start,end));
    printf("%d,%d,%d,%d,%d,%.9g\n",mode,blocks,mib,banks,w,ms*1000.0/repeats);
  }
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(end));
  if (mode == 0) {
    std::vector<unsigned> host(blocks);
    CHECK(cudaMemcpy(host.data(),sink,blocks*sizeof(unsigned),cudaMemcpyDeviceToHost));
    for (int b = 0; b < blocks; ++b) {
      unsigned expected = 0;
      for (int i = b*256; i < n; i += blocks*256) {
        unsigned j = i + (repeats-1)%banks*n;
        expected += (j * 2654435761u) ^ (j ^ 12345) ^ ~j ^ j;
      }
      if (host[b] != expected) exit(4);
    }
  } else {
    for (int i : {0,n/2,n-1}) {
      uint4 v;
      CHECK(cudaMemcpy(&v,dst+i,sizeof(v),cudaMemcpyDeviceToHost));
      if (v.x != i*2654435761u || v.y != (i^12345u) || v.z != ~unsigned(i) || v.w != unsigned(i)) exit(4);
    }
  }
}

int main(int argc, char** argv) {
  const int n = 512*65536;
  uint4 *src,*dst;
  unsigned* sink;
  CHECK(cudaMalloc(&src,16*n));
  CHECK(cudaMalloc(&dst,16*n));
  CHECK(cudaMalloc(&sink,4096));
  initialize<<<512,256>>>(src,n);
  CHECK(cudaDeviceSynchronize());
  if (argc == 3) {
    const int banks = atoi(argv[2]);
    if (banks != 1 && banks != 4) return 2;
    sample<0>(src,dst,sink,592,64,banks,true);
    return 0;
  }
  puts("mode,blocks,mib,banks,window,us");
  for (int blocks : {148,222,296,444,592}) {
    for (int mib : {16,512}) {
      sample<0>(src,dst,sink,blocks,mib,1,false);
      sample<1>(src,dst,sink,blocks,mib,1,false);
      sample<2>(src,dst,sink,blocks,mib,1,false);
    }
  }
  for (int mib : {32,64,96,128})
    for (int banks : {1,2,4}) sample<0>(src,dst,sink,592,mib,banks,false);
  CHECK(cudaFree(sink));
  CHECK(cudaFree(dst));
  CHECK(cudaFree(src));
}
