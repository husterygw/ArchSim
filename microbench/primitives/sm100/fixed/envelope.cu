// Matched CUDA event boundaries. No tensor operands or GPU workloads.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CHECK(call) do {auto err=(call); if(err!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(err));std::exit(3);}}while(0)
__global__ void idle(){asm volatile("");}
int main(){
 cudaEvent_t begin,end;cudaStream_t stream;
 CHECK(cudaEventCreate(&begin));CHECK(cudaEventCreate(&end));
 CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
 for(int n=1;n<=32;n*=2){
   cudaGraph_t graph; cudaGraphExec_t exec;
   CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
   for(int i=0;i<n;i++)idle<<<1,32,0,stream>>>();
   CHECK(cudaStreamEndCapture(stream,&graph)); CHECK(cudaGraphInstantiate(&exec,graph,0));
   printf("%d",n);
   for(int j=0;j<110;j++){
     CHECK(cudaEventRecord(begin,stream));CHECK(cudaGraphLaunch(exec,stream));CHECK(cudaEventRecord(end,stream));CHECK(cudaEventSynchronize(end));
     float ms;CHECK(cudaEventElapsedTime(&ms,begin,end));
     if(j>=80)printf(" %.1f",ms*1e6);
   }
   puts("");CHECK(cudaGraphExecDestroy(exec));CHECK(cudaGraphDestroy(graph));
 }
}
