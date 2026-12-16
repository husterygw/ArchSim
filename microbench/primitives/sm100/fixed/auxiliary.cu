#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdio>
#include <cmath>
#include <initializer_list>
using BF=__nv_bfloat16;
__global__ void silu_gate(BF* y,const BF* x,int n,int total){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<total){
    int j=i/n*(2*n)+i%n;
    float v=float(x[j]);
    y[i]=BF(v/(1.0f+expf(-v))*float(x[j+n]));
 }
}

#define OK(f) do{if((f)!=cudaSuccess)return 2;}while(0)
int main(){
 BF *x,*y;OK(cudaMalloc(&x,4*4194304));OK(cudaMalloc(&y,2*4194304));OK(cudaMemset(x,0,4*4194304));
 cudaStream_t s;OK(cudaStreamCreate(&s));
 cudaEvent_t a,b;OK(cudaEventCreate(&a));OK(cudaEventCreate(&b));
 for(int n:{4096,262144,1048576,4194304}){
  cudaGraph_t g;cudaGraphExec_t exec;
  OK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
  for(int i=0;i<16;i++)silu_gate<<<(n+255)/256,256,0,s>>>(y,x,256,n);
  OK(cudaStreamEndCapture(s,&g));OK(cudaGraphInstantiate(&exec,g,0));
  printf("%d",n);
  for(int i=0;i<35;i++){
   OK(cudaEventRecord(a,s));OK(cudaGraphLaunch(exec,s));OK(cudaEventRecord(b,s));OK(cudaEventSynchronize(b));
   float ms;OK(cudaEventElapsedTime(&ms,a,b));if(i>=5)printf(" %.5f",ms*1e6/16);
  }
  BF v;OK(cudaMemcpy(&v,y,sizeof(v),cudaMemcpyDeviceToHost));if(float(v)!=0)return 3;
  puts("");OK(cudaGraphExecDestroy(exec));OK(cudaGraphDestroy(g));
 }
}
