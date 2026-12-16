// Matched launch, local online reduction, load/store and scalar controls.
#include <initializer_list>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#define OK(cmd) do{cudaError_t err=(cmd);if(err!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(err));exit(1);}}while(false)
__global__ void control(int mode, int steps, float4 *data,float *sink){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 float a=(threadIdx.x%7)*.0625f,b=a,c=a,d=a;
 for(int j=0;j<steps;j++){
  if(mode==1){
   a=exp2f(-a);b=exp2f(-b);c=exp2f(-c);d=exp2f(-d);
  }else if(mode==2){
   float r=fmaxf(fmaxf(a,b),fmaxf(c,d));
   for(int k=16;k;k>>=1)r=fmaxf(r,__shfl_xor_sync(0xffffffff,r,k));
   a=exp2f(a-r);b=exp2f(b-r);c=exp2f(c-r);d=exp2f(d-r);
   float t=a+b+c+d;
   for(int k=16;k;k>>=1)t+=__shfl_xor_sync(0xffffffff,t,k);
   a/=t;b/=t;c/=t;d/=t;
  }else if(mode==3){
   data[long(j)*gridDim.x*blockDim.x+id]=make_float4(a,b,c,d);
  }else if(mode==4){
   a=__fmaf_rn(-a,.98f,.9f);b=__fmaf_rn(-b,.98f,.9f);c=__fmaf_rn(-c,.98f,.9f);d=__fmaf_rn(-d,.98f,.9f);
  }
 }
 sink[id]=a+b+c+d;
}
int main(){
 float4* data;float* sink;
 OK(cudaMalloc(&data,512ul<<20));OK(cudaMalloc(&sink,4*148*128));
 cudaStream_t s;OK(cudaStreamCreate(&s));
 cudaEvent_t a,b;OK(cudaEventCreate(&a));OK(cudaEventCreate(&b));
 for(int mode=0;mode<=4;mode++)for(int blocks:{1,32,148})for(int steps:{32,96,160}){
  cudaGraph_t g;cudaGraphExec_t exec;
  OK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
  for(int i=0;i<16;i++)control<<<blocks,128,0,s>>>(mode,steps,data,sink);
  OK(cudaStreamEndCapture(s,&g));OK(cudaGraphInstantiate(&exec,g,0));
  printf("%d %d %d",mode,blocks,steps);
  for(int i=0;i<35;i++){
   OK(cudaEventRecord(a,s));OK(cudaGraphLaunch(exec,s));OK(cudaEventRecord(b,s));OK(cudaEventSynchronize(b));
   float ms;OK(cudaEventElapsedTime(&ms,a,b));if(i>=5)printf(" %.4f",ms*1e6/16);
  }
  puts("");float v;OK(cudaMemcpy(&v,sink+1,4,cudaMemcpyDeviceToHost));if(!std::isfinite(v)||v<=0)return 2;
  OK(cudaGraphExecDestroy(exec));OK(cudaGraphDestroy(g));
 }
}
