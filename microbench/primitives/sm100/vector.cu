// nvcc -O3 -arch=sm_100a -std=c++17 vector.cu -o vector
// Independent primitive loops. No vLLM operators or inference shapes.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <array>
#define CHECK(x) do {auto rc=(x); if(rc!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(rc));exit(1);}} while(0)

enum Probe { Touch, Fma, Copy, Dependent, Issue, Strided };
template<Probe p>
__global__ void step(float *out, const float *in, int n) {
    int i=threadIdx.x + blockIdx.x * blockDim.x;
    if constexpr(p==Strided){
        // Traverse the columns of row-major input, deinterleave into two outputs.
        int start = ((blockIdx.x % n)*32 + blockIdx.x/n)*256 + threadIdx.x;
        int index = ((blockIdx.x % n)*32 + blockIdx.x/n)*128 + threadIdx.x;
        out[index]=in[start];
        out[index+n*4096]=in[start+128];
        return;
    }
    if constexpr(p==Issue){
        reinterpret_cast<unsigned short*>(out)[i]=reinterpret_cast<const unsigned short*>(in)[i];
        return;
    }
    if constexpr(p==Dependent){
        int j=i;
        for(int t=0;t<n;t++) j=reinterpret_cast<const volatile int*>(in)[j]&65535;
        reinterpret_cast<int*>(out)[i]=j;
        return;
    }
    if constexpr(p==Copy) {
        for(int j=0;j<n;j++){
            int at=i+j*blockDim.x*gridDim.x;
            reinterpret_cast<float4*>(out)[at]=reinterpret_cast<const float4*>(in)[at];
        }
        return;
    }
    float a=in[i];
    #pragma unroll 4
    for(int j=0;j<n;j++){
        if constexpr(p==Fma) a=__fmaf_rn(a,0.997f,0.002f);
    }
    out[i]=a;
}

template<Probe p>
void measure(const char *name, int blocks, int threads, int n, cudaStream_t s, float *out, float *in){
    const int batch=16;
    cudaGraph_t g;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
    for(int i=0;i<batch;i++) step<p><<<blocks,threads,0,s>>>(out,in,n);
    CHECK(cudaStreamEndCapture(s,&g));
    CHECK(cudaGraphInstantiate(&exec,g,0));
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    for(int i=0;i<4;i++) CHECK(cudaGraphLaunch(exec,s));
    std::array<float,9> t;
    for(float &v:t){
        CHECK(cudaEventRecord(a,s));
        for(int i=0;i<5;i++) CHECK(cudaGraphLaunch(exec,s));
        CHECK(cudaEventRecord(b,s)); CHECK(cudaEventSynchronize(b));
        CHECK(cudaEventElapsedTime(&v,a,b));
        v*=1000.f/(5*batch);
    }
    std::sort(t.begin(),t.end());
    printf("%s,%d,%d,%d,%.7f\n",name,blocks,threads,n,t[4]);
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
    CHECK(cudaGraphExecDestroy(exec)); CHECK(cudaGraphDestroy(g));
}
int main(){
    cudaDeviceProp d;
    CHECK(cudaGetDeviceProperties(&d,0));
    if (d.major!=10 || d.minor!=0 || d.multiProcessorCount!=148) return 2;
    float *a,*b;
    cudaStream_t s;
    CHECK(cudaStreamCreate(&s));
    CHECK(cudaMalloc(&a,1<<29)); CHECK(cudaMalloc(&b,1<<29));
    CHECK(cudaMemset(a,63,1<<29));
    CHECK(cudaDeviceSynchronize());
    puts("primitive,blocks,threads,steps,us");
    for(int repeat=0;repeat<3;repeat++){
        for(int rows:{256,512,1024,2048,3072,4096,6144,8192})
            measure<Strided>("strided",32*rows,128,rows,s,b,a);
        for(int steps:{1,2,4,8,16,32}) {
            measure<Dependent>("dependent",32,128,steps,s,b,a);
            measure<Issue>("issue",148*16*steps,128,1,s,b,a);
        }
        for(int blocks:{1,32,148,1184,2368}) measure<Touch>("touch",blocks,256,0,s,b,a);
        for(int n:{32,64,96,128,192,256}){
            int blocks=148*16;
            measure<Fma>("alu",blocks,256,n,s,b,a);
        }
        for(int n:{1,2,3,4,6,8,16,24,32}){
            measure<Copy>("row",1,1024,n,s,b,a);
            measure<Copy>("stream",148,256,n,s,b,a);
        }
        for(int n:{1,2,3,4,6,8,16}){
            measure<Copy>("l2",148*4,256,n,s,b,a);
            measure<Copy>("hbm",148*16,256,n+16,s,b,a);
        }
    }
    CHECK(cudaFree(a)); CHECK(cudaFree(b)); CHECK(cudaStreamDestroy(s));
}
