// Same grid-stride kernel as the event-timed run. Only profiled kernels are marked.
#define main original_memory
#include "memory.cu"
#undef main

template<bool shared>
__global__ void duplicate(const uint4* src, unsigned* sink, int n) {
    unsigned checksum=0;
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    for(int i=id;i<n;i+=blockDim.x*gridDim.x){
        int j=shared ? i/512*256 + i%256 : i;
        uint4 v=src[j];
        checksum+=v.x ^ v.y ^ v.z ^ v.w;
    }
    sink[id]=checksum;
}

int main(){
    unsigned* sink;
    uint4 *src,*dst;
    int n=512*65536;
    CHECK(cudaMalloc(&src,16*n));
    CHECK(cudaMalloc(&dst,16*n));
    CHECK(cudaMalloc(&sink,592*256*sizeof(unsigned)));
    initialize<<<512,256>>>(src,n);
    CHECK(cudaDeviceSynchronize());
    for(int mib:{32,64,96,128}) for(int banks:{1,2,4})
        sample<0>(src,dst,sink,592,mib,banks,true);
    // Warm a dirty cyclic write set, then measure the next complete sweep.
    for(int mib:{32,256}) sample<1>(src,dst,sink,592,mib,1,true);
    for(int repeated:{0,1}){
        stream_probe<0><<<592,256>>>(src,dst,sink,n);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStart());
        if(repeated) duplicate<true><<<592,256>>>(src,sink,64*65536);
        else duplicate<false><<<592,256>>>(src,sink,64*65536);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        unsigned check,expected=0;
        CHECK(cudaMemcpy(&check,sink,4,cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<64*65536;i+=592*256){
            unsigned j=repeated ? i/2 : i;
            expected+=(j*2654435761u)^(j^12345u)^~j^j;
        }
        if(check!=expected)return 4;
    }
    CHECK(cudaFree(src));
    CHECK(cudaFree(dst));
    CHECK(cudaFree(sink));
    return 0;
}
