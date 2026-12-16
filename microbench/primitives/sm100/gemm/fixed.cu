#include "sm100.cuh"
#ifdef PHASE_PRIMITIVE
#include <cuda_profiler_api.h>
#endif
#ifndef GROUP
#define GROUP 1
#define CONFIG_BN 128
#define CONFIG_BK 64
#define STAGES 3
#define PERSISTENT 0
#endif
__global__ void reduce_partial(float const* partial,BF* out,size_t n,int split) {
 for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){float v=0;for(int s=0;s<split;s++)v+=partial[size_t(s)*n+i];out[i]=__float2bfloat16(v);}
}
int request(int argc,char**argv) {
 try {
  std::cout<<std::setprecision(12);Args arg(argc,argv);CUDA(cudaSetDevice(arg.i("device",0)));if(!bench_stream)CUDA(cudaStreamCreate(&bench_stream));
  auto name=arg.s("mode","main");if(name=="inventory"){inventory();return 0;}warm_gpu();
  std::map<std::string,int> modes={{"mix",MIX},{"store",STORE},{"independent",INDEPENDENT},{"main",MAIN},{"mma",MMA},{"copy",COPY},{"skeleton",SKELETON},{"epilogue",EPILOGUE},{"scheduler",SCHEDULER}};
  if(!modes.count(name))throw std::runtime_error("unknown mode");int mode=modes.at(name);
  int steps=arg.i("steps",256),split=arg.i("split",1),batch=arg.i("batch",16);
  int m=arg.i("m",GROUP*128),n=arg.i("n",CONFIG_BN),k=arg.i("k",mode==COPY?steps*CONFIG_BK:CONFIG_BK);
  if(m<1||n<1||k<1||k%8||split<1||steps<1||batch<1)throw std::runtime_error("invalid dimensions; K must be multiple of 8");
  int pitch=arg.i("pitch",k);
  if(pitch<k || pitch%8)throw std::runtime_error("invalid physical BF16 row stride");
  Buffer<BF>a(size_t(m)*pitch),b(size_t(n)*pitch),out(size_t(m)*n);
  Buffer<float>partial(split>1?size_t(m)*n*split:1);
  int maxblocks=std::max(4096,((m+127)/128)*((n+63)/64)*split*2);
  #ifdef SAMPLE_TILE_WAITS
  Buffer<unsigned long long>stats(size_t(maxblocks)*16);
#else
  Buffer<unsigned long long>stats(size_t(maxblocks)*4);
#endif
  initialize_bf<<<1024,256,0,bench_stream>>>(a.p,a.n,17);initialize_bf<<<1024,256,0,bench_stream>>>(b.p,b.n,31);CUDA(cudaMemset(out.p,0,out.n*sizeof(BF)));CUDA(cudaMemset(stats.p,0,stats.n*sizeof(unsigned long long)));
  Manifest manifest;
  auto main=Instance<GROUP,CONFIG_BN,CONFIG_BK,STAGES,PERSISTENT>::launcher(a.p,b.p,out.p,partial.p,stats.p,m,n,k,split,mode,steps,batch,arg.i("clusters",0),manifest,pitch);
  auto launch=[&](){main();if(mode==MAIN && split>1)reduce_partial<<<std::min(4096,(m*n+255)/256),256,0,bench_stream>>>(partial.p,out.p,out.n,split);};
  Error err{0,0,true};
  #ifndef PHASE_LOOP_ONLY
  if(mode==MAIN) {
   Buffer<float>ref(size_t(m)*n);cublasHandle_t h;BLAS(cublasCreate(&h));reference(h,a.p,b.p,ref.p,m,n,k,pitch);launch();CUDA(cudaDeviceSynchronize());err=check(out.p,ref.p,out.n);BLAS(cublasDestroy(h));
   if(!err.correct){std::cerr<<"incorrect: NRMS="<<err.nrms<<" max_relative="<<err.max_relative<<"\n";return 3;}
  }
  #endif
  cudaDeviceProp dev;CUDA(cudaGetDeviceProperties(&dev,0));Buffer<float>evict(size_t(dev.l2CacheSize)*4/sizeof(float)),evict_sink(4096);CUDA(cudaMemset(evict.p,0,evict.n*sizeof(float)));
  std::function<void()>prepare;if(arg.s("cache","hot")=="cold")prepare=[&](){evict_kernel<<<4096,256,0,bench_stream>>>(evict.p,evict.n,evict_sink.p);};
  auto t=measure(launch,arg.i("warmup",20),arg.i("samples",30),arg.i("repeats",0),prepare);
  #ifdef PHASE_PRIMITIVE
  if(arg.i("counter")){if(prepare)prepare();CUDA(cudaStreamSynchronize(bench_stream));
   CUDA(cudaProfilerStart());launch();CUDA(cudaStreamSynchronize(bench_stream));CUDA(cudaProfilerStop());}
  #endif
  std::vector<unsigned long long>st(size_t(manifest.grid_clusters)*GROUP*4);CUDA(cudaMemcpy(st.data(),stats.p,st.size()*sizeof(st[0]),cudaMemcpyDeviceToHost));
  std::vector<double>cycles,nanos;for(size_t i=0;i<st.size();i+=4){cycles.push_back(double(st[i]));nanos.push_back(double(st[i+1]));}
  bool primitive_correct=true;
  if(mode==MMA||mode==MIX||mode==INDEPENDENT||mode==EPILOGUE){float value;uint32_t bits=uint32_t(st[2]);memcpy(&value,&bits,4);float expected=(mode==EPILOGUE?1:steps)*CONFIG_BK/(mode==INDEPENDENT?2:1)*0.015625f;primitive_correct=std::abs(value-expected)<std::max(1e-3f,expected*1e-5f);}
  #if defined(PHASE_PRIMITIVE) || defined(PHASE_LOOP_ONLY)
  if(mode==MIX || mode==MAIN){
   std::vector<BF> ar(k),br(k);CUDA(cudaMemcpy(ar.data(),a.p,k*sizeof(BF),cudaMemcpyDeviceToHost));
   CUDA(cudaMemcpy(br.data(),b.p,k*sizeof(BF),cudaMemcpyDeviceToHost));
   double expected=0;
   for(int j=0;j<steps;j++)for(int i=0;i<CONFIG_BK;i++){
    int off=(j%(k/CONFIG_BK))*CONFIG_BK+i;
    expected+=__bfloat162float(ar[off])*__bfloat162float(br[off])*batch;
   }
   float got;uint32_t bits=uint32_t(st[2]);memcpy(&got,&bits,4);
   primitive_correct=std::abs(got-expected)<.005*(1+std::abs(expected));
  }
  #endif
  if(mode==STORE){BF value;CUDA(cudaMemcpy(&value,out.p,sizeof(BF),cudaMemcpyDeviceToHost));primitive_correct=__bfloat162float(value)==CONFIG_BK*0.015625f;}
  if(mode==COPY){BF value;CUDA(cudaMemcpy(&value,a.p+((steps-1)%(k/CONFIG_BK))*CONFIG_BK,sizeof(BF),cudaMemcpyDeviceToHost));uint32_t bits=st[2];float got;memcpy(&got,&bits,sizeof(got));primitive_correct=got==__bfloat162float(value);}
  #ifdef PHASE_LOOP_ONLY
  const char* role="primitive";
  #else
  const char* role=mode==MAIN?"validation":"primitive";
  #endif
  std::cout<<"{\"role\":\""<<role<<"\",\"primitive\":\""<<name<<"\",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k
   <<",\"split_k\":"<<split<<",\"steps\":"<<steps<<",\"batch\":"<<batch<<",\"cache\":\""<<arg.s("cache","hot")<<"\",\"correct\":"<<(err.correct&&primitive_correct?"true":"false")
   <<",\"nrms\":"<<err.nrms<<",\"max_relative_error\":"<<err.max_relative<<',';
  #ifdef SAMPLE_TILE_WAITS
  const int blocks=manifest.grid_clusters*GROUP;
  std::vector<unsigned long long>waits(size_t(blocks)*12);
  CUDA(cudaMemcpy(waits.data(),stats.p+blocks*4,waits.size()*sizeof(waits[0]),cudaMemcpyDeviceToHost));
  std::cout<<"\"tile_wait_cycles\":[";
  for(int block=0;block<blocks;block+=13)for(int pos=0;pos<3;++pos){
   if(block || pos)std::cout<<',';
   auto v=waits.data()+(block*3+pos)*4;
   std::cout<<'['<<block<<','<<pos<<','<<v[0]<<','<<v[1]<<','<<v[2]<<','<<v[3]<<']';
  }
  std::cout<<"],";
#endif
  manifest.json();std::cout<<',';t.json();std::cout<<",\"cta_cycles\":";array_json(cycles);std::cout<<",\"cta_ns\":";array_json(nanos);std::cout<<"}\n";
  return primitive_correct?0:3;
 }catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 2;}
}
int main(int argc,char**argv){return worker_main(argc,argv,request);}
