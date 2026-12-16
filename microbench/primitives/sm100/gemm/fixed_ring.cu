// Single-CTA CuTe ring primitive. Independent tile addresses and loop counts;
// no GEMM output or library GEMM is used to measure pipeline service.
#include "sm100.cuh"
#include <cuda_profiler_api.h>
enum class Probe { copy, mma, joint, cache, empty };
template<int S, bool Trace, class AT, class BT, class MA, class TA, class TB, class LA, class LB>
__global__ __launch_bounds__(128) void ring_probe(AT a, BT b, MA mma,
 CUTE_GRID_CONSTANT TA const ta, CUTE_GRID_CONSTANT TB const tb, LA la, LB lb,
 BF* out, unsigned long long* stats, int m, int n, int steps, bool repeat, Probe mode) {
  extern __shared__ char raw[];
  auto& sh=*reinterpret_cast<Storage<LA,LB,S>*>(raw);
  int ci=blockIdx.x, nt=(n+63)/64, tm=ci/nt, tn=ci%nt;
  bool warp0=threadIdx.x<32, elected=elect_one_sync();
  bool loading=mode!=Probe::mma && mode!=Probe::empty;
  bool computing=mode==Probe::joint || mode==Probe::mma;
  auto sa=make_tensor(make_smem_ptr(sh.a.begin()),LA{});
  auto sb=make_tensor(make_smem_ptr(sh.b.begin()),LB{});
  auto cta=mma.get_slice(_0{});
  auto tiler=make_shape(_128{},_64{},_64{});
  auto ga=local_tile(a,tiler,make_coord(tm,tn,_),Step<_1,X,_1>{});
  auto gb=local_tile(b,tiler,make_coord(tm,tn,_),Step<X,_1,_1>{});
  auto ca=cta.partition_A(ga); auto cb=cta.partition_B(gb);
  auto [tga,tsa]=tma_partition(ta,_0{},make_layout(_1{}),group_modes<0,3>(sa),group_modes<0,3>(ca));
  auto [tgb,tsb]=tma_partition(tb,_0{},make_layout(_1{}),group_modes<0,3>(sb),group_modes<0,3>(cb));
  auto ident=make_identity_tensor(make_shape(_128{},_64{}));
  auto acc=cta.make_fragment_C(cta.partition_C(ident));
  auto ra=cta.make_fragment_A(sa); auto rb=cta.make_fragment_B(sb);
  TMEM::Allocator1Sm alloc;
  if(warp0)alloc.allocate(64,&sh.tmem);
  __syncthreads();acc.data()=sh.tmem;
  if(warp0 && elected) {
    initialize_barrier(sh.mma,1);
    for(int s=0;s<S;++s)initialize_barrier(sh.tma[s],1);
  }
  if(mode==Probe::mma) {
    for(int i=threadIdx.x;i<cosize_v<LA>;i+=128)sh.a.begin()[i]=cutlass::bfloat16_t(.125f);
    for(int i=threadIdx.x;i<cosize_v<LB>;i+=128)sh.b.begin()[i]=cutlass::bfloat16_t(.125f);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
  }
  cluster_sync();
  auto load=[&](int j) {
    int slot=j%S, address=repeat?0:j;
    if(warp0 && elected) {
      set_barrier_transaction_bytes(sh.tma[slot],24576);
      copy(ta.with(sh.tma[slot]),tga(_,address),tsa(_,slot));
      copy(tb.with(sh.tma[slot]),tgb(_,address),tsb(_,slot));
    }
  };
  auto stamp=[](){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;};
  unsigned long long t0=stamp();
  if(loading)for(int j=0;j<min(S,steps);++j)load(j);
  mma.accumulate_=UMMA::ScaleOut::Zero;
  for(int j=0;j<steps && mode!=Probe::empty;++j) {
    int slot=j%S;
    bool sample=Trace && !threadIdx.x && (j==0 || j==steps/2 || j==steps-1);
    unsigned long long submitted=sample?stamp():0;
    if(loading)wait_barrier(sh.tma[slot],(j/S)&1);
    unsigned long long ready=sample?stamp():0;
    if(computing) {
      if(warp0)for(int kb=0;kb<4;++kb){
        gemm(mma,ra(_,_,kb,slot),rb(_,_,kb,slot),acc);
        mma.accumulate_=UMMA::ScaleOut::One;
      }
      if(warp0)cutlass::arch::umma_arrive(&sh.mma);
      wait_barrier(sh.mma,j&1);
    }
    __syncthreads();
    unsigned long long release=sample?stamp():0;
    if(loading && j+S<steps)load(j+S);
    if(sample){
      auto dst=stats+ci*16+3+4*(j==0?0:j==steps-1?2:1);
      dst[0]=submitted-t0;dst[1]=ready-t0;dst[2]=release-t0;dst[3]=stamp()-t0;
    }
  }
  unsigned long long end=stamp();
  if(computing) {
    auto t2r=make_tmem_copy(SM100_TMEM_LOAD_16dp256b2x{},acc);
    auto thr=t2r.get_slice(threadIdx.x);
    auto regs=make_tensor<float>(shape(thr.partition_D(cta.partition_C(ident))));
    copy(t2r,thr.partition_S(acc),regs);
    asm volatile("tcgen05.wait::ld.sync.aligned;":::"memory");
    if(!threadIdx.x)stats[ci*16+1]=__float_as_uint(regs(0));
  } else if(loading && !threadIdx.x) {
    int slot=(steps-1)%S;
    stats[ci*16+1]=__float_as_uint(float(sh.a.begin()[slot*(cosize_v<LA>/S)]));
  }
  if(mode==Probe::cache)for(int i=threadIdx.x;i<8192;i+=128) {
    int row=128*tm+i/64,col=64*tn+i%64;
    if(row<m && col<n)out[size_t(row)*n+col]=__float2bfloat16(float((i*73+ci)%1021)/1024);
  }
  if(!threadIdx.x)stats[ci*16]=end-t0;
  __syncthreads();
  if(warp0){alloc.release_allocation_lock();alloc.free(sh.tmem,64);}
}

template<int S,bool Trace>
int run(Args const& args, Probe mode) {
  int m=args.i("m"),n=args.i("n"),steps=args.i("steps"),k=steps*64;
  bool repeat=args.i("repeat"), cold=args.i("cold");
  if(m<1||n<1||steps<1)throw std::runtime_error("invalid geometry");
  int grid=((m+127)/128)*((n+63)/64);
  Buffer<BF>a(size_t(m)*k),b(size_t(n)*k),out(size_t(m)*n);
  Buffer<unsigned long long>stats(size_t(grid)*16);
  initialize_bf<<<256,256,0,bench_stream>>>(a.p,a.n,17);
  initialize_bf<<<256,256,0,bench_stream>>>(b.p,b.n,31);
  CUDA(cudaMemsetAsync(stats.p,0,stats.n*8,bench_stream));
  auto [mma,la,lb,ta,tb,at,bt]=Instance<1,64,64,S,false>::setup(a.p,b.p,m,n,k);
  auto kernel=ring_probe<S,Trace,decltype(at),decltype(bt),decltype(mma),decltype(ta),decltype(tb),decltype(la),decltype(lb)>;
  size_t smem=sizeof(Storage<decltype(la),decltype(lb),S>);
  CUDA(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
  auto launch=[&](){
    cutlass::ClusterLaunchParams params={dim3(grid),dim3(128),dim3(1),int(smem)};
    params.cuda_stream=bench_stream;
    auto status=cutlass::launch_kernel_on_cluster(params,(void const*)kernel,at,bt,mma,ta,tb,la,lb,out.p,stats.p,m,n,steps,repeat,mode);
    if(status!=cutlass::Status::kSuccess)throw std::runtime_error("cluster launch failed");
  };
  cudaDeviceProp dev;CUDA(cudaGetDeviceProperties(&dev,0));
  Buffer<float> evict(cold?size_t(dev.l2CacheSize):1),sink(4096);
  std::function<void()> prepare;
  if(cold){CUDA(cudaMemsetAsync(evict.p,0,evict.n*4,bench_stream));prepare=[&](){evict_kernel<<<4096,256,0,bench_stream>>>(evict.p,evict.n,sink.p);};}
  Timing timing;
  if(args.i("counter")){
    launch();launch();if(cold)prepare();CUDA(cudaStreamSynchronize(bench_stream));
    CUDA(cudaProfilerStart());launch();CUDA(cudaStreamSynchronize(bench_stream));CUDA(cudaProfilerStop());
  }else timing=measure(launch,4,13,8,prepare);
  std::vector<unsigned long long> data(stats.n);CUDA(cudaMemcpy(data.data(),stats.p,stats.n*8,cudaMemcpyDeviceToHost));
  bool correct=true;
  if(mode!=Probe::empty){
    std::vector<BF> ar(k),br(k);
    CUDA(cudaMemcpy(ar.data(),a.p,k*sizeof(BF),cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(br.data(),b.p,k*sizeof(BF),cudaMemcpyDeviceToHost));
    float expected=0;
    if(mode==Probe::joint)for(int j=0;j<steps;j++)for(int i=0;i<64;i++){int idx=(repeat?0:64*j)+i;expected+=__bfloat162float(ar[idx])*__bfloat162float(br[idx]);}
    if(mode==Probe::mma)expected=steps;
    if(mode==Probe::copy || mode==Probe::cache)expected=__bfloat162float(ar[(repeat?0:steps-1)*64]);
    uint32_t bits=data[1];float got;memcpy(&got,&bits,4);correct=std::abs(expected-got)<.005f*(1+std::abs(expected));
    if(mode==Probe::cache){
      BF last;CUDA(cudaMemcpy(&last,out.p+out.n-1,sizeof(BF),cudaMemcpyDeviceToHost));
      int i=((m-1)%128)*64+(n-1)%64;
      correct=correct && __bfloat162float(last)==__bfloat162float(__float2bfloat16(float((i*73+grid-1)%1021)/1024));
    }
  }
  std::cout<<"{\"correct\":"<<(correct?"true":"false")<<",\"grid\":"<<grid<<",";timing.json();
  std::cout<<",\"body_ns\":[";
  for(int i=0;i<grid;i++)std::cout<<(i?",":"")<<data[i*16];
  std::cout<<"],\"trace_ns\":[";
  if(Trace)for(int i=0;i<grid;i+=13){if(i)std::cout<<',';std::cout<<'['<<i;for(int v=3;v<15;v++)std::cout<<','<<data[i*16+v];std::cout<<']';}
  std::cout<<"]}\n";return correct?0:3;
}
int request(int argc,char**argv){try{
 Args args(argc,argv);if(!bench_stream)CUDA(cudaStreamCreate(&bench_stream));warm_gpu();
 auto mode=std::map<std::string,Probe>{{"copy",Probe::copy},{"joint",Probe::joint},{"mma",Probe::mma},{"cache",Probe::cache},{"empty",Probe::empty}}.at(args.s("mode"));
 int s=args.i("stages");if(s!=2 && s!=3)throw std::runtime_error("invalid stages");
 if(args.i("trace"))return s==2?run<2,true>(args,mode):run<3,true>(args,mode);
 return s==2?run<2,false>(args,mode):run<3,false>(args,mode);
 }catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 2;}}
int main(int argc,char**argv){return worker_main(argc,argv,request);}
