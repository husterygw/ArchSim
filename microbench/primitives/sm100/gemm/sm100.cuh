#pragma once
// CuTe partitioning and barrier protocol adapted from NVIDIA CUTLASS's
// examples/cute/tutorial/blackwell/{01,02,04}_mma*_sm100.cu (BSD-3-Clause).
// See third_party/cutlass/LICENSE.txt and THIRD_PARTY_NOTICES.md.
#include "common.cuh"
#include <cutlass/bfloat16.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/cluster_launch.hpp>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
using namespace cute;
enum Mode { MAIN=0, MMA=1, COPY=2, SKELETON=3, EPILOGUE=4, SCHEDULER=5, MIX=6, STORE=7, INDEPENDENT=8 };
struct Config { int group,bn,bk,stages,persistent; };
struct Manifest {
 int bm,bn,bk,stages,group,persistent,smem,regs,threads,tmem,resident,grid_clusters;
 void json() const {
  std::cout<<"\"manifest\":{\"bm\":"<<bm<<",\"bn\":"<<bn<<",\"bk\":"<<bk
  <<",\"stages\":"<<stages<<",\"group\":"<<group<<",\"persistent\":"<<persistent
  <<",\"smem_bytes\":"<<smem<<",\"registers_per_thread\":"<<regs<<",\"threads\":"<<threads
  <<",\"tmem_columns\":"<<tmem<<",\"resident_ctas\":"<<resident<<",\"grid_clusters\":"<<grid_clusters
  <<",\"cluster\":["<<group<<",1],\"scheduler\":\""<<(persistent?"static_grid_stride":"direct")<<"\"}";
 }
};
template<class LA,class LB,int S> struct Storage {
 alignas(128) ArrayEngine<cutlass::bfloat16_t,cosize_v<LA>> a;
 alignas(128) ArrayEngine<cutlass::bfloat16_t,cosize_v<LB>> b;
 alignas(16) uint64_t tma[S];
 alignas(16) uint64_t mma;
 alignas(16) uint32_t tmem;
};

template<int G,int BN,int BK,int S,bool Persistent,class SS,class AT,class BT,class MA,class TA,class TB,class LA,class LB>
__global__ __launch_bounds__(128)
void sm100_kernel(AT a,BT b,MA mma,CUTE_GRID_CONSTANT TA const ta,CUTE_GRID_CONSTANT TB const tb,
 LA la,LB lb,BF* out,float* partial,unsigned long long* stats,int m,int n,int k,int split,int mode,int steps,int batch) {
 constexpr int BM=G*128;
 extern __shared__ char raw[]; SS& sh=*reinterpret_cast<SS*>(raw);
 auto sa=make_tensor(make_smem_ptr(sh.a.begin()),LA{});
 auto sb=make_tensor(make_smem_ptr(sh.b.begin()),LB{});
 auto cluster_shape=make_shape(Int<G>{},_1{},_1{});
 auto cl=tiled_divide(make_layout(cluster_shape),make_tile(typename MA::AtomThrID{}));
 auto coord=cl.get_flat_coord(int(block_rank_in_cluster()));
 bool leader=get<0>(coord)==0,warp0=threadIdx.x<32,one=elect_one_sync();
 auto cta=mma.get_slice(get<0>(coord));
 auto ident=make_identity_tensor(make_shape(Int<BM>{},Int<BN>{}));
 auto tc=cta.partition_C(ident);
 auto acc=cta.make_fragment_C(tc);
 using Alloc=std::conditional_t<G==1,TMEM::Allocator1Sm,TMEM::Allocator2Sm>;
 Alloc alloc;
 constexpr int columns=BN<32?32:BN;
 if(warp0)alloc.allocate(mode==INDEPENDENT?2*columns:columns,&sh.tmem);
 __syncthreads();acc.data()=sh.tmem;
 if(warp0 && one) {
  initialize_barrier(sh.mma,1);
  for(int s=0;s<S;s++)initialize_barrier(sh.tma[s],1);
 }
 cluster_sync();
 using Load=std::conditional_t<(BN<32),SM100_TMEM_LOAD_16dp64b1x,SM100_TMEM_LOAD_16dp256b2x>;
 auto t2r=make_tmem_copy(Load{},acc);
 auto thr=t2r.get_slice(threadIdx.x);
 auto tacc=thr.partition_S(acc);
 auto tids=thr.partition_D(tc);
 auto racc=make_tensor<float>(shape(tids));
 auto ra=cta.make_fragment_A(sa); auto rb=cta.make_fragment_B(sb);
 uint16_t maska=create_tma_multicast_mask<2>(cl,coord);
 uint16_t maskb=create_tma_multicast_mask<1>(cl,coord);
 uint16_t maskc=create_tma_multicast_mask<0,1>(cl,coord)|create_tma_multicast_mask<0,2>(cl,coord);
 int mp=0,tp[S];for(int s=0;s<S;s++)tp[s]=0;
 int nt=(n+BN-1)/BN,mt=(m+BM-1)/BM,kt=(k+split*BK-1)/(split*BK);
 int clusters=gridDim.x/G,ci=blockIdx.x/G;
 int count=mode==MAIN?mt*nt*split:clusters;
 if(mode==MMA || mode==EPILOGUE || mode==MIX || mode==STORE || mode==INDEPENDENT) {
  for(int i=threadIdx.x;i<cosize_v<LA>;i+=128)sh.a.begin()[i]=cutlass::bfloat16_t(0.125f);
  for(int i=threadIdx.x;i<cosize_v<LB>;i+=128)sh.b.begin()[i]=cutlass::bfloat16_t(0.125f);
  __syncthreads();asm volatile("fence.proxy.async.shared::cta;" ::: "memory");cluster_sync();
 }
 unsigned long long start=clock64(),ns_start;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns_start));
 for(int tile=ci;tile<count;tile+=Persistent?clusters:count) {
  int sk=mode==MAIN?tile/(mt*nt):0,tm=mode==MAIN?(tile%(mt*nt))/nt:(ci/nt)%mt,tn=mode==MAIN?tile%nt:ci%nt;
  auto tiler=make_shape(Int<BM>{},Int<BN>{},Int<BK>{});
  auto ga=local_tile(a,tiler,make_coord(tm,tn,_),Step<_1,X,_1>{});
  auto gb=local_tile(b,tiler,make_coord(tm,tn,_),Step<X,_1,_1>{});
  auto ca=cta.partition_A(ga);auto cb=cta.partition_B(gb);
  auto [tga,tsa]=tma_partition(ta,get<2>(coord),make_layout(size<2>(cl)),group_modes<0,3>(sa),group_modes<0,3>(ca));
  auto [tgb,tsb]=tma_partition(tb,get<1>(coord),make_layout(size<1>(cl)),group_modes<0,3>(sb),group_modes<0,3>(cb));
  int bytes=G*(sizeof(make_tensor_like(tsa(_,0)))+sizeof(make_tensor_like(tsb(_,0))));
  auto load=[&](int i,int slot) {
   if(warp0 && one) {
    if(leader)set_barrier_transaction_bytes(sh.tma[slot],bytes);
    if constexpr(G==1) {
     copy(ta.with(sh.tma[slot]),tga(_,sk*kt+i%kt),tsa(_,slot));
     copy(tb.with(sh.tma[slot]),tgb(_,sk*kt+i%kt),tsb(_,slot));
    } else {
     copy(ta.with(sh.tma[slot],maska),tga(_,sk*kt+i%kt),tsa(_,slot));
     copy(tb.with(sh.tma[slot],maskb),tgb(_,sk*kt+i%kt),tsb(_,slot));
    }
   }
  };
  auto commit=[&]() {
   if(leader && warp0) {
    if constexpr(G==1)cutlass::arch::umma_arrive(&sh.mma);
    else cutlass::arch::umma_arrive_multicast_2x1SM(&sh.mma,maskc);
   }
   wait_barrier(sh.mma,mp);mp^=1;__syncthreads();
   // Prefetch removes the implicit peer rendezvous of a one-buffer loop.
   // Both CTAs must observe completion before the leader can reuse this
   // phase bit; otherwise a delayed peer can miss two phase transitions.
   if constexpr(G==2)cluster_sync();
  };
  mma.accumulate_=UMMA::ScaleOut::Zero;
  if(mode==MAIN || mode==COPY
#ifdef PHASE_PRIMITIVE
     || mode==MIX
#endif
    ) {
   int iters=mode==MAIN?kt:steps;
   for(int j=0;j<S && j<iters;j++)load(j,j%S);
   for(int j=0;j<iters;j++) {
    int slot=j%S;
#ifdef SAMPLE_TILE_WAITS
    const bool sample=threadIdx.x==0 &&
#ifdef PHASE_PRIMITIVE
                      (mode==MIX || mode==MAIN) &&
#else
                      mode==MAIN &&
#endif
                      blockIdx.x%13==0 &&
                      (j==0 || j==iters/2 || j==iters-1);
    unsigned long long t0=sample?clock64():0, t1=0, t2=0, t3=0;
#endif
    if(leader)wait_barrier(sh.tma[slot],tp[slot]); tp[slot]^=1;
#ifdef SAMPLE_TILE_WAITS
    if(sample)t1=clock64();
#endif
    if(mode==MAIN
#ifdef PHASE_PRIMITIVE
       || mode==MIX
#endif
      ) {
     if(leader && warp0)for(int kb=0;kb<BK/16;kb++) {gemm(mma,ra(_,_,kb,slot),rb(_,_,kb,slot),acc);mma.accumulate_=UMMA::ScaleOut::One;}
#ifdef PHASE_PRIMITIVE
     if(mode==MIX && leader && warp0)for(int rep=1;rep<batch;rep++)for(int kb=0;kb<BK/16;kb++)
       gemm(mma,ra(_,_,kb,slot),rb(_,_,kb,slot),acc);
#endif
#ifdef SAMPLE_TILE_WAITS
     if(sample)t2=clock64();
#endif
     commit();
#ifdef SAMPLE_TILE_WAITS
     if(sample)t3=clock64();
#endif
    } else {
     cluster_sync();
     if(!threadIdx.x)stats[blockIdx.x*4+2]=__float_as_uint(float(sh.a.begin()[slot*(cosize_v<LA>/S)]));
    }
    if(j+S<iters)load(j+S,slot);
#ifdef SAMPLE_TILE_WAITS
    if(sample) {
     auto t4=clock64();
     int position=j==0?0:(j==iters-1?2:1);
     auto dst=stats+gridDim.x*4+(blockIdx.x*3+position)*4;
     dst[0]=t1-t0; dst[1]=t2-t1; dst[2]=t3-t2; dst[3]=t4-t3;
    }
#endif
   }
  } else if(mode==MMA || mode==EPILOGUE || mode==MIX || mode==STORE || mode==INDEPENDENT) {
   int iters=(mode==MMA || mode==MIX || mode==INDEPENDENT)?steps:1;
   auto second=acc; if(mode==INDEPENDENT)second.data()=sh.tmem+columns;
   for(int j=0;j<iters;j++) {
    if(mode==MIX)load(0,1);
    if(leader && warp0)for(int kb=0;kb<BK/16;kb++){
      if(mode==INDEPENDENT && kb%2)gemm(mma,ra(_,_,kb,0),rb(_,_,kb,0),second);
      else gemm(mma,ra(_,_,kb,0),rb(_,_,kb,0),acc);
      if(mode!=INDEPENDENT || kb>0)mma.accumulate_=UMMA::ScaleOut::One;
    }
    if(mode==MIX){if(leader)wait_barrier(sh.tma[1],tp[1]);tp[1]^=1;}
    if((j+1)%batch==0 || j+1==iters)commit();
   }
  } else if(mode==SCHEDULER) {
   unsigned long long v=0;
   for(int j=0;j<steps;j++) {asm volatile("" : "+l"(v));v+=ci+size_t(j)*clusters;}
   if(!threadIdx.x)stats[blockIdx.x*4+1]=v;
  }
#ifdef PHASE_LOOP_ONLY
  // Same four-atom, advancing-address loop; emit only a TMEM checksum.
  if(mode==MAIN)mode=MMA;
#endif
  if(mode==MAIN || mode==MMA || mode==EPILOGUE || mode==MIX || mode==INDEPENDENT || mode==STORE) {
   int epi=(mode==EPILOGUE || mode==STORE)?steps:1;
   float read_checksum=0.f;
   for(int rep=0;rep<epi;rep++) {
    copy(t2r,tacc,racc);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    for(int i=0;i<size(racc);i++) {
     auto ij=tids(i);int row=tm*BM+get<0>(ij),col=tn*BN+get<1>(ij);
     if(mode==MAIN || mode==STORE) {
      if(row<m && col<n) {size_t idx=size_t(row)*n+col;if(split>1)partial[size_t(sk)*m*n+idx]=racc(i);else out[idx]=__float2bfloat16(racc(i));}
     } else if(mode==EPILOGUE && i==0)read_checksum+=racc(i);
     else if(i==0 && threadIdx.x==0)stats[blockIdx.x*4+2]=__float_as_uint(racc(i));
    }
    // Readout-only probe: no overlapping full-output stores between CTAs.
    if(mode!=EPILOGUE)__syncthreads();
   }
   if(mode==EPILOGUE && !threadIdx.x)stats[blockIdx.x*4+2]=__float_as_uint(read_checksum/float(epi));
   __syncthreads();
  }
  cluster_sync();
 }
 if(!threadIdx.x){unsigned long long ns_end;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns_end)); 
 stats[blockIdx.x*4]=clock64()-start;stats[blockIdx.x*4+1]=ns_end-ns_start;stats[blockIdx.x*4+3]=sh.tmem;}
 cluster_sync();
 if(warp0){alloc.release_allocation_lock();alloc.free(sh.tmem,mode==INDEPENDENT?2*columns:columns);}
}

template<int G,int BN,int BK,int S,bool P> struct Instance {
 static constexpr int BM=128*G;
 using T=cutlass::bfloat16_t;
 static auto mma_type() {
  if constexpr(G==1)return make_tiled_mma(SM100_MMA_F16BF16_SS<T,T,float,BM,BN,UMMA::Major::K,UMMA::Major::K>{});
  else return make_tiled_mma(SM100_MMA_F16BF16_2x1SM_SS<T,T,float,BM,BN,UMMA::Major::K,UMMA::Major::K>{});
 }
 static auto setup(BF const* ap,BF const* bp,int m,int n,int k,int pitch=0) {
  if(!pitch)pitch=k;
  auto mma=mma_type();auto tiler=make_shape(Int<BM>{},Int<BN>{},Int<BK>{});
  auto la=UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<T>{},append(partition_shape_A(mma,select<0,2>(tiler)),Int<S>{}));
  auto lb=UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<T>{},append(partition_shape_B(mma,select<1,2>(tiler)),Int<S>{}));
  auto a=make_tensor(make_gmem_ptr(reinterpret_cast<T const*>(ap)),make_layout(make_shape(m,k),make_stride(pitch,_1{})));
  auto b=make_tensor(make_gmem_ptr(reinterpret_cast<T const*>(bp)),make_layout(make_shape(n,k),make_stride(pitch,_1{})));
  auto cl=tiled_divide(make_layout(make_shape(Int<G>{},_1{},_1{})),make_tile(typename decltype(mma)::AtomThrID{}));
  auto ta=[&](){if constexpr(G==1)return make_tma_atom(SM90_TMA_LOAD{},a,la(_,_,_,Int<0>{}),select<0,2>(tiler));
    else return make_tma_atom_A_sm100(SM100_TMA_2SM_LOAD_MULTICAST{},a,la(_,_,_,Int<0>{}),tiler,mma,cl);}();
  auto tb=[&](){if constexpr(G==1)return make_tma_atom(SM90_TMA_LOAD{},b,lb(_,_,_,Int<0>{}),select<1,2>(tiler));
    else return make_tma_atom_B_sm100(SM100_TMA_2SM_LOAD_MULTICAST{},b,lb(_,_,_,Int<0>{}),tiler,mma,cl);}();
  return make_tuple(mma,la,lb,ta,tb,ta.get_tma_tensor(shape(a)),tb.get_tma_tensor(shape(b)));
 }
 static std::function<void()> launcher(BF const* a,BF const* b,BF* out,float* partial,unsigned long long* stats,
  int m,int n,int k,int split,int mode,int steps,int batch,int wanted,Manifest& manifest,int pitch=0) {
  auto params=setup(a,b,m,n,k,pitch);auto [mma,la,lb,ta,tb,at,bt]=params;
  using SS=Storage<decltype(la),decltype(lb),S>;
  auto kernel=sm100_kernel<G,BN,BK,S,P,SS,decltype(at),decltype(bt),decltype(mma),decltype(ta),decltype(tb),decltype(la),decltype(lb)>;
  CUDA(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(SS)));
  cudaFuncAttributes attrs;CUDA(cudaFuncGetAttributes(&attrs,kernel));
  int occ;CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,kernel,128,sizeof(SS)));
  occ=std::min(occ,512/BN);
  cudaDeviceProp dev;CUDA(cudaGetDeviceProperties(&dev,0));
  int tiles=((m+BM-1)/BM)*((n+BN-1)/BN)*split;
  int capacity=dev.multiProcessorCount*occ/G;
  int clusters=mode==MAIN?(P?std::min(tiles,capacity):tiles):(wanted?wanted:capacity);
  if(!clusters)throw std::runtime_error("No resident cluster");
  manifest={BM,BN,BK,S,G,P,int(sizeof(SS)),attrs.numRegs,128,BN,occ,clusters};
  return [=](){
   cutlass::ClusterLaunchParams lp={dim3(clusters*G),dim3(128),dim3(G,1,1),int(sizeof(SS))};
   lp.cuda_stream=bench_stream;
   auto status=cutlass::launch_kernel_on_cluster(lp,(void const*)kernel,at,bt,mma,ta,tb,la,lb,out,partial,stats,m,n,k,split,mode,steps,batch);
   if(status!=cutlass::Status::kSuccess)throw std::runtime_error("cluster launch failed");
  };
 }
};
