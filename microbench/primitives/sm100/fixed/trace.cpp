// Optional CUPTI activity pass. Do not use this pass for the latency sample.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
static void CUPTIAPI request(uint8_t **buf,size_t *size,size_t *max) {
 *max=0;*size=8<<20;*buf=(uint8_t*)malloc(*size);
}
static void CUPTIAPI complete(CUcontext ctx,uint32_t id,uint8_t *buf,size_t size,size_t valid) {
 CUpti_Activity* rec=nullptr;
 while(cuptiActivityGetNextRecord(buf,valid,&rec)==CUPTI_SUCCESS){
  if(rec->kind!=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)continue;
  auto k=(CUpti_ActivityKernel10*)rec;
  fprintf(stderr,"activity %lu %lu %u %d %d %d %d %d %d %d %.54s\n",k->start,k->end,k->streamId,k->gridX,k->gridY,k->gridZ,k->blockX*k->blockY*k->blockZ,k->registersPerThread,k->staticSharedMemory,k->dynamicSharedMemory,k->name);
 }
 size_t dropped=0;cuptiActivityGetNumDroppedRecords(ctx,id,&dropped);
 if(dropped)fprintf(stderr,"dropped %zu\n",dropped);
 free(buf);
}
__attribute__((constructor)) static void setup(){
 if(cuptiActivityRegisterCallbacks(request,complete)||cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL))exit(8);
}
extern "C" void dump_activity(){
 if(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))exit(7);
}
