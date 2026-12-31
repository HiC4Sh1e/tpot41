from pathlib import Path
src = Path('../spec.asc').read_text()
def section(a,b):
    i = src.index(a)
    return src[i:src.index(b,i)]
mix = '__global__ __mix__(1, 2) __schedmode__(1) void ag_'
kernels = section(mix+'spec_decide_k',mix+'pick_k') + section('__aicore__ inline int64_t ag_engram_hist_tok',mix+'engram_gather_k')
api = section('int run_ag_spec_decide(', 'int run_ag_pick(') + section('int run_ag_engram_hash4(', 'int run_ag_engram_gather(')
print('#include "acl/acl.h"\n#include "c_api/asc_simd.h"')
print(kernels.replace(mix,'__global__ __vector__ void ag_').replace(' * 2u + static_cast<unsigned>(asc_get_sub_block_id())','').replace(' && static_cast<unsigned>(asc_get_sub_block_id()) == 0u','').replace('if ASC_IS_AIV',''))
print('extern "C" {',api.replace('AG_SPEC_WORKERS','64u'),'}')

# Stream verifies exactly one six-row block. Specialize the upstream restore
# so every worker derives the same prefix from immutable tokens. No inter-core
# barrier, cursor update or second publish kernel is needed.
restore = section('__global__ __vector__ void ag_graph_journal_k',mix+'pick_k')
restore = restore.replace('ag_graph_journal_k','ag_verify_restore_k').replace(
    'unsigned restore) {','__gm__ int64_t* target) {\n    constexpr unsigned restore = 1u;')
a = restore.index('        if (restore) {')
b = restore.index('        const int32_t pos_i',a)
restore = restore[:a]+'''        asc_dcci_single((__gm__ void*)ids);
        asc_dcci_single((__gm__ void*)(ids+5));
        asc_dcci_single((__gm__ void*)target);
        asc_dcci_single((__gm__ void*)(target+5));
'''+restore[b:]
a = restore.index('            unsigned keep =')
b = restore.index('            __gm__ bfloat16_t* ring',a)
restore = restore[:a]+'''            unsigned first=0;
            while(first+1<T && ids[first+1]==target[first]) ++first;
            unsigned keep=first+1<stop-pos?first+1:stop-pos;
            if(pid==0){
                keep_gm[0]=keep;
                keep_gm[1]=first<keep?first:keep;
                // Flash vocab fits int32. Include rejected predictions for diagnostics.
                for(unsigned j=0;j<T;++j) keep_gm[2+j]=static_cast<int32_t>(target[j]);
                asc_dcci_single((__gm__ void*)keep_gm);
            }
'''+restore[b:]
wrapper = section('int run_ag_graph_journal(', 'int run_ag_pick(')
wrapper = wrapper.replace('graph_journal','verify_restore').replace(
    'unsigned T, unsigned cap, unsigned start_pos, unsigned stop, unsigned restore,',
    'int64_t* target, unsigned T, unsigned cap, unsigned start_pos, unsigned stop,').replace(
    'stop, restore);','stop, target);').replace('if (!ring','if (!target || T!=6 || stop<=start_pos || !ring')
assert 'unsigned restore,' not in wrapper and 'stop, target);' in wrapper
api_restore = wrapper
print(restore,'extern "C" {',wrapper,'}')

# Resident A3 keeps a full embedding replica on device 0. Independent lanes
# prepare the six rows while the journal snapshots the old history and KV.
backup = section('__global__ __vector__ void ag_graph_journal_k',mix+'pick_k')
backup = backup.replace('ag_graph_journal_k','ag_journal_embed_k').replace(
    'unsigned restore) {','''unsigned vocab, __gm__ bfloat16_t* embedding,
        __gm__ bfloat16_t* hidden, __gm__ float* pre, __gm__ int32_t* limbs,
        __gm__ int64_t* moduli, __gm__ int64_t* origins, __gm__ int64_t* out) {
    constexpr unsigned restore=0;''')
hash_loop = section('            const unsigned b = pos / S;\n            const int32_t t = static_cast<int32_t>(pos % S);\n            const int64_t a = ag_engram_hist_tok', '        }\n    }\n    asc_sync_pipe(PIPE_ALL);')
# Restore alone commits the accepted history. Hashing must be read-only.
hash_loop = hash_loop[:hash_loop.index('            if (static_cast')] + hash_loop[hash_loop.index('            for (unsigned col'):]
lanes = '''
    if (pid >= 64u) {
        const unsigned pos=pid-64u, S=6u;
        auto hist=history;
        asc_dcci_single((__gm__ void*)ids);
        asc_dcci_single((__gm__ void*)(ids+5));
        asc_dcci_single((__gm__ void*)history);
        if (ids[pos]<0 || ids[pos]>=vocab) return;
        auto buf=reinterpret_cast<__ubuf__ bfloat16_t*>(asc_get_phy_buf_addr(0));
        auto p=reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(16384));
        asc_copy_gm2ub_align(buf,embedding+ids[pos]*5120,10240);
        if (!pos) for(unsigned j=0;j<24;++j) p[j]=(j%4==0)?1.f:0.f;
        asc_sync_pipe(PIPE_ALL);
        if (!pos) asc_copy_ub2gm_align(pre,p,96);
        for(unsigned j=0;j<4;++j) asc_copy_ub2gm_align(hidden+(pos*4+j)*5120,buf,10240);
''' + hash_loop + '''
    }
'''
backup = backup.replace('    if (pid < 64u) {',lanes+'    if (pid < 64u) {',1)
wrapper = section('int run_ag_graph_journal(', 'int run_ag_pick(')
wrapper = wrapper.replace('graph_journal','journal_embed').replace(
    'unsigned T, unsigned cap, unsigned start_pos, unsigned stop, unsigned restore,',
    '''uint16_t* embedding, uint16_t* hidden, float* pre, int32_t* limbs,
        int64_t* moduli, int64_t* origins, int64_t* out,
        unsigned T, unsigned cap, unsigned start_pos, unsigned stop, unsigned vocab,''').replace(
    'stop, restore);','''stop, vocab, reinterpret_cast<bfloat16_t*>(embedding),
        reinterpret_cast<bfloat16_t*>(hidden), pre, limbs, moduli, origins, out);''').replace(
    '<<<64u','<<<70u').replace('if (!ring','''if (T!=6 || !vocab || !embedding || !hidden || !pre || !limbs || !moduli || !origins || !out ||
        !ring''')
assert 'hist_out' not in backup and '<<<70u' in wrapper and 'constexpr unsigned restore=0' in backup
print(backup,'extern "C" {',wrapper,'}')

# Verifier + fresh seed MX8. Only committed rows are appended by the caller.
# Each row consists of three 5120-wide taps, split into eight 60-group lanes.
print(Path('mx.asc').read_text())
seed = restore.replace('ag_verify_restore_k','ag_verify_seed_k').replace(
    '__gm__ int64_t* target) {','''__gm__ int64_t* target, __gm__ uint16_t* taps,
        __gm__ uint16_t* seed, __gm__ uint16_t* lut, unsigned size) {''')
seed = seed.replace('    if (pid < 64u) {','''
    if (pid >= 64u) {
        auto tab=reinterpret_cast<__ubuf__ uint16_t*>(asc_get_phy_buf_addr(0));
        auto buf=tab+size;
        unsigned offset=(pid-64u)*1920;
        asc_copy_gm2ub_align(tab,lut,size*2);
        asc_copy_gm2ub_align(buf,taps+offset,3840);
        asc_sync_pipe(PIPE_ALL);
        for(unsigned j=0;j<60;++j) round_group(tab,buf+j*32);
        asc_sync_pipe(PIPE_ALL);
        asc_copy_ub2gm_align(seed+offset,buf,3840);
    }
    if (pid < 64u) {''',1)
api_seed = api_restore.replace('verify_restore','verify_seed').replace('<<<64u','<<<112u').replace(
    'int64_t* target, unsigned T','int64_t* target, uint16_t* taps, uint16_t* seed, uint16_t* lut, unsigned size, unsigned T').replace(
    'stop, target);','stop, target, taps, seed, lut, size);').replace(
    'if (!target','if (!taps || !seed || !lut || !size || size>60000 || !target')
assert '<<<112u' in api_seed and 'seed, lut, size);' in api_seed
print(seed,'extern "C" {',api_seed,'}')

# Last Markov global argmax is only needed by row five. The other five
# embedding/hash lanes and the journal can run without waiting for it.
print(Path('markov.asc').read_text())
tail = backup.replace('ag_journal_embed_k','ag_markov_input_k').replace(
    '__gm__ int64_t* out) {','__gm__ int64_t* out, __gm__ float* partial) {')
tail = tail.replace('        if (ids[pos]<0', '''
        if (pos==5u) {
            auto scores=reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(32768));
            asc_copy_gm2ub_align(scores,partial,1024);
            asc_sync_pipe(PIPE_ALL);
            unsigned best=0;
            for(unsigned i=8;i<256;i+=8) if(scores[i]>scores[best]) best=i;
            ids[5]=reinterpret_cast<__ubuf__ unsigned*>(scores)[best+1];
            asc_dcci_single((__gm__ void*)(ids+5));
            asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        }
        if (ids[pos]<0''')
tail_api = wrapper.replace('journal_embed','markov_input').replace('int64_t* out,','int64_t* out, float* partial,').replace(
    'origins, out);','origins, out, partial);').replace('if (T!=6','if (!partial || vocab!=129280 || T!=6')
assert "scores)[best+1]" in tail and 'out, partial);' in tail_api
print(tail,'extern "C" {',tail_api,'}')

# Finalize six vocabulary reductions locally, so journal workers never need
# a cross-core rendezvous or a separate launch to publish predicted tokens.
vocab = seed.replace('ag_verify_seed_k','ag_vocab_seed_k').replace(
    '__gm__ int64_t* target,','__gm__ float* partial,')
a = vocab.index('        asc_dcci_single((__gm__ void*)target);')
b = vocab.index('        const int32_t pos_i',a)
vocab = vocab[:a]+'''
        auto scores=reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(65536));
        asc_copy_gm2ub_align(scores,partial,6144);
        asc_sync_pipe(PIPE_ALL);
        unsigned target[6];
        for(unsigned j=0;j<6;++j){
            unsigned best=j*256;
            for(unsigned i=j*256+8;i<(j+1)*256;i+=8) if(scores[i]>scores[best]) best=i;
            target[j]=reinterpret_cast<__ubuf__ unsigned*>(scores)[best+1];
        }
''' + vocab[b:]
api_vocab = api_seed.replace('verify_seed','vocab_seed').replace('int64_t* target,','float* target,')
assert 'float* target,' in api_vocab and 'float* partial,' in vocab
print(vocab,'extern "C" {',api_vocab,'}')

peer_vocab = vocab.replace('ag_vocab_seed_k','ag_peer_seed_k').replace('partial,6144','partial,1536').replace('j*256','j*64').replace('(j+1)*256','(j+1)*64')
assert 'partial,1536' in peer_vocab and '(j+1)*64' in peer_vocab
print(peer_vocab,'extern "C" {',api_vocab.replace('vocab_seed','peer_seed'),'}')

# A5 graph step 1. Keep the original 48-lane coalesced journal and 16
# embedding lanes. The resident engine has the whole table on this device.
comm = Path('../comm.asc').read_text()
i = comm.index('#define AG_COMM_FENCE')
print(comm[i:comm.index('\n\n',i)])
i = comm.index('__aicore__',comm.rindex('__aicore__',0,comm.index('void ag_comm_journal_backup_48_balanced')))
print(comm[i:comm.index('\n}',i)+2])
print(Path('draft_start.asc').read_text())

# The two bookend variants following draft_start only prepare target rows.
for name,body,api in [('journal_embed',backup,wrapper),('markov_input',tail,tail_api)]:
    body=body[:body.index('    if (pid < 64u) {')]+'    asc_sync_pipe(PIPE_ALL);\n}\n'
    body=body.replace('static_cast<unsigned>(block_idx);','64u + static_cast<unsigned>(block_idx);')
    assert '64u + static_cast<unsigned>(block_idx)' in body
    print(body.replace(name,'target_'+name),'extern "C" {',
          api.replace(name,'target_'+name).replace('<<<70u','<<<6u'),'}')
print(Path('head_input.asc').read_text())
print(Path('engram_lookup.asc').read_text())
chain_lanes=lanes.replace('embedding+ids[pos]*5120','ag_embed_row(embedding,owners,ids[pos])')
assert 'ag_embed_row(' in chain_lanes
print(Path('chain5.asc').read_text().replace('// TARGET_INPUT',chain_lanes))

# Share exactly the same acceptance, journal and seed implementation in
# the last mixed kernel. 32 physical AIVs cover 112 logical lanes.
inline=peer_vocab.replace('__global__ __vector__ void ag_peer_seed_k(', '__aicore__ inline void peer_finish_lane(unsigned pid,').replace('    asc_init();','').replace('    const unsigned pid = static_cast<unsigned>(block_idx);','')
assert 'block_idx' not in inline and 'peer_finish_lane(' in inline
print(inline)

# K7 uses an append-only compressed bank. Only ring slots and hash history
# need a snapshot. Each AIV owns one layer or one input row.
print(r"""
__global__ __vector__ void ag_journal8_k(
    __gm__ int64_t* ids, __gm__ int64_t* table, __gm__ int64_t* history,
    __gm__ int64_t* saved, __gm__ int32_t* limbs, __gm__ int64_t* moduli,
    __gm__ int64_t* origins, __gm__ int64_t* out,
    __gm__ bfloat16_t* ring, __gm__ bfloat16_t* old,
    __gm__ bfloat16_t* embedding, __gm__ bfloat16_t* hidden, __gm__ float* pre,
    unsigned start,unsigned vocab,__gm__ uint64_t* owners=nullptr) {
    asc_init();
    const unsigned pid=static_cast<unsigned>(block_idx);
    if(pid<40u) {
        auto buf=reinterpret_cast<__ubuf__ bfloat16_t*>(asc_get_phy_buf_addr(0));
        for(unsigned j=0;j<8;++j)
            asc_copy_gm2ub_align(buf+j*512,ring+(pid*128+((start+j)%128))*512,1024);
        asc_sync_pipe(PIPE_ALL);
        asc_copy_ub2gm_align(old+pid*4096,buf,8192);
        if(!pid) {
            asc_dcci_single((__gm__ void*)history);
            for(unsigned k=0;k<3;k++) saved[k]=history[k];
            asc_dcci_single((__gm__ void*)saved);
        }
    }
""" + chain_lanes.replace('64u','40u').replace('S=6u','S=8u').replace('ids+5','ids+7')
    .replace('j<24','j<32').replace('pre,p,96','pre,p,128') + r"""
    asc_sync_pipe(PIPE_ALL);
}
extern "C" int run_ag_journal8(
    int64_t* ids,int64_t* table,int64_t* history,int64_t* saved,int32_t* limbs,
    int64_t* moduli,int64_t* origins,int64_t* out,bfloat16_t* ring,bfloat16_t* old,
    bfloat16_t* embedding,bfloat16_t* hidden,float* pre,unsigned start,unsigned vocab,
    aclrtStream stream) {
    ag_journal8_k<<<48,0,stream>>>(ids,table,history,saved,limbs,moduli,origins,out,
        ring,old,embedding,hidden,pre,start,vocab);
    return 0;
}
""")


print(r"""
extern "C" int run_ag_shard8(
    int64_t* ids,int64_t* table,int64_t* history,int64_t* saved,int32_t* limbs,
    int64_t* moduli,int64_t* origins,int64_t* out,bfloat16_t* ring,bfloat16_t* old,
    bfloat16_t* embedding,bfloat16_t* hidden,float* pre,uint64_t* owners,unsigned start,
    unsigned vocab,aclrtStream stream) {
    if(vocab!=129280 || !owners) return 1;
    ag_journal8_k<<<48,0,stream>>>(ids,table,history,saved,limbs,moduli,origins,out,
        ring,old,embedding,hidden,pre,start,vocab,owners);
    return 0;
}

// The verifier owns rollback and prepares the following draft's input.
// Recompute the 7 comparisons per lane to avoid a grid-wide barrier.
__aicore__ inline void ag_commit8_body(unsigned pid,
    __gm__ int64_t* ids,__gm__ int64_t* pred,__gm__ int64_t* table,
    __gm__ int64_t* saved,__gm__ int64_t* history,__gm__ int64_t* packet,
    __gm__ bfloat16_t* ring,__gm__ bfloat16_t* old,__gm__ bfloat16_t* embed,
    __gm__ uint64_t* owners,__gm__ bfloat16_t* h,__gm__ float* pre,
    unsigned pos,unsigned limit,unsigned noise,unsigned shard) {
    unsigned n=1;
    asc_dcci_single((__gm__ void*)ids);
    asc_dcci_single((__gm__ void*)pred);
    asc_dcci_single((__gm__ void*)(pred+7));
    while(n<limit && ids[n]==pred[n-1]) ++n;
    auto buf=(__ubuf__ bfloat16_t*)asc_get_phy_buf_addr(0);
    if(pid<40) {
        if(n<8){
            asc_copy_gm2ub_align(buf,old+pid*4096+n*512,(8-n)*1024);
            asc_sync_pipe(PIPE_ALL);
            for(unsigned j=n;j<8;++j)
                asc_copy_ub2gm_align(ring+(pid*128+(pos+j)%128)*512,buf+(j-n)*512,1024);
        }
    } else if(pid==40) {
        asc_dcci_single((__gm__ void*)saved);
        for(unsigned j=0;j<3;++j) {
            unsigned k=n+j;
            history[j]=k<3?saved[k]:table[ids[k-3]];
        }
        packet[0]=n;
        for(unsigned j=0;j<8;++j) packet[j+1]=pred[j];
        asc_dcci_single((__gm__ void*)history);
        asc_dcci_single((__gm__ void*)packet);
        asc_dcci_single((__gm__ void*)(packet+8));
    } else {
        unsigned row=pid-41,id=row?noise:pred[n-1];
        asc_copy_gm2ub_align(buf,ag_embed_row(embed,shard?owners:nullptr,id),10240);
        auto p=(__ubuf__ float*)(buf+5120);
        if(!row) for(unsigned j=0;j<32;++j) p[j]=j%4?0.f:1.f;
        asc_sync_pipe(PIPE_ALL);
        if(!row) asc_copy_ub2gm_align(pre,p,128);
        for(unsigned j=0;j<4;++j)
            asc_copy_ub2gm_align(h+(row*4+j)*5120,buf,10240);
    }
    asc_sync_pipe(PIPE_ALL);
}
__global__ __vector__ void ag_commit8_k(
    __gm__ int64_t* ids,__gm__ int64_t* pred,__gm__ int64_t* table,
    __gm__ int64_t* saved,__gm__ int64_t* history,__gm__ int64_t* packet,
    __gm__ bfloat16_t* ring,__gm__ bfloat16_t* old,__gm__ bfloat16_t* embed,
    __gm__ uint64_t* owners,__gm__ bfloat16_t* h,__gm__ float* pre,
    unsigned pos,unsigned limit,unsigned noise,unsigned shard) {
    asc_init();
    ag_commit8_body(block_idx,ids,pred,table,saved,history,packet,ring,old,embed,owners,h,pre,pos,limit,noise,shard);
}
extern "C" int run_ag_commit8(int64_t* ids,int64_t* pred,int64_t* table,
    int64_t* saved,int64_t* history,int64_t* packet,bfloat16_t* ring,
    bfloat16_t* old,bfloat16_t* embed,uint64_t* owners,bfloat16_t* h,float* pre,
    unsigned pos,unsigned limit,unsigned noise,unsigned shard,aclrtStream stream){
    if(!limit || limit>8 || noise>=129280) return 1;
    ag_commit8_k<<<48,0,stream>>>(ids,pred,table,saved,history,packet,ring,old,
                                  embed,owners,h,pre,pos,limit,noise,shard);
    return 0;
}
""")
