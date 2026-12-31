// Route-major GEMV. Each row points into a read-only MXFP4 checkpoint.
// Table byte planes permit a single TBL per 16 decoded low/high bytes.
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <cstdint>
struct Table {
    uint8_t lo[16],hi[16];
};
struct Levels {
    Table t[256];
    Levels(){
        const float v[]={0,.5,1,1.5,2,3,4,6};
        for(int s=0;s<256;++s) for(int j=0;j<16;++j){
            float x=s==255 ? NAN : std::ldexp(v[j&7],s-127);
            uint32_t u;
            std::memcpy(&u,&x,4);
            t[s].lo[j]=u>>16;
            t[s].hi[j]=(u>>24)|((j&8)<<4);
        }
    }
};
static const Levels levels;
static inline float dot(const uint8_t* w,const uint8_t* sc,const uint16_t* x,int k){
    float32x4_t a[4]={};
    for(int j=0;j<k;j+=32){
        auto b=vld1q_u8(w+j/2);
        auto l=vandq_u8(b,vdupq_n_u8(15)), h=vshrq_n_u8(b,4);
        const auto& t=levels.t[sc[j/32]];
        auto low=vld1q_u8(t.lo), high=vld1q_u8(t.hi);
        uint8x16_t idx[]={vzip1q_u8(l,h),vzip2q_u8(l,h)};
        #pragma GCC unroll 2
        for(int i=0;i<2;++i){
            auto u=vqtbl1q_u8(low,idx[i]),v=vqtbl1q_u8(high,idx[i]);
            auto p=vreinterpretq_bf16_u8(vzip1q_u8(u,v));
            auto q=vreinterpretq_bf16_u8(vzip2q_u8(u,v));
            a[2*i]=vbfdotq_f32(a[2*i],p,vreinterpretq_bf16_u16(vld1q_u16(x+j+16*i)));
            a[2*i+1]=vbfdotq_f32(a[2*i+1],q,vreinterpretq_bf16_u16(vld1q_u16(x+j+16*i+8)));
        }
    }
    return vaddvq_f32((a[0]+a[1])+(a[2]+a[3]));
}
extern "C" void packed_mv(const uint8_t* const* ptr,const uint16_t* x,float* out,
                          int routes,int n,int k,int repeat,int threads){
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<routes*n;++i){
        int r=i/n, row=i%n;
        out[i]=dot(ptr[2*r]+row*(k/2),ptr[2*r+1]+row*(k/32),x+(r/repeat)*k,k);
    }
}

// Exact E2M1 -> signed integer times half the original power-of-two scale.
extern "C" void expand_i8(const uint8_t* src,const uint8_t* scales,int8_t* dst,
                          uint16_t* factors,long groups){
    const int8x16_t lut={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    for(long i=0;i<groups;++i){
        uint8x16_t p=vld1q_u8(src+16*i);
        int8x16x2_t v={vqtbl1q_s8(lut,vandq_u8(p,vdupq_n_u8(15))),
                       vqtbl1q_s8(lut,vshrq_n_u8(p,4))};
        vst2q_s8(dst+32*i,v);
        int s=scales[i];
        factors[i]=s==255 ? 0x7fc0 : s<2 ? (32<<s) : ((s-1)<<7);
    }
}
