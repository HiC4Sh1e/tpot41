#include <cstdint>
#include <cmath>
#include <cstring>
extern "C" void unpack(const uint8_t* src, const uint8_t* scales, uint16_t* dst, long groups) {
    static const float levels[] = {0,.5,1,1.5,2,3,4,6};
    uint16_t table[256][16];
    for(int s=0;s<256;s++) for(int v=0;v<16;v++){
        float f = s==255 ? NAN : std::ldexp(levels[v&7],s-127);
        uint32_t u;
        std::memcpy(&u,&f,4);
        table[s][v]=(u>>16)|((v&8)<<12);
    }
    #pragma omp parallel for num_threads(8)
    for(long i=0;i<groups;i++){
        auto lut=table[scales[i]];
        for(int j=0;j<16;j++){
            uint8_t x=src[16*i+j];
            dst[i*32+2*j]=lut[x&15];
            dst[i*32+2*j+1]=lut[x>>4];
        }
    }
}
