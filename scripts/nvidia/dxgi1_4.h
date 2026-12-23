// How much of the card's memory Windows lets a program use, on Linux: what no program has taken yet.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#define IID_PPV_ARGS(to) to
#define SUCCEEDED(result) ((result) >= 0)

typedef int HRESULT;
struct LUID { uint32_t LowPart; int32_t HighPart; };
struct DXGI_QUERY_VIDEO_MEMORY_INFO { uint64_t Budget, CurrentUsage; };
enum DXGI_MEMORY_SEGMENT_GROUP { DXGI_MEMORY_SEGMENT_GROUP_LOCAL };

struct IDXGIAdapter3 {
    HRESULT QueryVideoMemoryInfo(unsigned, DXGI_MEMORY_SEGMENT_GROUP, DXGI_QUERY_VIDEO_MEMORY_INFO* share) {
        size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess) return -1;
        *share = {total, total - free};
        return 0;
    }
    void Release() {}
};
struct IDXGIFactory4 {
    HRESULT EnumAdapterByLuid(LUID, IDXGIAdapter3** adapter) {
        static IDXGIAdapter3 card;
        *adapter = &card;
        return 0;
    }
    void Release() {}
};
inline HRESULT CreateDXGIFactory1(IDXGIFactory4** factory) {
    static IDXGIFactory4 cards;
    *factory = &cards;
    return 0;
}
