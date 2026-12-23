// The native engines' weight loader: a file's tensors from `start` on, straight into VRAM.
#pragma once
#include "gpu.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// *utf8* is what Python sends. CreateFileA would read it in the code page of the system and miss any accented letter.
inline HANDLE open_to_read(const char* utf8, DWORD flags) {
    std::wstring path(std::strlen(utf8) + 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8, -1, path.data(), (int)path.size());
    return CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
}

// Reader threads fill a ring of ordinary (pageable) buffers starting immediately on construction,
// overlapping disk / page-cache reads with HIP init and VRAM allocation. The calling thread then
// streams any ready slot to VRAM asynchronously on `stream`. Pinning host memory costs ~230 ms on
// first use under ROCm, while pageable copies still run at ~20 GB/s, well above what the disk or
// the page cache delivers. Unbuffered reads skip the page cache (steady disk speed, never warms
// the cache; need a 4096-aligned start).
class WeightPrefetcher {
   public:
    static constexpr uint64_t kStep = 16ull << 20;
    static constexpr int kSlots = 24;

    WeightPrefetcher(const char* path, uint64_t start, bool unbuffered, int readers, uint64_t bytes)
        : bytes_(bytes), chunks_((bytes + kStep - 1) / kStep), state_(kSlots, kFree), chunk_of_(kSlots, -1) {
        if (chunks_ == 0) return;
        const int n_readers = std::max(1, std::min<int>(readers, (int)std::min<uint64_t>(chunks_, kSlots)));
        ring_ = (char*)VirtualAlloc(nullptr, (size_t)kSlots * kStep, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!ring_) throw std::runtime_error("cannot allocate the read ring");
        const std::string path_str(path);
        const DWORD flags = unbuffered ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_SEQUENTIAL_SCAN;
        pool_.reserve(n_readers);
        for (int r = 0; r < n_readers; r++) {
            pool_.emplace_back([this, path_str, start, unbuffered, flags, r, n_readers]() {
                HANDLE h = open_to_read(path_str.c_str(), flags);
                if (h == INVALID_HANDLE_VALUE) {
                    fail(std::string("cannot open ") + path_str);
                    return;
                }
                for (uint64_t c = (uint64_t)r; c < chunks_; c += (uint64_t)n_readers) {
                    const int slot = (int)(c % kSlots);
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_.wait(lk, [&] { return state_[slot] == kFree || cancelled_ || !error_.empty(); });
                        if (cancelled_ || !error_.empty()) break;
                        state_[slot] = kReading;
                    }
                    const uint64_t at = start + c * kStep;
                    const uint64_t want = std::min(kStep, bytes_ - c * kStep);
                    OVERLAPPED ov{};
                    ov.Offset = (DWORD)at;
                    ov.OffsetHigh = (DWORD)(at >> 32);
                    DWORD got = 0;
                    const DWORD ask = (DWORD)(unbuffered ? (want + 4095) / 4096 * 4096 : want);
                    if (!ReadFile(h, ring_ + (size_t)slot * kStep, ask, &got, &ov) || got < want) {
                        fail("short read");
                        break;
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        chunk_of_[slot] = (int64_t)c;
                        state_[slot] = kReady;
                        ready_slots_.push_back(slot);
                    }
                    cv_.notify_all();
                }
                CloseHandle(h);
            });
        }
    }

    WeightPrefetcher(const WeightPrefetcher&) = delete;
    WeightPrefetcher& operator=(const WeightPrefetcher&) = delete;

    ~WeightPrefetcher() { stop(); }

    void upload(char* dev, hipStream_t stream) {
        upload([dev](uint64_t at, uint64_t) { return std::pair<char*, uint64_t>(dev + at, UINT64_MAX); }, stream);
    }

    // `where(at, n)` gives the device address of byte `at` of the image and how many bytes from there on are
    // contiguous, so the image can sit in several allocations. No address: the card doesn't need these.
    template <class Where>
    void upload(Where where, hipStream_t stream) {
        if (chunks_ == 0) return;
        std::vector<hipEvent_t> events(kSlots, nullptr);
        auto destroy_events = [&]() {
            for (hipEvent_t ev : events)
                if (ev) (void)hipEventDestroy(ev);
        };
        for (int i = 0; i < kSlots; i++) {
            const hipError_t e = hipEventCreateWithFlags(&events[i], hipEventDisableTiming);
            if (e != hipSuccess) {
                destroy_events();
                stop();
                throw std::runtime_error(std::string("hipEventCreateWithFlags: ") + hipGetErrorString(e));
            }
        }
        std::deque<int> in_flight;
        auto release_completed = [&](bool wait_oldest) {
            bool freed = false;
            while (!in_flight.empty()) {
                const int slot = in_flight.front();
                const hipError_t q = hipEventQuery(events[slot]);
                if (q == hipSuccess) {
                    in_flight.pop_front();
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        state_[slot] = kFree;
                        chunk_of_[slot] = -1;
                    }
                    freed = true;
                } else if (q == hipErrorNotReady) {
                    if (wait_oldest && !freed) {
                        const hipError_t se = hipEventSynchronize(events[slot]);
                        if (se != hipSuccess) {
                            fail(std::string("hipEventSynchronize: ") + hipGetErrorString(se));
                            return;
                        }
                        in_flight.pop_front();
                        {
                            std::lock_guard<std::mutex> lk(mu_);
                            state_[slot] = kFree;
                            chunk_of_[slot] = -1;
                        }
                        freed = true;
                    }
                    break;
                } else {
                    fail(std::string("hipEventQuery: ") + hipGetErrorString(q));
                    return;
                }
            }
            if (freed) cv_.notify_all();
        };

        uint64_t uploaded = 0;
        while (uploaded < chunks_) {
            int slot = -1;
            int64_t chunk = -1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (ready_slots_.empty() && error_.empty() && !in_flight.empty()) {
                    lk.unlock();
                    release_completed(false);
                    lk.lock();
                }
                while (ready_slots_.empty() && error_.empty()) {
                    if (!in_flight.empty()) {
                        lk.unlock();
                        release_completed(true);
                        lk.lock();
                    } else {
                        cv_.wait(lk, [&] { return !ready_slots_.empty() || !error_.empty(); });
                    }
                }
                if (!error_.empty()) break;
                slot = ready_slots_.front();
                ready_slots_.pop_front();
                chunk = chunk_of_[slot];
                state_[slot] = kCopying;
            }
            const uint64_t c = (uint64_t)chunk;
            const uint64_t want = std::min(kStep, bytes_ - c * kStep);
            hipError_t ce = hipSuccess;
            for (uint64_t done = 0; done < want && ce == hipSuccess;) {
                const auto [to, room] = where(c * kStep + done, want - done);
                const uint64_t n = std::min(want - done, room);
                if (to) ce = hipMemcpyAsync(to, ring_ + (size_t)slot * kStep + done, n, hipMemcpyHostToDevice, stream);
                done += n;
            }
            if (ce != hipSuccess) {
                fail(std::string("hipMemcpyAsync: ") + hipGetErrorString(ce));
                break;
            }
            const hipError_t re = hipEventRecord(events[slot], stream);
            if (re != hipSuccess) {
                fail(std::string("hipEventRecord: ") + hipGetErrorString(re));
                break;
            }
            in_flight.push_back(slot);
            uploaded++;
            release_completed(false);
        }
        // Wait for every in-flight copy from `ring_` before freeing it.
        const hipError_t sync_err = hipStreamSynchronize(stream);
        if (sync_err != hipSuccess) fail(std::string("hipStreamSynchronize: ") + hipGetErrorString(sync_err));
        destroy_events();
        stop();
        if (!error_.empty()) throw std::runtime_error(error_);
    }

   private:
    enum SlotState : uint8_t { kFree = 0, kReading = 1, kReady = 2, kCopying = 3 };

    void fail(const std::string& why) {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = why;
        cv_.notify_all();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            cancelled_ = true;
        }
        cv_.notify_all();
        for (auto& t : pool_)
            if (t.joinable()) t.join();
        pool_.clear();
        if (ring_) {
            VirtualFree(ring_, 0, MEM_RELEASE);
            ring_ = nullptr;
        }
    }

    uint64_t bytes_ = 0;
    uint64_t chunks_ = 0;
    char* ring_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<SlotState> state_;
    std::vector<int64_t> chunk_of_;
    std::deque<int> ready_slots_;
    bool cancelled_ = false;
    std::string error_;
    std::vector<std::thread> pool_;
};

// A file's weights in blocks of up to 256 MB that each start at a tensor: Windows puts one allocation of a
// gigabyte or more in system memory even with room on the card, and every read then crosses PCIe.
class WeightBlocks {
   public:
    static constexpr uint64_t kBlock = 256ull << 20;

    // spans: [start, end) of each tensor in the file.
    hipError_t allocate(std::vector<std::pair<uint64_t, uint64_t>> spans) {
        std::sort(spans.begin(), spans.end());
        for (const auto& [a, b] : spans) {
            if (blocks_.empty() || b - blocks_.back().start > kBlock) {
                if (!blocks_.empty()) blocks_.back().end = a;
                blocks_.push_back({a, b, nullptr});
            } else blocks_.back().end = b;
        }
        for (Block& b : blocks_)
            if (const hipError_t e = hipMalloc(&b.p, b.end - b.start); e != hipSuccess) return e;
        return hipSuccess;
    }
    char* at(uint64_t offset) const { return find(offset).p + (offset - find(offset).start); }
    // What WeightPrefetcher::upload asks for: the address of a byte of the file and how many follow it in place.
    std::pair<char*, uint64_t> place(uint64_t offset) const { return {at(offset), find(offset).end - offset}; }
    ~WeightBlocks() {
        for (Block& b : blocks_)
            if (b.p) (void)hipFree(b.p);
    }

   private:
    struct Block { uint64_t start, end; char* p; };
    const Block& find(uint64_t offset) const {
        size_t i = blocks_.size() - 1;
        while (blocks_[i].start > offset) i--;
        return blocks_[i];
    }
    std::vector<Block> blocks_;
};

inline void stream_to_device(const char* path, uint64_t start, bool unbuffered, int readers, char* dev, uint64_t bytes,
                             hipStream_t stream = nullptr) {
    WeightPrefetcher prefetcher(path, start, unbuffered, readers, bytes);
    prefetcher.upload(dev, stream);
}
