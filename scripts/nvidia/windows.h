// The Windows calls the native engines make, on Linux, so scripts/check_nvidia.py can build and run them on a borrowed
// card. Only what the engines use, and each does what they rely on.
#pragma once
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <string>

#define __declspec(what) __attribute__((visibility("default")))
#define INVALID_HANDLE_VALUE ((HANDLE)(intptr_t)-1)

typedef void* HANDLE;
typedef void* HMODULE;
typedef int BOOL;
typedef uint32_t DWORD;
typedef long long LONGLONG;
typedef const wchar_t* LPCWSTR;

union LARGE_INTEGER { LONGLONG QuadPart; };
struct OVERLAPPED { DWORD Offset, OffsetHigh; };
struct FILETIME { DWORD dwLowDateTime, dwHighDateTime; };
struct FILE_STORAGE_INFO { DWORD Flags; };
struct WIN32_FILE_ATTRIBUTE_DATA { DWORD nFileSizeHigh, nFileSizeLow; FILETIME ftLastWriteTime; };

enum { MAX_PATH = 260, FILE_BEGIN = 0, GetFileExInfoStandard = 0, FileStorageInfo = 16, CP_UTF8 = 65001 };
enum : DWORD {
    GENERIC_READ = 0x80000000, GENERIC_WRITE = 0x40000000, FILE_SHARE_READ = 1, CREATE_ALWAYS = 2, OPEN_EXISTING = 3,
    FILE_ATTRIBUTE_NORMAL = 0x80, FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000, FILE_FLAG_NO_BUFFERING = 0x20000000,
    INVALID_FILE_ATTRIBUTES = 0xffffffff, MEM_COMMIT = 0x1000, MEM_RESERVE = 0x2000, MEM_RELEASE = 0x8000,
    PAGE_READWRITE = 4, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT = 2, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS = 4,
};

// Wide characters here are the bytes of a path, one each.
namespace windows_h {
inline int fd(HANDLE file) { return (int)(intptr_t)file; }
inline std::string bytes(LPCWSTR wide) { return std::string(wide, wide + std::wcslen(wide)); }
// The self-check's note goes to %LOCALAPPDATA%\Skryb.
inline std::string path(const char* name) {
    std::string p(name);
    std::replace(p.begin(), p.end(), '\\', '/');
    return p;
}
}  // namespace windows_h

inline HANDLE CreateFileA(const char* name, DWORD access, DWORD, void*, DWORD, DWORD, void*) {
    const int how = access == GENERIC_WRITE ? O_WRONLY | O_CREAT | O_TRUNC : O_RDONLY;
    return (HANDLE)(intptr_t)open(windows_h::path(name).c_str(), how | O_CLOEXEC, 0644);
}
inline HANDLE CreateFileW(LPCWSTR name, DWORD access, DWORD share, void* safety, DWORD how, DWORD flags, void* like) {
    return CreateFileA(windows_h::bytes(name).c_str(), access, share, safety, how, flags, like);
}
inline int MultiByteToWideChar(unsigned, DWORD, const char* from, int, wchar_t* to, int room) {
    const int size = (int)std::strlen(from) + 1;
    if (size > room) return 0;
    std::copy_n(from, size, to);
    return size;
}
inline BOOL CloseHandle(HANDLE file) { return close(windows_h::fd(file)) == 0; }

// From the file's own position, or from `at` when there is one. Fewer bytes than asked for means the file ended.
inline BOOL ReadFile(HANDLE file, void* to, DWORD size, DWORD* got, OVERLAPPED* at) {
    for (*got = 0; *got < size;) {
        char* next = (char*)to + *got;
        const ssize_t n = at ? pread(windows_h::fd(file), next, size - *got, ((off_t)at->OffsetHigh << 32 | at->Offset) + *got)
                             : read(windows_h::fd(file), next, size - *got);
        if (n < 0) return 0;
        if (n == 0) break;
        *got += (DWORD)n;
    }
    return 1;
}
inline BOOL WriteFile(HANDLE file, const void* from, DWORD size, DWORD* written, OVERLAPPED*) {
    const ssize_t n = write(windows_h::fd(file), from, size);
    *written = n < 0 ? 0 : (DWORD)n;
    return n == (ssize_t)size;
}
inline BOOL SetFilePointerEx(HANDLE file, LARGE_INTEGER to, LARGE_INTEGER*, DWORD) {
    return lseek(windows_h::fd(file), (off_t)to.QuadPart, SEEK_SET) >= 0;
}
inline BOOL GetFileSizeEx(HANDLE file, LARGE_INTEGER* size) {
    struct stat about;
    if (fstat(windows_h::fd(file), &about)) return 0;
    size->QuadPart = about.st_size;
    return 1;
}
// What kind of disk a file is on isn't known here, so the engines read it as from an SSD.
inline BOOL GetFileInformationByHandleEx(HANDLE, int, void*, DWORD) { return 0; }
inline DWORD GetFileAttributesA(const char* name) {
    return access(windows_h::path(name).c_str(), F_OK) ? INVALID_FILE_ATTRIBUTES : FILE_ATTRIBUTE_NORMAL;
}
inline BOOL CreateDirectoryA(const char* name, void*) { return mkdir(windows_h::path(name).c_str(), 0755) == 0; }

inline void* VirtualAlloc(void*, size_t size, DWORD, DWORD) { return std::aligned_alloc(4096, (size + 4095) / 4096 * 4096); }
inline BOOL VirtualFree(void* memory, size_t, DWORD) {
    std::free(memory);
    return 1;
}

// A module is known by an address inside it.
inline BOOL GetModuleHandleExW(DWORD, LPCWSTR address, HMODULE* module) {
    *module = (HMODULE)address;
    return 1;
}
inline DWORD GetModuleFileNameW(HMODULE module, wchar_t* name, DWORD size) {
    Dl_info about;
    if (!dladdr(module, &about) || std::strlen(about.dli_fname) >= size) return 0;
    std::copy_n(about.dli_fname, std::strlen(about.dli_fname) + 1, name);
    return (DWORD)std::wcslen(name);
}
inline BOOL GetFileAttributesExW(LPCWSTR name, int, WIN32_FILE_ATTRIBUTE_DATA* data) {
    struct stat about;
    if (stat(windows_h::bytes(name).c_str(), &about)) return 0;
    const uint64_t size = about.st_size, changed = about.st_mtim.tv_sec * 1000000000ull + about.st_mtim.tv_nsec;
    *data = {(DWORD)(size >> 32), (DWORD)size, {(DWORD)changed, (DWORD)(changed >> 32)}};
    return 1;
}
