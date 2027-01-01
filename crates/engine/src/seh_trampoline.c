/* Windows SEH trampoline so Rust FFI calls into native/cpu DLLs catch RaiseException
   (ERROR_FILE_CORRUPT, ERROR_NOT_ENOUGH_MEMORY) and hardware faults (STATUS_ILLEGAL_INSTRUCTION
   during SSE4.1 probes, STATUS_IN_PAGE_ERROR on corrupt mmap pages) cleanly without aborting. */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

typedef void (*SkrybSehFn)(void* ctx);

static int skryb_seh_filter(DWORD code) {
    switch (code) {
        case ERROR_FILE_CORRUPT:
        case ERROR_NOT_ENOUGH_MEMORY:
        case STATUS_ILLEGAL_INSTRUCTION:
        case STATUS_PRIVILEGED_INSTRUCTION:
        case STATUS_IN_PAGE_ERROR:
        case STATUS_ACCESS_VIOLATION:
            return EXCEPTION_EXECUTE_HANDLER;
        default:
            return EXCEPTION_CONTINUE_SEARCH;
    }
}

DWORD skryb_seh_call(SkrybSehFn fn, void* ctx) {
    __try {
        fn(ctx);
        return 0;
    } __except (skryb_seh_filter(GetExceptionCode())) {
        return GetExceptionCode();
    }
}

void skryb_seh_raise(DWORD code) {
    RaiseException(code, 0, 0, NULL);
}
