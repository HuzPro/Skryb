//! Windows Structured Exception Handling (SEH) trampoline for native CPU engine FFI calls.
//!
//! `native/cpu/cpu.h` raises Win32 SEH exceptions (`ERROR_FILE_CORRUPT`, `ERROR_NOT_ENOUGH_MEMORY`),
//! and SSE4.1 `works_here()` probes can trigger `STATUS_ILLEGAL_INSTRUCTION` on older CPUs.

use std::ffi::c_void;
use std::mem::MaybeUninit;

use crate::EngineError;
use crate::cpu_pack_file::LoadError;

pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
pub const ERROR_FILE_CORRUPT: u32 = 1392;
pub const STATUS_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
pub const STATUS_PRIVILEGED_INSTRUCTION: u32 = 0xC000_0096;
pub const STATUS_IN_PAGE_ERROR: u32 = 0xC000_0006;
pub const STATUS_ACCESS_VIOLATION: u32 = 0xC000_0005;

type SehFn = unsafe extern "C" fn(*mut c_void);

unsafe extern "C" {
    fn skryb_seh_call(f: SehFn, ctx: *mut c_void) -> u32;
    #[cfg(test)]
    fn skryb_seh_raise(code: u32);
}

/// Runs `f` inside an MSVC `__try/__except` block, returning `Ok(value)` on normal return
/// or `Err(exception_code)` when a handled Win32/NTSTATUS SEH exception is caught.
///
/// # Safety
/// `f` must not panic across the FFI boundary and must hold no `Drop` resources live during
/// the C call (enforced by `Copy`).
pub unsafe fn seh_try<F, R>(f: F) -> std::result::Result<R, u32>
where
    F: Copy + FnOnce() -> R,
{
    struct Packet<F, R> {
        func: F,
        out: MaybeUninit<R>,
    }

    unsafe extern "C" fn invoke<F: Copy + FnOnce() -> R, R>(ctx: *mut c_void) {
        let pkt = unsafe { &mut *(ctx.cast::<Packet<F, R>>()) };
        let val = (pkt.func)();
        pkt.out.write(val);
    }

    let mut packet = Packet { func: f, out: MaybeUninit::uninit() };
    let code = unsafe { skryb_seh_call(invoke::<F, R>, (&mut packet as *mut Packet<F, R>).cast()) };
    if code == 0 { Ok(unsafe { packet.out.assume_init() }) } else { Err(code) }
}

/// Maps an SEH exception code during model load into `LoadError::Corrupt` (triggers one repack)
/// or `LoadError::System` (propagates without deleting the packed file).
pub fn seh_to_load_error(code: u32, context: &str) -> LoadError {
    match code {
        ERROR_FILE_CORRUPT => LoadError::Corrupt(format!("{context}: damaged pack (SEH {code})")),
        ERROR_NOT_ENOUGH_MEMORY => LoadError::System(EngineError::new(format!("{context}: not enough memory"))),
        other => LoadError::System(EngineError::new(format!("{context}: native exception 0x{other:08X}"))),
    }
}

/// Maps an SEH exception code during runtime inference into an [`EngineError`].
pub fn seh_to_engine_error(code: u32, context: &str) -> EngineError {
    match code {
        ERROR_FILE_CORRUPT => EngineError::damaged(),
        ERROR_NOT_ENOUGH_MEMORY => EngineError::new(format!("{context}: not enough memory")),
        other => EngineError::new(format!("{context}: native exception 0x{other:08X}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seh_trampoline_catches_corrupt_oom_and_illegal_instruction_without_aborting() {
        let normal = unsafe { seh_try(|| 42i32) };
        assert_eq!(normal, Ok(42));

        for code in [ERROR_FILE_CORRUPT, ERROR_NOT_ENOUGH_MEMORY, STATUS_ILLEGAL_INSTRUCTION] {
            let caught = unsafe {
                seh_try(|| {
                    skryb_seh_raise(code);
                    1i32
                })
            };
            assert_eq!(caught, Err(code));
        }

        assert!(matches!(seh_to_load_error(ERROR_FILE_CORRUPT, "open"), LoadError::Corrupt(_)));
        assert!(matches!(seh_to_load_error(ERROR_NOT_ENOUGH_MEMORY, "open"), LoadError::System(_)));
        assert_eq!(seh_to_engine_error(ERROR_FILE_CORRUPT, "run"), EngineError::damaged());
    }
}
