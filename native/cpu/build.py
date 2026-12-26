"""Build the processor engines, one DLL per instruction set: Parakeet's encoder (npk_cpu.c), Qwen3-ASR (qasr_cpu.c), Cohere
Transcribe 2.0 (ct_cpu.c) and who is talking in a meeting (nd_cpu.c).

    python native/cpu/build.py [output folder] [npk_cpu | qasr_cpu | ct_cpu | nd_cpu] [instruction set]

With the clang of AMD's ROCm wheel, which the GPU engines are built with too, and the Windows SDK that
native/tdt/build.py finds. Windows only.
"""

import concurrent.futures
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tdt"))
from build import _msvc  # noqa: E402


def _resolve_clang() -> Path:
    if clang := os.environ.get("CLANG"):
        return Path(clang)
    if rocm_sdk_dir := os.environ.get("ROCM_SDK_DIR"):
        return Path(rocm_sdk_dir) / "_rocm_sdk_core/lib/llvm/bin/clang.exe"
    return Path(sys.prefix) / "Lib/site-packages/_rocm_sdk_core/lib/llvm/bin/clang.exe"


CLANG = _resolve_clang()
SOURCES = [source.stem for source in sorted(HERE.glob("*.c"))]
_AVX2 = ["-mavx2", "-mfma", "-mf16c"]
# Nothing in them that cpu_level() in native/tdt/tdt_cpu.c doesn't look for before it picks one.
_AVX512 = [*_AVX2, "-mavx512f", "-mavx512dq", "-mavx512bw", "-mavx512vl", "-mavx512vnni", "-mtune=icelake-client"]
VARIANTS = {
    "sse41": ["-msse4.1"], "avx2": _AVX2, "avxvnni": [*_AVX2, "-mavxvnni"], "avx512": _AVX512,
    # The AVX-VNNI kernels in the encoding Zen 4 has, to measure them on a processor without AVX-VNNI. Not shipped.
    "ymmvnni": [*_AVX2, "-mavx512f", "-mavx512vl", "-mavx512vnni", "-DYMM"],
}
_SHIPPED = ("avx2", "avxvnni", "avx512")
# Processors without AVX2 only get the engines of the model they start with and of Cohere's, which also writes meetings.
_SHIPPED_TOO = {"npk_cpu": ("sse41",), "ct_cpu": ("sse41",)}


def _compile_dll(clang: Path, out: Path, environment: dict[str, str], source: str, name: str) -> str:
    subprocess.run(
        [str(clang), "-O3", "-std=c11", "-shared", "-ffp-contract=fast", "-fno-math-errno", "-Wall",
         "-Wno-unused-parameter", "-Wno-unused-function", "-Wno-microsoft-anon-tag", *VARIANTS[name],
         str(HERE / f"{source}.c"), "-o", str(out / f"{source}_{name}.dll"), "-lSynchronization"],
        check=True, env=environment,
    )
    return f"{source}_{name}.dll"


def main(out: Path, sources: list[str], variants: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tasks = [
        (source, name)
        for source in sources
        for name in (variants or (*_SHIPPED, *_SHIPPED_TOO.get(source, ())))
    ]
    if not tasks:
        return
    clang = _resolve_clang()
    environment, _ = _msvc()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(tasks), os.cpu_count() or 4)) as pool:
        futures = [pool.submit(_compile_dll, clang, out, environment, source, name) for source, name in tasks]
        for future in concurrent.futures.as_completed(futures):
            print(f"built {future.result()}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "build", sys.argv[2:3] or SOURCES, sys.argv[3:])
