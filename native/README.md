# Native engines (AMD RX 5000 to 9000; NVIDIA GTX 10 to RTX 50, experimental)

Hand-written HIP kernels behind `qasr.dll`, loaded by `crates/engine/src/qasr.rs` for the `qwen3-asr-1.7b` model.
`engine/cohere.hip` runs Cohere Transcribe 2.0 on the same kernels, in either size and in 8 or 16 bits, behind the calls
of `cpu/ct_cpu.c` (`crates/engine/src/native_cohere.rs`).

`engine/whisper.hip`, in the same DLL, runs the Urdu model of meetings and files (Whisper Hindi2Hinglish Apex, a Large v3
Turbo): `wh_open` reads the downloaded `model.safetensors` straight to the card, so nothing is packed and no second copy
lies on the disk, and checks at load what it alone asks of the card. `crates/urdu` makes the sound features and picks the
tokens, by the same code as for the processor. Without the card, without room on it or when it fails in the middle of a
meeting, the processor writes the line (`crates/app/src/meetings/urdu_on_card.rs`). A DLL from before it has no `wh_*`
and leaves Urdu to the processor as well.

Build (needs AMD's `rocm-sdk-core` 7.2.1 wheel in the Python 3.12 on `PATH`, plus Visual Studio
2022's C++ build tools; no GPU needed). `rocm-sdk-devel` isn't needed: with or without it the DLLs
differ only in their link timestamp. Visual Studio 2026's C++ library
(MSVC 14.51) doesn't compile with ROCm 7.2.1's HIP headers, so CI builds on `windows-2022`:

```bash
python -m pip install --no-deps --find-links https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/ rocm-sdk-core==7.2.1
bash native/engine/build.sh
```

The three engines build independently, so `build.sh` for engine, parakeet and diar can run at the
same time. One takes about 90 s for all chips, or 14 s with `AMD_ARCHS=gfx1200` for one. CI does the
same, and the installer puts the DLLs next to the program of each version. The app loads those, then `native/*/build` in a
source checkout; `QASR_DLL`, `NPK_DLL` and `ND_DLL` override both. The AMD chips they are compiled for are listed in
`engine/amd_archs.sh`, and the app offers the engines on the same ones (`NATIVE_GPU_ARCHS` in `crates/engine/src/dll_lookup.rs`). Only the RX 9060 XT (gfx1200)
has been measured; every other card has the self-check at load, below.

Run HIP binaries from a short path: the HIP runtime crashes (0xC0000409) when its module path is long.

Benchmark against the PyTorch reference (clips stay outside the repo, in `D:/VoiceToText_bench`):

```bash
python native/bench/corpus.py
<venv with ROCm torch + transformers>/python native/bench/reference.py --model <Qwen3-ASR-1.7B-hf dir>
native/engine/build/qasr-bench.exe <snapshot>/.qasr/qwen3-asr.bin D:/VoiceToText_bench/corpus.jsonl D:/VoiceToText_bench/native.jsonl
python native/bench/compare.py
```

`QASR_DRAFT=0` turns off speculative decoding; `QASR_PROFILE=1` adds per-op prefill times to the stats.

## NVIDIA build

The same sources build for NVIDIA through `engine/gpu.h` (HIP's runtime names mapped onto CUDA's) and `engine/tile.h`
(the 16x16x16 bf16 tile product: WMMA on RDNA 3 and 4, two `mma.sync` m16n8k16 on RTX 30 to 50, plain multiply-adds on
older cards of both). One DLL per engine (`qasr_cuda.dll`, `npk_cuda.dll`, `nd_cuda.dll`) carries code for sm_61
(GTX 10), sm_75 (GTX 16, RTX 20), sm_86 (RTX 30), sm_89 (RTX 40) and sm_120 (RTX 50) plus PTX, with the CUDA runtime
linked in: users need only the NVIDIA driver. No GPU needed to build:

```bash
python native/cuda/fetch_toolkit.py   # nvcc, the runtime and CCCL from NVIDIA's archives, into native/cuda/build
python native/cuda/build.py           # all four, next to the AMD ones in native/*/build
```

Every engine runs `gpu_self_check` at load: the GEMM paths and attention on small random inputs against a CPU
reference. A GPU the kernels misbehave on fails to load (and Skryb retries on the CPU) instead of writing nonsense.

`-DMMA_NV_LAYOUT` and `-DMMA_GFX11_LAYOUT` build the RTX 30 to 50 and RDNA 3 tile layouts for another AMD card, with the
matrix product done by shuffles, so everything but those cards' own instructions can be checked on the RX 9060 XT;
`-DMMA_SOFT_LAYOUT` builds the plain path. On the bench corpus all three match the AMD build to bf16 rounding.

## CPU TDT decoder (`native/tdt`)

`tdt_cpu.dll` decodes for the NPU engine (`crates/openvino/src/parakeet.rs`): the greedy TDT walk, the prediction
LSTM and the joint in one call per clip, as int8 dot products (AVX-VNNI-INT8, else VNNI, else AVX2, else SSE4.1, else
plain C, picked at run time), with each product's rows split among three threads. No GPU, ROCm or CUDA:

```bash
python native/tdt/build.py   # MSVC on Windows (found through vswhere), gcc elsewhere; into native/tdt/build
```

The app loads `tdt_cpu.dll` from its own folder when installed, then from the build folder; `TDT_CPU_DLL` overrides
both, and without it the engine decodes through OpenVINO. On a Core 5 320 it decodes 10 s of speech in about
17 ms against OpenVINO's 44, with the same tokens as NumPy's fp32 decoder on the clips it was checked on.

## Processor engines (`native/cpu`)

For PCs without a graphics card Skryb can use. `npk_cpu.c` runs Parakeet's encoder (Phonon and Ultra) on int8 weights,
or 4-bit ones where a row holds only five values, as Phonon's do; `tdt_cpu.dll` makes the features and picks the words.
`qasr_cpu.c` runs both halves of Qwen3-ASR on int8 weights, `ct_cpu.c` all of Cohere Transcribe 2.0 in either size, and
`nd_cpu.c` the model that tells people apart in a meeting. `cpu.h` holds what they share. Work is cut into small pieces the
threads take one after another, so an efficiency core simply takes fewer. Plain C: no GPU, ROCm, OpenVINO or PyTorch.

```bash
python native/cpu/build.py   # with the ROCm wheel's clang and the Windows SDK; into native/cpu/build
```

There is one DLL of each per instruction set, and `cpu_level()` in `tdt_cpu.dll` says which one this processor gets
(`avx2` when its best one is missing):

| Build | Needs | Processors |
|---|---|---|
| `avx512` | AVX-512 with VNNI and VBMI | Intel Ice, Tiger and Rocket Lake; AMD Zen 4 and 5 |
| `avxvnni` | AVX-VNNI | Intel 12th generation to Panther Lake |
| `avx2` | AVX2, FMA and F16C | Intel Core from Haswell (2013), Celeron and Pentium from late 2020; AMD from Excavator (2015) to Zen 3 |
| `sse41`, of `npk_cpu.c` and `ct_cpu.c` | SSE4.1 | Older ones, down to SSE4.1 |

Without AVX2 the other two don't run, so there Skryb doesn't offer Qwen3-ASR and can't tell people apart in a meeting. No processor
without AVX2 has run `sse41` yet: it was timed on two cores of a Ryzen 5 7600, and Intel's SDE found no instruction in it that a
Celeron N4020 lacks.

At load the engine multiplies one block of the real weights and compares it with plain C; if that fails, or memory runs
out, the load fails and Skryb takes the next engine. `sse41` has to do the same with weights it makes up before Skryb counts
on it at all (`works_here`). If it can't, Skryb brings OpenVINO along with the model instead.

The app loads `npk_cpu_*.dll`, `qasr_cpu_*.dll`, `ct_cpu_*.dll` and `nd_cpu_*.dll` from its own folder when
installed, then from the build folder; `NPK_CPU_DLL`, `QASR_CPU_DLL`, `CT_CPU_DLL` and `ND_CPU_DLL` override both.
The weights are packed at the first load into `.native-cpu/` inside the download, one tensor at a time, and memory-mapped
read-only from then on.

Qwen3-ASR checks a whole draft in the pass that reads the prompt. For English the draft is Phonon's text, when Phonon is
downloaded; it only decides how many passes a clip takes, never a word of it.

Cohere's engine takes sound and gives every token's score, and `crates/engine/src/cohere_writer.rs` picks the tokens: it
checks a draft the same way and listens for listed names much as `tdt_cpu.c` does. The graphics card's engine leaves that to it as well,
and reads the same packed file. On a PC with an Intel NPU, `crates/openvino/src/cohere.rs` runs the encoder's layers there, from that file too: `ct_begin`
gives it what goes into the first layer, and `ct_finish` takes what comes out of the last.
