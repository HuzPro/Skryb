# Run Skryb from source

Most people should use the installer from the
[latest release](https://github.com/HuzPro/Skryb/releases/latest). This page is
for running a checkout.

## What you need

- Windows 10 or 11, 64-bit.
- Python 3.12 for AMD graphics cards. Anything else also runs on 3.11.
- Git.
- [Rust](https://rustup.rs), Node 22 and pnpm 11, to build the window.

## Pick a requirements file

| File | For |
|------|-----|
| `requirements-amd.txt` | AMD graphics cards. Gets PyTorch for ROCm 7.2.1 from AMD. |
| `requirements-nvidia.txt` | NVIDIA graphics cards. Gets PyTorch for CUDA. |
| `requirements-cpu.txt` | No graphics card, or an Intel NPU or Intel graphics. The smallest download. |
| `requirements-all.txt` | You already have the right PyTorch installed. |
| `requirements.txt` | The core packages without PyTorch. |

## Install it

```powershell
git clone https://github.com/HuzPro/Skryb.git
cd Skryb

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements-amd.txt   # or -nvidia, or -cpu
pip install --no-deps -e .
.\scripts\build_ui.ps1               # builds the window, about a minute
python -m skryb
```

The first start asks which model you want and downloads it. Run
`scripts\build_ui.ps1` again when something under `ui\` changes.

A checkout doesn't have Skryb's own engines. PyTorch or OpenVINO does the work
then, which is slower. [native/README.md](native/README.md) says how to build
them. Without them Phonon needs OpenVINO, which its download brings along on
Python 3.12. On 3.11, `pip install -e .[npu]` adds it.

`skryb-gui.exe` starts Skryb without a console window.
`skryb --create-shortcut` puts **Skryb (Dev)** in the Start menu.
`skryb --enable-autostart` and `--disable-autostart` decide whether it starts
with Windows. The installer's uninstaller doesn't remove that entry.

## Which model runs where

| Your PC | What a fresh install picks |
|---|---|
| AMD graphics card | `cohere-transcribe-2.0-nano`: 14 languages, 0.9 GB |
| The same without Skryb's own engines, or with Windows in a language that only Ultra knows, such as Czech or Russian | `parakeet-ultra`: 25 languages, 1.3 GB |
| NVIDIA graphics card | `parakeet-ultra`, because no Cohere model has run on one yet |
| Neither | `phonon-2.5-english`: English only, 164 MB, runs on the processor |
| Intel Core Series 3 with an NPU | `phonon-2.5-english`, on the NPU |

`cohere-transcribe-2.0` made the fewest mistakes in our English tests. It's a
4.3 GB download, and needs 2.2 GB more on the disk for the file it is packed into.
Both Cohere models run on graphics cards and processors, and only on Skryb's own
engines. When one isn't sure what you said, `qwen3-asr-1.7b` reads it again, if you
have it and a graphics card or a processor with AVX2 to run it.

`qwen3-asr-1.7b` knows Urdu and Hindi. It runs on graphics cards, Intel NPUs and
processors with AVX2. On a processor, keep Phonon downloaded too: for English it
guesses the text first and Qwen only checks it, which is up to twice as fast.

On a 6-core desktop limited to AVX2, Skryb's own engines turned 10 seconds of
speech into text in about 0.2 s with Phonon and Parakeet, and in about 1 s with
Qwen. Cohere Transcribe 2.0 Nano is as fast as Phonon, and the big one takes about
four times as long. That takes AVX2, which Intel Core processors have since 2013
and AMD's since 2015. All of them but Qwen also run without it, on Celerons and
Pentiums from before late 2020 for example. Nobody has tried that on a real one yet.
Two cores of that desktop took 0.7 s for 10 seconds of speech that way with Phonon or
Nano, and a Celeron will take several times as long.

Meetings use the model you dictate with, if it's a Cohere model or Qwen. With any
other they use one of those you have, Qwen first. In Arabic a Cohere model comes
first, because those make fewer mistakes there, then `jais-asr`, then Qwen. If you
have none of them, Skryb offers `cohere-transcribe-2.0-nano`, or `qwen3-asr-1.7b`
without Skryb's own engines. On an NVIDIA card it offers `qwen3-asr-1.7b`, and
`jais-asr` for Arabic, until a Cohere model has run on one.

Meetings tell people apart on all of these PCs. On the processor that takes AVX2
too, and about 30 s for an hour of recording on that desktop. Without AVX2, everyone
on a call is Speaker 1.

### Intel NPU and Intel graphics

`pip install -e .[npu]` adds OpenVINO. `requirements-cpu.txt` already has it. You
need Intel's NPU driver 32.0.100.5540 or newer.

- **Parakeet and Phonon** run their encoder on the NPU and the rest on the
  processor. The first load builds the NPU version, which takes about a minute
  once. Phonon takes dictation on the processor meanwhile. Later loads take less
  than a second. On an NPU other than Core Series 3, Parakeet uses it by itself.
  For Phonon, pick **NPU or processor** under **Advanced**, **Runs on**.
- **Qwen3-ASR** and the models that only meetings use need no PyTorch there. The
  first load takes under a minute per part. If you have Phonon too, it guesses
  the text first and Qwen only checks it, which is much faster.
- **Cohere Transcribe** runs on the processor. On an Intel Core Series 3 you can
  pick the NPU for it under **Advanced**, **Runs on**. It says "not tried yet" there,
  because it has never run on a real one. It needs OpenVINO and AVX2.
- **Intel graphics are experimental**, because nobody has tried them yet. To use
  Arc or Iris Xe graphics on a PC without an NPU, an NVIDIA or an AMD card, pick
  **NPU or processor** under **Advanced**, **Runs on**. Qwen3-ASR prefers an Arc
  card to the NPU.
- The first time a dictation model runs on an NPU or on Intel graphics, Skryb
  compares its results with the processor's. If they're wrong, or the model can't
  run there, the processor does the work, and the Home page says why.

`python scripts\check_npu.py` shows how busy Windows says the NPU is, and compares
its speed with the Intel graphics and the processor.
`python scripts\check_intel.py` times each step of Qwen3-ASR and Phonon on them.
OpenVINO's converter would report usage to Intel, so Skryb keeps that part from
loading.

## Text while you talk (experimental)

On the Model page, set **When the text appears** to **While you talk**. It needs
an NVIDIA or AMD graphics card and the PyTorch that belongs to it.
`parakeet-ultra` and `nemotron-speech-streaming-en-0.6b` can do it. Nemotron
shows the words sooner.

## Graphics cards

### AMD

- The PyTorch from AMD is for the RX 7000 and RX 9000 series, and only for Python
  3.12.
- You need AMD's driver 26.2.2 or newer.
- Keep PyTorch and torchaudio on the same ROCm version.
- `torch.distributed` isn't in AMD's Windows build. Packages that import it, such
  as `torchao`, `bitsandbytes`, `flash-attn`, `deepspeed` and `triton`, crash
  there, so don't add them.
- Skryb's own engines for Parakeet, Cohere Transcribe, Qwen3-ASR and speaker
  labels don't use PyTorch. They're faster, and Skryb picks them on the RX 5000 to
  RX 9000 series and on Radeon 680M to 890M graphics. Only the RX 9060 XT has been
  tested, so on any other card they check themselves when they load.

### NVIDIA

- `requirements-nvidia.txt` uses PyTorch for CUDA 13.0, which needs driver 580 or
  newer and covers the RTX 20 to RTX 50 series. For a GTX 10 or older, change
  `cu130` to `cu126` in that file. Those builds don't run on an RTX 50.
- Keep PyTorch below 2.15. From 2.15 on, pip finds a Windows build on PyPI that
  only uses the processor, and takes that one.
- You don't need the CUDA Toolkit.
- Skryb's own engines have an experimental build for the GTX 10 to RTX 50
  series. They check themselves when they load.

### When a card doesn't work

- The first time a version of Skryb sees a card, it tries it in a separate
  process. If the driver crashes or hangs there, or ends Skryb twice in a row while
  the model loads, Skryb doesn't use the card until you update the driver, change
  the card or update Skryb.
- If one of Skryb's own engines doesn't start or can't dictate, PyTorch takes over
  on the same card when it supports that card. Otherwise the processor does. A
  message by the clock and the Home page tell you, with the reason.

### You already have your own PyTorch

Install `requirements-all.txt` with a constraints file that pins your versions.
The file doesn't list PyTorch, but torchaudio depends on it and pip could replace
yours.

## When something doesn't work

`python -m skryb --doctor` prints your Python and PyTorch versions, your graphics
card and where the models are. Put that in the issue if you report one.

- **"Cannot install torch>=X because these package versions have conflicting
  dependencies"**: PyTorch and torchaudio don't match. Start with a new
  environment and the requirements file for your PC.
- **"Could not find a version that satisfies the requirement
  torch==2.9.1+rocm7.2.1"**: that build is only for Python 3.12. Make the
  environment again with `py -3.12 -m venv .venv`.
