# Run Skryb from source

Most people should use the installer from the
[latest release](https://github.com/HuzPro/Skryb/releases/latest). This page is
for running a checkout.

## What you need

- Windows 10 or 11, 64-bit.
- Git.
- [Rust](https://rustup.rs). It fetches the version in `rust-toolchain.toml` by itself.
- Visual Studio 2022's C++ build tools.
- Node 22 and pnpm 11, to build the window.
- Python 3.12, to build the engines. Skryb itself doesn't use Python.

## Run it

```powershell
git clone https://github.com/HuzPro/Skryb.git
cd Skryb
.\scripts\build_ui.ps1               # the window, about a minute
cargo run --release --bin skryb
```

The first start asks which model you want and downloads it. Run
`scripts\build_ui.ps1` again when something under `ui\` changes.

The models run on Skryb's own engines, which a checkout doesn't have yet.
[native/README.md](native/README.md) says how to build them. Skryb finds them in
the folders they are built into. The ones for the processor take a few minutes and
are enough to dictate.

A checkout uses the same settings and models as an installed Skryb. To keep them
apart, set `SKRYB_HOME` to a folder of its own, or make a folder called `home`
beside `skryb.exe`.

`skryb-cli.exe` beside it has the commands for terminals and AI assistants.

## Tests

```powershell
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
pnpm --dir ui test
```

Tests marked as ignored need a model, a card or a recording.

## Which model runs where

| Your PC | What a fresh install picks |
|---|---|
| AMD graphics card | `cohere-transcribe-2.0-nano`: 14 languages, 0.9 GB |
| The same, with Windows in a language that only Ultra knows, such as Czech or Russian | `parakeet-ultra`: 25 languages, 1.3 GB |
| NVIDIA graphics card | `parakeet-ultra`, because no Cohere model has run on one yet |
| Neither | `phonon-2.5-english`: English only, 164 MB, runs on the processor |
| Intel Core Series 3 with an NPU | `phonon-2.5-english`, on the NPU |

`cohere-transcribe-2.0` made the fewest mistakes in our English tests. It's a
4.3 GB download, and needs 2.2 GB more on the disk for the file it is packed into.
Both Cohere models run on graphics cards and processors. When one isn't sure what
you said, `qwen3-asr-1.7b` reads it again, if you have it and a graphics card or a
processor with AVX2 to run it.

`qwen3-asr-1.7b` knows Urdu and Hindi. It runs on graphics cards, Intel NPUs and
processors with AVX2. On a processor, keep Phonon downloaded too: for English it
guesses the text first and Qwen only checks it, which is up to twice as fast.

On a 6-core desktop limited to AVX2, 10 seconds of speech take about 0.2 s with
Phonon and Parakeet, and about 1 s with Qwen. Cohere Transcribe 2.0 Nano is as
fast as Phonon, and the big one takes about four times as long. That takes AVX2,
which Intel Core processors have since 2013 and AMD's since 2015. All of them but
Qwen also run without it, on Celerons and Pentiums from before late 2020 for
example. Nobody has tried that on a real one yet.

Meetings use the model you dictate with, if it's a Cohere model or Qwen. With any
other they use one of those you have, Qwen first. In Arabic a Cohere model comes
first, because those make fewer mistakes there, then `jais-asr`, then Qwen. If you
have none of them, Skryb offers `cohere-transcribe-2.0-nano`. On an NVIDIA card it
offers `qwen3-asr-1.7b`, and `jais-asr` for Arabic, until a Cohere model has run
on one.

Meetings tell people apart on all of these PCs. On the processor that takes AVX2
too, and about 30 s for an hour of recording on that desktop. Without AVX2, everyone
on a call is Speaker 1.

### Intel NPU and Intel graphics

You need Intel's NPU driver 32.0.100.5540 or newer. Skryb downloads OpenVINO with
the first model that runs on one.

- **Parakeet and Phonon** run their encoder on the NPU and the rest on the
  processor. The first load builds the NPU version, which takes about a minute
  once. Phonon takes dictation on the processor meanwhile. Later loads take less
  than a second. On an NPU other than Core Series 3, Parakeet uses it by itself.
  For Phonon, pick **NPU or processor** under **Advanced**, **Runs on**.
- **Qwen3-ASR** and the models that only meetings use take under a minute per part
  at the first load. If you have Phonon too, it guesses the text first and Qwen
  only checks it, which is much faster.
- **Cohere Transcribe** runs on the processor. On an Intel Core Series 3 you can
  pick the NPU for it under **Advanced**, **Runs on**. It says "not tried yet" there,
  because it has never run on a real one.
- **Intel graphics are experimental**, because nobody has tried them yet. To use
  Arc or Iris Xe graphics on a PC without an NPU, an NVIDIA or an AMD card, pick
  **NPU or processor** under **Advanced**, **Runs on**. Qwen3-ASR prefers an Arc
  card to the NPU.
- The first time a dictation model runs on an NPU or on Intel graphics, Skryb
  compares its results with the processor's. If they're wrong, or the model can't
  run there, the processor does the work, and the Home page says why.

## Graphics cards

- **AMD.** You need driver 26.2.2 or newer. Skryb uses the RX 5000 to RX 9000
  series and Radeon 680M to 890M graphics. Only the RX 9060 XT has been tested, so
  on any other card the engines check themselves when they load.
- **NVIDIA.** The engines have an experimental build for the GTX 10 to RTX 50
  series. They check themselves when they load. You need only the driver.
- The first time a version of Skryb sees a card, it tries it in a separate
  process. If the driver crashes or hangs there, or ends Skryb twice in a row while
  the model loads, Skryb doesn't use the card until you update the driver, change
  the card or update Skryb.
- If an engine doesn't start on the card or can't dictate there, the processor
  does the work. A message by the clock and the Home page tell you, with the
  reason.

## When something doesn't work

`skryb --doctor` prints your graphics card, the engines and where the models are.
In a checkout that's `cargo run --bin skryb-cli -- --doctor`. Put what it prints in
the issue if you report one.
