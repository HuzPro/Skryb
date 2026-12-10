<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/skryb-wordmark-dark.svg">
    <img alt="Skryb" src="brand/skryb-wordmark-light.svg" height="72">
  </picture>
</h1>

*Said like "scribe".* Local, offline speech-to-text dictation for Windows. Press a hotkey, speak,
and the transcription is typed straight into whatever window has focus. All
transcription runs on your own machine. There's no cloud and no account, and
your audio never leaves the computer.

## Download

Get `Skryb-Setup-<version>.exe` from the
[latest release](https://github.com/HuzPro/Skryb/releases/latest) and
run it. The installer detects your GPU, lets you pick NVIDIA (CUDA), AMD
(ROCm) or CPU, and downloads the matching PyTorch build during setup. On a GPU
machine that download is several GB. It installs for your Windows account
only, so it never asks for admin rights.

Skryb checks GitHub for a new version once an hour and downloads it in the
background. When one is ready, it asks you; click **Restart and update** and
it installs and opens again. Turn the checks off in Settings > Updates.

The installer isn't code-signed yet, so Windows SmartScreen may say it
protected your PC. Click **More info**, then **Run anyway**.

You need 64-bit Windows 11, or Windows 10 with the Microsoft Edge WebView2
Runtime, which most Windows 10 PCs already have. A GPU is recommended but not
required. On AMD, the ROCm runtime needs Adrenalin driver 26.2.2 or newer.

To run from source instead, follow
[INSTALL.md](https://github.com/HuzPro/Skryb/blob/main/INSTALL.md).

## Getting started

Launch Skryb from the Start Menu, or run `skryb` in a terminal.
The first run opens a setup window where you pick a model, download it and
set your hotkey. Then dictate anywhere. Press the hotkey, talk, press it
again, and the text is typed into the active window.

If something misbehaves, run `skryb --doctor` and read the report. It
covers Python, PyTorch, the GPU and the model cache in one go, and it's the
first thing to include in a bug report.

## Features

- **Dictate into any app.** Set up as many toggle or hold shortcuts as you
  like, on keys (punctuation and the Copilot key included) or mouse buttons 3
  to 5. The default is `Ctrl+Alt+M`. Double-tap a hold shortcut to go
  hands-free. The shortcut's last key never reaches the focused app, and your
  clipboard is preserved.
- **Local models, in three sizes.** Small is Phonon-2.5 English (CPU or Intel
  NPU, no GPU), Medium is Parakeet Ultra (`parakeet-ultra`, the default on a
  GPU) and Large is Qwen3-ASR 1.7B, the most accurate.
- **Live streaming mode (experimental).** Text appears while you speak, using
  Parakeet or the cache-aware `nemotron-speech-streaming-en-0.6b`. GPU only.
- **GPU first, CPU works too.** CUDA and ROCm, Windows ROCm included, are
  first-class. On a computer with no GPU the default is `phonon-2.5-english`, Parakeet
  v3 shrunk to 164 MB (English only). It runs on Fermion Research's CPU engine
  at roughly 15 to 30 times faster than real time.
- **Spells your names right.** List the people, products and terms you say on
  the Dictionary page, with a note such as "the app I'm building". Dictation and
  meetings tell the model about them. Select a name it got wrong and say it
  again to get the other spelling; Skryb then offers to swap that spelling
  every time.
- **Small footprint.** A tray icon, plus a pill on screen while you dictate.
  Settings and History open in a separate 3.5 MB window only when you ask for
  them, and it closes completely when you close it.

## Meetings from a terminal or a coding agent

Saved meetings can be read without opening Skryb's window:

- `skryb meetings list` lists them, newest first, each with an id that stays
  the same when you rename the meeting. `skryb meetings search <text>` finds
  words in every meeting's lines and your notes, inside words too (`0.21`,
  part of an Urdu or Arabic word). `skryb meetings show <id>` prints one, with
  `--format md`, `json`, `srt` or `vtt`, and `--speaker`, `--from` and `--to`
  (seconds) to print part of it. Add `--json` to `list` or `search` for scripts.
- `skryb transcribe <file>` hands an audio or video file to the running Skryb,
  waits, and prints the transcript (`-o <file>` saves it instead). It becomes a
  meeting like any other. `--lang en`, `ur` or `ar` picks the language; the
  default is the one in Meetings settings. Skryb has to be running.
- `skryb mcp` serves your meetings to coding agents such as Claude Code, Codex
  or Cursor over MCP (stdio). It is off until you turn on agent access in
  Settings, and your dictation history is shared only if you turn that on
  too. Agents can read meetings and your notes, and the only thing they can
  write is a meeting's `summary.md`.

The **Copy MCP config** button next to the switch copies the entry for your
agent's MCP settings, with the right path. It looks like this:

```json
{
  "mcpServers": {
    "skryb": {
      "command": "C:\\Users\\you\\AppData\\Local\\Programs\\Skryb\\python\\skryb-cli.exe",
      "args": ["mcp"]
    }
  }
}
```

`integrations/skryb-meetings/SKILL.md` is a short skill telling an agent how
to use these tools.

## Privacy

Audio and transcripts aren't saved by default. The **Save history** switch in
History settings, behind the sliders button on the History page, lets you opt
in, and saved sessions go to the logs folder. Ordinary logs hold timing and
status information, never transcript text.

Usage data is off by default too. **Keep usage data** in Settings records which
pages, buttons and settings you use, and nothing you say or type: no dictated
text, audio, names or folders. It stays in `telemetry.jsonl` in the logs folder
and is never sent anywhere. Skryb uses it to put the History action you use
most first. Settings can export it as one file, to read yourself or send to
the developers if you choose, and can delete it.

The default folder is `%APPDATA%\Skryb\diagnostics`. Use a local folder
that isn't synced or shared. Turning history off keeps the files already
saved, so delete them yourself if you no longer want them. Automatic cleanup
keeps the last 50 marked sessions. Older, unmarked folders stay until you
remove them.

Edit capture is also off by default. It needs history turned on and the
separate **Capture my edits** switch in History settings, and it starts the
next time Skryb starts. It saves your edits to dictated text along with window
titles, so only turn it on deliberately. Turning it or history off stops edit
capture writing at once.

## License

The application is licensed under
[Apache-2.0](https://github.com/HuzPro/Skryb/blob/main/LICENSE.txt).
Downloaded models have their own licenses.

## Sponsorship

The open-source release of Skryb was partly sponsored by
[BitSmith365](https://github.com/BitSmith365).
