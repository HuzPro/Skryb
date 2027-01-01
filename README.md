<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/skryb-wordmark-dark.svg">
    <img alt="Skryb" src="brand/skryb-wordmark-light.svg" height="72">
  </picture>
</h1>

*Said like "scribe".* Skryb turns what you say into text on Windows. Press a
shortcut, talk, press it again, and the text appears wherever your cursor is.
Everything runs on your own PC. There's no account, and your voice never leaves
the computer.

## Download

Get `Skryb-Setup-<version>.exe` from the
[latest release](https://github.com/HuzPro/Skryb/releases/latest) and run it.
It's about 20 MB and the same file for every PC. It installs for your Windows
account only, so it never asks for admin rights.

Windows may say it "protected your PC", because the installer isn't signed yet.
Click **More info**, then **Run anyway**.

Skryb looks for a new version every hour and downloads it in the background.
When one is ready, click **Restart and update** in Settings. You can turn this
off there too.

Skryb is a Windows program written in Rust, with engines of its own for the speech
models. Up to 0.42 it was written in Python.

You need 64-bit Windows 11, or Windows 10 with Microsoft Edge WebView2, which
most Windows 10 PCs already have. A graphics card makes Skryb faster, but you
don't need one. An AMD card needs driver 26.2.2 or newer.

To run Skryb from its source code, follow
[INSTALL.md](https://github.com/HuzPro/Skryb/blob/main/INSTALL.md).

## Getting started

Open Skryb from the Start menu. The first time, it helps you pick a model,
downloads it and lets you try it. After that, press `Ctrl+Alt+M` in any app,
talk, and press it again. You can change the shortcut whenever you like.

If something goes wrong, run `skryb --doctor` in a terminal and put what it
prints in your bug report.

## What it does

- **Types into any app.** Use as many shortcuts as you like, with letters,
  numbers, F keys or mouse buttons 3 to 5. Press one to start and stop, or hold
  it while you talk. Double-tap a hold shortcut to keep recording with your hands
  free. What you had copied is still on the clipboard afterwards. If a stray
  click takes the cursor out of the text box, Skryb puts it back first.
- **Three sizes of model.** Small is Phonon-2.5 (164 MB, English only). Medium is
  Cohere Transcribe 2.0 Nano (0.9 GB) and Large Cohere Transcribe 2.0 (4.3 GB),
  both in 14 languages. Parakeet Ultra knows 25, and Qwen3-ASR also Urdu and
  Hindi.
- **Uses what your PC has.** That can be an NVIDIA or AMD graphics card, an Intel
  NPU, or only the processor. Without an NVIDIA or AMD card, Skryb picks Phonon,
  which writes 10 seconds of speech in about 0.2 s on a 6-core desktop.
- **Spells your names right.** List the people, products and words you use, and
  Skryb tells the model about them. Qwen3-ASR also reads your notes about them,
  like "the app I'm building". If one still comes out wrong, select it and say it
  again. Skryb then offers to fix that spelling every time.
- **Meetings.** It records your microphone and what your PC plays, writes down
  who said what, and keeps the recording next to the text. It reads audio and
  video files too, and the voice notes people send you on WhatsApp and Telegram.
  Copy the text, or save it as a text file, Markdown or subtitles.
- **Text while you talk (experimental).** Parakeet Ultra can do it on a graphics
  card, and Nemotron Streaming, which knows only English, on any PC.
- **Stays out of the way.** There's an icon by the clock, and a small pill on the
  screen while you dictate.

## Dictate from a Stream Deck, a mouse button or a script

Have the button open `%LOCALAPPDATA%\Programs\Skryb\python\Skryb.exe` with one of
these after it:

- `dictate` starts a dictation or ends the one you're in, like your shortcut.
- `dictate start`, `dictate stop` and `dictate cancel` only ever do that one thing.

In a terminal or a script it's `skryb dictate`. `skryb dictate status` prints
what Skryb is doing: `loading`, `idle`, `recording`, `transcribing` or `error`.
Skryb has to be running.

## Meetings from a terminal or an AI assistant

You can read saved meetings without opening Skryb:

- `skryb meetings list` lists them, newest first. Each has an id that stays the
  same when you rename the meeting.
- `skryb meetings search <text>` finds words in every meeting and in your notes,
  inside longer words too.
- `skryb meetings show <id>` prints one. `--format` can be `md`, `json`, `srt` or
  `vtt`. `--speaker`, `--from` and `--to` (in seconds) print part of it.
- `skryb transcribe <file>` sends an audio or video file to Skryb, waits, and
  prints the text. `-o <file>` saves it instead. `--lang` can be `en`, `ur` or
  `ar`. If you leave it out, Skryb takes the language in your meeting settings,
  or English when that's English and Urdu mixed. Skryb has to be running.
- Add `--json` to `list` or `search` to use them in scripts.
- `skryb mcp` lets AI assistants such as Claude Code, Codex or Cursor read your
  meetings over MCP (stdio).

Assistants can't read anything until you turn that on in Settings, and there's a
separate switch for your dictation history. They can read meetings and your
notes, and the only thing they can write is a meeting's `summary.md`. The summary
it replaces is kept as `summary.previous.md`. What they read goes to the company
that runs them.

To connect one, press **Copy** under **AI assistants** in Settings and paste it
into the assistant's MCP settings. It looks like this:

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

`integrations/skryb-meetings/SKILL.md` tells an assistant how to use these tools.

## Privacy

Skryb doesn't save what you dictate until you turn on **Save my dictations** in
History settings. The text and the sound then go to the folder shown there,
which is `%APPDATA%\Skryb\diagnostics` unless you change it. Pick a folder that
isn't synced or shared. While you talk, the sound goes there every few seconds,
so it isn't lost if Skryb or the PC crashes. If you turn it off again, what's
already saved stays until you delete it. The ordinary logs never contain what
you said.

Meetings are different. Skryb saves the sound and the text of every meeting you
record and every file you give it. Each one gets its own folder on your PC and
stays there until you delete it. They go in `D:\Meetings`, or in
`Documents\Skryb Meetings` if you have no D: drive. You can change that under
**Meetings folder**.

**Record my corrections** is off by default and only works while Skryb saves your
dictations. After a dictation it saves what you type in that window, until you
press Enter, Tab or Esc, click, or go to another window. The window's title is
saved with it.

**Count what I use** is off by default too. It counts which pages, buttons and
settings you use, in a file called `telemetry.jsonl` next to the logs. What you
say, names and folders are never in it, and Skryb never sends it anywhere. You
can export it or delete it in Settings.

What you dictate into a password box isn't saved. In a window that runs as
administrator, Skryb can't tell that it is one.

Two things send text to another company, and only if you turn them on. The
meeting coach and meeting summaries send the meeting's text, the speakers' names
and your notes to Anthropic with your own API key. AI assistants read your
meetings, as described above.

## License

The application is licensed under
[Apache-2.0](https://github.com/HuzPro/Skryb/blob/main/LICENSE.txt).
Downloaded models have their own licenses. Cohere Transcribe is Apache-2.0 too.

## Sponsorship

The open-source release of Skryb was partly sponsored by
[BitSmith365](https://github.com/BitSmith365).
