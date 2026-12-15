"""Try reliable paste and the clipboard-history markers on the real clipboard, with real keys.

RUN IT IN A THROWAWAY VM ONLY. It overwrites the clipboard, opens windows and types into
whatever has the focus. It refuses to start without --in-a-vm.

    python scripts\\check_reliable_paste.py --in-a-vm [--repeat 10] [--gap 0.3] [--app "wt.exe"] ...

Part 1 needs no app: this script plays the target and reads the clipboard itself.
Part 2 opens each app (Notepad and an Edge text box unless --app is given), pastes --repeat
dictations --gap seconds apart through the same code path Skryb uses, then reads the box back
with Ctrl+A, Ctrl+C. The stale-clipboard bug this replaces shows as OLD CLIPBOARD in the box.
Each app's box must start empty and take the focus when it opens ("in front:" names what did).

What a good run prints (the ms figures vary; every line ends in PASS):

    part 1: the clipboard alone
      the text is promised, not yet on the clipboard ............ PASS
      history markers on the promise (1, 0, 0) .................. PASS
      a read gets the dictation ................................. PASS
      the read was seen as a receipt ............................ PASS
      sequence number moved by N when the text was handed over    (information)
      old clipboard back after the read went quiet .............. PASS
      a newer copy is left alone ................................ PASS
      with no read the old clipboard is back by the timeout ..... PASS
      the plain writer adds the markers when asked .............. PASS
    part 2: notepad.exe
      reliable paste: read 9 ms after the paste keys; clipboard restored      (one per dictation)
      every dictation landed, in order, none replaced by the old clipboard .. PASS
      old clipboard back ........................................ PASS
    ...
    ALL PASS

A line saying "another program read the text before the paste keys" or "nothing read the
clipboard in time" is not a failure of the paste, but it means that app gave no receipt:
note which app. Still to check by eye: Win+V shows no dictation after part 2.
"""

import argparse
import ctypes
import ctypes.wintypes as wt
import logging
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skryb.edit_capture.win32_foreground import foreground_window  # noqa: E402
from skryb.output.paste_method import PasteMethod  # noqa: E402
from skryb.output.receipt_paste import RESTORE_TIMEOUT_SECONDS, ReceiptPaste  # noqa: E402
from skryb.output.sleeper import TimeSleeper  # noqa: E402
from skryb.output.win32_clipboard_writer import Win32ClipboardWriter  # noqa: E402
from skryb.output.win32_delayed_clipboard import Win32DelayedClipboard  # noqa: E402
from skryb.output.win32_key_sender import Win32KeySender, _send_combination  # noqa: E402

OLD = "OLD CLIPBOARD (the user's own copy)"
MARKERS = {
    "ExcludeClipboardContentFromMonitorProcessing": 1,
    "CanIncludeInClipboardHistory": 0,
    "CanUploadToCloudClipboard": 0,
}
EDGE_BOX = 'msedge.exe --new-window "data:text/html,<textarea autofocus style=width:90vw;height:80vh></textarea>"'

user32 = ctypes.WinDLL("user32")
kernel32 = ctypes.WinDLL("kernel32")
user32.GetClipboardData.restype = wt.HANDLE
user32.GetClipboardData.argtypes = [wt.UINT]
user32.OpenClipboard.argtypes = [wt.HWND]
user32.RegisterClipboardFormatW.argtypes = [wt.LPCWSTR]
kernel32.GlobalLock.restype = ctypes.c_void_p
kernel32.GlobalLock.argtypes = [wt.HANDLE]
kernel32.GlobalUnlock.argtypes = [wt.HANDLE]

failures: list[str] = []


def report(what: str, passed: bool) -> None:
    print(f"  {what} {'.' * max(3, 58 - len(what))} {'PASS' if passed else 'FAIL'}", flush=True)
    if not passed:
        failures.append(what)


def read(fmt: int = 13) -> bytes | None:
    """What a pasting app does: open, ask for one format, close. None when the format is absent."""
    for _ in range(50):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.01)
    else:
        return None
    try:
        handle = user32.GetClipboardData(fmt)
        if not handle:
            return None
        pointer = kernel32.GlobalLock(handle)
        try:
            return ctypes.wstring_at(pointer).encode() if fmt == 13 else ctypes.string_at(pointer, 4)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def text() -> str | None:
    data = read()
    return None if data is None else data.decode()


def markers() -> dict[str, int | None]:
    found = {}
    for name in MARKERS:
        data = read(user32.RegisterClipboardFormatW(name))
        found[name] = None if data is None else int.from_bytes(data, "little")
    return found


def part_one() -> None:
    print("part 1: the clipboard alone")
    writer = Win32ClipboardWriter(TimeSleeper())
    clipboard = Win32DelayedClipboard(TimeSleeper())

    writer.set_text(OLD)
    receipts = clipboard.publish("dictation one, ünïcödé and 🙂")
    report("the text is promised, not yet on the clipboard", not receipts.read_at)
    report("history markers on the promise (1, 0, 0)", markers() == MARKERS)
    receipts.paste_sent_at = receipts.paste_done_at = time.monotonic()
    before = user32.GetClipboardSequenceNumber()
    report("a read gets the dictation", text() == "dictation one, ünïcödé and 🙂")
    report("the read was seen as a receipt", receipts.last_read_by_the_target() is not None)
    moved = user32.GetClipboardSequenceNumber() - before
    print(f"  sequence number moved by {moved} when the text was handed over    (information)")
    time.sleep(0.6)
    report("old clipboard back after the read went quiet", text() == OLD)

    receipts = clipboard.publish("dictation two")
    receipts.paste_sent_at = receipts.paste_done_at = time.monotonic()
    text()
    writer.set_text("NEWER COPY")
    time.sleep(0.6)
    report("a newer copy is left alone", text() == "NEWER COPY")

    writer.set_text(OLD)
    receipts = clipboard.publish("dictation three")
    receipts.paste_sent_at = receipts.paste_done_at = time.monotonic()
    time.sleep(RESTORE_TIMEOUT_SECONDS + 0.5)
    report("with no read the old clipboard is back by the timeout", text() == OLD)

    Win32ClipboardWriter(TimeSleeper(), keep_out_of_history=lambda: True).set_text("kept out of history")
    report("the plain writer adds the markers when asked", markers() == MARKERS)


def part_two(command: str, repeat: int, gap: float) -> None:
    print(f"part 2: {command.split()[0]}")
    # "start" finds apps the way the Run box does (Edge is not on PATH).
    subprocess.Popen(f'start "" {command}', shell=True)  # noqa: S602 - the tester's own command line, in a VM
    time.sleep(5.0)
    print(f"  in front: {foreground_window().process}")
    Win32ClipboardWriter(TimeSleeper()).set_text(OLD)
    clipboard = Win32DelayedClipboard(TimeSleeper())
    paste = ReceiptPaste(
        usual=_NeverTheUsualPaste(),
        enabled=lambda: True,
        clipboard=clipboard,
        key_sender=Win32KeySender(),
        sleeper=TimeSleeper(),
        paste_method=lambda: PasteMethod.CTRL_V,
        record=lambda _text: None,
    )
    dictations = [f"dictation {index:02d} of {repeat}. " for index in range(1, repeat + 1)]
    for dictation in dictations:
        paste.output(dictation)
        time.sleep(gap)
    time.sleep(1.0)
    old_is_back = text() == OLD
    _send_combination((0x11, 0x41))  # Ctrl+A
    time.sleep(0.2)
    _send_combination((0x11, 0x43))  # Ctrl+C
    time.sleep(0.4)
    landed = (text() or "").replace("\r\n", "\n").rstrip("\n")
    report("every dictation landed, in order, none replaced by the old clipboard", landed == "".join(dictations))
    if landed != "".join(dictations):
        print(f"    the box holds: {landed[:300]!r}")
    report("old clipboard back", old_is_back)


class _NeverTheUsualPaste:
    def output(self, text: str) -> None:
        report(f"reliable paste started (it fell back for {text!r})", False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in-a-vm", action="store_true", help="confirm this is a throwaway VM")
    parser.add_argument("--repeat", type=int, default=10, help="dictations pasted back to back per app")
    parser.add_argument("--gap", type=float, default=0.3, help="seconds between dictations; 0 is the hardest")
    parser.add_argument("--app", action="append", help="command line of an app whose text box takes the focus")
    args = parser.parse_args()
    if not args.in_a_vm:
        print("This overwrites the clipboard and types into the focused window. Run it in a VM, with --in-a-vm.")
        return 2
    logging.basicConfig(level=logging.INFO, format="  %(message)s", stream=sys.stdout)
    part_one()
    for command in args.app or ["notepad.exe", EDGE_BOX]:
        part_two(command, args.repeat, args.gap)
    print("ALL PASS" if not failures else f"{len(failures)} FAILED: " + "; ".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
