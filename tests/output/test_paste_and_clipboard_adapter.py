from unittest.mock import MagicMock

import pytest

from skryb.core.exceptions import OutputError
from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.clipboard_writer import ClipboardWriter
from skryb.output.handler import TextOutputHandler
from skryb.output.key_sender import KeySender
from skryb.output.paste_and_clipboard_adapter import PasteAndClipboardAdapter
from skryb.output.paste_method import PasteMethod
from skryb.output.sleeper import Sleeper


def _adapter(
    paste_method=None,
) -> tuple[PasteAndClipboardAdapter, MagicMock, MagicMock, MagicMock]:
    sleeper = MagicMock(spec=Sleeper)
    writer = MagicMock(spec=ClipboardWriter)
    key_sender = MagicMock(spec=KeySender)
    adapter = PasteAndClipboardAdapter(
        sleeper=sleeper, writer=writer, key_sender=key_sender,
        paste_method=paste_method,
    )
    return adapter, sleeper, writer, key_sender


class TestPasteAndClipboardAdapterOutput:
    def test_should_write_to_clipboard_then_paste(self):
        adapter, _, writer, key_sender = _adapter()

        adapter.output("hello world")

        writer.set_text.assert_called_once_with("hello world")
        key_sender.send_paste.assert_called_once_with(PasteMethod.CTRL_V, "hello world")

    def test_pastes_with_the_method_chosen_for_the_app_in_front(self):
        adapter, _, _, key_sender = _adapter(lambda: PasteMethod.SHIFT_INSERT)

        adapter.output("ls -la")

        key_sender.send_paste.assert_called_once_with(PasteMethod.SHIFT_INSERT, "ls -la")

    def test_an_app_that_cannot_be_identified_fails_the_paste_with_the_text_on_the_clipboard(self):
        def unknown_app() -> PasteMethod:
            raise OSError("access denied")

        adapter, _, writer, key_sender = _adapter(unknown_app)

        with pytest.raises(OSError, match="access denied"):
            adapter.output("hello world")

        writer.set_text.assert_called_once_with("hello world")
        key_sender.send_paste.assert_not_called()

    def test_should_wait_before_pasting(self):
        adapter, sleeper, _, _ = _adapter()

        adapter.output("text")

        sleeper.sleep.assert_called_once()

    @pytest.mark.parametrize(("held_for", "keys_at"), [(0.0, 0.015), (0.03, 0.03), (0.4, 0.4), (60.0, 0.515)])
    def test_the_keys_wait_up_to_half_a_second_for_a_clipboard_tool_to_let_go(
        self, held_for: float, keys_at: float,
    ) -> None:
        now = [0.0]
        sent_at: list[float] = []
        sleeper = MagicMock(spec=Sleeper)
        sleeper.sleep.side_effect = lambda seconds: now.append(now[-1] + seconds)
        key_sender = MagicMock(spec=KeySender)
        key_sender.send_paste.side_effect = lambda _method, _text: sent_at.append(now[-1])
        adapter = PasteAndClipboardAdapter(
            sleeper=sleeper,
            writer=MagicMock(spec=ClipboardWriter),
            key_sender=key_sender,
            clipboard_owner=lambda: 0x5042E if now[-1] < held_for else 0,
        )

        adapter.output("queued text")

        assert sent_at == [pytest.approx(keys_at, abs=0.006)]

    def test_reports_the_paste_right_after_ctrl_v_goes_out(self):
        calls = MagicMock()
        writer = MagicMock(spec=ClipboardWriter)
        key_sender = MagicMock(spec=KeySender)
        calls.attach_mock(writer.set_text, "set_text")
        calls.attach_mock(key_sender.send_paste, "send_paste")
        adapter = PasteAndClipboardAdapter(
            sleeper=MagicMock(spec=Sleeper), writer=writer, key_sender=key_sender,
            on_pasted=calls.pasted,
        )

        adapter.output("ship it")

        assert [name for name, _args, _kwargs in calls.mock_calls] == [
            "set_text", "send_paste", "pasted",
        ]

    def test_keys_that_windows_refuses_fail_the_paste_and_are_not_reported_as_pasted(self):
        pasted = MagicMock()
        writer = MagicMock(spec=ClipboardWriter)
        key_sender = MagicMock(spec=KeySender)
        key_sender.send_paste.side_effect = OutputError("SendInput injected 0 of 4 paste key events.")
        adapter = PasteAndClipboardAdapter(
            sleeper=MagicMock(spec=Sleeper), writer=writer, key_sender=key_sender, on_pasted=pasted,
        )

        with pytest.raises(OutputError):
            adapter.output("text stays on the clipboard")

        writer.set_text.assert_called_once_with("text stays on the clipboard")
        pasted.assert_not_called()

    def test_should_not_attempt_paste_when_clipboard_write_fails(self):
        adapter, _, writer, key_sender = _adapter()
        writer.set_text.side_effect = ClipboardWriteError("GlobalLock returned NULL")

        with pytest.raises(ClipboardWriteError):
            adapter.output("text")

        key_sender.send_paste.assert_not_called()


class TestPasteAndClipboardAdapterIsATextOutputHandler:
    def test_should_implement_text_output_handler_interface(self):
        adapter, *_ = _adapter()

        assert isinstance(adapter, TextOutputHandler)
