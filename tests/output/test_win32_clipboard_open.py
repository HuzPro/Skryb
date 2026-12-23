from tests.fakes import InstantSleeper
from skryb.output import win32_clipboard_open
from skryb.output.win32_clipboard_open import open_clipboard_with_retry


class _FakeUser32:
    """Fails ``OpenClipboard`` the first *fail_first* times, then succeeds."""

    def __init__(self, fail_first: int) -> None:
        self._fail_first = fail_first
        self.calls = 0

    def OpenClipboard(self, hwnd: object) -> int:  # noqa: N802 (Win32 name)
        self.calls += 1
        return 0 if self.calls <= self._fail_first else 1


class TestOpenClipboardWithRetry:
    def test_should_succeed_without_retry_when_clipboard_is_free(self) -> None:
        fake = _FakeUser32(fail_first=0)

        assert open_clipboard_with_retry(fake, InstantSleeper()) is True
        assert fake.calls == 1

    def test_should_retry_then_succeed_under_brief_contention(self) -> None:
        fake = _FakeUser32(fail_first=2)

        assert open_clipboard_with_retry(fake, InstantSleeper()) is True
        assert fake.calls == 3

    def test_a_clipboard_another_app_holds_for_four_tenths_of_a_second_is_waited_for(self) -> None:
        sleeper = InstantSleeper()

        class _BusyFor400Ms:
            def OpenClipboard(self, hwnd: object) -> int:  # noqa: N802 (Win32 name)
                return int(sleeper.total_requested >= 0.4)

        assert open_clipboard_with_retry(_BusyFor400Ms(), sleeper) is True

    def test_a_clipboard_that_is_never_let_go_is_given_up_after_about_half_a_second(self) -> None:
        sleeper = InstantSleeper()

        assert open_clipboard_with_retry(_FakeUser32(fail_first=10_000), sleeper) is False
        assert 0.4 <= sleeper.total_requested <= 0.6

    def test_should_wait_via_injected_sleeper_between_failed_attempts(self) -> None:
        fake = _FakeUser32(fail_first=2)
        sleeper = InstantSleeper()

        open_clipboard_with_retry(fake, sleeper)

        # Two failures before success -> two waits, each the retry interval.
        assert sleeper.requested_durations == [
            win32_clipboard_open._RETRY_SECONDS,
            win32_clipboard_open._RETRY_SECONDS,
        ]
