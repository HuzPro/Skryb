from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable

from skryb.core.events import SessionChange


class HotkeyListener(ABC):

    @abstractmethod
    def start(self, take_over: Callable[[], Iterable[int]] = tuple) -> None:
        """``take_over`` ends another hook and gives the keys that are down.

        By then every key comes here, and none is decided on before it is back.
        """

    @abstractmethod
    def stop(self) -> None:
        pass

    @abstractmethod
    def pause(self) -> None:
        pass

    @abstractmethod
    def resume(self) -> None:
        pass

    @abstractmethod
    def heard_elsewhere(self, is_key_down: bool, vks: Iterable[int]) -> None:
        """These keys went down, or came up, while another hook listened in place of this one."""

    @abstractmethod
    def session_changed(self, change: SessionChange) -> None:
        """The PC was locked, unlocked, put to sleep or woken."""
