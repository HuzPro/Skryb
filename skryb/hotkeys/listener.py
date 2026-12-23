from abc import ABC, abstractmethod
from collections.abc import Iterable

from skryb.core.events import SessionChange


class HotkeyListener(ABC):

    @abstractmethod
    def start(self) -> None:
        pass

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
