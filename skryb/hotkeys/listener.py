from abc import ABC, abstractmethod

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
    def session_changed(self, change: SessionChange) -> None:
        """The PC was locked, unlocked, put to sleep or woken."""
