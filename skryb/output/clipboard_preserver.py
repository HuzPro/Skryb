from abc import ABC, abstractmethod


class ClipboardPreserver(ABC):

    @abstractmethod
    def save(self) -> None:
        pass

    @abstractmethod
    def mark_as_ours(self) -> None:
        """What is on the clipboard now is Skryb's own; anything after it is newer, and not restored over."""

    @abstractmethod
    def restore(self) -> None:
        pass
