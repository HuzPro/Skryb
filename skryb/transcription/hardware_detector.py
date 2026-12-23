from abc import ABC, abstractmethod

from skryb.transcription.engine_types import HardwareProfile


class HardwareDetector(ABC):
    """Port for probing the local accelerator landscape.

    The detector returns a :class:`HardwareProfile` describing the most
    capable available device. Adapters wrap third-party probes (e.g.
    PyTorch's ``torch.cuda.*`` namespace, which serves both CUDA and
    ROCm builds) so the rest of the app stays free of those imports.
    """

    @abstractmethod
    def detect(self) -> HardwareProfile:
        pass

    @abstractmethod
    def peek(self) -> HardwareProfile | None:
        """The profile if it is already known without probing, else None.

        Safe on the GUI thread: it never imports torch or waits on a probe.
        """

    def forget_trial(self) -> None:
        """Note that an engine failed on the card, so the next start tries the card again before it uses it."""

    def tried_amds_runtime(self) -> bool:
        """Whether the card has been tried with AMD's own copy of its runtime, which only some PCs have."""
        return True

    def remember(self, profile: HardwareProfile | None) -> None:
        """Take *profile* for what another trial of the card has shown."""
