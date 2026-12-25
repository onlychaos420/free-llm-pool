"""Bounded, process-local model history. No prompt or answer data."""
import time
from collections import OrderedDict


class QuietHistory:
    """Deprioritize after two empty replies or timeouts in an hour, until success or expiry."""

    def __init__(self):
        self._recent = OrderedDict()

    def quiet(self, tag: str) -> None:
        previous = self._recent.pop(tag, ())
        self._recent[tag] = previous[-1:] + (time.monotonic(),)
        if len(self._recent) > 512:
            self._recent.popitem(last=False)

    def success(self, tag: str) -> None:
        self._recent.pop(tag, None)

    def deferred(self, tag: str) -> bool:
        recent = self._recent.get(tag, ())
        return len(recent) == 2 and time.monotonic() - recent[0] < 3600
