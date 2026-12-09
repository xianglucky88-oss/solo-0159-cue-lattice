"""Half-open time constraints keyed by target occurrence."""
from dataclasses import dataclass

from .errors import InputError


@dataclass(frozen=True, slots=True)
class Window:
    position: int
    start: int
    stop: int

    def __post_init__(self) -> None:
        if any(type(x) is not int for x in (self.position, self.start, self.stop)):
            raise InputError("window position and bounds must be integers")
        if self.position < 0 or not 0 <= self.start < self.stop:
            raise InputError("window needs a nonnegative position and a nonempty span")


def index_windows(windows: tuple[Window, ...], positions: int, frames: int) -> dict[int, Window]:
    index = {}
    for window in windows:
        if not isinstance(window, Window) or window.position >= positions or window.stop > frames:
            raise InputError("window must refer to an existing target position and effective frame range")
        if window.position in index:
            raise InputError("each target position supports at most one window")
        index[window.position] = window
    return index
