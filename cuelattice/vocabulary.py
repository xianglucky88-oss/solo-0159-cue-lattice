"""Stable class numbering and the special blank class."""
from dataclasses import dataclass

from .errors import InputError


@dataclass(frozen=True, slots=True)
class Vocabulary:
    names: tuple[str, ...]
    blank: int = 0

    def __post_init__(self) -> None:
        names = tuple(self.names)
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise InputError("class names must be nonempty strings")
        if len(names) != len(set(names)):
            raise InputError("class names must be unique")
        if type(self.blank) is not int or not 0 <= self.blank < len(names):
            raise InputError("blank must be a valid class index")
        object.__setattr__(self, "names", names)

    @property
    def size(self) -> int:
        return len(self.names)

    def validate_target(self, labels: tuple[int, ...]) -> None:
        for label in labels:
            if type(label) is not int or label == self.blank or not 0 <= label < self.size:
                raise InputError("target must contain nonblank class indices")
