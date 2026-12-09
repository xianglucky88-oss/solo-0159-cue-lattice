"""Own gradient attribution and restore explicit zeros on padded positions."""
from dataclasses import dataclass

from .budget import Budget
from .errors import InputError


@dataclass(frozen=True, slots=True)
class BatchItem:
    key: str
    loss: float
    gradient: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class BatchResult:
    loss: float
    items: tuple[BatchItem, ...]
    class_count: int
    reduction: str

    def padded_gradients(self, lengths: tuple[int, ...], *, budget: Budget = Budget()) -> tuple[tuple[tuple[float, ...], ...], ...]:
        if len(lengths) != len(self.items):
            raise InputError("provide a padded length for each sample in logical order")
        for item, length in zip(self.items, lengths, strict=True):
            if type(length) is not int or length < len(item.gradient):
                raise InputError("padded length cannot truncate effective gradients")
        budget.check_batch(sum(lengths) * self.class_count)
        zero = (0.0,) * self.class_count
        return tuple(item.gradient + (zero,) * (length - len(item.gradient))
                     for item, length in zip(self.items, lengths, strict=True))
