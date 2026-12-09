"""Explicit limits on dense lattice and score work, before allocation."""
from dataclasses import dataclass

from .errors import BudgetExceeded, InputError


@dataclass(frozen=True, slots=True)
class Budget:
    sample_cells: int = 200_000
    batch_cells: int = 1_000_000
    oracle_paths: int = 100_000

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in (self.sample_cells, self.batch_cells, self.oracle_paths)):
            raise InputError("budget limits must be positive integers")

    def check_sample(self, cells: int) -> None:
        if cells > self.sample_cells:
            raise BudgetExceeded(f"sample needs {cells} cells, limit is {self.sample_cells}")

    def check_batch(self, cells: int) -> None:
        if cells > self.batch_cells:
            raise BudgetExceeded(f"batch needs {cells} cells, limit is {self.batch_cells}")


def work_cells(frames: int, labels: int, width: int) -> int:
    return max(1, frames) * (2 * labels + 1 + width)
