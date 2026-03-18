from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any


class Problem(ABC):
    name: str
    dimension: int
    minimize: bool = True

    @abstractmethod
    def evaluate(self, phenotype: Any) -> float:
        raise NotImplementedError

    def decode(self, genotype: Any) -> Any:
        return genotype

    def repair(self, phenotype: Any) -> Any:
        return phenotype

    def is_valid(self, phenotype: Any) -> bool:
        return True

    def penalty_value(self) -> float:
        return 1e12 if self.minimize else -1e12