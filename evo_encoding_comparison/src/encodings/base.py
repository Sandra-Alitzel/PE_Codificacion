from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class Encoding(ABC):
    name: str

    @abstractmethod
    def initialize(self, problem: Any, rng: np.random.Generator) -> Any:
        raise NotImplementedError

    @abstractmethod
    def crossover(self, parent1: Any, parent2: Any, rng: np.random.Generator) -> tuple[Any, Any]:
        raise NotImplementedError

    @abstractmethod
    def mutate(self, genotype: Any, problem: Any, rng: np.random.Generator) -> Any:
        raise NotImplementedError

    @abstractmethod
    def decode(self, genotype: Any, problem: Any) -> Any:
        raise NotImplementedError