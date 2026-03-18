from dataclasses import dataclass, field
from typing import Any
import copy


@dataclass
class Individual:
    genotype: Any
    phenotype: Any = None
    fitness: float | None = None
    is_valid: bool = True
    repaired: bool = False
    metadata: dict = field(default_factory=dict)

    def copy(self) -> "Individual":
        return Individual(
            genotype=copy.deepcopy(self.genotype),
            phenotype=copy.deepcopy(self.phenotype),
            fitness=self.fitness,
            is_valid=self.is_valid,
            repaired=self.repaired,
            metadata=copy.deepcopy(self.metadata),
        )