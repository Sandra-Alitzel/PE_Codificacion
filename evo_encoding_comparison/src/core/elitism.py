from src.models.individual import Individual


def get_elites(
    population: list[Individual],
    elite_size: int,
    minimize: bool = True,
) -> list[Individual]:
    ordered = sorted(population, key=lambda ind: ind.fitness, reverse=not minimize)
    return [ind.copy() for ind in ordered[:elite_size]]