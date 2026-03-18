def repair_permutation(values: list[int], n: int) -> list[int]:
    used = set()
    repaired: list[int] = []

    for v in values:
        if 0 <= v < n and v not in used:
            repaired.append(v)
            used.add(v)

    missing = [i for i in range(n) if i not in used]
    repaired.extend(missing)
    return repaired[:n]