from experiments.run_parametric import main as run_parametric
from experiments.run_combinatorial import main as run_combinatorial


def main() -> None:
    run_parametric()
    run_combinatorial()


if __name__ == "__main__":
    main()
    