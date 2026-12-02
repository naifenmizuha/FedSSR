"""Run the single Aion configuration, optionally with a matched FedAvg run."""

from aion_batch import main as run_batch


def main(argv=None):
    return run_batch(argv, single=True)


if __name__ == '__main__':
    raise SystemExit(main())
