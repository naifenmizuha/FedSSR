# FedSSR

## Project Structure

| Path | Contents |
| --- | --- |
| `src/main.py` | Command-line entry point for running one experiment from a TOML file |
| `src/mozi/experiment/` | Experiment configuration, training loops, and method implementations |
| `src/mozi/training/` | Dataset loaders, data partitioning, model definitions, and local training |
| `src/mozi/aggregation.py` and `src/mozi/attack.py` | Aggregation methods and simulated attacks |
| `conf/` | TOML experiment configurations |
| `batch_runner.py` and `batch.sh` | Experiment launchers that use tmux |
| `process_logs.py` and `plot_sensitivity.py` | Result summaries and plots |
| `tests/` | Unit tests |
| `pyproject.toml` and `uv.lock` | Python dependency declarations and locked versions |

## Running the Code

From the repository root, use `uv` to set up the Python 3.13 environment and install dependencies.

```sh
uv sync --locked
```

### Run a FedSSR experiment

Save this one-round CPU example as `conf/fedssr-example.toml`.

```toml
method = "ours"
model = "cnn-gray"
dataset = "fmnist"
split = "iid"
seed = 42

n_client = 4
m_client = 0
n_server = 3
m_server = 0
n_round = 1
n_epoch = 1

device = "cpu"
datapath = "./data"
learning_rate = 0.05
batch_size = 128
num_workers = 0

attack = "none"
aggregation = "fedavg"
selection_fraction = 0.5
```

```sh
uv run python -m src.main -c conf/fedssr-example.toml
```

Fashion-MNIST is downloaded to `./data` if needed. The run writes a text log to `log/fedssr-example.log` and per-round loss and accuracy to `log/fedssr-example.parquet`. Rerunning the same configuration filename replaces its Parquet file.

Use `--help` to see available overrides. For example, add `--n-round 10` to run ten rounds.

### Run experiments in tmux

The batch runner requires `tmux`. Use `--config` to launch a single configuration in a detached session, or use `--batch` to launch every TOML file directly under `conf/`.

```sh
uv run python batch_runner.py --config conf/fedssr-example.toml
```
