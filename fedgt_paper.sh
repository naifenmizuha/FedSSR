#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec uv run python fedgt_batch.py --paper-tables 3 5 6 --device cuda:0 "$@"
