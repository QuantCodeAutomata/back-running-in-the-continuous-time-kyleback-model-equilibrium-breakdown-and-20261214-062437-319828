#!/usr/bin/env bash
set -euo pipefail
python -m pytest -m "not market_data"
python -m exp.exp1_filtering
