#!/usr/bin/env bash
# One command to set up everything on a clean machine: bash setup.sh
set -euo pipefail   # stop at the first error

pip install -r requirements.txt

echo "Setup complete. Now run: python train.py, then python train.py --onedal"