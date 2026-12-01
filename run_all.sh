#!/bin/sh
# Reproduce everything.  Needs: pip install -r requirements.txt   (gymnasium is used when installed)
set -e
python3 -m pip install -r requirements.txt   # skip if already installed
python3 check_env_clone.py || true            # compares the built-in fallback with gymnasium (if installed)
python3 paper_replay.py                       # Part C -> outputs/paper-replay/
python3 simulate.py                           # Part D -> outputs/{fixed-policy,qlearning,summary,plots}/
