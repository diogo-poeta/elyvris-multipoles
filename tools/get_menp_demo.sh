#!/usr/bin/env bash
# Get MENP's demo data for the parity tests (run in a Unix shell, from the project folder):
#   bash tools/get_menp_demo.sh
#
# 1. Clone MENP (MIT licence) into third_party/MENP at a fixed commit, unless it is already there.
#    This downloads about 150 MB from GitHub.
# 2. Convert the two demo field files (.mat, HDF5) to .npz in tests/data/, using a Python
#    with numpy and h5py.
# Both folders are in .gitignore: they are never committed.
set -euo pipefail

MENP_URL="https://github.com/Hinamoooon/MENP.git"
MENP_COMMIT="23ca7a6fb3c592006db62bc9a57a26dc1e1f1759"   # last commit, 7 May 2022
# Any Python with numpy and h5py: python3 by default; set PYTHON_H5 to choose another one.
H5_PY="${PYTHON_H5:-python3}"

if [ ! -d third_party/MENP ]; then
    git clone "$MENP_URL" third_party/MENP
fi
git -C third_party/MENP checkout --quiet "$MENP_COMMIT"
echo "MENP at commit $(git -C third_party/MENP rev-parse HEAD)"

mkdir -p tests/data
for demo in sphere disk; do
    echo "Converting demo_$demo ..."
    "$H5_PY" tools/mat_to_npz.py "third_party/MENP/demo_$demo/ENxyzf.mat" "tests/data/$demo.npz"
done
echo "Done."
