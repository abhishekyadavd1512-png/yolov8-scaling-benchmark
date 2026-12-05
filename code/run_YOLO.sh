#!/bin/bash
cd "$(dirname "$0")"
mkdir -p ../logs
for p in "$@"; do
    caffeinate -i python -u "$p.py" 2>&1 | tee "../logs/${p}_log.txt"
done
