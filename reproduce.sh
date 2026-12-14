#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p results
python fetch.py
python -m unittest -v
python audit.py
for i in "${@:-all}"; do
    case "$i" in
        all) studies="1 2 5";;
        1|2|5) studies=$i;;
        *) echo "Use 1, 2, 5 or all"; exit 2;;
    esac
    for study in $studies; do
        folder="results/study$study"
        python restore.py "$folder"
        python "study$study.py" --steps 600 --interval 120 --pairs 150 --save --threads 1
        python agreement.py "$study"
        python holdout.py "$folder"
        python verify.py "$folder"
        if [ "$study" = 2 ]; then
            python replicate.py
            python replication_summary.py
        fi
    done
done
