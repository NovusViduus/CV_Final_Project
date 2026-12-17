#!/usr/bin/env bash
# Work before and after the team merges the shared spectra loader.
set -eu -o pipefail
cd "$(dirname "$0")/.."
python_bin=python3
if [[ -x .venv/bin/python ]]; then python_bin=.venv/bin/python; fi

data=data/shared
if [[ ! -f spectra_loader.py ]]; then
    # Extract only Wenqi's loader and prepared inputs from this local clone.
    # Never switch branches or overwrite a teammate's working files.
    version=5c0b022b0107717442d14536200597af325c75db
    base="results/shared-${version:0:7}"
    if [[ ! -f "$base/spectra_loader.py" ]]; then
        if ! git cat-file -e "$version^{commit}" 2>/dev/null; then
            echo "Need spectra_loader.py and data/shared. See sim2real/README.md." >&2
            exit 1
        fi
        mkdir -p "$base"
        git archive "$version" spectra_loader.py data/shared | tar -x -C "$base"
    fi
    export PYTHONPATH="$PWD/$base${PYTHONPATH:+:$PYTHONPATH}"
    data="$base/data/shared"
fi
if [[ "${1:-}" == --test ]]; then
    exec "$python_bin" -m unittest discover -s sim2real/tests -v
fi
exec "$python_bin" -m sim2real --data "$data" "$@"
