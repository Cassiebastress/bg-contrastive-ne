#!/bin/bash
# Build docs/supervisor_report.zip (for Overleaf) from exactly the files main.tex uses: main.tex, refs.bib, and every
# \includegraphics and \input target. Run from the repository root after the report compiles:
#   bash scripts/build_overleaf_zip.sh
set -euo pipefail
cd docs/supervisor_report
files=(main.tex refs.bib)
while IFS= read -r f; do
    [ -f "$f" ] || f="$f.tex"
    [ -f "$f" ] || { echo "missing: $f" >&2; exit 1; }
    files+=("$f")
done < <(grep -o '\\\(includegraphics\(\[[^]]*\]\)\?\|input\){[^}]*}' main.tex | sed 's/.*{\(.*\)}/\1/' | sort -u)
rm -f ../supervisor_report.zip
zip -q ../supervisor_report.zip "${files[@]}"
unzip -Z1 ../supervisor_report.zip
