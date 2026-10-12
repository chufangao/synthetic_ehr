#!/usr/bin/env bash
# Build the companion page: inline the generated table body (a \input'd body
# breaks booktabs' \bottomrule lookahead), then pdflatex. Usage: bash build.sh [dataset]
set -eu
cd "$(dirname "$0")"
ds=${1:-mimic}
export PATH=/software/texlive2024/bin/x86_64-linux:$PATH
python3 - "$ds" <<'PY'
import sys, re
ds = sys.argv[1]
src = open("response_page.tex").read()
body = open(f"tables/response_{ds}.tex").read().rstrip("\n")
out = re.sub(r"\\input\{tables/response_\w+\.tex\}", lambda m: body, src)
open("response_page_build.tex", "w").write(out)
PY
pdflatex -interaction=nonstopmode -halt-on-error response_page_build.tex > build.log 2>&1 && echo "built response_page_build.pdf" || { grep -m3 -A3 '^!' build.log; exit 1; }
