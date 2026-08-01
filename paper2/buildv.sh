#!/usr/bin/env bash
source /usr/share/Modules/init/bash 2>/dev/null
module load texlive/2024 >/dev/null 2>&1
export PATH=/software/texlive2024/bin/x86_64-linux:$PATH
cd /home/chufan2/github/synthetic_ehr/paper2
xelatex -interaction=nonstopmode main_neurips.tex >/tmp/v1.log 2>&1
bibtex main_neurips >/tmp/vbib.log 2>&1
xelatex -interaction=nonstopmode main_neurips.tex >/tmp/v2.log 2>&1
xelatex -interaction=nonstopmode main_neurips.tex >/tmp/v3.log 2>&1
echo "=== result ==="; grep -iE "output written" /tmp/v3.log | tail -1
echo "=== conclusion/appendix pages ==="; grep -E "section.10.*Conclusion|appendix.A" main_neurips.aux | grep -oE "\{[0-9]+\}\{(section.10|appendix.A)" | head
echo "=== undefined ==="; grep -ciE "undefined (reference|citation)" /tmp/v3.log
echo "=== errors ==="; grep -iE "^! " /tmp/v1.log /tmp/v3.log | head
