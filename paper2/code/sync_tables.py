"""Re-paste regenerated results/tables/*.tex into the inlined blocks of main.tex.

main.tex carries each auto-generated table inline between markers:

    % BEGIN tables/<name>.tex (...)
    % ...
    \\resizebox{\\linewidth}{!}{%
    <tabular>
    }
    % END tables/<name>.tex

After running make_tables.py / make_supp.py, run this to refresh every block
from the files on disk. Blocks whose table file is missing are left untouched.

Usage: python sync_tables.py [--main ../latex/main.tex]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

PAPER_ROOT = Path(__file__).parents[1]

BLOCK_RE = re.compile(
    r"(?P<begin>^% BEGIN tables/(?P<name>[a-z_0-9]+)\.tex[^\n]*\n"
    r"(?:%[^\n]*\n)*)"          # any further comment lines of the header
    r".*?"
    r"(?P<end>^% END tables/(?P=name)\.tex$)",
    re.M | re.S)


def sync(main_path: Path, tables_dir: Path) -> int:
    src = main_path.read_text()
    n = 0

    def repl(m):
        nonlocal n
        f = tables_dir / f"{m.group('name')}.tex"
        if not f.exists():
            print(f"[sync] {f.name}: missing, block left as-is")
            return m.group(0)
        body = "\n".join(l for l in f.read_text().strip().splitlines()
                         if not l.startswith("% AUTO-GENERATED"))
        n += 1
        return (m.group("begin")
                + "\\resizebox{\\linewidth}{!}{%\n" + body + "}\n"
                + m.group("end"))

    out, hits = BLOCK_RE.subn(repl, src)
    if out != src:
        main_path.write_text(out)
    print(f"[sync] {hits} blocks found, {n} refreshed in {main_path}")
    return n


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--main", type=Path,
                   default=PAPER_ROOT / "latex" / "main.tex")
    p.add_argument("--tables-dir", type=Path,
                   default=PAPER_ROOT / "results" / "tables")
    args = p.parse_args(argv)
    sync(args.main, args.tables_dir)


if __name__ == "__main__":
    main()
