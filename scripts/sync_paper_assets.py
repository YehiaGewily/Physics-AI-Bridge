"""Copy the Phase 2 paper's figures (and any \\input data) from results/hopfield/ into the paper.

results/hopfield/ is the single source of truth. This script reads docs/phase2_project/main.tex,
collects every file it pulls in with \\includegraphics{figures/...} or \\input{data/...}, maps
each one to results/hopfield/<basename>, copies it into docs/phase2_project/<figures|data>/ and
prints a checksum table. It fails loudly (exit code 1, MissingAssetError) if a file the paper
needs does not exist in results/hopfield/.

Usage:
    python scripts/sync_paper_assets.py            # copy and print the table
    python scripts/sync_paper_assets.py --dry-run  # only compare, copy nothing
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_TEX = ROOT / "docs" / "phase2_project" / "main.tex"
DEFAULT_SOURCE = ROOT / "results" / "hopfield"
GRAPHIC_EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg", ".eps")

_INCLUDEGRAPHICS = re.compile(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")
_INPUT = re.compile(r"\\input\s*\{([^}]+)\}")


class MissingAssetError(RuntimeError):
    """A file referenced by the .tex has no source in results/."""


def _strip_comments(text: str) -> str:
    """Remove LaTeX comments: everything after an unescaped % on each line."""
    return "\n".join(re.split(r"(?<!\\)%", line, maxsplit=1)[0] for line in text.splitlines())


def referenced_assets(tex_text: str) -> list[str]:
    """Paths (relative to the .tex) of figures and \\input-ed data files, in order, no duplicates."""
    body = _strip_comments(tex_text)
    refs = [m.strip() for m in _INCLUDEGRAPHICS.findall(body)]
    refs += [m.strip() for m in _INPUT.findall(body) if m.strip().startswith("data/")]
    seen: list[str] = []
    for r in refs:
        if r not in seen:
            seen.append(r)
    return seen


def _md5(path: pathlib.Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def build_plan(tex_path: pathlib.Path, source_dir: pathlib.Path,
               paper_dir: pathlib.Path) -> list[tuple[str, pathlib.Path, pathlib.Path]]:
    """Map every referenced asset to (relative name, source file, destination file).

    Extension-less \\includegraphics names are resolved against the source directory in the
    order LaTeX tries them. Raises MissingAssetError listing every asset without a source.
    """
    plan, missing = [], []
    for ref in referenced_assets(tex_path.read_text(encoding="utf-8")):
        rel = pathlib.PurePosixPath(ref)
        candidates = [rel] if rel.suffix else [rel.with_suffix(ext) for ext in GRAPHIC_EXTENSIONS]
        for cand in candidates:
            src = source_dir / cand.name
            if src.is_file():
                plan.append((str(cand), src, paper_dir / cand))
                break
        else:
            missing.append(ref)
    if missing:
        raise MissingAssetError(f"{tex_path} needs files not found in {source_dir}: {missing}")
    return plan


def run(tex_path: pathlib.Path, source_dir: pathlib.Path, paper_dir: pathlib.Path,
        dry_run: bool) -> list[dict]:
    """Compare (and unless dry_run, copy) every asset. Returns one row per asset."""
    rows = []
    for rel, src, dst in build_plan(tex_path, source_dir, paper_dir):
        src_md5 = _md5(src)
        dst_md5 = _md5(dst) if dst.is_file() else None
        if dst_md5 == src_md5:
            status = "identical"
        elif dry_run:
            status = "would copy" if dst_md5 else "would create"
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            status = "copied" if dst_md5 else "created"
        rows.append({"file": rel, "source": str(src), "source_md5": src_md5,
                     "paper_md5_before": dst_md5, "status": status})
    return rows


def format_table(rows: list[dict]) -> str:
    """Checksum table: file, source md5, paper md5 (before), status."""
    head = f"{'file':45s} {'source md5':12s} {'paper md5':12s} status"
    lines = [head, "-" * len(head)]
    for r in rows:
        before = (r["paper_md5_before"] or "-")[:12]
        lines.append(f"{r['file']:45s} {r['source_md5'][:12]:12s} {before:12s} {r['status']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tex", type=pathlib.Path, default=DEFAULT_TEX)
    parser.add_argument("--source", type=pathlib.Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dry-run", action="store_true", help="compare only, copy nothing")
    args = parser.parse_args(argv)
    try:
        rows = run(args.tex, args.source, args.tex.parent, dry_run=args.dry_run)
    except MissingAssetError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
