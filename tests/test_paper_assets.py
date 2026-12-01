"""Phase 2 paper assets come from one source: results/hopfield/ (Prompt 0.5).

Runs scripts/sync_paper_assets.py in dry-run mode and asserts that every figure (and any
data file pulled in with \\input) referenced in docs/phase2_project/main.tex exists in
results/hopfield/ and is byte-identical to the copy the paper compiles from.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEX = ROOT / "docs" / "phase2_project" / "main.tex"


def _load_sync():
    path = ROOT / "scripts" / "sync_paper_assets.py"
    spec = importlib.util.spec_from_file_location("sync_paper_assets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_main_tex_references_are_found():
    sync = _load_sync()
    refs = sync.referenced_assets(TEX.read_text(encoding="utf-8"))
    assert refs, "no \\includegraphics found in main.tex"
    assert all(r.startswith(("figures/", "data/")) for r in refs), refs


def test_every_paper_asset_is_byte_identical_to_results_source():
    sync = _load_sync()
    rows = sync.run(TEX, ROOT / "results" / "hopfield", TEX.parent, dry_run=True)
    print("\n" + sync.format_table(rows))
    not_identical = [r for r in rows if r["status"] != "identical"]
    assert not_identical == [], f"paper copies differ from results/hopfield: {not_identical}"


def test_missing_source_fails_loudly(tmp_path):
    """A figure referenced by the .tex but absent from the source dir must raise, not skip."""
    sync = _load_sync()
    tex = tmp_path / "main.tex"
    tex.write_text("\\includegraphics[width=1cm]{figures/does_not_exist.png}\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    with pytest.raises(sync.MissingAssetError):
        sync.run(tex, tmp_path / "src", tmp_path, dry_run=True)


def test_comments_and_extensionless_names(tmp_path):
    sync = _load_sync()
    text = ("% \\includegraphics{figures/commented_out.png}\n"
            "\\includegraphics{figures/plain}  % trailing comment\n"
            "100\\% sure \\includegraphics[width=2cm]{figures/after_escaped_percent.png}\n")
    refs = sync.referenced_assets(text)
    assert "figures/commented_out.png" not in refs
    assert "figures/after_escaped_percent.png" in refs
    src = tmp_path / "src"
    src.mkdir()
    (src / "plain.png").write_bytes(b"x")
    (src / "after_escaped_percent.png").write_bytes(b"y")
    tex = tmp_path / "main.tex"
    tex.write_text(text, encoding="utf-8")
    rows = sync.run(tex, src, tmp_path / "paper", dry_run=False)
    assert {r["file"] for r in rows} == {"figures/plain.png", "figures/after_escaped_percent.png"}
    assert (tmp_path / "paper" / "figures" / "plain.png").read_bytes() == b"x"
