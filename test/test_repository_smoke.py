from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

import pytest
from PIL import Image


FIGURE_COLLECTIONS = ("figures", "subsonic/figures", "supersonic/figures")
ALLOWED = {".pdf", ".png", ".svg"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_required_active_directories_and_readmes(repository_root: Path) -> None:
    required = [
        "documentation", "data", "scripts", "figures", "assets_article", "test",
        "subsonic", "subsonic/figures", "supersonic", "supersonic/figures",
    ]
    for relative in required:
        path = repository_root / relative
        assert path.is_dir(), relative
        assert (path / "README.md").is_file(), f"missing {relative}/README.md"


def test_figure_collections_have_exact_layout(repository_root: Path) -> None:
    for relative in FIGURE_COLLECTIONS:
        root = repository_root / relative
        assert {p.name for p in root.iterdir()} == {"README.md", "main", "supplementary", "article"}
        for child in ("main", "supplementary", "article"):
            assert (root / child / "README.md").is_file()


def test_figure_directories_contain_only_graphics_and_readmes(repository_root: Path) -> None:
    for relative in FIGURE_COLLECTIONS:
        for path in (repository_root / relative).rglob("*"):
            if not path.is_file():
                continue
            assert path.name == "README.md" or path.suffix.lower() in ALLOWED, path
    for path in (repository_root / "assets_article").rglob("*"):
        if path.is_file():
            assert path.name == "README.md" or path.suffix.lower() in ALLOWED, path


def test_central_style_contract(repository_root: Path) -> None:
    style = (repository_root / "scripts/figure_generation/kh_publication_style.py").read_text()
    for color in ("#000000", "#D94F91", "#2878B5", "#C9A000", "#29934A", "#D62728"):
        assert color in style
    assert 'LEGEND_FONT_SIZE = 20' in style
    assert 'FIGURE_DPI = 360' in style
    assert 'FONT_FAMILY = "DejaVu Sans"' in style


@pytest.mark.figure
def test_figure_registry_and_materialized_hashes(repository_root: Path) -> None:
    registry = repository_root / "data/figure_sources/figure_provenance_registry.csv"
    rows = list(csv.DictReader(registry.open(encoding="utf-8", newline="")))
    assert rows
    assert {row["output_format"] for row in rows} == {"pdf", "png", "svg"}
    for row in rows:
        source = repository_root / row["source_asset_path"]
        output = repository_root / row["output_path"]
        assert source.is_file(), source
        assert output.is_file(), output
        assert sha256(source) == row["source_sha256"], source
        assert sha256(output) == row["output_sha256"], output
        assert row["publication_title_status"] in {
            "verified_title_free_in_source_release",
            "verified_no_general_title",
        }
        assert (repository_root / row["original_plotting_script"]).is_file(), row["original_plotting_script"]


@pytest.mark.figure
def test_publication_png_resolution(repository_root: Path) -> None:
    for collection in FIGURE_COLLECTIONS + ("assets_article",):
        for path in (repository_root / collection).rglob("*.png"):
            with Image.open(path) as image:
                dpi = image.info.get("dpi")
            assert dpi is not None, path
            # Preserved legacy publication assets include validated 300 dpi
            # exports. Newly regenerated figures are checked at 360 dpi below.
            assert min(dpi) >= 299.5, (path, dpi)


@pytest.mark.figure
def test_corrected_publication_pngs_are_360_dpi(repository_root: Path) -> None:
    names = {
        "subsonic_method_success_and_spectral_error.png",
        "subsonic_acceptance_rescoring_transitions.png",
        "supersonic_spectral_prediction_accuracy.png",
        "supersonic_robustness_and_local_failure_structure.png",
        "complex_eigenmode_reconstruction.png",
    }
    paths = [path for path in (repository_root / "assets_article").rglob("*.png") if path.name in names]
    assert {path.name for path in paths} == names
    for path in paths:
        with Image.open(path) as image:
            dpi = image.info.get("dpi")
        assert dpi is not None, path
        assert min(dpi) >= 359.5, (path, dpi)


def test_active_scripts_do_not_require_personal_absolute_paths(repository_root: Path) -> None:
    forbidden = re.compile(r"/(?:Users|home|lustre|gpfs|ccc)/")
    active = [repository_root / "scripts/generate_assets.py", repository_root / "scripts/figure_generation/kh_publication_style.py"]
    for path in active:
        assert not forbidden.search(path.read_text(encoding="utf-8")), path


def test_core_markdown_links_resolve(repository_root: Path) -> None:
    documents = [
        repository_root / "README.md",
        repository_root / "REPOSITORY_STRUCTURE.md",
        repository_root / "documentation/README.md",
        repository_root / "subsonic/README.md",
        repository_root / "supersonic/README.md",
    ]
    pattern = re.compile(r"\[[^]]+\]\(([^)]+)\)")
    for document in documents:
        for target in pattern.findall(document.read_text(encoding="utf-8")):
            if "://" in target or target.startswith("#"):
                continue
            path = (document.parent / target.split("#", 1)[0]).resolve()
            assert path.exists(), f"broken link in {document}: {target}"


@pytest.mark.metadata
def test_active_document_links_and_anchors(repository_root: Path) -> None:
    documents = [
        "README.md", "REPOSITORY_STRUCTURE.md", "REPRODUCIBILITY.md",
        "CANONICAL_ASSETS.md", "METHODOLOGICAL_DIFFERENCES.md",
        "documentation/methodology/README.md",
        "documentation/publication/README.md",
        "documentation/publication/CLAIM_EVIDENCE_REGISTER.md",
        "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/README.md",
    ]
    pattern = re.compile(r"\[[^]]+\]\(([^)]+)\)")
    heading_pattern = re.compile(r"^#+\s+(.+?)\s*$", re.MULTILINE)
    for relative in documents:
        document = repository_root / relative
        assert document.is_file(), relative
        text = document.read_text(encoding="utf-8")
        headings = {re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-") for h in heading_pattern.findall(text)}
        for target in pattern.findall(text):
            if "://" in target:
                continue
            path_text, _, fragment = target.partition("#")
            path = (document.parent / path_text).resolve() if path_text else document
            assert repository_root.resolve() in path.parents or path == repository_root.resolve(), f"path escapes root: {target}"
            assert path.exists(), f"broken active link in {document}: {target}"
            if fragment:
                assert fragment.lower() in headings, f"missing active anchor in {document}: {target}"


@pytest.mark.metadata
def test_active_wrappers_have_no_personal_absolute_paths(repository_root: Path) -> None:
    forbidden = re.compile(r"/(?:Users|home|lustre|gpfs|ccc)/")
    active = [
        repository_root / "scripts/generate_assets.py",
        repository_root / "scripts/figure_generation/kh_publication_style.py",
        repository_root / "scripts/verify/verify_tiers.py",
        repository_root / "scripts/verify/run_cpu_canaries.py",
        repository_root / "scripts/verify/build_claim_evidence_register.py",
    ]
    for path in active:
        assert not forbidden.search(path.read_text(encoding="utf-8")), path
