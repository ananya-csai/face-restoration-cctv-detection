"""Guard: only verified, citable references may enter the proposal or paper."""

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "docs" / "literature" / "literature_matrix.csv"
STATUSES = {"cite", "citable", "candidate", "removed", "do-not-cite"}  # candidate = found, not yet verified


def _rows():
    with open(MATRIX, newline="") as f:
        return list(csv.DictReader(f))


def _bib_keys():
    keys = set()
    for bib in [*(ROOT / "docs").rglob("*.bib"), *(ROOT / "paper").rglob("*.bib")]:
        keys |= set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib.read_text()))
    return keys


def test_every_row_has_a_known_status():
    bad = [(r["id"], r["citation_status"]) for r in _rows() if r["citation_status"] not in STATUSES]
    assert not bad, bad


def test_every_bib_entry_is_a_cite_row():
    cite = {r["bib_key"]: r for r in _rows() if r["bib_key"]}
    for k in _bib_keys():
        assert k in cite, f"{k} is in a .bib file but not in the literature matrix"
        assert cite[k]["citation_status"] == "cite", f"{k} is cited but has status {cite[k]['citation_status']}"


def test_removed_and_unverified_rows_have_no_bib_key():
    for r in _rows():
        if r["citation_status"] in {"removed", "do-not-cite", "candidate"}:
            assert not r["bib_key"], f"row {r['id']} must not have a bib key"
        if r["citation_status"] == "cite":
            assert r["bib_key"], f"row {r['id']} has status cite but no bib key"
            assert r["verification"].startswith("VERIFIED"), f"row {r['id']} is not verified"


def test_every_cite_in_paper_is_in_bib():
    keys = _bib_keys()
    used = set()
    for tex in (ROOT / "paper").rglob("*.tex"):
        for group in re.findall(r"\\cite[tp]?\{([^}]*)\}", tex.read_text()):
            used |= {k.strip() for k in group.split(",") if k.strip()}
    missing = sorted(used - keys)
    assert not missing, f"cited but not in any .bib: {missing}"


def test_paper_bib_entries_have_doi_or_url():
    bib = ROOT / "paper" / "references.bib"
    if not bib.exists():
        return
    for key, body in re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", bib.read_text(), re.S):
        assert re.search(r"\b(doi|url)\s*=", body), f"{key} has neither doi nor url"


def test_reference_list_is_complete_and_every_entry_is_used(capsys):
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import check_references as c
    assert c.main() == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert "not cited yet: none" in out, out
