"""Checks paper/references.bib: every entry has the fields a reader needs, no duplicates, and every
citation in the paper has an entry. It does not check the facts; that record is in
docs/literature/reference_check.csv. Run: python tools/check_references.py"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENUE = {"inproceedings": "booktitle", "article": "journal", "misc": "howpublished"}


def _braced(s, i):
    """Text from position i to the brace that closes it, and the position after it."""
    d, j = 1, i
    while d:
        d += (s[j] == "{") - (s[j] == "}")
        j += 1
    return s[i:j - 1], j


def parse(s):
    out, i = [], 0
    s = re.sub(r"(?m)^%.*$", "", s)
    while True:
        m = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,").search(s, i)
        if not m:
            break
        assert not s[i:m.start()].strip(), f"stray text before {m[2]}: {s[i:m.start()].strip()!r}"
        body, i = _braced(s, m.end())
        f, j = {}, 0
        while (k := re.compile(r"(\w+)\s*=\s*\{").search(body, j)):
            v, j = _braced(body, k.end())
            f[k[1].lower()] = re.sub(r"\s+", " ", v).strip()
        out.append((m[1].lower(), m[2], f))
    assert not s[i:].strip(), "stray text at the end"
    return out


def problems(entries, cited, checked):
    bad = []
    keys = [k for _, k, _ in entries]
    dois = [f["doi"].lower() for _, _, f in entries if "doi" in f]
    titles = [re.sub(r"[^a-z0-9]", "", f.get("title", "").lower()) for _, _, f in entries]
    for name, xs in (("key", keys), ("DOI", dois), ("title", titles)):
        bad += [f"{name} used twice: {x}" for x in sorted({x for x in xs if xs.count(x) > 1})]
    for t, k, f in entries:
        bad += [f"{k}: no {x}" for x in ("author", "title", "year", VENUE.get(t, "title")) if not f.get(x)]
        if not (f.get("doi") or f.get("url")):
            bad.append(f"{k}: no DOI and no link")
        if f.get("doi") and not re.fullmatch(r"10\.\d{4,9}/\S+", f["doi"]):
            bad.append(f"{k}: DOI looks wrong: {f['doi']}")
        if f.get("url") and not f["url"].startswith("https://"):
            bad.append(f"{k}: link looks wrong: {f['url']}")
        if not re.fullmatch(r"(19|20)\d\d", f.get("year", "")):
            bad.append(f"{k}: year looks wrong")
        if t == "article" and "arxiv" not in f.get("journal", "").lower() and not (f.get("volume") or f.get("doi")):
            bad.append(f"{k}: journal paper without volume or DOI")
    bad += [f"cited but not in the list: {k}" for k in sorted(cited - set(keys))]
    bad += [f"no line in reference_check.csv: {k}" for k in sorted(set(keys) - checked)]
    return bad


def main():
    entries = parse((ROOT / "paper/references.bib").read_text(encoding="utf-8"))
    tex = "\n".join(re.sub(r"(?<!\\)%.*", "", p.read_text(encoding="utf-8")) for p in (ROOT / "paper").rglob("*.tex"))
    cited = {k.strip() for g in re.findall(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex) for k in g.split(",")}
    with open(ROOT / "docs/literature/reference_check.csv", encoding="utf-8", newline="") as h:
        checked = {r["key"] for r in csv.DictReader(h)}
    bad = problems(entries, cited, checked)
    print(f"{len(entries)} entries | {len(cited)} cited | {sum('doi' in f for *_, f in entries)} with DOI | "
          f"not cited yet: {', '.join(sorted({k for _, k, _ in entries} - cited)) or 'none'}")
    print("\n".join("PROBLEM " + b for b in bad) or "ALL REFERENCES COMPLETE")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
