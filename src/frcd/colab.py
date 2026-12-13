"""Colab helpers: Drive layout, downloads, local extraction.

Large files live on Google Drive (survive disconnects). Each session copies the
archives to the fast local disk (/content/data) and extracts them there.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DRIVE = Path("/content/drive/MyDrive/cvbl_face_restoration")
LOCAL = Path("/content/data")

WIDER_FILES = {  # Hugging Face mirror of the official WIDER FACE release
    "repo_id": "CUHK-CSE/wider_face",
    "val_zip": "data/WIDER_val.zip",
    "split_zip": "data/wider_face_split.zip",
}
DARKFACE_GDRIVE_ID = "10W3TDvEAlZfEt88hMxoEuRULr42bIV7s"  # train/val images + labels (dataset page)
CHOKEPOINT_API = "https://zenodo.org/api/records/815657"
# File names are read from Zenodo at run time; these are prefixes to match.
CHOKEPOINT_WANT = ["readme", "groundtruth", "p1e_s1", "p2e_s1"]
BUFFALO_L_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"


def drive_dirs(root: Path = DRIVE) -> dict:
    d = {k: root / k for k in ("datasets", "weights", "outputs", "logs")}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def _wget(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"already on Drive: {dest.name}")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["wget", "-q", "--show-progress", "-c", "-O", str(tmp), url], check=True)
    tmp.rename(dest)
    return dest


# ----------------------------------------------------------------- downloads
def download_wider(root: Path = DRIVE) -> Path:
    from huggingface_hub import hf_hub_download

    out = root / "datasets" / "wider_face"
    out.mkdir(parents=True, exist_ok=True)
    for key in ("val_zip", "split_zip"):
        dest = out / Path(WIDER_FILES[key]).name
        if dest.exists():
            print(f"already on Drive: {dest.name}")
            continue
        p = hf_hub_download(WIDER_FILES["repo_id"], WIDER_FILES[key], repo_type="dataset")
        tmp = dest.with_suffix(".part")
        shutil.copy(p, tmp)  # copy then rename, so a broken copy is never taken as done
        tmp.rename(dest)
        print(f"saved {dest.name} ({dest.stat().st_size / 1e6:.0f} MB)")
    return out


def download_darkface(root: Path = DRIVE) -> Path:
    import gdown

    out = root / "datasets" / "dark_face"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "DarkFace_Train.zip"
    if dest.exists() and zipfile.is_zipfile(dest):
        print("already on Drive:", dest.name)
        return dest
    tmp = out / "DarkFace_Train.zip.part"
    try:
        gdown.download(id=DARKFACE_GDRIVE_ID, output=str(tmp), quiet=False)
    except Exception as e:  # Google Drive quota ("too many users") or a moved file
        print("gdown failed:", repr(e))
    if tmp.exists() and zipfile.is_zipfile(tmp):
        tmp.rename(dest)
        return dest
    print("DARK FACE did not download. Open the official page "
          "(https://flyywh.github.io/CVPRW2019LowLight/), download the train/val zip "
          f"by hand, and upload it to Drive as {dest}. Then run this cell again.")
    return dest


def chokepoint_file_list() -> list[dict]:
    """Ask Zenodo for the real file names and download links of record 815657."""
    import json
    import urllib.request

    with urllib.request.urlopen(CHOKEPOINT_API, timeout=60) as r:
        rec = json.load(r)
    files = rec.get("files", [])
    if isinstance(files, dict):  # newer API shape: {"entries": {...}}
        files = list(files.get("entries", {}).values())
    out = []
    for f in files:
        key = f.get("key") or f.get("filename")
        links = f.get("links", {})
        url = links.get("self") or links.get("content") or links.get("download")
        if not url or url.rstrip("/").endswith(key or ""):
            url = f"https://zenodo.org/records/815657/files/{key}?download=1"
        out.append({"key": key, "size": f.get("size"), "url": url})
    return out


def pick_chokepoint(files: list[dict], want=CHOKEPOINT_WANT) -> list[dict]:
    """Keep files whose name starts with one of the wanted prefixes (case-insensitive)."""
    return [f for f in files if any(f["key"].lower().startswith(w) for w in want)]


def download_chokepoint(root: Path = DRIVE, want=CHOKEPOINT_WANT) -> Path:
    out = root / "datasets" / "chokepoint"
    files = chokepoint_file_list()
    print("Zenodo files:", ", ".join(f"{f['key']} ({(f['size'] or 0) / 1e6:.0f} MB)" for f in files))
    chosen = pick_chokepoint(files, want)
    if not chosen:
        print("No file matched", want, "- send this list to Claude.")
        return out
    for f in chosen:
        print("downloading", f["key"])
        _wget(f["url"], out / f["key"])
    return out


def download_buffalo_l(root: Path = DRIVE) -> Path:
    wdir = root / "weights" / "buffalo_l"
    onnx = wdir / "det_10g.onnx"
    if onnx.exists():
        print("already on Drive: det_10g.onnx")
        return onnx
    z = _wget(BUFFALO_L_URL, root / "weights" / "buffalo_l.zip")
    with zipfile.ZipFile(z) as zf:
        member = next(m for m in zf.namelist() if m.endswith("det_10g.onnx"))
        wdir.mkdir(parents=True, exist_ok=True)
        with zf.open(member) as src, open(onnx, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return onnx


# ------------------------------------------------------------ local extraction
def extract_local(archive: Path, name: str, local_root: Path | None = None) -> Path:
    """Copy an archive from Drive to /content/data/<name> and extract it once per session.

    Several archives may share one target folder (WIDER images + annotations), so
    the "already extracted" marker is kept per archive.
    """
    target = (local_root or LOCAL) / name
    marker = target / f".extracted_{archive.name}"
    if marker.exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    local = target / archive.name
    shutil.copy(archive, local)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(local) as zf:
            zf.extractall(target)
    else:
        subprocess.run(["tar", "-xf", str(local), "-C", str(target)], check=True)
    local.unlink()
    marker.touch()
    return target


def wider_local(root: Path = DRIVE) -> dict:
    src = root / "datasets" / "wider_face"
    base = extract_local(src / "WIDER_val.zip", "wider_val")
    extract_local(src / "wider_face_split.zip", "wider_val")
    return {"images": base / "WIDER_val" / "images",
            "gt_txt": base / "wider_face_split" / "wider_face_val_bbx_gt.txt"}


def find_darkface_dirs(root: Path) -> dict:
    """Locate the image folder and label folder inside the extracted DARK FACE archive."""
    best_img, best_lab = (None, 0), (None, 0)
    for d in [root, *[p for p in root.rglob("*") if p.is_dir()]]:
        n_img = sum(1 for _ in d.glob("*.png")) + sum(1 for _ in d.glob("*.jpg"))
        n_txt = sum(1 for _ in d.glob("*.txt"))
        if n_img > best_img[1]:
            best_img = (d, n_img)
        if n_txt > best_lab[1]:
            best_lab = (d, n_txt)
    return {"images": best_img[0], "labels": best_lab[0],
            "n_images": best_img[1], "n_labels": best_lab[1]}


def darkface_local(root: Path = DRIVE) -> dict:
    base = extract_local(root / "datasets" / "dark_face" / "DarkFace_Train.zip", "dark_face")
    return find_darkface_dirs(base)


def get_yolo5face(root: Path = DRIVE, code_dir: Path = Path("/content/yolov5-face")) -> dict:
    """Clone the YOLO5Face code at the pinned commit (local disk) and download the
    YOLOv5m-Face weights to Drive once (SHA-256 checked)."""
    from .detectors import YOLO5FACE_COMMIT, YOLO5FACE_REPO, YOLO5FACE_WEIGHTS, sha256_file

    if not (code_dir / ".git").exists():
        subprocess.run(["git", "clone", "-q", YOLO5FACE_REPO, str(code_dir)], check=True)
    subprocess.run(["git", "-C", str(code_dir), "checkout", "-q", YOLO5FACE_COMMIT], check=True)
    w = _wget(YOLO5FACE_WEIGHTS["url"], root / "weights" / "yolo5face" / YOLO5FACE_WEIGHTS["file"])
    ok = sha256_file(w) == YOLO5FACE_WEIGHTS["sha256"]
    if not ok:
        w.unlink()
        raise ValueError("YOLO5Face weights failed the SHA-256 check and were deleted; run again")
    return {"code": code_dir, "weights": w, "commit": YOLO5FACE_COMMIT}


def get_difface(code_dir: Path = Path("/content/DifFace")) -> Path:
    """Clone the official DifFace code at the pinned commit and install its light extra
    packages (omegaconf, einops, timm; Colab has the rest). Weights: frcd.difface."""
    from .difface import DIFFACE_COMMIT, DIFFACE_REPO

    if not (code_dir / ".git").exists():
        subprocess.run(["git", "clone", "-q", DIFFACE_REPO, str(code_dir)], check=True)
    subprocess.run(["git", "-C", str(code_dir), "checkout", "-q", DIFFACE_COMMIT], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "omegaconf", "einops", "timm", "loguru"], check=True)
    return code_dir
