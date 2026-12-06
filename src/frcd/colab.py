"""Colab helpers: Drive layout, downloads, local extraction.

Large files live on Google Drive (survive disconnects). Each session copies the
archives to the fast local disk (/content/data) and extracts them there.
"""

from __future__ import annotations

import shutil
import subprocess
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
CHOKEPOINT_URL = "https://zenodo.org/records/815657/files/{name}?download=1"
CHOKEPOINT_FILES = ["groundtruth.tar.xz", "README.txt", "P1E_S1.tar.xz", "P2E_S1.tar.xz"]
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
        shutil.copy(p, dest)
        print(f"saved {dest.name} ({dest.stat().st_size / 1e6:.0f} MB)")
    return out


def download_darkface(root: Path = DRIVE) -> Path:
    import gdown

    out = root / "datasets" / "dark_face"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "DarkFace_Train.zip"
    if dest.exists():
        print("already on Drive:", dest.name)
    else:
        gdown.download(id=DARKFACE_GDRIVE_ID, output=str(dest), quiet=False)
    return dest


def download_chokepoint(root: Path = DRIVE, files=CHOKEPOINT_FILES) -> Path:
    out = root / "datasets" / "chokepoint"
    for name in files:
        _wget(CHOKEPOINT_URL.format(name=name), out / name)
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
def extract_local(archive: Path, name: str) -> Path:
    """Copy an archive from Drive to /content/data/<name> and extract it once per session."""
    target = LOCAL / name
    marker = target / ".extracted"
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
