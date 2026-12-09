"""Build the Overleaf and arXiv upload bundles for the paper.

Writes paper/overleaf_bundle.zip and paper/arxiv_bundle.tar.gz (both gitignored)
from the files committed at HEAD: main.tex, references.bib, main.bbl, the local
.bst file named in \\bibliographystyle (if there is one) and every figure that
main.tex includes.

Figures are optimised for compile time. Each is flattened onto white (pdfLaTeX
is slow on PNGs with an alpha channel) and downscaled to at most 2400 px wide
(about 380 dpi at the 6.27 in text width). The repository's own figures are not
modified.

--extra adds a committed file under paper/ to the Overleaf zip only (not the
arXiv tarball), at its path relative to paper/. It may be repeated.

Usage:
    python scripts/build_paper_bundles.py [--extra revision/note.md ...]
"""
import argparse
import io
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MAX_WIDTH_PX = 2400


def blob(path: str) -> bytes:
    return subprocess.run(
        ["git", "show", f"HEAD:{path}"], cwd=ROOT, check=True, capture_output=True
    ).stdout


def optimise_png(data: bytes) -> bytes:
    im = Image.open(io.BytesIO(data))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    if im.width > MAX_WIDTH_PX:
        h = round(im.height * MAX_WIDTH_PX / im.width)
        im = im.resize((MAX_WIDTH_PX, h), Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, format="PNG", optimize=True)
    return out.getvalue()


def tracked(path: str) -> bool:
    return bool(subprocess.run(
        ["git", "ls-files", "--error-unmatch", path], cwd=ROOT, capture_output=True
    ).returncode == 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", action="append", default=[],
                    help="committed file under paper/ to add to the Overleaf zip only")
    args = ap.parse_args()

    tex = blob("paper/main.tex").decode("utf-8")
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{(figures/[^}]+)\}", tex)))
    files = {n: blob(f"paper/{n}") for n in ("main.tex", "references.bib", "main.bbl")}
    style = re.search(r"^[^%\n]*\\bibliographystyle\{([^}]+)\}", tex, re.M)
    if style and tracked(f"paper/{style.group(1)}.bst"):
        files[f"{style.group(1)}.bst"] = blob(f"paper/{style.group(1)}.bst")
    for f in figs:
        raw = blob(f"paper/{f}")
        files[f] = optimise_png(raw) if f.lower().endswith(".png") else raw

    ts = int(subprocess.run(
        ["git", "log", "-1", "--format=%ct"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout)

    import time
    dt = time.gmtime(ts)[:6]
    extras = {e: blob(f"paper/{e}") for e in args.extra}
    with zipfile.ZipFile(ROOT / "paper/overleaf_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in {**files, **extras}.items():
            info = zipfile.ZipInfo(n, date_time=dt)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data)
    with tarfile.open(ROOT / "paper/arxiv_bundle.tar.gz", "w:gz") as t:
        for n, data in files.items():
            ti = tarfile.TarInfo(n)
            ti.size, ti.mtime, ti.mode = len(data), ts, 0o644
            t.addfile(ti, io.BytesIO(data))

    total = sum(len(d) for d in files.values())
    for n, data in files.items():
        print(f"{len(data):>9,}  {n}")
    print(f"{total:>9,}  total ({len(figs)} figures)")
    for n, data in extras.items():
        print(f"{len(data):>9,}  {n}  (Overleaf zip only)")


if __name__ == "__main__":
    main()
