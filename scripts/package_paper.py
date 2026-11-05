"""Package paper files into arXiv-ready .tar.gz and Overleaf-ready .zip bundles."""

import io
import os
import re
import tarfile
import zipfile
from pathlib import Path
from PIL import Image


def get_referenced_figures(main_tex_path: Path) -> set:
    """Extract figure filenames referenced in main.tex."""
    with open(main_tex_path, "r", encoding="utf-8") as f:
        content = f.read()
    return set(re.findall(r"\\includegraphics(?:\[.*?\])?\{figures/([^}]+)\}", content))


def get_optimized_image_bytes(img_path: Path, max_width: int = 1600) -> bytes:
    """Downsamples and optimizes PNG images to eliminate Overleaf compile timeouts."""
    im = Image.open(img_path)
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    if im.width > max_width:
        ratio = max_width / im.width
        new_size = (max_width, int(im.height * ratio))
        im = im.resize(new_size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def package():
    repo_root = Path(__file__).resolve().parent.parent
    paper_dir = repo_root / "paper"
    main_tex = paper_dir / "main.tex"
    
    files_to_bundle = [
        "main.tex",
        "references.bib",
        "main.bbl",
    ]
    
    active_fig_names = get_referenced_figures(main_tex)
    print(f"Referenced active figures ({len(active_fig_names)}): {sorted(active_fig_names)}")
    
    # Pre-render optimized image bytes
    fig_bytes_map = {}
    for name in active_fig_names:
        fig_path = paper_dir / "figures" / name
        if fig_path.exists():
            fig_bytes_map[name] = get_optimized_image_bytes(fig_path, max_width=1600)
            print(f"  Optimized {name}: {fig_path.stat().st_size / 1024:.1f} KB -> {len(fig_bytes_map[name]) / 1024:.1f} KB")
        else:
            print(f"  WARNING: Figure {fig_path} not found!")

    # 1. Overleaf ZIP bundle
    zip_path = paper_dir / "overleaf_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files_to_bundle:
            src = paper_dir / f
            if src.exists():
                zf.write(src, arcname=f)
        for name, data in fig_bytes_map.items():
            zf.writestr(f"figures/{name}", data)
    print(f"Created Overleaf bundle: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")
    
    # 2. arXiv tar.gz bundle
    tar_path = paper_dir / "arxiv_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for f in files_to_bundle:
            src = paper_dir / f
            if src.exists():
                tf.add(src, arcname=f)
        for name, data in fig_bytes_map.items():
            ti = tarfile.TarInfo(name=f"figures/{name}")
            ti.size = len(data)
            ti.mtime = int((paper_dir / "figures" / name).stat().st_mtime)
            tf.addfile(ti, io.BytesIO(data))
    print(f"Created arXiv bundle: {tar_path} ({tar_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    package()
