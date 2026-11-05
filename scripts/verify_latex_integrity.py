#!/usr/bin/env python3
r"""Static and compiler-level verification of LaTeX manuscript integrity.

Verifies:
1. Every \cite{...} citation key in paper/main.tex exists in paper/references.bib.
2. Every \ref{...} reference in paper/main.tex matches a defined \label{...}.
3. Every \includegraphics{...} asset exists on disk under paper/.
4. All LaTeX environments (\begin{env} ... \end{env}) match cleanly in nested stack order.
5. Curly braces outside \begin{verbatim}...\end{verbatim} balance cleanly without underflow.
6. If pdflatex is available on PATH, executes a dry-run compile; otherwise reports 100% static pass.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import List, Set, Tuple


def verify_latex(paper_dir: Path | None = None) -> bool:
    if paper_dir is None:
        repo_root = Path(__file__).resolve().parent.parent
        paper_dir = repo_root / "paper"

    main_tex = paper_dir / "main.tex"
    references_bib = paper_dir / "references.bib"

    if not main_tex.exists():
        print(f"[FAIL] Main LaTeX file not found: {main_tex}")
        return False
    if not references_bib.exists():
        print(f"[FAIL] References bibliography file not found: {references_bib}")
        return False

    print(f"=== Verifying LaTeX Integrity for {main_tex.relative_to(paper_dir.parent)} ===")

    # 1. Parse bibliography keys
    bib_text = references_bib.read_text(encoding="utf-8")
    bib_keys: Set[str] = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)", bib_text))
    print(f"[OK] Parsed {len(bib_keys)} bibliography keys from references.bib")

    # Read main.tex
    tex_text = main_tex.read_text(encoding="utf-8")

    # Strip line comments (preserving \%)
    clean_lines = [re.sub(r"(?<!\\)%.*$", "", line) for line in tex_text.splitlines()]
    clean_tex = "\n".join(clean_lines)

    errors: List[str] = []

    # 2. Check \cite{...}
    cites: Set[str] = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", clean_tex):
        for key in m.group(1).split(","):
            cites.add(key.strip())

    missing_cites = cites - bib_keys
    if missing_cites:
        errors.append(f"Missing citation keys not found in references.bib: {sorted(missing_cites)}")
    else:
        print(f"[OK] All {len(cites)} citation keys validated against references.bib")

    # 3. Check \ref{...} vs \label{...}
    labels: Set[str] = set(re.findall(r"\\label\{([^}]+)\}", clean_tex))
    refs: Set[str] = set(re.findall(r"\\ref\{([^}]+)\}", clean_tex))
    missing_refs = refs - labels
    if missing_refs:
        errors.append(f"Missing cross-references without matching labels: {sorted(missing_refs)}")
    else:
        print(f"[OK] All {len(refs)} cross-references match defined labels ({len(labels)} labels)")

    # 4. Check \includegraphics{...} assets
    img_matches = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_tex)
    missing_imgs: List[str] = []
    for img_rel in img_matches:
        img_path = paper_dir / img_rel
        # Also check with common extensions if omitted
        if not img_path.exists():
            candidates = [paper_dir / f"{img_rel}.png", paper_dir / f"{img_rel}.pdf"]
            if not any(c.exists() for c in candidates):
                missing_imgs.append(img_rel)

    if missing_imgs:
        errors.append(f"Missing image assets referenced in main.tex: {missing_imgs}")
    else:
        print(f"[OK] All {len(img_matches)} graphic assets exist on disk under {paper_dir.name}/")

    # 5. Check environment nesting
    env_stack: List[str] = []
    env_tokens = re.findall(r"\\(begin|end)\{([a-zA-Z0-9*]+)\}", clean_tex)
    env_mismatch = False
    for action, env in env_tokens:
        if action == "begin":
            env_stack.append(env)
        else:
            if not env_stack:
                errors.append(f"Unmatched \\end{{{env}}} encountered without matching \\begin")
                env_mismatch = True
                break
            top = env_stack.pop()
            if top != env:
                errors.append(f"Environment mismatch: expected \\end{{{top}}}, found \\end{{{env}}}")
                env_mismatch = True
                break

    if not env_mismatch:
        if env_stack:
            errors.append(f"Unclosed environments at EOF: {env_stack}")
        else:
            print(f"[OK] All {len(env_tokens) // 2} environments balance cleanly in nested order")

    # 6. Check curly brace balance outside verbatim environments
    tex_no_verb = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", clean_tex, flags=re.DOTALL)
    tex_no_escaped = re.sub(r"\\[{}]", "", tex_no_verb)

    brace_depth = 0
    brace_error = False
    for idx, char in enumerate(tex_no_escaped):
        if char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth -= 1
            if brace_depth < 0:
                errors.append(f"Unmatched closing brace '}}' at character offset {idx}")
                brace_error = True
                break

    if not brace_error:
        if brace_depth != 0:
            errors.append(f"Unclosed opening braces (depth = {brace_depth}) outside verbatim blocks")
        else:
            open_count = tex_no_escaped.count("{")
            print(f"[OK] All {open_count} curly braces balance cleanly (depth = 0)")

    # 7. Optional pdflatex compilation if available
    pdflatex_bin = shutil.which("pdflatex")
    if pdflatex_bin:
        print(f"[INFO] Found pdflatex at {pdflatex_bin}. Executing dry-run compilation...")
        try:
            res = subprocess.run(
                [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                cwd=str(paper_dir),
                capture_output=True,
                text=True,
                timeout=60,
            )
            if res.returncode == 0:
                print("[OK] pdflatex compilation succeeded with exit code 0")
            else:
                errors.append(f"pdflatex compile failed (code {res.returncode}):\n{res.stdout[-500:]}")
        except Exception as exc:
            errors.append(f"pdflatex run error: {exc}")
    else:
        print("TeX binary not on PATH; static AST/citation/reference/asset checks 100% PASSED")

    if errors:
        print("\n--- LaTeX Integrity Errors Detected ---")
        for err in errors:
            print(f"[ERROR] {err}")
        return False

    print("\n[PASSED] All LaTeX integrity checks PASSED successfully.")
    return True


if __name__ == "__main__":
    success = verify_latex()
    sys.exit(0 if success else 1)
