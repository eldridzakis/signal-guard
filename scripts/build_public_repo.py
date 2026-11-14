"""Build the public snapshot history of this repository.

Each snapshot commit holds the tree of one private commit, minus EXCLUDE.
Snapshots are chained in order, with no link to the private history, and
carry the private commit's author, date and tag. The final snapshot also
adds PROVENANCE.md, which maps each private commit to its public one.

The commits are built with git plumbing directly from this repo's objects,
so file contents are byte-identical to the private tree (no checkout, no
line-ending conversion). Author and committer dates are copied from the
private commits, so rerunning the script gives the same public hashes.

Usage:
    python scripts/build_public_repo.py [--final REV] [--branch NAME]

Writes refs/heads/<branch> (default: public-main) and refs/tags/public/<tag>
in this repo. Push them to the public remote with, for example:
    git push <public-remote> public-main:main
    git push <public-remote> refs/tags/public/<tag>:refs/tags/<tag>
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[1]

# (private commit, tag in the public repo or None, why it is included)
SNAPSHOTS = [
    ("64c6f29", "stage2-frozen", "Stage 2 frozen code; recorded by all Stage 2 sessions"),
    ("ee3ff38", "stage3-moduleA-frozen", "Stage 3 frozen code; recorded by the Stage 3 pilot"),
    ("d153f09", "stage3-moduleA-registered", "Stage 3 pre-registration v1.0.0 registered"),
    ("df31805", None, "recorded by 166 Stage 3 sessions"),
    ("4b03a1e", None, "recorded by 42 Stage 3 sessions"),
    ("89c4c04", "paper1-v1", "Paper 1 code before PR #3"),
]

EXCLUDE = [
    "archive",  # notebooks from earlier work containing third-party material
    "paper/SUBMISSION_CHECKLIST.md",  # drafting file
    "paper/writeup_draft.md",  # drafting file
]


def git(*args: str, env: dict | None = None, input: str | None = None) -> str:
    out = subprocess.run(
        ["git", *args], cwd=REPO, env=env, input=input, capture_output=True,
        text=True, encoding="utf-8", check=True,
    )
    return out.stdout.strip()


def filtered_tree(rev: str, extra: dict[str, str] | None = None) -> str:
    """Return the id of rev's tree with EXCLUDE removed and extra files added."""
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(pathlib.Path(tmp) / "index")}
        git("read-tree", rev, env=env)
        git("rm", "-r", "--cached", "--quiet", "--ignore-unmatch", "--", *EXCLUDE, env=env)
        for path, content in (extra or {}).items():
            blob = git("hash-object", "-w", "--stdin", input=content)
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=env)
        return git("write-tree", env=env)


def commit(tree: str, parent: str | None, rev: str, message: str) -> str:
    name, email, date = git("log", "-1", "--format=%an%x00%ae%x00%cI", rev).split("\0")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email, "GIT_AUTHOR_DATE": date,
        "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email, "GIT_COMMITTER_DATE": date,
    }
    args = ["commit-tree", tree, "-m", message]
    if parent:
        args += ["-p", parent]
    return git(*args, env=env)


def message(rev: str, why: str) -> str:
    full = git("rev-parse", rev)
    subject = git("log", "-1", "--format=%s", rev)
    return (
        f"Snapshot of private commit {full[:7]}: {subject}\n\n"
        f"Private commit: {full}\nIncluded because: {why}\n"
        f"Tree: the private tree minus {', '.join(EXCLUDE)}.\n"
    )


def provenance(rows: list[tuple[str, str, str | None, str]]) -> str:
    lines = [
        "# Provenance of this repository",
        "",
        "This public repository holds cleaned snapshots of the author's private development",
        "repository, one per commit cited in the paper, the pre-registrations or the",
        "per-session data. Commit hashes and pull-request numbers in those documents and in",
        "`Data/` refer to the private repository; the table maps each private commit to its",
        "public snapshot. Each snapshot has the private commit's author, date and tag, and",
        "its files are byte-identical to the private tree except for these omissions:",
        "",
        "- `archive/`: notebooks from the author's earlier work that contain third-party material;",
        "- `paper/SUBMISSION_CHECKLIST.md` and `paper/writeup_draft.md`: drafting files.",
        "",
        "The snapshots were built with `scripts/build_public_repo.py`. The private repository",
        "is available to reviewers on request.",
        "",
        "| Private commit | Public commit | Tag | Date | Why included |",
        "|---|---|---|---|---|",
    ]
    for priv, pub, tag, why in rows:
        date = git("log", "-1", "--format=%cs", priv)
        lines.append(f"| `{priv}` | `{pub}` | {f'`{tag}`' if tag else ''} | {date} | {why} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--final", default="HEAD", help="private revision for the final snapshot")
    ap.add_argument("--branch", default="public-main")
    a = ap.parse_args()

    parent = None
    rows = []
    for rev, tag, why in SNAPSHOTS:
        parent = commit(filtered_tree(rev), parent, rev, message(rev, why))
        rows.append((git("rev-parse", "--short=7", rev), parent[:7], tag, why))
        if tag:
            git("update-ref", f"refs/tags/public/{tag}", parent)

    final_why = "release snapshot (adds PROVENANCE.md)"
    final_short = git("rev-parse", "--short=7", a.final)
    rows_with_final = rows + [(final_short, "this commit", None, final_why)]
    tree = filtered_tree(a.final, {"PROVENANCE.md": provenance(rows_with_final)})
    head = commit(tree, parent, a.final, message(a.final, final_why))
    git("update-ref", f"refs/heads/{a.branch}", head)

    for priv, pub, tag, _ in rows_with_final:
        print(f"{priv} -> {pub[:7] if pub != 'this commit' else head[:7]}  {tag or ''}")
    print(f"refs/heads/{a.branch} = {head}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
