"""Build the public snapshot history of this repository.

Each snapshot commit holds the tree of one private commit, minus EXCLUDE.
Snapshots are chained in order, with no link to the private history, and
carry the private commit's author, date and tag. The final snapshot also
adds PROVENANCE.md, which maps each private commit to its public one.

The commits are built with git plumbing directly from this repo's objects,
so file contents are byte-identical to the private tree (no checkout, no
line-ending conversion), apart from the replacements PROVENANCE.md lists. Author and committer dates are copied from the
private commits, so rerunning the script gives the same public hashes.

The final snapshot must be a tagged release commit (for example paper1-v2), so that
work in progress on the development main branch never reaches the public repository.

Usage:
    python scripts/build_public_repo.py --final TAG [--branch NAME] [--allow-untagged]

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
    ("64c6f29", "stage2-frozen", "Study 1 (Stage 2) frozen code; recorded by all Study 1 sessions"),
    ("ee3ff38", "stage3-moduleA-frozen", "Study 2 (Stage 3) frozen code; recorded by the Study 2 pilot"),
    ("d153f09", "stage3-moduleA-registered", "Study 2 (Stage 3) pre-registration v1.0.0 registered"),
    ("df31805", None, "recorded by 166 Study 2 sessions"),
    ("4b03a1e", None, "recorded by 42 Study 2 sessions"),
    ("89c4c04", "paper1-v1", "Paper 1 code before PR #3"),
    ("1b3cd96", "local-ollama-frozen", "Study 3 frozen code (local open-weight models); recorded by all Study 3 sessions"),
    ("fc69a69", None, "Study 3 data lock (Deviation 1); recorded in the Study 3 provenance files"),
]

# Earlier release snapshots (tag names), oldest first. Each is rebuilt exactly as it was published, with
# its own PROVENANCE.md, so a new release extends the public history instead of replacing it and can be
# pushed as a fast-forward. Rebuilding is byte-identical only while SNAPSHOTS, EXCLUDE_REASONS and the
# provenance text are unchanged; check that the rebuilt commit equals the published one before pushing.
EARLIER_RELEASES = ["paper1-v2", "paper1-v2.1", "paper1-arxiv-v1", "paper1-arxiv-v1.1"]

# path -> reason, as shown in PROVENANCE.md
EXCLUDE_REASONS = {
    "archive": "notebooks from the author's earlier work that contain third-party material",
    "paper/SUBMISSION_CHECKLIST.md": "drafting file",
    "paper/writeup_draft.md": "drafting file",
    "paper/estimator_evaluation_plan.md": (
        "planning document for unpublished follow-on work; its exploratory results are in "
        "`paper/estimator_replay_results.md` in the release snapshot"
    ),
    "paper/stage4_preregistration_draft.md": "unfrozen draft plan for unpublished follow-on work",
    "paper/revision": (
        "working notes from the co-authors' review of the manuscript; the revised text is in "
        "`paper/main.tex`"
    ),
    "PATH2_PROJECT_BRIEF.md": "internal collaborator brief written before the paper, which supersedes it",
}
EXCLUDE_DIRS = {"archive", "paper/revision"}
EXCLUDE = list(EXCLUDE_REASONS)

# Author and committer addresses in the public history: GitHub no-reply addresses, keyed by author name.
# The build stops if a snapshot has an author not listed here, so no private address is published.
PUBLIC_EMAILS = {
    "Peter Eldridge": "16108728+eldridzakis@users.noreply.github.com",
    "Matt Faltyn": "76570855+mattfaltyn@users.noreply.github.com",
}

# The author's contact address in the paper changed; older snapshots carry the earlier one in these
# files. The build replaces it there and stops if the earlier address appears anywhere else. The
# earlier address is the author address of the private commits, read at build time so that it is
# not written into this (published) script.
ADDRESS_OLD = ""  # set in main()
ADDRESS_NEW = "peter.eldridge.research@gmail.com"
ADDRESS_FILES = ["paper/main.tex", "paper/paper.md"]

# Study 3 diagnostic sidecars recorded the operator's GPU identifiers and local server ports. PR #15 of the
# private repository removed them (commit REDACT_AFTER on top of REDACT_BEFORE), and the Zenodo archive uses
# the cleaned files. A snapshot that holds one of these paths gets the cleaned file, but only if its own file
# is exactly the version before cleaning; otherwise the build stops. No file used in the analysis changes.
REDACT_BEFORE = "1e60bad"
REDACT_AFTER = "177d1fe"
REDACT_FILES = [
    "Data/local_ollama/pilot/local-g4-31b/determinism/other_slot/rerun_sidecar.jsonl",
    "Data/local_ollama/pilot/local-g4-31b/determinism/same_slot/rerun_sidecar.jsonl",
    "Data/local_ollama/pilot/local-g4-31b/slot1/pilot_sidecar.jsonl",
    "Data/local_ollama/pilot/local-q35-27b/determinism/other_slot/rerun_sidecar.jsonl",
    "Data/local_ollama/pilot/local-q35-27b/determinism/same_slot/rerun_sidecar.jsonl",
    "Data/local_ollama/pilot/local-q35-27b/slot0/pilot_sidecar.jsonl",
    "Data/local_ollama/pilot/local-q35-9b/determinism/other_slot/rerun_sidecar.jsonl",
    "Data/local_ollama/pilot/local-q35-9b/determinism/same_slot/rerun_sidecar.jsonl",
    "Data/local_ollama/pilot/local-q35-9b/slot0/pilot_sidecar.jsonl",
    "Data/local_ollama/slot_info/slot0.json",
    "Data/local_ollama/slot_info/slot1.json",
]
GPU_UUID = r"GPU-[0-9a-f]{8}-"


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
        git("rm", "-r", "-f", "--cached", "--quiet", "--ignore-unmatch", "--", *EXCLUDE, env=env)
        for path in ADDRESS_FILES:
            got = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=REPO, capture_output=True)
            if got.returncode != 0 or ADDRESS_OLD.encode() not in got.stdout:
                continue
            new = got.stdout.replace(ADDRESS_OLD.encode(), ADDRESS_NEW.encode())
            blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=REPO, input=new,
                                  capture_output=True, check=True).stdout.decode().strip()
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=env)
        for path in REDACT_FILES:
            have = subprocess.run(["git", "rev-parse", "-q", "--verify", f"{rev}:{path}"], cwd=REPO,
                                  capture_output=True, text=True).stdout.strip()
            if not have:
                continue
            if have != git("rev-parse", f"{REDACT_BEFORE}:{path}"):
                sys.exit(f"{path} in {rev} is not the version PR #15 cleaned; check it by hand")
            git("update-index", "--cacheinfo", f"100644,{git('rev-parse', f'{REDACT_AFTER}:{path}')},{path}",
                env=env)
        for path, content in (extra or {}).items():
            blob = git("hash-object", "-w", "--stdin", input=content)
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=env)
        tree = git("write-tree", env=env)
    left = subprocess.run(["git", "grep", "-l", "-F", ADDRESS_OLD, tree], cwd=REPO, capture_output=True, text=True)
    if left.stdout.strip():
        sys.exit(f"earlier contact address still in {rev}: {left.stdout.strip()}")
    left = subprocess.run(["git", "grep", "-l", "-E", GPU_UUID, tree], cwd=REPO, capture_output=True, text=True)
    if left.stdout.strip():
        sys.exit(f"GPU identifiers still in {rev}: {left.stdout.strip()}")
    return tree


def commit(tree: str, parent: str | None, rev: str, message: str) -> str:
    name, _private_email, date = git("log", "-1", "--format=%an%x00%ae%x00%cI", rev).split("\0")
    if name not in PUBLIC_EMAILS:
        sys.exit(f"author {name!r} of {rev} has no entry in PUBLIC_EMAILS")
    email = PUBLIC_EMAILS[name]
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
        "its files are byte-identical to the private tree except that the author's contact",
        f"address in {' and '.join(f'`{x}`' for x in ADDRESS_FILES)} is updated to the current one,",
        "that the Study 3 pilot sidecars and `Data/local_ollama/slot_info/` have the operator's",
        "GPU identifiers and local server ports removed (as in the Zenodo archive of the Study 3",
        "data), and for these omissions:",
        "",
        *[f"- `{path}{'/' if path in EXCLUDE_DIRS else ''}`: {why}{'.' if i == len(EXCLUDE_REASONS) - 1 else ';'}"
          for i, (path, why) in enumerate(EXCLUDE_REASONS.items())],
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
    global ADDRESS_OLD
    ADDRESS_OLD = git("log", "-1", "--format=%ae", "--author=Peter Eldridge", SNAPSHOTS[0][0])
    if "@" not in ADDRESS_OLD or ADDRESS_OLD == ADDRESS_NEW:
        sys.exit("could not read the earlier contact address from the private history")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--final", required=True, help="release tag for the final snapshot")
    ap.add_argument("--branch", default="public-main")
    ap.add_argument("--allow-untagged", action="store_true",
                    help="allow a final revision that is not a tag (for test builds only; do not push)")
    a = ap.parse_args()

    is_tag = subprocess.run(["git", "show-ref", "--verify", "--quiet", f"refs/tags/{a.final}"],
                            cwd=REPO).returncode == 0
    if not is_tag and not a.allow_untagged:
        ap.error(f"--final {a.final!r} is not a tag. Tag the release commit first "
                 "(git tag paper1-vN <commit>), or pass --allow-untagged for a local test build.")
    if a.branch.startswith("public") and a.allow_untagged:
        ap.error("an untagged test build must not use a public* branch name; pass --branch test-...")

    parent = None
    rows = []
    for rev, tag, why in SNAPSHOTS:
        parent = commit(filtered_tree(rev), parent, rev, message(rev, why))
        rows.append((git("rev-parse", "--short=7", rev), parent[:7], tag, why))
        if tag and not a.allow_untagged:  # test builds leave the public/* tags alone
            git("update-ref", f"refs/tags/public/{tag}", parent)

    final_why = "release snapshot (adds PROVENANCE.md)"
    final_sha = git("rev-parse", f"{a.final}^{{commit}}")
    for tag in EARLIER_RELEASES:
        rev = git("rev-parse", f"refs/tags/{tag}^{{commit}}")
        if rev == final_sha:
            break  # rebuilding that release itself: it is the final snapshot below
        short = git("rev-parse", "--short=7", rev)
        tree = filtered_tree(rev, {"PROVENANCE.md": provenance(rows + [(short, "this commit", None, final_why)])})
        parent = commit(tree, parent, rev, message(rev, final_why))
        rows.append((short, parent[:7], tag, f"earlier {final_why}"))
        if not a.allow_untagged:
            git("update-ref", f"refs/tags/public/{tag}", parent)

    final_short = git("rev-parse", "--short=7", final_sha)  # the commit, also when the tag is annotated
    rows_with_final = rows + [(final_short, "this commit", None, final_why)]
    tree = filtered_tree(a.final, {"PROVENANCE.md": provenance(rows_with_final)})
    head = commit(tree, parent, a.final, message(a.final, final_why))
    git("update-ref", f"refs/heads/{a.branch}", head)
    if is_tag:
        git("update-ref", f"refs/tags/public/{a.final}", head)

    for priv, pub, tag, _ in rows_with_final:
        print(f"{priv} -> {pub[:7] if pub != 'this commit' else head[:7]}  {tag or ''}")
    print(f"refs/heads/{a.branch} = {head}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
