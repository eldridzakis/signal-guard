# Provenance of this repository

This public repository holds cleaned snapshots of the author's private development
repository, one per commit cited in the paper, the pre-registrations or the
per-session data. Commit hashes and pull-request numbers in those documents and in
`Data/` refer to the private repository; the table maps each private commit to its
public snapshot. Each snapshot has the private commit's author, date and tag, and
its files are byte-identical to the private tree except that the author's contact
address in `paper/main.tex` and `paper/paper.md` is updated to the current one,
that the Study 3 pilot sidecars and `Data/local_ollama/slot_info/` have the operator's
GPU identifiers and local server ports removed (as in the Zenodo archive of the Study 3
data), and for these omissions:

- `archive/`: notebooks from the author's earlier work that contain third-party material;
- `paper/SUBMISSION_CHECKLIST.md`: drafting file;
- `paper/writeup_draft.md`: drafting file;
- `paper/estimator_evaluation_plan.md`: planning document for unpublished follow-on work; its exploratory results are in `paper/estimator_replay_results.md` in the release snapshot;
- `paper/stage4_preregistration_draft.md`: unfrozen draft plan for unpublished follow-on work;
- `paper/revision/`: working notes from the co-authors' review of the manuscript; the revised text is in `paper/main.tex`;
- `PATH2_PROJECT_BRIEF.md`: internal collaborator brief written before the paper, which supersedes it.

The snapshots were built with `scripts/build_public_repo.py`. The private repository
is available to reviewers on request.

| Private commit | Public commit | Tag | Date | Why included |
|---|---|---|---|---|
| `64c6f29` | `4689dd8` | `stage2-frozen` | 2026-11-05 | Study 1 (Stage 2) frozen code; recorded by all Study 1 sessions |
| `ee3ff38` | `8da59bd` | `stage3-moduleA-frozen` | 2026-11-06 | Study 2 (Stage 3) frozen code; recorded by the Study 2 pilot |
| `d153f09` | `117768f` | `stage3-moduleA-registered` | 2026-11-06 | Study 2 (Stage 3) pre-registration v1.0.0 registered |
| `df31805` | `1eebefa` |  | 2026-11-06 | recorded by 166 Study 2 sessions |
| `4b03a1e` | `18f5d48` |  | 2026-11-06 | recorded by 42 Study 2 sessions |
| `89c4c04` | `ea86296` | `paper1-v1` | 2026-11-11 | Paper 1 code before PR #3 |
| `1b3cd96` | `fe85054` | `local-ollama-frozen` | 2026-11-14 | Study 3 frozen code (local open-weight models); recorded by all Study 3 sessions |
| `fc69a69` | `913511a` |  | 2026-11-15 | Study 3 data lock (Deviation 1); recorded in the Study 3 provenance files |
| `a77f0fd` | `8e72436` | `paper1-v2` | 2026-12-09 | earlier release snapshot (adds PROVENANCE.md) |
| `aa14262` | `21897d0` | `paper1-v2.1` | 2026-12-09 | earlier release snapshot (adds PROVENANCE.md) |
| `21393d1` | `5230080` | `paper1-arxiv-v1` | 2026-12-10 | earlier release snapshot (adds PROVENANCE.md) |
| `6e14b8a` | `e3fc8f3` | `paper1-arxiv-v1.1` | 2026-12-10 | earlier release snapshot (adds PROVENANCE.md) |
| `a5b30df` | `this commit` |  | 2026-12-11 | release snapshot (adds PROVENANCE.md) |
