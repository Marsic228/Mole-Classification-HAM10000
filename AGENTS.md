# HAM10000 — working instructions for Codex

Goal: reliable, understandable diploma research with minimal maintenance overhead. Follow the user's **current approved task**; do not start unrelated work.

## Reuse first; do not duplicate fold scripts

- Inspect the current working tree, canonical modules, existing tests and documented run arguments before editing. Never overwrite uncommitted work.
- Prefer **one parameterized source per experiment family**, capable of processing folds 1–5 through a `--fold` argument and a simple sequential runner if needed. Produce separate **checkpoints, logs and reports** for each fold, not five copies of the source. New per-fold implementations require a specific justified difference and the user's consent.
- Existing consolidated segmentation entry points are `experiments/segmentation/train.py`, `evaluation/export_predicted_roi.py`, and `evaluation/compare_predicted_roi.py`. **Each currently requires `--fold 1..5`; none currently accepts `--all-folds`.** Verify the actual CLI before running; never invent flags. The 15 historical fold-specific scripts are preserved evidence, not starting templates.
- Keep shared model/data/loss logic in `core/`, experiments in `experiments/`, preprocessing in `preprocessing/`, evaluation in `evaluation/`, and numerical evidence under `reports/`. Avoid root-level scratch scripts and duplicate documentation.
- Verify frozen split identity (`splits/ham10000_dev_cv_v1.csv`), unique `image_id`, zero train/validation `lesion_id` overlap, class ordering and per-fold output naming. Never reuse an occupied `RUN_NAME` or overwrite prior checkpoints/reports. Match baselines on image IDs, not merely numeric fold IDs. Separate fold-mean F1 from pooled OOF F1 and development evidence from independent validation.

## Privacy by construction

- Do not put credentials, tokens, API keys, private keys, emails, usernames, account IDs, machine-specific home/Temp paths or sensitive environment values into published code, Git artifacts, reports, manifests, terminal excerpts or final summaries. Never print a detected secret in a finding.
- Prefer repository-relative paths, stable artifact IDs and explicit allowlisted report fields. If exact private provenance must be retained, keep its original in an **existing ignored local verification area** and publish only a sanitized copy. Preserve numerical evidence and explain any intentionally changed hashes.
- Before publishing, inspect generated text/JSON/CSV, including untracked files to be selected. **Scan the exact staged Git blobs**, not just the working tree. Do not stage datasets, masks, raw images, checkpoints, image archives, environments, private verification bundles or credentials.
- Use the repository's lightweight gate after exact-path staging:

  `python -B scripts/prepublish_check.py`

  The gate checks staged content only, reports locations/types of findings without revealing values, and is heuristic: a PASS is **not proof of zero secrets**. Block on any finding and investigate safely.

## Report index and manifest publication

`reports/README.md` and `reports/MANIFEST.csv` are **generated** by `evaluation/build_reports_index.py`. Do not edit either file by hand. The generator indexes files from `git ls-files --cached -- reports/`, so new report artifacts that have not yet been staged will be absent from the index.

1. When the **set of tracked report artifacts changes**, first review and obtain approval for the exact new/removed report paths. Stage **only** those approved report paths; do not stage unrelated files or assume earlier approval covers the generated indexes.
2. Then run from the repository root:

   `python -B -m evaluation.build_reports_index`

   This regenerates exactly `reports/README.md` and `reports/MANIFEST.csv`. Inspect the artifact count, groupings, paths and Markdown links; ensure the index reflects the final intended staged report set.
3. Obtain approval for these two generated files if not already included in the approved staging scope; stage them by their **exact paths** and review their diff together with the report files. If the staged report set changes, regenerate and review the index again before committing.
4. Run the staged-blob privacy gate and inspect `git diff --cached --stat` and the complete staged patch. Include the two generated files in the same approved commit as the new report artifacts. Commit and push each require their own authorization.

**Manifest-size caveat:** the current generator records working-tree file sizes (`Path.stat().st_size`), not normalized Git blob sizes. On Windows, CRLF-to-LF conversion may therefore make `MANIFEST.csv` byte counts differ from staged blob sizes despite unchanged content. Document and check such differences; do not silently rewrite scientific evidence or change Git line-ending policy just to make sizes match. If this distinction becomes a reproducibility requirement, propose a separately reviewed generator change.

For documentation-only changes that do **not** change the tracked report set, do not regenerate the index without a concrete reason.

## Fast default workflow

1. Identify one concrete task and minimum affected files; use the current inspected source.
2. Make the approved smallest change; run targeted syntax/tests and one-fold preflight if relevant. Full historical audits, dataset hashes and five-fold reruns are for material scientific/provenance changes, **not every publish**.
3. Summarize changed paths, verification and open limits briefly. Obtain approval before Git staging/commits/pushes as applicable. Stage only explicitly approved exact paths, never `git add .` / `git add -A`.
4. Run `python -B scripts/prepublish_check.py` **after staging and before a commit**. Review `git diff --cached --stat` and the actual staged content; a failed gate must not be bypassed. Confirm committed content and remote fast-forward separately, only if explicitly authorized.

Do not silently change `.gitignore`, `.gitattributes`, existing experimental scripts, frozen splits, report indexes, historical evidence or Obsidian. No force-push, cleanup, archive, retraining or other phase without specific approval.
