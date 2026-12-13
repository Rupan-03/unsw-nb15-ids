# AI-use log (final exam)

Tool: Claude (Anthropic) in Claude Code. Format: date/time, request, output, accepted or rejected, how it was checked.
"Student" = Thangarupan Suseendran Saravanan.

## Interactions

| Time (13 Dec) | Request | Output | Decision / check |
|---|---|---|---|
| 17:57 | Student: read the assignment and colloquium, propose the final-exam idea | PLAN.md: carry out the colloquium plan (S1, S2, S3, ablations, Track A/B) | Accepted by the student |
| ~18:05 | Student: deadline and compute (Colab Pro) | Proposed a reduced budget; then local development + Colab T4 for training | Student chose Colab T4 via the `colab` CLI and supplied two handover guides (Colab management, planning) |
| ~18:20 | Student: deadline is Friday | Rule proposed: February hold-out opened only once, after all settings are frozen | Accepted |
| 18:30 | Build data pipeline | `src/data.py`, `src/split_tracks.py` | Executed: counts 1,087,203 / 1,452,844 equal the colloquium audit; input SHA-256 equal Appendix A |
| 18:45 | Build dedup, preprocessing, features, models, tests | `src/*.py`, `tests/test_pipeline.py` | 12 tests pass (loss identity difference < 1e-10, equal-batch average = full objective, repeatability) |

## Student interventions

- Chose Colab T4 and provided `HANDOVER_colab.pdf` and `HANDOVER_planning.pdf`.
- Moved the handover PDFs into the project folder (the agent could not read ~/Downloads).

## AI errors, unsupported assumptions or misleading suggestions detected

| # | AI output | How it was detected | Correction |
|---|-----------|---------------------|------------|
| 1 | Colloquium Algorithm 1 (AI-assisted): when the best removal does not improve the score, only `wait` is increased and the loop repeats | Found while implementing: F is unchanged, so the next round recomputes exactly the same scores; the loop would stop after 5 identical rounds | Standard RFE with patience (CHANGES.md #4) |
| 2 | Agent claimed the T4/L4 GPU would barely help and that Colab work required the student to copy cells by hand | The student pointed out the `colab` CLI; `colab --help` showed `exec`, `upload`, `download` | Plan changed to drive Colab from the CLI |
| 3 | Plan assumed `pip install xgboost` is enough on macOS | Import failed: `libomp.dylib` missing | `brew install libomp`; XGBoost 3.4.1 then loads |
