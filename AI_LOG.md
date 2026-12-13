# AI-use log (final exam)

**Tool:** Claude (Anthropic), used as a coding agent in Claude Code, 13–14 December 2026.
**Student:** Thangarupan Suseendran Saravanan.
**Roles:** the AI wrote code, ran experiments on the student's Mac and drafted text. The student asked the
questions, set the working rules and took every decision that changed the design, the budget or the
evaluation. Student questions are quoted word for word from the session history (times are Vilnius time).
Every number below comes from a result file or an executed check.

---

## 1. Questions from the student and what they changed

### 1.1 Understanding the task before any code was written

| Time | Student's question | What was checked or answered | Impact on the work |
|---|---|---|---|
| 13 Dec 2:39 PM | "before starting it explain me what the work is about what is track A and B what are you going to do now ?" | Track A = January development → February hold-out (decides the hypotheses); Track B = Yin et al.'s own 6-class protocol on the official files (comparison only) | The two-track design was confirmed before implementation |
| 2:40 PM | "ok how the Track A differs from the authors implementation?" | Table of differences: data files, test data, 10 vs 6 classes, 41 vs 42 features, RFE scorer, duplicate handling | These differences are stated in the report (Sections 4 and 12) instead of being hidden |
| 3:07 PM / 3:09 PM | "what is the diff work your are going to perform diff from author, what i am propossing." / "what is the diff i am proposing and how it makes a diff" | I1 (merged rows with soft labels) and I2 (class-weighted focal loss) explained with a worked 70 % / 30 % duplicate example, including their risks (more false alarms) | The student fixed what S3 must change relative to S2 and nothing else |
| 3:09 PM | "what is my hypothesis" | H1 (≥ 0.02 macro-F1, FAR ≤ +1 pp), H2 (seen/unseen rows), H3 (TTL) restated from the colloquium | Hypotheses and decision rule kept unchanged; later decided exactly by this rule |
| 3:12 PM | "so before that check did you have access for all the things you needed?" | Read-only check: data folder writable, Colab CLI working, GitHub readable, no LaTeX installed | Missing pieces (LaTeX, GitHub push) were known in advance |
| 3:17 PM | "is this thinks are mentioned in the colloquium?" | Each planned step traced to a colloquium section; three details found that go beyond it (Normal doubling in Track B, half of the test file for validation, one hidden layer in S1) | Those three are marked as approximations, and practical changes are listed as plan changes (`CHANGES.md`) |

### 1.2 Compute: where to run

| Time | Student's question or instruction | What was checked or answered | Impact |
|---|---|---|---|
| 2:57 PM | "first try to set a L4 session on the colab and try to run a sample on it and test that is working or not uplaoding jan data everytime wil consume too much" | A small GPU check ran on Colab first; the agent advised keeping `january.parquet` on Google Drive once instead of uploading it for every session, and the student put the data folder on Drive (3:01 PM, "Yes, it's uploaded") | No repeated uploads; Colab tested on a sample before any real work |
| 5:59 PM / 6:07 PM | "why mac better than colab" / "why step 1 and 2 in mac is better not in colab?" | Most steps are CPU work (loading, merging, random forest, XGBoost, bootstrap); the network is small; Colab adds upload and disconnect risks | The agent committed to timing one training run before deciding |
| 6:01 PM | "can we use T4 model of colab pro. as we can connect it to colab CLI." | The `colab` CLI can create sessions, upload and run code from the terminal, which removed the agent's main objection | The agent's earlier claim was corrected (AI error 2) |
| 6:21 PM | "which is better do which suits best" | One epoch on 870,000 rows took 1.5 s on the Mac CPU | All runs done on the Mac: no GPU cost, one code version, one commit hash (plan change 9) |

### 1.3 The runs: progress, budget and the files on disk

| Time | Student's question | What was checked or answered | Impact |
|---|---|---|---|
| 6:36 PM | "how many trails done so far" | S1 7/30, S2 1/30, S3 4/30; S2 needs about 10 min per trial with batch 512; estimate corrected to 9:30–10:00 PM | The agent offered to cut to 20 trials per method |
| 6:37 PM | "Run all 30" | – | Full budget of 30 trials per method kept, as planned in the colloquium. All 90 trials finished, 0 failed |
| 7:12 PM | "i think s2 is at 30?" | S2 had 20 of 30 trials done; "30" in the process list was the planned number (`--trials 30`) | Waited for real completion before freezing |
| 7:13 PM | "but on the results/ tuning file it looks different" | The student had opened `results/tuning/`. `S2_29.json` existed early because the second worker counts down from trial 29; files `S2_17`–`S2_25` were still missing (21/30 done) | Completion was checked by "no gaps from S2_00 to S2_29", not by the last file name |

### 1.4 Output values: why is our accuracy lower than the paper's?

| Time | Student's question | What was checked or answered | Impact |
|---|---|---|---|
| 6:49 PM | "what is the progress now ? on the one which is running. next why the accuracy fails to low." | Confusion matrix of the Track B reproduction (78.6 % vs the paper's 84.24 %): 43 % of errors are Normal predicted as Fuzzers, 21 % are DoS predicted as Exploits. The Normal shift between the official files (ROC-AUC 0.92) costs about 9 accuracy points; 79.5 % of DoS training rows share features with another class | Gap explained by the data, not by a bug; this analysis is Section 12 of the report. The rerun also showed seed 0 gave 79.38 % then 79.57 % with a different thread count (AI error 8), so the final runs fix the thread count |
| 7:00 PM | "what is the paper accuracy means and what accuracy we get. is it the exact replication of author?" | Item-by-item table: split sizes and network match; validation/test rows, extra Normal copies, selected features and early-stopping target cannot be copied from the paper | Report calls Track B "a reproduction with four documented approximations"; the 10-class results are never compared with 84.24 % |
| 7:02 PM | "i don't get it properlly explain it with simpler terms" | Same explanation in plain words | Led to the later request to write the report in simpler words |

### 1.5 Differences and impact: is the improvement fair, and can it be improved?

| Time | Student's question | What was checked or answered | Impact |
|---|---|---|---|
| 7:05 PM | "so we are checking is S3 beats and gives better results S1 and S2?" | Yes for S2 (H1 is S3 vs S2 under identical features, network, budget and seeds); S1 is an extra reference | Main comparison kept to S3 vs S2, so the test isolates the improvement |
| 7:07 PM | "so S1 is the older one and S2 is the one the authour did and improved it." / "what fixes i am doing" | S1 = Kasongo & Sun 2020, S2 = Yin et al. 2023 rebuilt, S3 = S2 + I1 + I2 | – |
| 7:09 PM | "so is then anything to improve?" | Proposals: re-check the best 3 settings per method with 2 more seeds; check whether winners sit at the edge of the search space; do **not** correct for February's higher attack share (that would use test knowledge) | Led directly to the re-check (plan change 10) and the "edges of the search space" paragraph in Section 5 |
| 7:10 PM | "so it is to rerun the tuning again?" | No: only the top 3 × 2 seeds = 18 extra trainings (about 30–40 min); the 90 trials are kept | – |
| 7:28 PM | "Yes, re-check" | Re-check run: S2's single-run best (0.508) averaged only 0.486 ± 0.025 over 3 seeds and was replaced by a steadier setting (0.494 ± 0.002); S1 and S3 unchanged | **Changed S2's frozen setting** before February was opened, so S2 was not judged on a lucky run |
| 7:49 PM | "Yes, start it" | Settings frozen and committed at 7:37 PM (`2b6ebe2`); February opened once, 87 runs, 7:49–8:24 PM | Result: S3 0.475 ± 0.014 vs S2 0.448 ± 0.027; gain 0.027, CI [0.020, 0.035], p = 0.020, FAR +0.87 pp → H1 supported, narrowly. On/off tests: the gain comes from I2; I1 alone lowered macro-F1 by 0.007 |

### 1.6 The report and the repository

| Time | Student's question or instruction | What was checked or done | Impact |
|---|---|---|---|
| 8:46 PM | "you know the colloquium format right if not check it make a report. note: try to use easier and simpler words but don't compromise technical words." | Report rebuilt in the colloquium structure; weakness → result table (W1–W4) added | Report follows the colloquium section order |
| 8:58 PM | "do complie it and show it to me inside the claude like chat do" | LaTeX (Tectonic) installed and the PDF compiled; every page inspected; 6 lines running past the margin fixed | – |
| 9:56 PM | "remove the "unchanged from the colloquium" thing no need for commit info and the git repo link should not be presented in the first page." | Title page cleaned; commit hash kept only where the assignment requires it (appendix) or where it is evidence (freeze commit) | – |
| 14 Dec 12:25 AM | "did you pushed the solutions to the git hub?" | No remote and no GitHub sign-in on the Mac | Student signed in; code pushed |
| 12:33 AM / 12:34 AM | "what are the things the assignment wanted to do." / "specially this part "Report and repository content"" | Requirement-by-requirement check against the report | Found two gaps: no single reproduce command, and the repository was private. Led to `run_all.sh` |
| 1:09 AM | "who are the 2 in my commit ? NOreply and claude" | Commit authors checked on GitHub: the agent's placeholder email credited 11 commits to an unrelated account `noreply` | Detected AI error 9; author rewritten to the student's GitHub address (dates and contents unchanged) |
| 1:15 AM | Asked for this log to show the student's own questions | Log rebuilt from the session history | This file |

---

## 2. Rules and decisions set by the student

- **Working rules** (from the student's handover documents): give a plan with time and cost before runs; ask
  before any run longer than 30 minutes; every number must come from a result file; stop and ask after two
  failures; report what was not run as not run; keep earlier work as a backup.
- **"Run all 30"**: kept the colloquium's full tuning budget instead of the agent's suggested 20 trials.
- **"Yes, re-check"**: added the top-3, 3-seed re-check before freezing (plan change 10).
- **"Yes, start it"**: approved the single February run only after the settings were committed.
- **"Yes, rewrite (A)"**: chose to fix the commit author so the work is credited to the student's account.
- **"tell the timing in 12 hours"**: all times reported in 12-hour format.

## 3. Main requests to the AI

1. Build the pipeline from the colloquium plan (data split, merging, preprocessing, IGRF-RFE, XGBoost ranking,
   MLP/ANN, focal loss, tuning, final evaluation, statistics, figures) with tests.
2. Measure the run time and choose between Colab and the Mac.
3. Run the tuning, the re-check and the one-time February evaluation.
4. Reproduce Yin et al.'s 6-class protocol (Track B) and explain the gap to the paper.
5. Write the report in the colloquium format, compile it and push the code to GitHub.

## 4. AI proposals accepted and rejected

| Proposal | Decision | Reason |
|---|---|---|
| Two-track design (Track A decides, Track B compares) | Accepted | From the colloquium plan |
| Dry run of the whole evaluation on January data before opening February | Accepted | Found 2 bugs before February was opened |
| Final run split over 3 processes, 3 CPU threads each | Accepted | Finished in 35 minutes; thread count recorded |
| Re-check of the best 3 settings with seeds 1–2 | Accepted by the student | Changed S2's setting |
| Cut the tuning budget to 20 trials per method | **Rejected** by the student | Keep the colloquium budget |
| Use the Colab GPU for training | **Rejected** after measurement | 1.5 s per epoch on the Mac CPU |
| Add Normal copies to Track B until accuracy matches 84.24 % | **Rejected** | Would tune on the paper's test data |
| Adjust the models for February's higher attack share | **Rejected** | Would use knowledge of the test data |

## 5. AI errors, unsupported assumptions and misleading suggestions detected

| # | AI output | Detected by | How it was checked | Correction |
|---|---|---|---|---|
| 1 | Colloquium Algorithm 1 (AI-assisted): when no removal helps, only `wait` increases, so the loop repeats the same computation | Implementation | The feature set never changes, so 5 identical rounds | Standard RFE with patience (plan change 4) |
| 2 | Agent claimed a Colab GPU would barely help and that Colab needed manual cell copying | **Student** ("can we use T4 … as we can connect it to colab CLI") | `colab --help` showed `exec`, `upload`, `download` | Claim withdrawn; decision then made by measurement |
| 3 | Plan assumed `pip install xgboost` is enough on macOS | Executed import | `libomp.dylib` missing | `brew install libomp` |
| 4 | Track B script (first version) removed training duplicates before training; Yin et al. remove them only before feature ranking | Result vs paper | 77.4 % vs 84.24 %; the paper's 68:16:16 split matches the data sizes only without de-duplication | Fixed and re-run (78.6 %); first result kept as `results/trackb_yin_repro_v1_dedup_training.json` |
| 5 | `analyze.py` named the hold-out result file | Leak test | `test_holdout_path_only_in_allowed_files` failed | File renamed `eval_meta.npz` |
| 6 | Tuning estimated to end about 7:30 PM | **Student** ("how many trails done so far") | Measured trial times: S2 about 10 min per trial | Estimate corrected to 9:30–10:00 PM; the student kept 30 trials |
| 7 | Drafted report text: seen February rows "mostly Normal"; missed reset flows "occur as Normal" in the same data | Checking result files | 33.5 % of seen rows are Normal; the reset pattern could be checked only in January (110 rows, all Normal) | Both sentences rewritten |
| 8 | "The same seed always gives identical results" | **Student's question** "why the accuracy fails to low" (rerun) | Track B seed 0: 79.38 % with 1 thread, 79.57 % with 2 | Thread count fixed (`--threads 3`) and recorded |
| 9 | Commit author email `noreply@users.noreply.github.com` assumed to be a neutral placeholder | **Student** ("who are the 2 in my commit ?") | GitHub credited 11 commits to an unrelated account `noreply` | Email rewritten to `146194506+Rupan-03@users.noreply.github.com`; dates and file contents unchanged (same file-tree hash); freeze commit `270b521` → `2b6ebe2`; old history kept in `backup_git_before_author_fix.bundle` |
| 10 | Agent ran Colab jobs from the command-line tool without keeping the machine busy | Colab itself | The machine was taken back after about 20 minutes as idle; the work on it and about 2 compute units were lost | Jobs keep the machine busy and copy results back every 5 minutes; later all runs were moved to the Mac |

## 6. Timeline of executed work

| Time | Work | Check |
|---|---|---|
| 13 Dec 6:30 PM | Data pipeline (`src/data.py`, `src/split_tracks.py`) | Row counts 1,087,203 / 1,452,844 equal the colloquium audit; input SHA-256 match |
| 6:45 PM | Merging, preprocessing, features, models, tests | Tests pass (loss identity < 1e-10, equal-batch average, repeatability) |
| 6:20–7:26 PM | Tuning: 30 trials × S1/S2/S3 (first trial file 6:23 PM, last 7:26 PM) | 90 trials, 0 failed |
| 7:29–7:37 PM | Re-check of the best 3 settings per method with seeds 1–2 | 18 runs; S2's frozen setting changed |
| 7:37 PM | Settings frozen and committed (`2b6ebe2`) | Committed before the hold-out was opened |
| 7:49–8:24 PM | February opened once; 87 runs | `holdout_access.log`: 3 openings, all at 7:49 PM, SHA-256 matches |
| 8:30 PM | Analysis and report | Every number copied from a result file |
| 14 Dec 12:31 AM | Code pushed to GitHub | Commit hashes checked on GitHub |
| 12:41 AM | `run_all.sh` (one-command reproduction into a separate folder) | January, February and split files rebuilt identical (SHA-256); 16 tests pass |
| 1:10 AM | Commit author fixed and force-pushed | Every commit on GitHub credited to Rupan-03 |
