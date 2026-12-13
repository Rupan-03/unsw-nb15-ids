# Reliable intrusion detection with UNSW-NB15

Final examination code for Intelligent Systems (VILNIUS TECH, 2026–2027), Thangarupan Suseendran Saravanan, group DISfmu-26.

Three solutions are compared on the same hold-out (February 2015 recording session, opened once):

- **S1** – XGBoost feature ranking + one-layer ANN (Kasongo & Sun 2020)
- **S2** – IGRF-RFE + MLP 2×128 (Yin et al. 2023)
- **S3** – S2 + merged duplicate rows with soft labels (I1) + class-weighted focal loss (I2)

Main result (macro-F1, mean ± sd over 10 seeds): S3 0.475 ± 0.014, S2 0.448 ± 0.027, S1 0.459 ± 0.012.

## Layout

| Path | Contents |
|---|---|
| `src/` | pipeline: split, feature selection, models, tuning, final evaluation, statistics |
| `scripts/` | Track B reproduction of Yin et al., tuning figure, report bundle |
| `tests/` | 16 pytest checks (leakage, split, loss, statistics, repeatability) |
| `results/` | tuning trials, frozen settings, final runs, analysis tables, hold-out access log |
| `figures/` | figures used in the report |
| `CHANGES.md` | changes from the colloquium plan |
| `AI_LOG.md` | AI-use log, including detected AI errors |

## Reproduce

Python 3.14. Install the exact versions with `pip install -r requirements.lock`
(`requirements.txt` is an older notebook environment and is not used). On macOS, XGBoost also needs `brew install libomp`.

The dataset is not included (licence and size). Download the *CSV Files* folder from
<https://research.unsw.edu.au/projects/unsw-nb15-dataset> to the folder set as `csv_dir` in `config.yaml` (default `../../2_Dataset/CSV Files`); the SHA-256 fingerprints are in `config.yaml` too.

One command reproduces the main comparison:

```
bash run_all.sh            # full run: tests, split, features, tuning, re-check, freeze, February, analysis (4-5 h)
bash run_all.sh --quick    # reuse the committed frozen settings (about 1 h)
```

Everything is written to a new folder `runs/<date-time>/`; the committed `results/` are never changed.
Set `PYTHON=/path/to/python` if `python` is not the environment with `requirements.lock`.
Results are bit-identical only with the same number of CPU threads (the final runs used 3); with a different
count, scores can differ in the third decimal. Track B (exploratory): `python -u scripts/trackb_yin_repro.py`.
