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

```
python -u src/split_tracks.py
python -u src/prepare_dev.py
python -u src/tune.py --out results --trials 30 --method S1   # also S2, S3
python -u src/recheck.py --method S1                          # also S2, S3
python -u src/select_config.py
python -u src/evaluate_final.py --random-cv-check
python -u src/analyze.py
python -m pytest -q tests
```
