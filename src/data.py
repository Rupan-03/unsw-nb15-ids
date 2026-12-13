"""Loading and cleaning UNSW-NB15 (full CSV files and official training/testing files).

The full files have no header and use six different column names from the official files;
they are renamed so both file types share the same 41 input features.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

CLASSES = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance",
           "Analysis", "Backdoor", "Shellcode", "Worms"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

CAT_COLS = ["proto", "service", "state"]
# The 41 features shared by both file types, in official-file order ("rate" exists only in the
# official files and is left out so Track A and Track B use the same inputs).
FEATURES = ["dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes", "sttl", "dttl",
            "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit", "swin", "stcpb",
            "dtcpb", "dwin", "tcprtt", "synack", "ackdat", "smean", "dmean", "trans_depth",
            "response_body_len", "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
            "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd",
            "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports"]
NUM_COLS = [c for c in FEATURES if c not in CAT_COLS]
TTL_COLS = ["sttl", "dttl", "ct_state_ttl"]

FULL_RENAME = {"smeansz": "smean", "dmeansz": "dmean", "res_bdy_len": "response_body_len",
               "sintpkt": "sinpkt", "dintpkt": "dinpkt", "ct_src_ ltm": "ct_src_ltm"}


def load_config() -> dict:
    with open(ROOT / "config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    # every string in these sections is a repository-relative path
    for sec in ("paths", "evaluate"):
        for k, v in cfg.get(sec, {}).items():
            cfg[sec][k] = str((ROOT / v).resolve())
    # Optional fresh run folder (used by run_all.sh): every file this project writes
    # (data split, results, figures) goes under $IDS_RUN_DIR; the raw CSV inputs are unchanged.
    run = os.environ.get("IDS_RUN_DIR")
    if run:
        run = Path(run).resolve()
        moves = {Path(cfg["paths"]["data_dir"]): run / "data",
                 Path(cfg["paths"]["results_dir"]): run / "results",
                 Path(cfg["paths"]["figures_dir"]): run / "figures"}
        for sec in ("paths", "evaluate"):
            for k, v in cfg.get(sec, {}).items():
                for old, new in moves.items():
                    if Path(v) == old or old in Path(v).parents:
                        cfg[sec][k] = str(new / Path(v).relative_to(old))
    return cfg


def sha256(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def clean_attack_cat(s: pd.Series) -> pd.Series:
    """Map the 14 spellings in the full files to the 10 class names (blank = Normal)."""
    out = s.fillna("").astype(str).str.strip().replace({"": "Normal", "Backdoors": "Backdoor"})
    bad = set(out.unique()) - set(CLASSES)
    if bad:
        raise ValueError(f"unknown attack_cat values: {bad}")
    return out


def _to_numeric(df: pd.DataFrame, cols: list[str]) -> dict:
    """Convert columns to float64; blanks/strings become NaN and then 0. Returns NaN counts."""
    nan_counts = {}
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce")
        n = int(v.isna().sum())
        if n:
            nan_counts[c] = n
        df[c] = v.fillna(0.0).astype("float64")
    return nan_counts


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    for c in CAT_COLS:
        df[c] = df[c].astype(str).str.strip().str.lower()
    df["y"] = df["attack_cat"].map(CLASS_TO_ID).astype("int8")
    return df


def load_full(csv_dir: str) -> tuple[pd.DataFrame, dict]:
    """All four full CSV files with session labels (UTC month of stime)."""
    names = (pd.read_csv(os.path.join(csv_dir, "NUSW-NB15_features.csv"), encoding="latin-1")["Name"]
             .str.strip().str.lower().tolist())
    frames = []
    for i in range(1, 5):
        d = pd.read_csv(os.path.join(csv_dir, f"UNSW-NB15_{i}.csv"), header=None, names=names,
                        low_memory=False, encoding="latin-1")
        d["file"] = i
        frames.append(d)
    df = pd.concat(frames, ignore_index=True).rename(columns=FULL_RENAME)
    info = {"n_records": len(df)}
    df["attack_cat"] = clean_attack_cat(df["attack_cat"])
    info["nan_filled"] = _to_numeric(df, NUM_COLS + ["label", "stime"])
    df["label"] = df["label"].astype("int8")
    t = pd.to_datetime(df["stime"], unit="s", utc=True)
    df["session"] = np.where(t < pd.Timestamp("2015-02-01", tz="UTC"), 1, 2).astype("int8")
    df = _finish(df)
    info["label_mismatch"] = int(((df.label == 0) != (df.attack_cat == "Normal")).sum())
    return df[FEATURES + ["attack_cat", "y", "label", "session", "stime"]], info


def load_official(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    _to_numeric(df, NUM_COLS)
    df = _finish(df)
    return df[FEATURES + ["attack_cat", "y", "label"]]


def row_keys(X: pd.DataFrame) -> np.ndarray:
    """64-bit hash of a row's feature values: identical rows get identical keys."""
    return pd.util.hash_pandas_object(X[FEATURES], index=False).to_numpy()
