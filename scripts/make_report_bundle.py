"""Build the Overleaf bundle: report.tex with the commit hash, the code appendix, and the figures.

Usage: python scripts/make_report_bundle.py   (run from the repository root after the final commit)
Writes ../report/code_appendix.tex, copies figures/*.png to ../report/figures/ and creates
../report/Final_exam_Overleaf.zip. Refuses to run with uncommitted source changes, so the appendix
always matches the commit hash printed in the report.
"""
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT.parent / "report"
FILES = ["config.yaml", "src/data.py", "src/split_tracks.py", "src/prepare_dev.py", "src/dedup.py",
         "src/preprocess.py", "src/features.py", "src/models.py", "src/experiment.py", "src/tune.py",
         "src/recheck.py", "src/select_config.py", "src/evaluate_final.py", "src/stats.py", "src/analyze.py",
         "scripts/trackb_yin_repro.py", "scripts/plot_tuning.py", "tests/test_pipeline.py"]


def main():
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "tests", "config.yaml"],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"uncommitted source changes, commit first:\n{dirty}")
    h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    parts = []
    for f in FILES:
        name = f.replace("_", r"\_")
        parts.append(f"\\subsection*{{\\texttt{{{name}}}}}\n\\addcontentsline{{toc}}{{subsection}}{{{name}}}\n"
                     f"\\lstinputlisting{{code/{f}}}\n")
    (REPORT / "code_appendix.tex").write_text("\n".join(parts))
    for f in FILES:
        dst = REPORT / "code" / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, dst)
    (REPORT / "figures").mkdir(exist_ok=True)
    for png in (ROOT / "figures").glob("*.png"):
        shutil.copy(png, REPORT / "figures" / png.name)
    tex = (REPORT / "report.tex").read_text().replace(r"\newcommand{\commit}{\texttt{COMMIT}}",
                                                       rf"\newcommand{{\commit}}{{\texttt{{{h[:10]}}}}}")
    (REPORT / "report_final.tex").write_text(tex)
    z = REPORT / "Final_exam_Overleaf.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(REPORT / "report_final.tex", "main.tex")
        zf.write(REPORT / "code_appendix.tex", "code_appendix.tex")
        for p in (REPORT / "figures").glob("*.png"):
            zf.write(p, f"figures/{p.name}")
        for f in FILES:
            zf.write(REPORT / "code" / f, f"code/{f}")
    print(f"commit {h}\nwrote {z}")


if __name__ == "__main__":
    main()
