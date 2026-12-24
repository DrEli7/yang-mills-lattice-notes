"""Build the English articles using pdfLaTeX with shell escape disabled."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
NOTES = ROOT / "notes"
NAMES = sorted(p.stem for p in NOTES.glob("*.tex"))
PROBLEMS = re.compile(
    r"Overfull \\[hv]box|Missing character:|^! |LaTeX Font Warning:|"
    r"LaTeX Warning: (?:There were undefined|There were multiply-defined|"
    r".*undefined on input|Label\(s\) may have changed)|"
    r"Package hyperref Warning: Token not allowed|Rerun to get outlines right",
    re.M,
)


def compile_paper(name, out):
    env = os.environ.copy()
    env.update(SOURCE_DATE_EPOCH="1798070400", FORCE_SOURCE_DATE="1")
    with tempfile.TemporaryDirectory(prefix="ym-notes-") as tmp:
        cmd = [
            "pdflatex", "-no-shell-escape", "-halt-on-error", "-file-line-error",
            "-interaction=nonstopmode", "-output-directory=" + tmp, name + ".tex",
        ]
        for attempt in range(1, 5):
            run = subprocess.run(
                cmd, cwd=NOTES, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            if run.returncode:
                print(run.stdout.decode(errors="replace")[-5000:])
                raise SystemExit(f"{name}: pdfLaTeX failed on pass {attempt}")
            log = (Path(tmp) / (name + ".log")).read_text(encoding="utf-8", errors="replace")
            diagnostics = [ln for ln in log.splitlines() if PROBLEMS.search(ln)]
            if attempt >= 2 and not diagnostics:
                break
        if diagnostics:
            raise SystemExit(name + ": unresolved diagnostics\n" + "\n".join(diagnostics))
        pdf = Path(tmp) / (name + ".pdf")
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        out.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(pdf, out / pdf.name)
        print(f"{pdf.name}   {digest}   ({attempt} passes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("papers", nargs="*", help="Defaults to all papers: " + ", ".join(NAMES))
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    todo = args.papers or NAMES
    for name in todo:
        if name not in NAMES:
            parser.error("Unknown paper " + name)
    for name in todo:
        compile_paper(name, args.out.resolve())


if __name__ == "__main__":
    main()
