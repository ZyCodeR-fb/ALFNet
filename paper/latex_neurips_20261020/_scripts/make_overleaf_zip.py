"""Package the Overleaf upload archive for the ALFNet LaTeX project.

Run from the repository root:

    python paper/latex_neurips_20261020/_scripts/make_overleaf_zip.py

Only the files needed to compile are included. The working documents (README,
change notes for the author, provenance JSON, drafts, notes, scripts and the original
template) stay in the repository and are not uploaded to Overleaf.
"""
import hashlib
import os
from pathlib import Path
import re
import tempfile
import zipfile

ROOT = os.getcwd()
BASE = os.path.join(ROOT, "paper", "latex_neurips_20261020")
TARGET = os.path.join(ROOT, "paper", "latex_neurips_20261020_overleaf.zip")
FILES = ["main.tex", "neurips_2026.sty", "references.bib"]
TEX_DIRS = ("sections", "tables")
TEX_REFERENCE = re.compile(
    r"\\(includegraphics\*?|input|include)\s*(?:\[[^\]]*\]\s*)?\{([^{}]+)\}"
)


def referenced_figures(base):
    """Follow the manuscript's literal TeX inputs and collect its figure PDFs."""
    base = Path(base).resolve()
    seen = set()
    pending = [base / "main.tex"]
    figures = set()
    while pending:
        source = pending.pop()
        if source in seen:
            continue
        seen.add(source)
        # Retain escaped percent signs in the body of the manuscript.
        body = re.sub(r"(?<!\\)%[^\n]*", "", source.read_text(encoding="utf-8"))
        for command, filename in TEX_REFERENCE.findall(body):
            asset = (base / filename.strip()).resolve()
            if not asset.is_relative_to(base):
                raise ValueError(f"{source.name} references a file outside the project: {filename}")
            if command in ("input", "include"):
                pending.append(asset if asset.suffix else asset.with_suffix(".tex"))
                continue
            if not asset.suffix:
                asset = asset.with_suffix(".pdf")
            if asset.suffix != ".pdf" or not asset.is_relative_to(base / "figures"):
                raise ValueError(f"{source.name}: use a final PDF from figures/ for {filename}")
            if not asset.is_file():
                raise FileNotFoundError(f"{source.name} references missing figure: {filename}")
            figures.add(asset.relative_to(base).as_posix())
    return sorted(figures)


def main():
    members = list(FILES)
    for d in TEX_DIRS:
        for name in sorted(os.listdir(os.path.join(BASE, d))):
            if name.endswith(".tex"):
                members.append(f"{d}/{name}")
    members.extend(referenced_figures(BASE))
    with tempfile.TemporaryDirectory(dir=os.path.dirname(TARGET)) as tmp:
        archive = os.path.join(tmp, os.path.basename(TARGET))
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for rel in members:
                z.write(os.path.join(BASE, *rel.split("/")), arcname=rel)
        os.replace(archive, TARGET)
    with open(TARGET, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    print(f"{os.path.relpath(TARGET, ROOT)}: {len(members)} files, "
          f"{os.path.getsize(TARGET)} bytes, sha256 {digest}")
    for rel in members:
        print("  ", rel)


if __name__ == "__main__":
    main()
