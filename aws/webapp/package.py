"""Writes what the function needs into aws/webapp/build/: python aws/webapp/package.py

* function.zip: the code, to upload to Lambda
* pc_scraping.sqlite.gz: the current database, to upload once to webapp/ in the bucket
"""
import gzip
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def package(out=HERE / "build"):
    out.mkdir(parents=True, exist_ok=True)
    files = {"lambda_function.py": HERE / "lambda_function.py"}
    for pattern in ("pc_scraping/*.py", "web/*"):
        files |= {str(f.relative_to(ROOT).as_posix()): f for f in sorted(ROOT.glob(pattern))}
    with zipfile.ZipFile(out / "function.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, file in files.items():
            archive.write(file, name)
    (out / "pc_scraping.sqlite.gz").write_bytes(gzip.compress((ROOT / "data/pc_scraping.sqlite").read_bytes(), 9))
    return out


if __name__ == "__main__":
    for file in sorted(package().iterdir()):
        print(f"{file} ({file.stat().st_size / 1e6:.2f} MB)")
