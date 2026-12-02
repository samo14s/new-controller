"""Build ozsoy2026_simulator.zip: this folder's README files, requirements,
self-check and examples, with byte-identical copies of the six simulator
modules of ../src, and a MANIFEST.txt of SHA-256 hashes.

    python make_zip.py

The archive is deterministic (fixed order, timestamps and permissions), so it
changes only when one of its files does.
"""
import hashlib
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "src"))
NAME = "ozsoy2026_simulator"
OUT = os.path.join(HERE, NAME + ".zip")
MODULES = ["tdsim.c", "tdsim.py", "params.py", "structure.py", "zoa.py", "tdboundary.py"]
OWN = ["README.md", "README_ar.md", "requirements.txt", "check_simulator.py",
       "examples/ex1_two_outcomes.py", "examples/ex2_entries.py", "examples/ex3_critical_kick.py"]
STAMP = (2026, 1, 1, 0, 0, 0)


def main():
    files = [(m, os.path.join(SRC, m)) for m in MODULES] + [(f, os.path.join(HERE, f)) for f in OWN]
    data = {arc: open(path, "rb").read() for arc, path in files}
    sha_c = hashlib.sha256(data["tdsim.c"]).hexdigest()
    lines = [f"{NAME}: SHA-256 of every file",
             f"tdsim.c build identifier (first 12 digits, recorded with the maps and basins of Section 4 of the article): {sha_c[:12]}",
             f"The six simulator modules are copies of src/ of the article's repository.", ""]
    lines += [f"{hashlib.sha256(data[arc]).hexdigest()}  {arc}" for arc in sorted(data)]
    data["MANIFEST.txt"] = ("\n".join(lines) + "\n").encode()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for arc in sorted(data):
            info = zipfile.ZipInfo(f"{NAME}/{arc}", date_time=STAMP)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data[arc])
    print(f"{OUT}: {len(data)} files, tdsim.c {sha_c[:12]}")


if __name__ == "__main__":
    main()
