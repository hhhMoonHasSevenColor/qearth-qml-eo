"""Apply v6 patch by reading cell{3,6,8,10,13}.py and replacing notebook cells.
Usage:
  cd <kaggle_notebooks dir containing kaggle_qska_sen12flood.ipynb>
  python <path-to>/apply_patch.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
NB = "kaggle_qska_sen12flood.ipynb"
BACKUP = "kaggle_qska_sen12flood.v5_backup.ipynb"
OUT = "kaggle_qska_sen12flood.v6.ipynb"

if not os.path.exists(NB):
    print(f"ERROR: {NB} not in cwd ({os.getcwd()})"); sys.exit(1)

nb = json.load(open(NB, encoding="utf-8"))
if not os.path.exists(BACKUP):
    json.dump(nb, open(BACKUP, "w", encoding="utf-8"), indent=1)
    print(f"[backup] wrote {BACKUP}")

PATCHES = {3: "cell3.py", 6: "cell6.py", 8: "cell8.py", 10: "cell10.py", 13: "cell13.py"}
for idx, fn in PATCHES.items():
    src = open(os.path.join(HERE, fn), encoding="utf-8").read()
    if idx >= len(nb["cells"]):
        print(f"  WARNING: cell {idx} out of range"); continue
    cell = nb["cells"][idx]
    old = "".join(cell.get("source", []))
    print(f"  patch cell[{idx}]  ({len(old):>5} -> {len(src):>5} chars)  from {fn}")
    cell["cell_type"] = "code"
    cell["source"] = src.splitlines(keepends=True)
    cell["outputs"] = []
    cell["execution_count"] = None
    if "metadata" not in cell: cell["metadata"] = {}

# Insert top marker
marker = {
    "cell_type": "markdown",
    "metadata": {},
    "source": ["# v6 PATCH APPLIED\n",
               "\n",
               "Real SEN12-FLOOD loader (S1list/S2list FLOODING field) + matched-param fairness fixes.\n",
               "Patched cells: 3 (env+probe, no-SystemExit), 6 (real loader), 8 (per-fold normalize), 10 (6 model variants), 13 (training loop with val-best-epoch).\n"]
}
nb["cells"].insert(0, marker)

json.dump(nb, open(OUT, "w", encoding="utf-8"), indent=1)
print(f"[done] wrote {OUT}")
print(f"\nNext: ensure your kernel-metadata.json sets 'code_file' to {OUT},")
print(f"      then: kaggle kernels push -p <kernel_dir>")
