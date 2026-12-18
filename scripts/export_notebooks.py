"""Export the LightGBM forecast notebooks to plain scripts for sbatch.

The notebooks are the source; the scripts are generated from them (same code, markdown
cells become comments), so re-run this after editing a notebook:

    python scripts/export_notebooks.py

Each script runs headless: figures go to figures/lgbm_<version>/ and tables to
outputs/forecast_lgbm_<version>/ (see the Env / Config cells).
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    "v3": "6-Forecast-LightGMB-v3.ipynb",
    "v4": "6-Forecast-LightGMB-v4.ipynb",
    "v5": "6-Forecast-LightGMB-v5.ipynb",
    "v6": "6-Forecast-LightGMB-v6.ipynb",
    "v7": "6-Forecast-LightGMB-v7.ipynb",
}


def export(version, nb_name):
    src = REPO / "notebooks" / nb_name
    dst = REPO / "scripts" / f"lgbm_forecast_{version}.py"
    cells = json.loads(src.read_text())["cells"]
    out = [
        "#!/usr/bin/env python3",
        f"# GENERATED from notebooks/{nb_name} by scripts/export_notebooks.py -- edit the notebook, then re-export.",
        f"# Run through SLURM: sbatch runs/sbatch_lgbm_{version}.sh",
        "",
    ]
    for cell in cells:
        text = "".join(cell["source"]).rstrip("\n")
        if not text:
            continue
        if cell["cell_type"] == "markdown":
            out += ["# %% [markdown]"] + [("# " + line).rstrip() for line in text.splitlines()]
        elif cell["cell_type"] == "code":
            out += ["# %%", text]
        out.append("")
    dst.write_text("\n".join(out))
    dst.chmod(0o755)
    print("wrote", dst.relative_to(REPO))


if __name__ == "__main__":
    for v in sys.argv[1:] or NOTEBOOKS:
        export(v, NOTEBOOKS[v])
