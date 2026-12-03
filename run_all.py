"""Reproduce the analyses and numerical figure panels from the paper."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ["data/prepare_data.py", "data/publish_data_indexes.py"]
ML = [
    "analysis/experiments.py",
    "analysis/external_study_calibration.py",
    "analysis/gate_sensitivity.py",
    "analysis/interval_sensitivity.py",
    "analysis/mechanism_sensitivity.py",
]
FIGURES = [
    "figures/plot_manuscript.py",
    "figures/plot_calibration_composition.py",
    "figures/plot_aggregate_case.py",
    "figures/Fig08_fem_mesh_details/plot.py",
    "figures/Fig09_explainability/plot.py",
]

def run_scripts(scripts):
    for script in scripts:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / script)], cwd=ROOT, check=True)

def run_abaqus(command):
    fem = ROOT / "fem"
    executable = shutil.which(command) or str(Path(command).resolve(strict=True))
    subprocess.run(
        [executable, "job=slag_elastic_checked", "input=inp/slag_elastic.inp",
         "cpus=1", "interactive"], cwd=fem, check=True, input="y\n", text=True,
    )
    run_scripts(["fem/read_abaqus_reactions.py"])
    subprocess.run(
        [executable, "python", "export_abaqus_s22.py", "slag_elastic_checked.odb", "results"],
        cwd=fem, check=True,
    )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "data", "ml", "fem", "figures"), default="all")
    parser.add_argument("--abaqus", help="Optional licensed Abaqus executable or batch file")
    args = parser.parse_args()
    if args.abaqus and args.stage not in {"all", "fem"}:
        parser.error("--abaqus can only be used with --stage all or --stage fem")
    if args.stage in {"all", "data"}:
        run_scripts(DATA)
    if args.stage in {"all", "ml"}:
        run_scripts(ML)
    if args.stage in {"all", "fem"}:
        run_scripts(["fem/solve_elastic.py"])
        if args.abaqus:
            run_abaqus(args.abaqus)
    if args.stage in {"all", "figures"}:
        run_scripts(FIGURES)

if __name__ == "__main__":
    main()
