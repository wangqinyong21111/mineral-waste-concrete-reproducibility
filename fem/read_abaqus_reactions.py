"""Extract printed top-node reactions from the completed Abaqus solver output."""
import csv
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
dat = HERE / "slag_elastic_checked.dat"
log = dat.read_text(encoding="ascii", errors="ignore")
if "THE ANALYSIS HAS BEEN COMPLETED" not in log:
    raise RuntimeError("Incomplete Abaqus analysis")
lines = log.split("NODE FOOT-", 1)[1].split("TOTAL", 1)[0].splitlines()
number = r"[+-]?\d*\.\d+(?:[Ee][+-]?\d+)?"
values = [float(m.group(2)) for line in lines
          if (m := re.match(rf"\s*\d+\s+({number})\s+({number})\s*$", line))]
if len(values) != 101:
    raise ValueError(f"Expected 101 top nodal reactions, received {len(values)}")
reaction = -sum(values)
abaqus = reaction / (100.0 * 1.0 * 0.0002)
with (HERE/"results"/"elastic_results.csv").open(newline="") as f:
    reference = next(row for row in csv.DictReader(f)
                     if row["series"] == "refinement" and float(row["mesh_mm"]) == 1.)
python = float(reference["E_app_MPa"])
relative_error = (abaqus/python-1)*100
if abs(relative_error)>1e-4:
    raise RuntimeError("Abaqus and Python disagree on the elastic reference case")
with (HERE/"results"/"abaqus_crosscheck.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["job", "n_top_nodes", "reaction_N", "E_Abaqus_MPa", "E_Python_MPa",
                     "relative_difference_pct"])
    writer.writerow([dat.stem, len(values), reaction, abaqus, python, relative_error])
print(f"F = {reaction:.8f} N; E = {abaqus:.8f} MPa; relative difference = {relative_error:.6g}%")
