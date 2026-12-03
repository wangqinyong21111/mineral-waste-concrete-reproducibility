"""Build traceable indexes and an analysis-neutral inventory from prepared datasets."""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
META = ROOT / "metadata"
PROC = ROOT / "processed"
EXT = ROOT / "external_validation"
for directory in (META, PROC, EXT):
    directory.mkdir(exist_ok=True)


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


source_rows = [
    ("UCI", "Yeh 1998 · Concrete Compressive Strength", "10.24432/C5PK67",
     "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength",
     "CC BY 4.0", "development", "1030 reported rows", "raw/uci_yeh_official.csv",
     "Official CSV; aggregate types and specimen geometry are not available by row."),
    ("A", "Durai and Kandasamy 2024 · Investigation study data", "10.1016/j.dib.2023.109837",
     "https://data.mendeley.com/datasets/p2w6rf3gs7/1",
     "CC BY 4.0", "aggregate experiment", "15 mix-age means; 45 tested cubes", "raw/durai_test_methods.xlsx",
     "Workbook dataset DOI 10.17632/p2w6rf3gs7.1. Table 5 FA45 coarse aggregate reports 13274 kg/m3; exclude that amount from modelling until verified."),
    ("B", "X. Zhang et al. 2024 · Metallurgical slag aggregate concrete", "10.3390/buildings14082548",
     "https://www.mdpi.com/2075-5309/14/8/2548",
     "CC BY 4.0", "aggregate experiment", "4 selected control and copper-slag fine aggregate means", "",
     "Tables 2–4, Sections 2.1 and 3.3, and Figures 1, 4, 6 and 12. Iron sand is an iron-bearing fine aggregate and should keep its original label."),
    ("C", "Romero et al. 2026 · Copper tailings and slag concrete", "10.3390/su18041889",
     "https://www.mdpi.com/2071-1050/18/4/1889",
     "CC BY 4.0", "aggregate experiment", "3 mixes and 9 mix-age means", "raw/romero_supplement.zip",
     "Tables 6–8 provide composition, fresh density and strength; Official supplement downloaded and checked. It explains methods and sampling, and supplies no replicate force records. Admixture and effective water-to-cement ratio vary."),
    ("D", "Penido et al. 2022 · Steelmaking slag concrete", "10.1016/j.conbuildmat.2022.127896",
     "https://github.com/cidengcnpq/concrete_compressive_strength_1",
     "Public GitHub; no separate licence found", "source and validation audit", "406 literature rows; 146 at 28 d; 20 original lab rows at 28 d", "",
     "Banco de Dados_VsF.xlsx has original source and adjusted strength. Banco_28 and Banco_all overlap. DF_Laboratorio_Adap is an external author-lab set."),
    ("E", "Liu, Mo and Lee 2025 · Global SCM concrete v2", "10.17632/npwgdyy4np.2",
     "https://data.mendeley.com/datasets/npwgdyy4np/2",
     "CC BY 4.0", "external SCM validation", "1456 source rows; 631 eligible records from 107 sources", "raw/liu_scm.xlsx",
     "Data article DOI 10.1016/j.dib.2025.111616. Some observed cube results converted to equivalent cylinders by source using factor 0.85."),
    ("F", "Baten et al. 2026 · BOxCrete", "10.48550/arXiv.2603.21525",
     "https://github.com/facebookresearch/SustainableConcrete",
     "MIT repository", "method and data benchmark", "670 data rows; mixed concrete and mortar", "raw/boxcrete_data.csv",
     "Data retain material-source ID, GWP, multi-age average and specimen fields in psi. Geometry and coated waste material are not shared with the source paper."),
    ("G1", "Sun et al. 2021 · Graphite and slag powder", "10.1016/j.jobe.2021.102544",
     "https://www.sciencedirect.com/science/article/abs/pii/S2352710221004010",
     "Publication marked retracted", "excluded", "0", "",
     "Publisher retracted the paper. Excluded as factual support and for training or validation."),
    ("G2", "Ren et al. 2022 · Nano-graphite activated magnetite", "10.1016/j.jobe.2022.104847",
     "https://www.sciencedirect.com/science/article/pii/S2352710222008609",
     "Publisher copyright", "same-group context", "360 specimens proposed over multiple endpoints; 0 extracted", "",
     "Original manuscript reference [28]. Publisher summary reports electrical and mechanical endpoints, but no independently accessible machine-readable attachment was located."),
    ("G3", "Ren et al. 2022 · Copper slag conductive cementitious composite", "10.1016/j.conbuildmat.2022.127650",
     "https://www.sciencedirect.com/science/article/abs/pii/S0950061822013253",
     "Publisher copyright", "same-group context", "0 extracted", "",
     "Nano-graphite and copper slag change together with activation mode. Author-group overlap requires row-level provenance checks."),
    ("G4", "Ren et al. 2024 · Limonite self-compacting conductive concrete", "10.1038/s41598-024-69671-2",
     "https://www.nature.com/articles/s41598-024-69671-2",
     "CC BY-NC-ND 4.0", "same-group context", "0 extracted", "",
     "Tables 6–9 and 11–13 contain mix and strength means. Graphite, water reducer and special specimen geometry constrain comparability."),
    ("H1", "Kubissa et al. 2018 · Copper slag and heavyweight aggregates", "10.5755/j01.sace.22.1.20006",
     "https://sace.ktu.lt/index.php/DAS/article/view/20006",
     "Public article; numerical facts cited", "aggregate experiment", "4 mixes; 8 mix-age means", "",
     "Tables 1–2 report bulk density, replacement and strength with 95% confidence intervals. Magnetite and basalt coarse aggregates co-occur in mix M."),
    ("H2", "Moon et al. 2026 · Heavyweight anti-washout self-compacting concrete", "10.1186/s40069-026-00916-2",
     "https://link.springer.com/article/10.1186/s40069-026-00916-2",
     "CC BY-NC-ND 4.0", "independent experimental context", "0 extracted", "",
     "Section 3.4 and Table 7 compare ordinary, copper slag and copper slag–magnetite fine aggregates under air and underwater casting."),
    ("H3", "Z. Zhang et al. 2024 · Copper tailings sand concrete", "10.3390/buildings14061789",
     "https://www.mdpi.com/2075-5309/14/6/1789",
     "CC BY 4.0", "mechanical validation reference", "5 mixtures, 6 cubes per mixture at 28 d", "",
     "Table 6 records exact recipes. Figures 8–9 show full uniaxial curves for copper tailings, a distinct resource from copper smelting slag."),
]
registry_fields = ["source_id", "publication", "doi", "source_url", "licence", "role", "scope", "local_raw", "provenance_notes"]
write(META / "data_source_registry.csv", (dict(zip(registry_fields, row)) for row in source_rows))

uci = read("uci_yeh.csv")
liu = read("independent_strength.csv")
aggregate = read("aggregate_evidence.csv")
features = ["cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_aggregate", "fine_aggregate"]
comparable = []
cleaning = []
seen = set()
for row in uci:
    key = tuple(float(row[col]) for col in features + ["age", "strength"])
    duplicate = key in seen
    seen.add(key)
    cleaning.append(dict(dataset="UCI", source_row=row["source_row"], study_id="UCI_Yeh1998",
                         mix_id="", decision="duplicate_full_row" if duplicate else "included_development",
                         source_url=source_rows[0][3], candidate_urls="", silica_fume="", strength=row["strength"]))
    if not duplicate:
        comparable.append(dict(dataset="UCI", mechanism="cementitious binder", role="development",
                               study_id="UCI_Yeh1998", source_url=source_rows[0][3], **row))
for row in read("liu_external_audit.csv"):
    cleaning.append(dict(dataset="Liu2025", **row))
for row in liu:
    comparable.append(dict(dataset="Liu2025", mechanism="cementitious binder", role="external_scm", **row))
aggregate_releases = [dict(dataset=row["study_id"], mechanism="aggregate replacement", role="external_experimental_context",
                           source_url="https://doi.org/" + row["doi"], **row) for row in aggregate]
write(META / "data_cleaning_log.csv", cleaning)
write(PROC / "unified_concrete_database.csv", comparable + aggregate_releases)
write(EXT / "external_validation_database.csv", comparable[-len(liu):] + aggregate_releases)
print(json.dumps({"inventory": len(comparable + aggregate_releases),
                  "external": len(liu) + len(aggregate), "aggregate_studies": Counter(r["study_id"] for r in aggregate)},
                 indent=2))
