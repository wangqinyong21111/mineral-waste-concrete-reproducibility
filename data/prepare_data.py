"""Normalize source-tagged public concrete data and audit source overlap."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
FEATURES = ["cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_aggregate", "fine_aggregate"]
YEH_DOI = "10.1016/s0008-8846(98)00165-3"
SCM_DOI = "10.17632/npwgdyy4np.2"
DURAI_DOI = "10.1016/j.dib.2023.109837"
ZHANG_DOI = "10.3390/buildings14082548"
ROMERO_DOI = "10.3390/su18041889"
KUBISSA_DOI = "10.5755/j01.sace.22.1.20006"
AGE = 28


def write_csv(name, fields, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_key(mix_id):
    match = re.match(r"^(R\d+)[_ -]", str(mix_id))
    return match[1] if match else ""


def yeh_rows():
    with (ROOT / "raw/uci_yeh_official.csv").open(newline="", encoding="utf-8-sig") as file:
        raw = list(csv.reader(file))
    expected_header = ["Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer", "Coarse Aggregate", "Fine Aggregate", "Age", "Concrete compressive strength"]
    assert raw[0] == expected_header and len(raw) == 1031
    rows = [dict(zip(FEATURES + ["age", "strength", "source_row"], row + [i])) for i, row in enumerate(raw[1:], 2)]
    write_csv("uci_yeh.csv", FEATURES + ["age", "strength", "source_row"], rows)
    return rows


def liu_external(yeh):
    yeh_mix = sorted({tuple(float(row[key]) for key in FEATURES) for row in yeh})
    sheet = load_workbook(ROOT / "raw/liu_scm.xlsx", read_only=True, data_only=True).active
    raw = [(i, row) for i, row in enumerate(sheet.values, 1) if i > 1 and row[0]]
    assert len(raw) == 1456
    links = defaultdict(set)
    for _, row in raw:
        if source_key(row[0]) and row[24]:
            links[source_key(row[0])].add(str(row[24]).strip())

    records = []
    audit = []
    for source_row, row in raw:
        mix_id, cement, water, coarse, fine, fly_ash, silica_fume, slag, sp, strength = row[:10]
        key = source_key(mix_id)
        sources = sorted(links.get(key, set()))
        src = sources[0] if len(sources) == 1 else ""
        doi = re.search(r"10\.\d{4,9}/\S+", src)
        if doi:
            src = "https://doi.org/" + doi[0]
        mix = (cement, slag, fly_ash, water, sp, coarse, fine)

        if key == "R19" or YEH_DOI in src.lower():
            decision = "yeh_source"
        elif not key or len(sources) != 1:
            decision = "ambiguous_source"
        elif not all(isinstance(v, (int, float)) and v >= 0 for v in mix):
            decision = "invalid_predictor"
        elif silica_fume != 0:
            decision = "silica_fume_present_or_unknown"
        elif not isinstance(strength, (int, float)) or strength <= 0:
            decision = "missing_or_invalid_strength"
        elif mix in yeh_mix:
            decision = "exact_yeh_mix"
        elif any(all(abs(ext - dev) <= 1 for ext, dev in zip(mix, train_mix)) for train_mix in yeh_mix):
            decision = "near_yeh_mix"
        else:
            decision = "included"
            record = dict(zip(FEATURES, mix))
            record.update(age=AGE, strength=strength, study_id=key, mix_id=mix_id,
                          source_row=source_row, source_url=src, compilation_doi=SCM_DOI)
            records.append(record)
        audit.append(dict(source_row=source_row, study_id=key, mix_id=mix_id,
                          source_url=src, candidate_urls=" | ".join(sources),
                          silica_fume=silica_fume, strength=strength, decision=decision))

    write_csv("liu_external_audit.csv", list(audit[0]), audit)
    write_csv("independent_strength.csv", list(records[0]), records)
    yeh_source = [(i, row) for i, row in raw if source_key(row[0]) == "R19"]
    yeh_source_mix = [(row[1], row[7], row[5], row[2], row[8], row[3], row[4]) for _, row in yeh_source]
    n_known_exact = sum(mix in yeh_mix for mix in yeh_source_mix)
    n_known_near = sum(any(all(abs(ext - dev) <= 1 for ext, dev in zip(mix, train_mix)) for train_mix in yeh_mix)
                       for mix in yeh_source_mix)
    return {
        "yeh_rows_liu_same_mix_exact": n_known_exact,
        "yeh_rows_liu_same_mix_within_1kg_m3": n_known_near,
        "n_uci_raw": len(yeh),
        "n_uci_unique_mix": len(yeh_mix),
        "n_uci_unique_mix_age_strength": len({tuple(r[f] for f in FEATURES + ["age", "strength"]) for r in yeh}),
        "n_liu_raw": len(raw),
        "n_liu_included": len(records),
        "n_liu_eligible_sources": len({r["source_url"].lower() for r in records}),
        "liu_decisions": dict(Counter(r["decision"] for r in audit)),
        "liu_strength_range": [min(r["strength"] for r in records), max(r["strength"] for r in records)],
    }


def aggregate_external():
    sheet = load_workbook(ROOT / "raw/durai_test_methods.xlsx", read_only=True, data_only=True).active
    groups = ["Control", "C123", "FA45", "CA67", "CFACA1234567"]
    materials = ["natural aggregate", "natural aggregate with modified binder",
                 "copper slag and foundry sand", "sintered fly ash and recycled aggregate",
                 "copper slag, foundry sand, sintered fly ash and recycled aggregate with modified binder"]
    replacement = [0, 0, 50, 0, 50]
    means, replicates = [], []
    for index, mix_id in enumerate(groups):
        for age, load_col in [(7, 2), (14, 5), (28, 8)]:
            values = []
            for specimen in range(3):
                source_row = 8 + index * 3 + specimen
                values_row = list(sheet.iter_rows(min_row=source_row, max_row=source_row, values_only=True))[0]
                load = values_row[load_col]
                strength = values_row[load_col + 1]
                assert abs(strength - 1000 * load / 150**2) < 1e-10
                values.append(strength)
                replicates.append(dict(study_id="Durai2024", mix_id=mix_id, age=age,
                                       specimen=specimen + 1, load_kN=load, strength=strength, source_row=source_row))
            means.append(dict(study_id="Durai2024", doi=DURAI_DOI, mix_id=mix_id, aggregate=materials[index],
                              age=age, strength=round(mean(values), 8), strength_sd=round(stdev(values), 8),
                              n_specimens=3, specimen_geometry="150 mm cube",
                              copper_slag_fine_replacement_pct=replacement[index], replacement_basis="reported mix proportions",
                              source_location=f"Original workbook Overall Data rows {8+index*3}-{10+index*3}"))
    write_csv("durai_compression_replicates.csv", list(replicates[0]), replicates)
    for mix_id, aggregate, ratio, compressive, split in [
        ("Z-1", "natural aggregate", 0, 24.1, 1.48),
        ("W1+1", "copper slag fine aggregate", 20, 26.4, 1.53),
        ("W1+2", "copper slag fine aggregate", 30, 30.8, 1.70),
        ("W1+3", "copper slag fine aggregate", 40, 29.0, 1.62),
    ]:
        means.append(dict(study_id="Zhang2024", doi=ZHANG_DOI, mix_id=mix_id, aggregate=aggregate,
                          age=28, strength=compressive, splitting_strength=split, n_specimens=3,
                          specimen_geometry="100 mm cube", copper_slag_fine_replacement_pct=ratio,
                          replacement_basis="volume", source_location="Tables 3–4, Fig. 12 and Section 3.3"))
    for mix_id, aggregate, density, wc, strength_values in [
        ("Mix1", "natural aggregate", 2407, 0.63, [28.3, 37.5, 42.7]),
        ("Mix2", "copper slag gravel and sand, copper tailings sand", 2981, 0.51, [44.6, 55.3, 62.2]),
        ("Mix3", "copper slag gravel and sand, copper tailings sand", 2924, 0.60, [37.7, 46.9, 51.4]),
    ]:
        for age, strength, n in zip([7, 28, 60], strength_values, [2, 2, 1]):
            means.append(dict(study_id="Romero2026", doi=ROMERO_DOI, mix_id=mix_id, aggregate=aggregate,
                              age=age, strength=strength, density_kg_m3=density, effective_wc=wc,
                              n_specimens=n, specimen_geometry="150 × 300 mm cylinder", density_basis="fresh unit weight",
                              source_location="Tables 6–8 and Section 3.3"))
    for mix_id, aggregate, ratio, density, values in [
        ("M", "magnetite and basalt coarse aggregate; copper slag fine aggregate", 100, 3444, [(28, 37.9, 2.2), (90, 52.4, 4.0)]),
        ("Ba", "barite coarse aggregate; copper slag fine aggregate", 100, 3445, [(28, 39.2, 2.4), (90, 48.7, 2.8)]),
        ("R-P", "amphibolite coarse aggregate; natural fine aggregate", 0, 2578, [(28, 43.3, 4.5), (90, 52.0, 2.8)]),
        ("R-CS", "amphibolite coarse aggregate; copper slag fine aggregate", 100, 2660, [(28, 50.3, 2.2), (90, 65.0, 3.0)]),
    ]:
        for age, strength, halfwidth in values:
            means.append(dict(study_id="Kubissa2018", doi=KUBISSA_DOI, mix_id=mix_id, aggregate=aggregate,
                              age=age, strength=strength, density_kg_m3=density, effective_wc=0.48,
                              n_specimens=6, specimen_geometry="100 mm cube", strength_ci95_halfwidth=halfwidth,
                              density_basis="bulk density (Table 1)", copper_slag_fine_replacement_pct=ratio,
                              replacement_basis="fraction of fine aggregate assigned to copper slag",
                              source_location="Tables 1–2"))
    fields = list(dict.fromkeys(key for record in means for key in record))
    write_csv("aggregate_evidence.csv", fields, means)


if __name__ == "__main__":
    outputs = liu_external(yeh_rows())
    aggregate_external()
    (ROOT / "data_audit.json").write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(outputs, indent=2))
