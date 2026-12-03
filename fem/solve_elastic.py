from pathlib import Path
import argparse
import csv

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT, THICKNESS = 100., 200., 1.
MACRO_STRAIN = 2e-4
PHASES = ("mortar", "slag", "itz")
POISSON = np.array([0.22, 0.25, 0.22])
# Sensitivity assumptions, unless linked explicitly to a source in the report.
TARGET = {"SSC-0.55": 0.40, "SSC-0.4": 0.41, "SSC-0.3": 0.39}
WC = {"SSC-0.55": 0.55, "SSC-0.4": 0.4, "SSC-0.3": 0.3}
OBS = {"SSC-0.55": [39907, 40118, 39503],
       "SSC-0.4": [45252, 45677, 45202],
       "SSC-0.3": [45899, 45733, 45173]}


def particles(seed, fraction):
    """Generate non-overlapping circles; boundary has a mortar margin."""
    rng = np.random.default_rng(seed)
    items, area = [], 0.
    for _ in range(70000):
        radius = rng.choice([2.5, 4.0, 6.5, 9.0], p=[.34, .30, .23, .13])
        center = rng.uniform(radius + 1, np.array([WIDTH, HEIGHT]) - radius - 1)
        if any(np.linalg.norm(center - current) < radius + size + 0.50
               for current, size in items):
            continue
        items.append((center, radius))
        area += np.pi * radius ** 2
        if area / (WIDTH * HEIGHT) >= fraction:
            return items
    raise RuntimeError("Unable to pack the target particle fraction")


def make_mesh(h, inclusions):
    nx, ny = round(WIDTH/h), round(HEIGHT/h)
    xx, yy = np.meshgrid(np.linspace(0, WIDTH, nx + 1), np.linspace(0, HEIGHT, ny + 1))
    nodes = np.c_[xx.ravel(), yy.ravel()]
    conn = []
    for row in range(ny):
        for col in range(nx):
            bl = row * (nx + 1) + col
            tl = bl + nx + 1
            if (row + col) % 2 == 0:
                conn.extend([[bl, bl + 1, tl + 1], [bl, tl + 1, tl]])
            else:
                conn.extend([[bl, bl + 1, tl], [bl + 1, tl + 1, tl]])
    tri = np.asarray(conn)
    centroids = nodes[tri].mean(axis=1)
    distance = np.full(len(tri), np.inf)
    for center, radius in inclusions:
        distance = np.minimum(distance, np.linalg.norm(centroids - center, axis=1) - radius)
    phase = np.where(distance <= 0, 1, np.where(distance <= .65, 2, 0))
    return nodes, tri, phase


def solve(mesh, e_values):
    nodes, tri, phase = mesh
    x, y = nodes[tri].transpose(2, 0, 1)
    xx, yy = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
    two_a = (x * yy - xx * y).sum(axis=1)
    if not np.all(two_a > 0):
        raise ValueError("Element orientation must be counterclockwise")
    dx = (np.roll(y, -1, axis=1) - np.roll(y, 1, axis=1)) / two_a[:, None]
    dy = (np.roll(x, 1, axis=1) - np.roll(x, -1, axis=1)) / two_a[:, None]
    b = np.zeros((len(tri), 3, 6))
    b[:, 0, ::2], b[:, 1, 1::2] = dx, dy
    b[:, 2, ::2], b[:, 2, 1::2] = dy, dx
    nu = POISSON[phase]
    d = np.zeros((len(tri), 3, 3))
    d[:, 0, 0] = d[:, 1, 1] = 1.
    d[:, 0, 1] = d[:, 1, 0] = nu
    d[:, 2, 2] = (1. - nu) / 2.
    d *= (np.asarray(e_values)[phase] / (1. - nu**2))[:, None, None]
    ke = np.einsum("eai,eab,ebj,e->eij", b, d, b, two_a * THICKNESS / 2)
    dof = np.stack((2 * tri, 2 * tri + 1), axis=-1).reshape(-1, 6)
    shape = (2 * len(nodes),) * 2
    k = coo_matrix((ke.ravel(), (np.repeat(dof, 6, axis=1).ravel(),
                                   np.tile(dof, (1, 6)).ravel())), shape=shape).tocsr()
    bottom = np.flatnonzero(nodes[:, 1] == 0)
    top = np.flatnonzero(nodes[:, 1] == HEIGHT)
    fixed = np.r_[0, 2 * bottom + 1, 2 * top + 1]
    free = np.setdiff1d(np.arange(shape[0]), fixed)
    displacement = np.zeros(shape[0])
    displacement[2*top + 1] = -MACRO_STRAIN * HEIGHT
    displacement[free] = spsolve(k[free][:, free], -k[free][:, fixed] @ displacement[fixed])
    reaction = k @ displacement
    denom = WIDTH * THICKNESS
    surface = -reaction[2 * top + 1].sum() / denom
    if not np.isclose(-reaction[2 * top + 1].sum(), reaction[2 * bottom + 1].sum(),
                      rtol=1e-8):
        raise RuntimeError("Top/base reactions do not balance")
    if np.linalg.norm(reaction[free]) > 1e-7 * abs(surface * denom):
        raise RuntimeError("Residual on free degrees of freedom is too large")
    sigma = np.einsum("eab,ebj,ej->ea", d, b, displacement[dof])
    return surface / MACRO_STRAIN, -sigma[:, 1] / surface


def deck(mesh, e_values, output):
    nodes, triangles, phase = mesh
    with output.open("w", newline="\n") as out:
        out.write("*Heading\nSteel slag virtual specimen, 2D plane-stress elastic sensitivity\n*Node\n")
        for i, (x, y) in enumerate(nodes, 1):
            out.write(f"{i}, {x:.9g}, {y:.9g}\n")
        out.write("*Element, type=CPS3\n")
        for i, (a, b, c) in enumerate(triangles + 1, 1):
            out.write(f"{i}, {a}, {b}, {c}\n")

        def aset(key, name, ids):
            out.write(f"*{key}, {key}={name}\n")
            for start in range(0, len(ids), 12):
                out.write(", ".join(map(str, ids[start:start + 12])) + "\n")

        for i, name in enumerate(PHASES):
            aset("Elset", name, np.flatnonzero(phase == i) + 1)
            out.write(f"*Solid Section, elset={name}, material={name}\n{THICKNESS},\n")
        aset("Nset", "bottom", np.flatnonzero(nodes[:, 1] == 0) + 1)
        aset("Nset", "top", np.flatnonzero(nodes[:, 1] == HEIGHT) + 1)
        aset("Nset", "anchor", np.array([1]))
        for i, name in enumerate(PHASES):
            out.write(f"*Material, name={name}\n*Elastic\n{e_values[i]:.9g}, {POISSON[i]:.9g}\n")
        out.write("*Boundary\nanchor, 1, 1\nbottom, 2, 2\n"
                  "*Step, name=ElasticCompression\n*Static\n1., 1.\n"
                  f"*Boundary\ntop, 2, 2, {-MACRO_STRAIN * HEIGHT:.9g}\n"
                  "*Output, field\n*Node Output\nU, RF\n*Element Output\nS, E\n"
                  "*Node Print, nset=top, totals=yes, summary=no\nRF\n*End Step\n")


def work():
    for name in ["results", "inp"]:
        (ROOT/name).mkdir(exist_ok=True)
    if not np.isclose(solve(make_mesh(5, []), [30000., 60000., 20000.])[0],
                      30000., rtol=1e-9):
        raise RuntimeError("Homogeneous patch test failed")
    ratios = np.array([1., 2.5, 0.60])
    reference = "SSC-0.4"
    seed_list = [11, 23, 37]
    ref_clouds = [particles(seed, TARGET[reference]) for seed in seed_list]
    unit_reference = np.mean([solve(make_mesh(1., cloud), ratios)[0] for cloud in ref_clouds])
    e_ref = np.mean(OBS[reference]) / unit_reference
    e_values = e_ref * ratios
    rows = []

    def case(kind, name, seed, cloud, h, values, save=False):
        mesh = make_mesh(h, cloud)
        eff, magnification = solve(mesh, values)
        nodes, triangle, phase = mesh
        rows.append(dict(series=kind, mix=name, seed=seed, mesh_mm=h, E_app_MPa=eff,
                         n_elements=len(triangle), slag_area_fraction=(phase == 1).mean(),
                         itz_area_fraction=(phase == 2).mean(), E_mortar_MPa=values[0],
                         E_slag_MPa=values[1], E_itz_MPa=values[2],
                         max_ratio=np.max(magnification),
                         p95_mortar_ratio=np.quantile(magnification[phase == 0], .95),
                         p95_itz_ratio=np.quantile(magnification[phase == 2], .95)))
        if save:
            np.savez_compressed(ROOT/"results"/"reference_field.npz", nodes=nodes, tri=triangle,
                                phase=phase, axial_stress_ratio=magnification)
            deck(mesh, values, ROOT/"inp"/"slag_elastic.inp")

    for h in [2., 1., 0.5]:
        case("refinement", reference, 11, ref_clouds[0], h, e_values, save=(h == 1.))
    for i, seed in enumerate(seed_list):
        for ratio in [.35, .60, .85]:
            vals = e_values.copy()
            vals[2] = ratio * e_ref
            case("itz_sensitivity", reference, seed, ref_clouds[i], 1., vals)
    for name, frac in TARGET.items():
        vals = e_values.copy()
        # Keep slag stiffness unchanged. A preselected water/cement scaling probes transfer.
        vals[[0, 2]] *= (WC[reference] / WC[name])**0.5
        for seed in seed_list:
            case("holdout_comparison", name, seed, particles(seed, frac), 1., vals)
    with (ROOT/"results"/"elastic_results.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT/"results"/"experimental_moduli.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["mix", "specimen", "age_day", "w_c", "E_MPa", "role", "source"])
        for name, values in OBS.items():
            for i, value in enumerate(values, 1):
                role = "calibration" if name == reference else "held_out_mix_same_study"
                writer.writerow([name, f"{name}-{i:02d}", 28, WC[name], value, role,
                                 "Yu (2017), Chapter 4, Table 4.4"])
    print(f"Calibrated mortar E = {e_ref:.1f} MPa; {len(rows)} FE cases solved.")


if __name__ == "__main__":
    work()
