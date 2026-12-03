"""Plot the actual finite-element mesh and Abaqus S22 field at 200 microstrain."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_core import DARK, GOLD, GRAY, ROOT, export, panel, plt

FEM = ROOT / 'fem' / 'results'
SOURCES = [FEM / name for name in (
    'abaqus_nodes.csv', 'abaqus_s22.csv', 'abaqus_s22_metadata.json',
    'reference_field.npz',
)]
PHASES = ('Mortar', 'Steel slag', 'ITZ')
COLORS = ('#EDF6FA', '#006885', '#FF9C18')
ZOOM = (37, 63, 87, 113)
CROP_COLOR = '#DC5006'
STRESS_LIMIT = 18
STRESS_COLORS = LinearSegmentedColormap.from_list(
    'blue_cyan_yellow',
    ['#10208F', '#1246DF', '#0085E6', '#00B4DE', '#3BD6C3', '#A2E66A', '#FFEA35'],
)
STRESS_COLORS.set_over('#FF730D')


def read_field():
    nodes_file, stress_file, metadata_file, phase_file = SOURCES
    nodes = pd.read_csv(nodes_file)
    field = pd.read_csv(stress_file)
    xy = nodes[['x_mm', 'y_mm']].to_numpy()
    triangles = field[['node_1', 'node_2', 'node_3']].to_numpy() - 1
    metadata = json.loads(metadata_file.read_text(encoding='ascii'))
    with np.load(phase_file) as reference:
        if not np.array_equal(xy, reference['nodes']):
            raise ValueError('ODB and reference coordinates differ.')
        if not np.array_equal(triangles, reference['tri']):
            raise ValueError('ODB and reference element connectivity differ.')
        phases = reference['phase'].copy()
    if not np.array_equal(nodes.node_id, np.arange(1, len(xy) + 1)):
        raise ValueError('Unexpected node label sequence.')
    if not np.array_equal(field.element_id, np.arange(1, len(triangles) + 1)):
        raise ValueError('Unexpected element label sequence.')
    if not np.array_equal(np.ptp(xy, axis=0), [100, 200]):
        raise ValueError('Unexpected specimen size.')
    if metadata['element_type'] != 'CPS3' or metadata['field_position'] != 'INTEGRATION_POINT':
        raise ValueError('Unexpected element or field output format.')
    compression = -field.s22_mpa.to_numpy()
    if not np.all(np.isfinite(compression)):
        raise ValueError('Non-finite integration-point S22 value.')
    if np.min(compression) < 0:
        raise ValueError('A signed color scale is required for tensile axial stresses.')
    return xy, triangles, phases, compression, metadata


def full_coordinates(ax):
    ax.set(xlim=(0, 100), ylim=(0, 200), aspect='equal',
           xticks=[0, 50, 100], yticks=[0, 50, 100, 150, 200],
           xlabel='x (mm)', ylabel='y (mm)')


def zoom_coordinates(ax):
    x0, x1, y0, y1 = ZOOM
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect='equal',
           xticks=[40, 50, 60], yticks=[90, 100, 110],
           xlabel='x (mm)', ylabel='y (mm)')


def phase_map(ax, xy, triangles, phases):
    return ax.tripcolor(*xy.T, triangles, facecolors=phases,
                        cmap=ListedColormap(COLORS), vmin=-.5, vmax=2.5,
                        shading='flat', rasterized=True)


def mesh_lines(ax, xy, triangles, linewidth, color, rasterized):
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    ax.add_collection(LineCollection(xy[edges], linewidths=linewidth, colors=color,
                                     rasterized=rasterized, zorder=2))


def mark_zoom(ax, stress=False):
    x0, x1, y0, y1 = ZOOM
    if stress:
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False,
                               linewidth=2.0, edgecolor='#32383C', zorder=4))
    ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, linewidth=1.15,
                           edgecolor='#FFFFFF' if stress else CROP_COLOR, zorder=5))


def boundary_diagram(ax, xy, triangles, phases, top_u2):
    phase_map(ax, xy, triangles, phases)
    ax.add_patch(Rectangle((0, 0), 100, 200, fill=False, linewidth=.8, edgecolor=GRAY))
    for pos in (10, 30, 50, 70, 90):
        arrow = FancyArrowPatch((pos, 220), (pos, 202), arrowstyle='-|>',
                                mutation_scale=7, color=DARK, linewidth=.95)
        ax.add_patch(arrow)
    ax.plot([0, 100], [0, 0], color=GRAY, linewidth=1.2)
    for pos in range(0, 101, 8):
        ax.plot([pos-4, pos], [-5, 0], color=GRAY, linewidth=.7)
    ax.plot(0, 0, marker='s', markersize=3.1, color=GOLD)
    ax.text(50, 223, f'Top: $u_y$ = {top_u2:.2f} mm', ha='center', va='bottom', fontsize=8)
    ax.text(50, -9, 'Base: $u_y$ = 0\nLeft base node: $u_x$ = 0',
            ha='center', va='top', fontsize=8, color=GRAY, linespacing=1.22)
    ax.set(xlim=(-14, 114), ylim=(-40, 241), aspect='equal')
    ax.axis('off')


def render():
    xy, triangles, phases, compression, metadata = read_field()
    fig = plt.figure(figsize=(7.05, 5.92), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=[1.10, 1.15, 1.48], height_ratios=[1.03, 1.])
    a, b, c = [fig.add_subplot(grid[0, idx]) for idx in range(3)]
    d, e, f = [fig.add_subplot(grid[1, idx]) for idx in range(3)]
    for ax, label, title in zip((a, b, c, d, e, f), 'abcdef',
                                ('Boundary conditions', 'CPS3 mesh', 'Interfacial mesh',
                                 'Abaqus stress', 'Local stress', 'Stress by phase')):
        panel(ax, label, title)

    boundary_diagram(a, xy, triangles, phases, metadata['top_u2_mm'])
    phase_map(b, xy, triangles, phases)
    mesh_lines(b, xy, triangles, .12, '#777C80B8', rasterized=True)
    mark_zoom(b)
    full_coordinates(b)
    phase_map(c, xy, triangles, phases)
    mesh_lines(c, xy, triangles, .25, '#40464B8F', rasterized=False)
    zoom_coordinates(c)
    handles = [Patch(facecolor=color, edgecolor='none', label=phase)
               for phase, color in zip(PHASES, COLORS)]
    c.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.32),
             ncol=3, columnspacing=.65, handlelength=1.05, handletextpad=.35,
             borderaxespad=0.)

    norm = Normalize(0, STRESS_LIMIT, clip=False)
    field_mesh = []
    for ax in (d, e):
        field_mesh.append(ax.tripcolor(*xy.T, triangles, facecolors=compression,
                                       cmap=STRESS_COLORS, norm=norm, shading='flat',
                                       rasterized=True))
    mark_zoom(d, stress=True)
    full_coordinates(d)
    zoom_coordinates(e)
    for spine in e.spines.values():
        spine.set_color(CROP_COLOR)
    color = fig.colorbar(field_mesh[0], ax=[d, e], orientation='horizontal',
                         extend='max', shrink=.9, fraction=.10, pad=.14, aspect=32,
                         ticks=[0, 6, 12, 18])
    color.set_label('Axial compression, −S22 (MPa)', fontsize=8.5)
    color.outline.set_linewidth(.45)

    x0, x1, y0, y1 = ZOOM
    centres = xy[triangles].mean(axis=1)
    roi = ((centres[:, 0] >= x0) & (centres[:, 0] <= x1)
           & (centres[:, 1] >= y0) & (centres[:, 1] <= y1))
    if not np.array_equal(np.unique(phases[roi]), [0, 1, 2]):
        raise ValueError('The fixed specimen-center crop must contain all three phases.')

    phase_count = np.bincount(phases, minlength=3)
    above = 100 * np.mean(compression > STRESS_LIMIT)
    for idx, name in enumerate(PHASES):
        limits = np.quantile(compression[phases == idx], [.05, .25, .50, .75, .95])
        q05, q25, q50, q75, q95 = limits
        f.plot([q05, q95], [idx, idx], color=GRAY, linewidth=.9)
        f.plot([q25, q75], [idx, idx], color=COLORS[idx], linewidth=5,
               solid_capstyle='butt')
        f.scatter([q50], [idx], color='#252F37', s=12, zorder=3, edgecolors='white',
                  linewidths=.25)
        f.text(q95 + .40, idx, f'{q50:.1f}', va='center', color=GRAY, fontsize=8.5)
    f.set(yticks=range(3), yticklabels=PHASES, xlim=(0, 19), ylim=(2.65, -.65),
          xticks=[0, 6, 12, 18], xlabel='Axial compression (MPa)')
    f.spines['left'].set_visible(False)
    f.tick_params(axis='y', length=0)
    f.grid(axis='x', color='#E6E9EA', linewidth=.65)

    caption = (
        'Steel-slag aggregate concrete represented by a 100 mm × 200 mm two-dimensional '
        'plane-stress mesh. (a) Prescribed top vertical displacement of −0.04 mm, vertical '
        'restraint along the base and horizontal restraint at the left base node. '
        '(b) Actual 1 mm CPS3 discretization with 40,000 triangular elements. '
        '(c) A fixed 26 mm × 26 mm crop centered on the specimen shows the element '
        'assignment of mortar, steel-slag aggregate and the interfacial transition zone (ITZ). '
        '(d,e) Unsmoothed elementwise axial compression −S22 from the final integration-point '
        'output of the Abaqus job slag_elastic_checked at 200 microstrain. The two panels use '
        'the same scale. The marked window in (d) and crop in (e) match (b,c). '
        f'The displayed scale caps {above:.2f}% of elements above {STRESS_LIMIT:g} MPa '
        f'(full range {compression.min():.2f}–{compression.max():.2f} MPa). '
        f'(f) Empirical elementwise stress quantiles for {phase_count[0]:,} mortar, '
        f'{phase_count[1]:,} aggregate and {phase_count[2]:,} ITZ elements. The elements '
        'belong to one simulated realization. The line spans the 5th–95th percentiles, '
        'the bar spans the interquartile range, and the dot and its label give the median. '
        'The phase geometry is generated numerically and the solver assumes linear elasticity.'
    )
    export(fig, 'Fig08_fem_mesh_details', SOURCES, caption)


if __name__ == '__main__':
    render()
