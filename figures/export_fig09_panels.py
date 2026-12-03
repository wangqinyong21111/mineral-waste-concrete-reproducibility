"""Render Fig. 9 as four title-free PNG files using the published source tables."""

from pathlib import Path
import runpy

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.text import Text
import pandas as pd
from PIL import Image

FIGURES = Path(__file__).resolve().parent
SOURCE = FIGURES / "Fig09_explainability"
DESTINATION = FIGURES.parent / "\u72ec\u7acb\u5b50\u56fe_PNG"
DPI = 600


def load_plot_functions():
    import sys

    sys.path.insert(0, str(SOURCE))
    try:
        return runpy.run_path(str(SOURCE / "plot.py"))
    finally:
        sys.path.pop(0)


def render(dest=DESTINATION):
    original = load_plot_functions()
    source = pd.read_csv(SOURCE / "source_data.csv")
    features = source[original["ORDER"]]
    shap = source.add_prefix("").filter(regex=r"^shap_").rename(columns=lambda c: c[5:])
    response = pd.read_csv(SOURCE / "local_response_data.csv")
    waterfall = pd.read_csv(SOURCE / "waterfall_data.csv")
    columns = pd.read_csv(SOURCE / "shap_summary.csv")["feature"].head(8).tolist()

    original_font = FontProperties(family="Times New Roman", weight="bold")
    font_path = Path(findfont(original_font, fallback_to_default=False))
    assert font_path.stem.lower() == "timesbd", font_path

    def swarm(fig, axis):
        original["plot_swarm"](fig, axis, columns, shap, features)
        fig.axes[1].set_ylabel("Feature percentile", labelpad=4)

    def dependence(fig, axis):
        original["plot_dependence"](fig, axis, features, shap)

    def local_response(fig, axis):
        original["plot_response"](axis, response)

    def waterfall_panel(fig, axis):
        original["plot_waterfall"](axis, waterfall)
        statistics = axis.texts[0]
        statistics.set_text(
            f"Base {waterfall.start_mpa.iloc[0]:.1f}  |  "
            f"Pred. {waterfall.end_mpa.iloc[-1]:.1f}  |  "
            f"Obs. {waterfall.observed_strength_mpa.iloc[0]:.1f} MPa"
        )
        statistics.set_position((0.025, 0.9775))
        statistics.set_verticalalignment("top")
        statistics.set_fontsize(7.4)
        statistics.set_color("#38465D")

    dest.mkdir(parents=True, exist_ok=True)
    panels = {"a": swarm, "b": dependence, "c": local_response, "d": waterfall_panel}
    properties = {
        "font.family": "Times New Roman",
        "font.weight": "bold",
        "font.size": 8.7,
        "axes.labelweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    }
    with mpl.rc_context(properties):
        for tag, draw in panels.items():
            fig, axis = plt.subplots(figsize=(3.48, 2.52), constrained_layout=True)
            fig.set_constrained_layout_pads(w_pad=0.065, h_pad=0.065)
            draw(fig, axis)
            for label in fig.findobj(match=Text):
                label.set_fontfamily("Times New Roman")
                label.set_fontweight("bold")
            fig.canvas.draw()
            assert all(not other.get_title(loc=loc) for other in fig.axes
                       for loc in ("left", "center", "right"))
            assert all(text.get_fontweight() == "bold" for text in fig.findobj(match=Text)
                       if text.get_visible() and text.get_text())
            filename = dest / f"Fig09_{tag}.png"
            fig.savefig(filename, dpi=DPI, facecolor="white")
            plt.close(fig)
            with Image.open(filename) as image:
                assert abs(image.info["dpi"][0] - DPI) < 0.1
                assert abs(image.info["dpi"][1] - DPI) < 0.1
                print(filename.name, image.size, image.info["dpi"])


if __name__ == "__main__":
    render()
