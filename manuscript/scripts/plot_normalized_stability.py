"""Replot individual S4 panels without grid lines from the archived source data.

Run from any directory. Separate outputs are written to
manuscript/build/normalized_stability unless --out-dir is supplied.
No model fitting or normalization calculations are performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

MANUSCRIPT = Path(__file__).resolve().parents[1]
ROOT = MANUSCRIPT.parent
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cbook import boxplot_stats
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import fitz

from manuscript_plot_style import (
    BLUE, TEAL, INK, NEUTRAL, PanelSpec, publication_style, export_panel,
)

SOURCE_FILES = [MANUSCRIPT / "source/data" / panel / "plot_data.csv" for panel in ("figs4a_normalized_stability", "figs4b_normalization_sensitivity")]
STEMS = ["figs4a_normalized_stability", "figs4b_normalization_sensitivity"]
WIDTH_IN = 4.50
HEIGHT_IN = 4.10
TICK_PT = 11.0
AXIS_PT = 12.0
LEGEND_PT = 11.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scenario_label(value: str) -> str:
    if value.startswith("Ea "):
        return r"$E_a$ = " + value[3:]
    if value.startswith("RH exponent "):
        return "RH exponent = " + value.removeprefix("RH exponent ")
    if value.startswith("Light exponent "):
        return "Light exponent = " + value.removeprefix("Light exponent ")
    return value


def style_axes(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_linewidth(0.9)
    axis.tick_params(axis="both", labelsize=TICK_PT, pad=4)
    axis.tick_params(axis="y", length=0)
    axis.grid(False, which="both", axis="both")
    axis.set_axisbelow(True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=MANUSCRIPT / "build" / "normalized_stability")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source_hash_before = {path.relative_to(ROOT).as_posix(): sha256(path) for path in SOURCE_FILES}
    distributions = pd.read_csv(SOURCE_FILES[0])
    sensitivity = pd.read_csv(SOURCE_FILES[1])
    order = distributions.scenario.drop_duplicates().tolist()
    assert len(order) == 9
    assert sensitivity.scenario.tolist() == order
    values = [distributions.loc[distributions.scenario.eq(label), "log10_T80_ref_h"].dropna().to_numpy(float) for label in order]
    assert all(len(v) == 675 for v in values)
    assert len(distributions) == 6075 and len(sensitivity) == 9
    assert np.isfinite(np.concatenate(values)).all()
    sensitivity = sensitivity.set_index("scenario").loc[order]
    spearman = sensitivity.spearman_vs_baseline.to_numpy(float)
    overlap = sensitivity.top_quartile_overlap_vs_baseline.to_numpy(float)
    assert np.isfinite(spearman).all() and np.isfinite(overlap).all()

    # Copies record precisely which archived values enter each plot.
    distribution_csv = out / "FigureS4A_plotted_values.csv"
    sensitivity_csv = out / "FigureS4B_plotted_values.csv"
    distributions[["scenario", "log10_T80_ref_h"]].to_csv(distribution_csv, index=False, float_format="%.17g")
    sensitivity.reset_index()[["scenario", "spearman_vs_baseline", "top_quartile_overlap_vs_baseline"]].to_csv(sensitivity_csv, index=False, float_format="%.17g")

    stats = boxplot_stats(values, whis=1.5)
    records = []
    artist_checks = {}
    with publication_style(**{
        "font.size": TICK_PT, "axes.labelsize": AXIS_PT,
        "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT,
        "legend.fontsize": LEGEND_PT,
    }):
        for index, stem in enumerate(STEMS):
            spec = PanelSpec(
                panel_id=f"FigureS4{chr(65 + index)}", stem=stem,
                title="Condition-normalized target distributions" if index == 0 else "Normalization ranking robustness",
                width_mm=WIDTH_IN * 25.4, height_mm=HEIGHT_IN * 25.4,
                figure="FigureS4", panel_label="", role="supplementary",
                renderer="render_s4_readable.py", min_text_pt=TICK_PT,
                min_tick_pt=TICK_PT, min_axis_label_pt=AXIS_PT, dpi=600,
            )
            fig, axis = plt.subplots(figsize=spec.figsize)
            # Both panels have equal plot bounds and nine aligned scenario rows.
            fig.subplots_adjust(left=0.335, right=0.965, bottom=0.20, top=0.815)
            style_axes(axis)
            axis.set_yticks(np.arange(1, 10), [scenario_label(label) for label in order])
            axis.set_ylim(9.6, 0.4)
            if index == 0:
                fig.text(0.335, 0.885, "675 records per scenario", fontsize=TICK_PT, va="center")
                boxes = axis.boxplot(
                    values, vert=False, positions=np.arange(1, 10),
                    patch_artist=True, showfliers=False, widths=0.52,
                    manage_ticks=False,
                    medianprops={"color": INK, "linewidth": 1.2},
                    whiskerprops={"color": INK, "linewidth": 0.9},
                    capprops={"color": INK, "linewidth": 0.9},
                )
                for patch, label in zip(boxes["boxes"], order):
                    patch.set_facecolor(TEAL if label == "Baseline" else BLUE)
                    patch.set_alpha(0.82)
                    patch.set_edgecolor(INK)
                    patch.set_linewidth(0.8)
                axis.set_xlim(-0.3, 5.6)
                axis.set_xticks([0, 1, 2, 3, 4, 5])
                axis.set_xlabel("log$_{10}$ condition-normalized\n$T_{80}$ (h)", labelpad=7)
                medians = np.array([line.get_xdata()[0] for line in boxes["medians"]])
                quartiles = np.array([[patch.get_path().vertices[:, 0].min(), patch.get_path().vertices[:, 0].max()] for patch in boxes["boxes"]])
                whiskers = np.array([[boxes["whiskers"][2*i].get_xdata()[-1], boxes["whiskers"][2*i+1].get_xdata()[-1]] for i in range(9)])
                np.testing.assert_array_equal(medians, [s["med"] for s in stats])
                np.testing.assert_array_equal(quartiles, [[s["q1"], s["q3"]] for s in stats])
                np.testing.assert_array_equal(whiskers, [[s["whislo"], s["whishi"]] for s in stats])
                artist_checks["boxplot_medians_quartiles_whiskers_match_archived_values"] = True
            else:
                y = np.arange(1, 10)
                for row, s, q in zip(y, spearman, overlap):
                    axis.plot([s, q], [row, row], color=NEUTRAL, linewidth=1.0, zorder=1)
                squares = axis.scatter(spearman, y - 0.10, marker="s", s=35, color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
                circles = axis.scatter(overlap, y + 0.10, marker="o", s=35, color=TEAL, edgecolor="white", linewidth=0.5, zorder=3)
                axis.axvline(1.0, color=NEUTRAL, linewidth=0.8, linestyle="--")
                axis.set_xlim(0.87, 1.01)
                axis.set_xticks([0.88, 0.92, 0.96, 1.00])
                axis.set_xlabel("Agreement with\nbaseline scenario", labelpad=7)
                fig.legend(
                    handles=[
                        Line2D([], [], marker="s", linestyle="none", color=BLUE, label="Spearman rank correlation", markersize=6),
                        Line2D([], [], marker="o", linestyle="none", color=TEAL, label="Top-quartile overlap", markersize=6),
                    ],
                    frameon=False, loc="upper left", bbox_to_anchor=(0.25, 0.955),
                    ncol=1, handletextpad=0.3, handlelength=1.0, borderaxespad=0,
                    labelspacing=0.4,
                )
                np.testing.assert_array_equal(squares.get_offsets()[:, 0], spearman)
                np.testing.assert_array_equal(circles.get_offsets()[:, 0], overlap)
                artist_checks["all_18_rank_agreement_coordinates_match_archived_values"] = True
            fig.canvas.draw()
            assert not any(line.get_visible() for line in [*axis.get_xgridlines(), *axis.get_ygridlines()])
            artist_checks[f"{spec.panel_id}_grid_lines_absent"] = True
            record = export_panel(fig, out, spec, source_files=[*SOURCE_FILES, Path(__file__).resolve(), ROOT / "scripts/manuscript_plot_style.py"])
            # Text exports use the repository's LF convention before hashing.
            svg_path = out / f"{stem}.svg"
            svg_path.write_bytes(svg_path.read_bytes().replace(b"\r\n", b"\n"))
            record["exports"]["svg"].update(bytes=svg_path.stat().st_size, sha256=sha256(svg_path))
            (out / f"{stem}.panel.json").write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
            records.append(record)

    pdf_checks = []
    for stem in STEMS:
        with fitz.open(out / f"{stem}.pdf") as pdf:
            page = pdf[0]
            spans = [span for block in page.get_text("dict")["blocks"] if "lines" in block for line in block["lines"] for span in line["spans"] if span["text"].strip()]
            pdf_checks.append({
                "file": f"{stem}.pdf", "pages": len(pdf),
                "vector_only_no_images": not page.get_images(),
                "width_in": page.rect.width / 72, "height_in": page.rect.height / 72,
                "minimum_pdf_span_size_pt": min(s["size"] for s in spans),
                "extractable_text": True,
            })

    # Source serialization preserves every number to round-trip precision.
    reread = pd.read_csv(distribution_csv, float_precision="round_trip")
    np.testing.assert_array_equal(reread.log10_T80_ref_h, distributions.log10_T80_ref_h)
    reread = pd.read_csv(sensitivity_csv, float_precision="round_trip")
    np.testing.assert_array_equal(reread.spearman_vs_baseline, spearman)
    np.testing.assert_array_equal(reread.top_quartile_overlap_vs_baseline, overlap)
    assert {path.relative_to(ROOT).as_posix(): sha256(path) for path in SOURCE_FILES} == source_hash_before
    report = {
        "source": list(source_hash_before),
        "source_sha256": source_hash_before,
        "source_unmodified": True,
        "source_rows": {"distribution_values": 6075, "scenarios": 9, "records_per_scenario": 675, "sensitivity_rows": 9},
        "scientific_values_reused_without_reanalysis": True,
        "scenario_order": order,
        "artist_parity_checks": artist_checks,
        "plotted_csv_round_trip_exact": True,
        "typography": {
            "scenario_and_tick_pt": TICK_PT, "axis_label_pt": AXIS_PT,
            "legend_pt": LEGEND_PT,
            "mathematical_subscripts": "Matplotlib scales subscripts to 70% of their base font (minimum 7.7 pt); full-height text is at least 11 pt.",
            "standalone_panels_have_embedded_letters_or_titles": False,
        },
        "grid_lines": False,
        "output_policy": "Individual panels only; user assembles the multipanel figure.",
        "insertion_guidance": {"individual_panel_width_in": WIDTH_IN, "panel_height_in": HEIGHT_IN, "larger_insertion_allowed": True},
        "rendered_panels": records,
        "pdf_checks": pdf_checks,
    }
    (out / "S4_readability_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(out), "source_values": 6075, "minimum_text_pt": TICK_PT, "panels": STEMS, "checks_passed": True}))


if __name__ == "__main__":
    main()
