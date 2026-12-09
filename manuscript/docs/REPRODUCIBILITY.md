# Reproduction

Use Python 3.11 or later. From the repository root, install the manuscript
dependencies and validate the released data:

```powershell
python -m pip install -r manuscript/requirements.txt
python manuscript/scripts/validate_release.py
python manuscript/scripts/reproduce_comparisons.py --check
```

Validation reconciles figures, source tables, saved predictions, publication
groups, folds, predictor membership, and file checksums. Statistical comparisons
are recomputed from saved predictions without fitting new estimators.

## Individual Python-rendered panels

```powershell
python manuscript/scripts/plot_stability.py
python manuscript/scripts/plot_normalized_stability.py
```

`plot_stability.py` renders Figure 5a and 5b from their final canonical-publication
estimate tables. Each panel contains six endpoints and two database series.
The tables retain asymmetric confidence bounds, target and feature definitions,
population counts, and hashes of prediction/fold sources.

`plot_normalized_stability.py` renders Figure S4a and S4b separately. It uses
the nine normalization scenarios and 675 records per scenario already present
in `source/data/`. Panels are 4.5 by 4.1 inches with 11-point ticks, categories,
and legend text and 12-point axis labels. Grid lines are disabled. Panel B
retains a dashed reference at perfect agreement. Outputs are 600-dpi PNG,
editable SVG, vector PDF, plotted-value CSVs, and a source-parity report.

The S4 check verifies all 6,075 distribution values, boxplot quartiles, medians,
1.5-IQR whiskers, and 18 ranking coordinates. It does not recalculate the
normalization or fit a model. Both commands write separate outputs under
`manuscript/build/`; use `--help` for output-directory options.

## OriginPro panels

The retained editable Origin projects support the PCE, SHAP, and system-benchmark
panels. Rebuilding them requires Windows, licensed OriginPro, its Python bridge,
Times New Roman, and Edge or Chrome for export:

```powershell
python -m pip install -r manuscript/requirements-origin.txt
python manuscript/scripts/build_manuscript_plot.py all --dry-run
python manuscript/scripts/build_figs6_benchmark_origin.py all --dry-run
```

The benchmark builder keeps its stable analysis filename; its panels belong to
Figure S5 in the current manuscript. Source IDs `figs6c_benchmark` and
`figs6d_benchmark` correspond to S5d (token F1) and S5c (verbosity), respectively.
The independent S4 Python renderer is the active S4 export command.

Builders read `manuscript/source/` and write to `manuscript/build/`. Run `--help`
for the selected builder and inspect newly rendered files before replacing
the retained figure assets. Desktop-specific Origin export has not been
reexecuted by the portable validation command.

## Manually designed graphics

Figures 1, 2, 4a, and 6 are manually designed diagrams identified in
`figures/AUTHOR_GRAPHICS.csv`. The source data and graph counts are included;
final editable layout masters are outside this repository. Figure 7's retained
three-path scientific diagram is a source component for manual layout.
The figure indexes identify 19 independent plot/diagram components. They do
not assemble a manuscript page or multipanel figure.

## Models and external inputs

`models/pce_stability.py` and the snapshot under `models/frozen/` contain model
implementations. The 278-feature inventory, 113 numeric/165 categorical typing,
target definitions, saved predictions, and fold assignments are retained.
The 124-record sensitivity comparison uses 2,000 normalized-publication cluster
bootstrap replicates with seed 42 and leaves the 125-record primary evaluation
unchanged.

Refitting and acquisition require the source datasets or publications identified
by the analysis records, plus access to the configured external services.
The record-level graph and private source-document locators are not public
inputs. Graph aggregates and representative relationship records support the
displayed scientific summaries. Entries under `source_records/` identify
archived source records; they do not provide the underlying private documents.
