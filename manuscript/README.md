# Manuscript figures and supporting data

This directory contains the scientific source tables, saved predictions,
evaluation partitions, figure components, and validation tools for the
LiteratureAgent manuscript. Numerical results use the repaired October 2026
analysis and final canonical-publication uncertainty estimates. Figure numbers
follow the December 2026 manuscript: the directional-claim diagram is Figure 7
and the system benchmark is Figure S5.

The 19 supplied plot and diagram components comprise ten main-text and nine
supplementary panels. Each component is supplied separately for manual figure
assembly. Figure S4 uses the grid-free December 2026 exports with 11-point labels
and 12-point axis text.

## Directory contents

- `figures/`: individual panel exports, editable sources, figure indexes, and
  legends. `AUTHOR_GRAPHICS.csv` identifies manually designed graphics whose
  final editable masters are outside this repository.
- `source/data/`: numerical plotting inputs and shared scientific tables.
- `source/specifications/`: plotting definitions and current figure numbers.
- `source/graph_assets/`: graph aggregates and representative relationships.
- `analysis/`: estimates, saved predictions, split membership, verified folds,
  stability alternatives, and dependency records.
- `data_adjudication/`: the 173-field evidence assessment, typed corrections,
  eligibility decisions, and publication-identity mappings.
- `supplementary_data/`: Data S1 and its companion files, plus the complete
  Data S2 predictor inventory.
- `scripts/`: plotting, statistical comparison, and validation commands.
- `provenance/`: source identities, release transformations, and figure scope.

## Validation and plotting

From the repository root:

```powershell
python -m pip install -r manuscript/requirements.txt
python manuscript/scripts/validate_release.py
python manuscript/scripts/reproduce_comparisons.py --check
python manuscript/scripts/plot_stability.py
python manuscript/scripts/plot_normalized_stability.py
```

The final two commands render individual Figure 5 and S4 panels. S4 exports
are 4.5 by 4.1 inches, with editable SVG, vector PDF, and 600-dpi PNG outputs.
The S4 command needs no OriginPro installation and uses the released nine-scenario,
675-record source cohort. Generated files go into `manuscript/build/`.

[Reproduction instructions](docs/REPRODUCIBILITY.md) describe optional OriginPro
workflows and the data needed to refit models.
[Analysis definitions](docs/ANALYSIS.md) explain the populations, uncertainty
estimates, and scientific interpretation limits.

## Figure identities and scientific scope

`figures/ALL_FIGURES.csv` supplies current figure membership and asset paths.
Stable analysis IDs retain their original names: `figs5_reasoning_graph` now
corresponds to Figure 7, and `figs6*_benchmark` correspond to Figure S5. The
benchmark's verbosity panel is S5c and token-F1 panel is S5d.

Figures 1, 2, 4a, and 6 are manually designed diagrams. Their scientific source
tables are included; final editable layout masters are not available here.
Dense SHAP SVG/PDF exports contain the complete raster rendering, while their
Origin projects retain editable plot data. Figure 5 and S4 SVG/PDF exports
retain vector graphics.

The current SHAP cohort contains 21,426 records from 4,080 publication groups,
with 278 predictors and 218 scientific groups. The primary Figure 3 evaluation
uses fixed publication-aware tests. The row-random diagnostic is a separate
comparison with publication overlap. Figure 5 retains the final 24 selected
estimates and confidence intervals; Table S10 reports all 33 outcome/input-set
comparisons. These statistical checks use saved outputs and do not rerun
publication acquisition or fit new models.
