# Data inputs and provenance

## Photovoltaic baseline

`Perovskite_database_content_all_data.csv` is the bundled baseline used by the
halide-perovskite photovoltaic workflow. General-science, oxide-perovskite,
and synthesis outputs use separate schemas and are not appended to this table.

The baseline originates from the [Perovskite Database Project](https://www.perovskitedatabase.com/).
Cite the database description independently of this software:

Jacobsson, T. J., Hultqvist, A., García-Fernández, A., et al. *An open-access
database and analysis tool for perovskite solar cells based on the FAIR data
principles*. Nature Energy **7**, 107–115 (2022).
[doi:10.1038/s41560-021-00941-3](https://doi.org/10.1038/s41560-021-00941-3).

The [upstream data notice](https://www.perovskitedatabase.com/How_to_cite)
and [archive repository](https://github.com/Jesperkemist/perovskitedatabase_data)
identify the database data as CC BY 4.0 unless otherwise noted. Preserve the
database attribution and identify the data snapshot used in an analysis.
The upstream [Zenodo archive](https://doi.org/10.5281/zenodo.5834698) provides
version-specific records; an exact upstream archive version for this bundled
CSV is not asserted here.

Bundled file SHA-256:

```text
da66a634e9106e58ce4d012558d468bc2f19b95987f149fb9c5d208d363ea67a
```

This identifies the exact repository input without treating a changing live
database as the same snapshot.

## Manuscript and historical inputs

Current manuscript figure tables, saved predictions, supplementary data,
and provenance are under [`manuscript/`](../manuscript/README.md).

`data/figure5/` retains an earlier SHAP-analysis snapshot. Its grouped
contributions, choice-bundle tables, plotting context, formulation summaries,
and validation metadata reproduce the historical figures described in
[`scripts/FIGURE5_REPRODUCTION.md`](../scripts/FIGURE5_REPRODUCTION.md).
It is separate from the current manuscript analysis and does not contain the
complete raw modeling predictor table.

Local source papers, retrieval credentials, runtime evidence packets, caches,
and new campaign outputs remain outside source control. Their absence does
not prevent rendering the figures from the included manuscript tables.
