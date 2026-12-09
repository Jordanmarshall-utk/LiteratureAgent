# LiteratureAgent

LiteratureAgent collects scientific papers, extracts structured records with
source evidence, checks record quality, and builds directed knowledge graphs.
The halide-perovskite photovoltaic workflow also supports power conversion
efficiency (PCE) and stability modeling. General-science and oxide-perovskite
profiles retain domain-specific records and evidence without applying
photovoltaic models to unrelated research.

## Workflows

| Workflow | Entry point | Required input |
|---|---|---|
| Browser application | `Launch_LiteratureAgent.cmd` or Streamlit | Domain profile and a local model or configured compatible endpoint |
| Literature extraction | `literature_agent_pipeline.py --pipeline_stage extract_batch` | Search query, Google Drive collection, or local PDF |
| Vision and summary processing | `--pipeline_stage vision_pass` or `sanitize_summaries` | Existing run directory; vision also needs a vision model |
| Knowledge graphs and policy comparisons | `--pipeline_stage knowledge_graph` or the graph scripts | Extracted records, ontology, and supporting evidence |
| Focused evidence retrieval | `--pipeline_stage evidence_packet` | Existing run directory and a scientific query |
| PCE and stability analysis | `--pipeline_stage integrate_and_model` | Halide-PV records and the baseline database |
| Source-bound device extraction | `scripts/source_first_device_extraction.py` | A hash-bound manifest of local primary/supplementary documents |
| Source-bound synthesis extraction | `python -m literature_agent.synthesis` | A manifest of local source documents |
| Manuscript reproduction | `manuscript/scripts/` | Included figure tables, specifications, and saved analysis outputs |

The [workflow guide](docs/WORKFLOWS.md) provides commands and explains the
inputs, outputs, and external-service requirements for each mode.

## Install and run

On Windows, run `Setup_LiteratureAgent.cmd` once, then
`Launch_LiteratureAgent.cmd`. Setup installs dependencies and downloads the
selected Qwen text and vision models through Ollama. A source checkout can use
an installed Python; a complete Windows distribution can include a portable
runtime and the official Ollama installer. Model weights are downloaded during
setup and are not stored in this repository.

For manual setup with Python 3.12:

```powershell
py -3.12 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-platform.txt
./.venv/Scripts/python.exe -m streamlit run literature_agent_platform/app.py
```

The browser application opens at `http://127.0.0.1:8501`. See the
[platform guide](docs/STANDALONE_PLATFORM_GUIDE.md) for model profiles,
settings, runtime storage, and Windows packaging. For another scientific
field, start with General science and the
[domain customization guide](docs/CUSTOMIZING_FOR_A_NEW_DOMAIN.md).

Use `python literature_agent_pipeline.py --help` for all controller options.
Live extraction needs a running text-model endpoint; visual analysis needs a
vision-model endpoint. Web retrieval uses external scholarly services. Google
Drive additionally needs locally supplied OAuth credentials. Existing-output
graph builds, saved-response synthesis replay, and figure rendering can run
without a model endpoint.

## Manuscript materials

The [manuscript directory](manuscript/README.md) contains the figure source
panels, editable assets, exact plotting tables, supplementary data, data
adjudication, and publication-grouped evaluation results. Panels are supplied
individually for manual assembly. See the
[reproduction instructions](manuscript/docs/REPRODUCIBILITY.md),
[analysis description](manuscript/docs/ANALYSIS.md), and
[figure inventory](manuscript/figures/AUTHOR_GRAPHICS.csv).

Rendering figures from saved tables and refitting models are separate tasks.
The reproduction guide identifies which inputs are included and which analyses
need additional local source data. SHAP explains a fitted model; it does not
measure held-out performance or establish causal effects.

The earlier SHAP analysis under `data/figure5/` is retained for historical
reproducibility. Its [documentation](scripts/FIGURE5_REPRODUCTION.md)
identifies that scope. Use `manuscript/` for the current manuscript sources.

## Repository layout

| Path | Purpose |
|---|---|
| `literature_agent_pipeline.py` | Retrieval, extraction, and resumable processing controller |
| `literature_agent/` | Domain contracts, scientific reasoning policies, and synthesis extraction |
| `literature_agent_platform/` | Local application, settings, and run management |
| `models/pce_stability.py` | PCE and stability model implementation |
| `config/` | Ontologies, domain profiles, output contracts, and graph schemas |
| `data/` | Baseline photovoltaic data and separately identified historical figure inputs |
| `scripts/` | Reusable campaign, graph, analysis, and Windows distribution tools |
| `manuscript/` | Manuscript figure sources, scientific data, and reproduction tools |
| `tests/` | Automated runtime, modeling, and data-contract checks |
| `third_party/licenses/` | Dependency notices |

Credentials belong under `secrets/` or in files selected in Settings. Browser
runs use `platform_workspace/` by default; the Windows launcher uses a runtime
directory under `%LOCALAPPDATA%/LiteratureAgent`. These local files are excluded
from Git. [Data provenance](data/README.md) identifies the baseline database
and its attribution.

## Validation

```powershell
python -m pip install -r requirements-dev.txt -r manuscript/requirements.txt
python -m pytest tests -q
python manuscript/scripts/validate_release.py
```

The automated suite uses local fixtures and mocked external services. It
checks code behavior and file consistency; it does not perform a new live
literature campaign or independently repeat the scientific validation study.

## Citation and rights

See [citation information](docs/CITATION.md) and
[software and data rights](docs/RIGHTS.md). No software license has been
designated for this repository. Third-party software, model weights, source
publications, and underlying data retain their own terms.
