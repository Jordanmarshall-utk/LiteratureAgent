# Running LiteratureAgent workflows

Run these commands from the repository root after installing
`requirements-platform.txt`. The commands use `python` from the active
environment. `python literature_agent_pipeline.py --help` lists every option.

## Inputs and processing stages

The controller accepts three scientific profiles through `--domain_profile`:
`general_science`, `oxide_perovskite`, and `halide_pv`. The first two export
domain records and graphs. Only `halide_pv` supports integration with the
bundled photovoltaic database and the PCE/stability models.

The controller currently requires `--base_csv` for every stage, including
general-science extraction and processing existing outputs. Supply the bundled
CSV as shown below; doing so does not enable photovoltaic integration for
another domain.

| `--pipeline_stage` | Input | Output | Model or network requirement |
|---|---|---|---|
| `full` | Papers or search query | Extraction followed by configured integration/modeling | Text endpoint and selected retrieval services; modeling only when requested |
| `extract_batch` | Local PDF, Drive files, or scholarly search | Records, summaries, evidence, and figure crops | Text endpoint; remote sources also need network access |
| `vision_pass` | Existing figure crops and summaries | Visual evidence and summary additions | Vision endpoint; a text endpoint is used for a regenerated addendum |
| `sanitize_summaries` | Existing summaries | Cleaned summary text and metadata | Local scan; text endpoint is used to rewrite flagged non-English summaries |
| `knowledge_graph` | Existing records, ontology, and evidence | Graph tables, plots, and reports | Local processing |
| `evidence_packet` | Existing run directory and scientific query | A focused packet of source-linked evidence | Local processing |
| `integrate_and_model` | Halide-PV records and baseline CSV | Integration audit, updated dataset, and optional model outputs | Local processing; `--run_model` requests model fitting |

`--run_mode initial` starts the ordinary extraction workflow;
`expand` continues a literature search; `benchmark` selects the controller's
benchmark behavior. `reset` is an explicit reset mode. Routine resumption uses
the existing work directory and cached paper/stage/model/prompt results.
Use a new directory for a separate experiment.

### Local-PDF extraction

This example extracts a single locally available paper using the
domain-neutral schema and a running local text model:

```powershell
python literature_agent_pipeline.py `
  --pipeline_stage extract_batch `
  --base_csv data/Perovskite_database_content_all_data.csv `
  --domain_profile general_science `
  --ontology_path config/domain_packs/general_science.json `
  --test_one_paper --single_paper_source pdf `
  --single_paper_pdf_path path/to/paper.pdf `
  --disable_google_drive 1 `
  --work_dir platform_workspace/example_run
```

For web retrieval, select **Web search** in the application or use
`--single_paper_source search`, `--search_query`, and `--disable_google_drive 1`.
Use `--test_one_paper` for a single search result or `--full_literature_run`
with a bounded `--max_papers` for a batch. Select **Google Drive** in the
application to configure a collection and locally supplied OAuth files.
Drive processing can be capped with `--drive_process_all_files 0` and
`--google_drive_max_files_per_run`.

The text endpoint defaults to `http://localhost:11434/v1/chat/completions`
with `qwen2.5:3b`. Override `--llm_api_url` and `--llm_model` for another
compatible endpoint. Configure credentials locally when the endpoint needs
authentication. Vision defaults to `qwen2.5vl:3b`; use `--vision_api_url` and
`--vision_model` to change it. Cross-domain visual analysis uses the separate
`vision_pass`; the older inline-vision path is restricted to halide-PV.

The optional OCR fallback for scanned PDFs also needs the separate Tesseract
executable and the requested language data. The Python requirements install
the `pytesseract` wrapper. Put Tesseract on `PATH` or set `OCR_TESSERACT_CMD`
to its executable path; `OCR_LANG` selects the installed language data.
Without that executable, OCR cannot recover text from image-only pages.

### Process existing outputs

Use the same `--work_dir`, domain profile, and ontology as the extraction run:

```powershell
python literature_agent_pipeline.py --base_csv data/Perovskite_database_content_all_data.csv --pipeline_stage sanitize_summaries --work_dir platform_workspace/example_run
python literature_agent_pipeline.py --base_csv data/Perovskite_database_content_all_data.csv --pipeline_stage vision_pass --domain_profile general_science --ontology_path config/domain_packs/general_science.json --work_dir platform_workspace/example_run --vision_max_figures_per_paper 2
python literature_agent_pipeline.py --base_csv data/Perovskite_database_content_all_data.csv --pipeline_stage knowledge_graph --domain_profile general_science --ontology_path config/domain_packs/general_science.json --work_dir platform_workspace/example_run --knowledge_graph_out_dir platform_workspace/example_run/knowledge_graph
python literature_agent_pipeline.py --base_csv data/Perovskite_database_content_all_data.csv --pipeline_stage evidence_packet --work_dir platform_workspace/example_run --evidence_query "Which processing conditions support the reported result?"
```

General-science and oxide runs write `csv/domain_records.csv` and the
compatibility table `csv/all_records.csv`. Summaries, raw extraction responses,
evidence excerpts, and figure artifacts remain in the run directory. Graph
outputs include Neo4j import CSVs, reports, plots, and derived views.

### Photovoltaic integration and modeling

Use a separate output directory and inspect the integration audit before
using the merged data:

```powershell
python literature_agent_pipeline.py `
  --pipeline_stage integrate_and_model --domain_profile halide_pv `
  --base_csv data/Perovskite_database_content_all_data.csv `
  --work_dir platform_workspace/pv_run `
  --integration_out_dir platform_workspace/pv_integration `
  --integration_dry_run
```

Remove `--integration_dry_run` to write the merge. Add `--run_model`,
`--model_script models/pce_stability.py`, and `--model_out_dir` to fit the
PCE/stability models after integration. These new fits are separate from
the saved manuscript evaluations and do not overwrite their results.

## Scientific reasoning and graph comparisons

`--use_reasoning_layer 1` enables reasoning-policy routing around extraction
model calls. `--reasoning_policy_mode` accepts `off`, `single`, `multi`, and
`auto`. The reasoning layer changes task-specific prompts and constraints;
it does not replace the source-evidence checks.

The graph comparison script constructs graph views from the same existing
records using these policies:

- `current`: the baseline evidence-grounded graph;
- `socratic_uncertainty`: missing evidence, assumptions, and uncertainty;
- `cartesian_decomposition`: stepwise scientific relationships;
- `kantian_constraints`: schema and consistency constraints;
- `humean_evidence`: direct evidence and cautious induction;
- `aristotelian_classification`: categories and definitions;
- `hegelian_conflict_resolution`: conflicting claims and possible synthesis;
- `platonic_abstraction`: abstract principles and recurring patterns.

```powershell
python scripts/build_reasoning_policy_knowledge_graph_variants.py `
  --records platform_workspace/example_run/csv/all_records.csv `
  --ontology config/domain_packs/general_science.json `
  --work-dir platform_workspace/example_run `
  --out-root platform_workspace/example_run/policy_comparison
```

`--policies` restricts the comparison to selected policies. Optional
`--portable-formats jsonl graphml` adds portable graph exports. Scientific
directional edges describe paper-reported relationships and hypotheses;
they do not independently establish causation.

## Source-bound synthesis extraction

For source-bound photovoltaic device extraction, use the separate local-source
adapter:

```powershell
python scripts/source_first_device_extraction.py --source-manifest examples/synthesis/source_manifest.json --out-dir platform_workspace/device_prepared --prepare-only
```

The example source is synthetic and illustrates manifest validation and prompt
preparation. For real device extraction, supply a manifest with the paper's
local primary and supplementary documents and their SHA-256 hashes. The adapter
also accepts `--responses-json` for its own saved-response contract and
`--run-local` for installed `qwen2.5:7b`. Install that model with
`ollama pull qwen2.5:7b` before local inference. It does not search for papers,
merge device rows, or fit models; its outputs retain validation and source
coverage information for subsequent assessment.

### Synthesis records

The synthesis CLI is separate from the photovoltaic controller. It binds
extracted facts to source passages and uses the versioned synthesis schema.
It accepts preparation, saved-response replay, or bounded local-model modes:

```powershell
python -m literature_agent.synthesis --source-manifest examples/synthesis/source_manifest.json --out-dir platform_workspace/synthesis_prepared --prepare-only
python -m literature_agent.synthesis --source-manifest examples/synthesis/source_manifest.json --out-dir platform_workspace/synthesis_replay --responses-json examples/synthesis/responses.json
python -m literature_agent.synthesis --source-manifest examples/synthesis/source_manifest.json --out-dir platform_workspace/synthesis_local --run-local --model qwen2.5:3b --max-model-calls 1
```

The bundled example is synthetic software-test text, not a publication or an
accuracy benchmark. Replace its manifest and sources for a real experiment.
Each retrieved source is local and hash-bound to its manifest. Preparation
writes prompts without calling a model; replay checks saved annotations;
`--run-local` calls loopback Ollama. The alias
`python literature_agent_pipeline.py synthesis` accepts the same arguments.
The example selects the standard laptop's `qwen2.5:3b` explicitly. The synthesis
CLI otherwise defaults to `qwen2.5:7b`, which requires the larger model to be
installed. Use a new output directory for every preparation or extraction run.

Outputs include `extraction.json`, sample CSV, prompts/responses, analyzed text,
source coverage, and a validation report. Optional `--sqlite` exports to a new
synthesis-only database. Synthesis records are kept separate from the
photovoltaic baseline. Exit status `0` means prepared or validation-complete,
`2` means stopped by an input/configuration error, and `3` means partial or
rejected extraction. Successful software execution does not establish
independent extraction accuracy.

## Validation and reproduction scope

`python -m pytest tests -q` exercises local fixtures and mocked service calls.
It does not download model weights, authenticate to Drive, run a new literature
campaign, or establish live-provider availability. To check a configured
installation, use a small known local paper and inspect its retained evidence,
record structure, and run log before starting a larger campaign.

For the manuscript, follow
[`manuscript/docs/REPRODUCIBILITY.md`](../manuscript/docs/REPRODUCIBILITY.md).
That workflow distinguishes figure rendering from statistical recomputation
and full model refitting, and identifies the inputs available for each.
