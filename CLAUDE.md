# CLAUDE.md — SwissIsoform v2

## Project

**SwissIsoform v2** — A protein characterization pipeline. It takes a set of protein products (alternative isoforms from translation initiation sequencing, an external start table, or a FASTA), annotates each one with independent modules, and compares each isoform with its canonical. Consolidates code from three repos (`swissisoform`, `tiap`, `coTISja`).

## Pipeline contract

The pipeline has three stages, always in this order. Do not move work between them.

```
1. MODULES     each measures one thing about a protein or a locus, alone   (the slow part)
2. PROT_ANNOT  collects every protein module's result into one row per protein
3. COMPARE     pairs each isoform with its canonical; compares, scores, tags, writes
   └─ COLLECT  concatenates the chunks and shards into the two final tables
```

- **A module is one approach in its own Nextflow step, writing only its own layer.** It reads no other module's output and knows nothing about canonical versus isoform. Swapping how a module works (the fold model, a predictor, a search) means rerunning that step and what follows it (`--rerun <step>`), nothing else.
- **`PROT_ANNOT` is the global collection step. It waits for every module, mass spec included, and that wait is intended.** Never take a module out of `PROT_ANNOT`, and never add a module's columns to `prot_annot` somewhere else (in `COLLECT`, in compare) so that `PROT_ANNOT` can finish sooner. One step builds the whole row.
- **`COMPARE` is the only place that holds isoform-versus-canonical logic.** It reads protein results through `prot_annot` and the site-, genome- and peptide-keyed layers directly, and it compares, scores, tags and writes in one step. Do not split it, and do not give a module its own compare step.
- **Everything after the modules is fast, so nothing downstream needs to start early.** The slow part is the modules (mass spec search by hours). Speed work goes inside a module: how it chunks, batches and parallelises its own step. It never goes into reordering, bypassing or splitting `PROT_ANNOT`, `COMPARE` or `COLLECT`.
- **Built for thousands of protein products, end to end.** The test presets (`cheeseman_smoke`, `cheeseman_test`) check the pipeline; they are not what it is designed around.

Before changing what a step waits for or where a result is assembled, stop and ask: that is a change to this contract, not an optimisation.

## What's Built

Current state only. When something changes, update this section in place rather than appending a dated entry.

### Input: ribotish's start list (`io/starts.py`)

```
ribotish release (references.STARTS_DIR = ribotish/results/v50/release/)
  starts.parquet      one row per start per line, already filtered (8 lines, GENCODE v50)
  references.parquet  each chosen transcript's Annotated start where it isn't itself a start
  release.json        run id, gencode, commits, selection, md5 per file
    → load_starts: check gencode + md5s
    → drop starts on transcripts with no Annotated row (non-coding)
    → fold an imputed canonical into the called one at the same (Tid, InitSite)
    → pivot per line (combine_filtered_samples): present_{line}, {line}_{metric}
```

All Ribo-TISH filtering (counts, significance, dedup, canonical imputation, start-incomplete, long-read absence, one transcript per start across lines) lives in the ribotish repo; swissisoform reads its release and filters nothing. `scripts/run.py` is a thin front-end that builds a `RunSpec` and calls `runner.run()` (`runner.py`: `prepare` / `annotate` / `run`); `prepare` calls `load_starts` and records the release in `population.json`. `--starts-dir` reads another release.

### Foundation layers

| Layer | Files | What it does |
|---|---|---|
| Filtering | `filtering.py` | 5-step TIS filter (ported from coTISja) |
| Merging | `merging.py` | Cross-cell-line combine, canonical-vs-alternative pairing |
| Assembly | `assembly.py` | DataFrame → `Gene` objects: canonical selection, ORF-type mapping, `DifferentialRegion` via sequence comparison, Kozak context from the genome FASTA |
| ORF coordinates | `models.py` (`TranscriptCoordinates`), `io/gtf.py` (`load_exon_skeletons`), `coords.py` | Layer 1: one exon skeleton (5'UTR + CDS + 3'UTR) per transcript. Layer 2: `orf_exons_from_skeleton` walks it from each ORF start for `aa_len × 3` nt, skipping introns, and populates `TIS.orf_exons`, `TIS.canonical_orf_exons` and `Gene.canonical_orf_exons`. `interval_difference` / `interval_intersection` / `interval_length` derive the unique and shared regions |
| Tag layer | `tags/`, `setup/tags.py`, `modules/tags.py` | Frozen tag vocabulary + cutoffs → tri-state `isoform_tags_*` columns (see Design Decisions) |

### Annotation modules

| Module | Location | Type | What it does |
|---|---|---|---|
| Biophysics | `modules/biophysics.py` | ProteinModule | Scalar properties (pI, GRAVY, …), inline |
| Motifs | `modules/motifs.py` | ProteinModule | Positional regex hits |
| Stability | `modules/stability.py` | ProteinModule | Predicted N-terminal Protein Stability Index (PSI, 1-6) from the first 23 residues: an 8-member transformer ensemble trained on the Timms 2019 GPS screen, run in NumPy. `psi`, `psi_spread` (member disagreement) and the `nterm` scored; None under 23 residues or with a non-standard residue |
| Localization | `evidence/l1_localization/localization.py` | ProteinModule | DeepLoc lookup (precomputed) |
| Clinical | `clinical/module.py` | ProteinModule | gnomAD / ClinVar / COSMIC variants from local DBs, codon-level consequence validation |
| Mass spec | `evidence/d3_mass_spec/massspec.py` | ProteinModule | Tryptic digest + PepQuery search of isoform-unique peptides |
| Conservation | `modules/conservation.py` | SiteModule | Zoonomia 241-mammal PhyloP + PhastCons exact per-base means at the TIS codon (3 nt) and Kozak window (13 nt, strand-aware), plus unique/shared region means and enrichment (None with a negative side) |
| Conservation frame | `conservation_frame/` | SiteModule | Primate (25) + mammalian (20) reading-frame integrity over the unique region, with the shared region scored the same way as its baseline (`{clade}_shared_*`): MAF parse, per-species start-codon / frameshift / premature-stop / identity, deepest intact species from the HAL species tree (`halStats --tree`), whose Newick the `conservationframe/meta` run row keeps. Statuses `not_run` / `no_skeleton` / `no_unique_region` / `no_alignment` / `ok` |
| Variant intersection | `modules/variant_intersection.py` | SiteModule | Tags each clinical hit as isoform-unique or shared by genomic membership; emits aggregate + pathogenic-in-unique counts |
| Variant effect | `modules/varianteffect.py` | SiteModule | Per-variant ESM-C masked-marginal ΔLLR (frame-aware) + AlphaMissense, aggregated over the unique region |
| PLM VEP | `plm/module.py` | SiteModule | ESM-C per-residue constraint from cached `logP(wt)`, unique vs shared region enrichment |
| SAE features | `plm/sae.py`, `plm/sae_module.py`, `plm/atlas.py` | SiteModule | Top-K SAE on the ESM-C residual stream (default 6B layer 60), features differentially active in unique vs shared region, with ESM-Atlas term labels (aligned only for 6B) |
| Structure | `structure/module.py` | SiteModule | Cached fold lookups (colabfold-cuda models; ESMFold2-Fast default) for canonical + isoform: diff-region pLDDT, TM-score, shared-region RMSD, contacts |
| Secondary structure | `structure/sse.py` | (in Structure) | P-SEA helix/strand elements with per-type length floors (`MIN_LENGTH = {helix: 5, strand: 3}`), each tagged `unique` / `shared` / `spans` |
| Core identity, initiation context | `modules/core_identity.py`, `modules/initiation_context.py` | SiteModule | TIS metadata |
| GeneRef | `modules/generef.py` | Gene-level | External reference context, not diffed |
| Evidence scoring | `modules/scoring.py` + `evidence/<criterion>/` | — | `EvidenceScoringModule`: 16 criteria on two axes, existence (C+D) and functional (L+M+P+S). Each returns True / False / None |

`modules/conservation_homology.py` (DIAMOND/blastp homology) is dormant: kept, not wired in.

GPU precomputes land in the shared cache (`data/cache/plm_esmc`, `sae_esmc`, `structure`, keyed by `protein_hash`): from the workflow's ESMC / SAE / FOLD steps (see "Workflow and layers"), or out-of-band from `run_plm_embed.sbatch` (ESM-C embed, then the SAE encode in the same job; skip the SAE with `--skip-modules sae`) and `run_fold.sbatch` (structures). `SWISSISO_GPU_CACHE` (`paths.GPU_CACHE`) points the GPU readers and writers at another root.

Folds all run through colabfold-cuda's C++/CUDA binaries (`structure/colabfold.py`). The backend is the model's name (`structure/cfmodels.py:MODELS`: `ef2-fast`, the default; `boltz2`, `chai1`, `protenix2`, `af2`) and the name selects the binary (`cf-ef2` / `cf-af3` / `cf-af2`). One `--batch` process folds every uncached protein, from the sequence alone (`--search`, which sends sequences to a public server, is never passed), into `colabfold-<model>@5445ace` (`fold.backend_dir`). Binaries + weights come from `bash scripts/setup/build_colabfold.sh [ef2 af3 af2]` under `data/reference/colabfold-cuda/` (`SWISSISO_COLABFOLD` / `SWISSISO_COLABFOLD_WEIGHTS` override). Per-residue pLDDT is the mean over the residue's atoms. A campaign picks its model with `--fold_model <name>` (`run_workflow.sbatch <campaign> ... --fold_model boltz2`): the catalog records it, FOLD writes that model's directory and every reader takes it from `cfg.structure.backend`. `backend="esmfold2"` still reads the folds the `esm` package wrote (`esmfold2@45fe865`); nothing produces them any more.

### Workflow and layers

`workflow/main.nf` (Nextflow, driven by `sbatch scripts/slurm/run_workflow.sbatch <campaign> --select 'preset cheeseman_test'`) runs one Slurm process per module:

```
CATALOG (start list → genes, ORFs, proteins, peptides, generef; protein chunks + gene shards)
  ├─ per protein chunk: BIOPHYSICS MOTIFS STABILITY LOCALIZATION SIGNALP TARGETP DOMAINS
  ├─ per protein chunk: GPU_CACHED → ESMC → SAE, FOLD → SSE; GPU_CHUNK (→ PROT_ANNOT), GPU_ALL (→ COMPARE)
  ├─ MASSSPEC_SEARCH (dataset × peptide chunk) → MASSSPEC_COLLECT (PSMs + every protein's digest)
  ├─ per protein chunk: PROT_ANNOT (one row per protein from its own layers)
  ├─ per gene shard: VARIANTS (+ AlphaMissense) INITIATION CONSERVATION CONSERVATIONFRAME
  └─ COMPARE (per shard) → COLLECT (workflow/collect.py) → prot_annot.parquet + all_paired.parquet
```

Each module writes only its own **layer** (`src/swissisoform/layers/`): `FeatureData` / `TrackData` / `VariantData` / `ScalarData` / `PairData` rows keyed by `protein_hash`, genome position or site, through `LayerStore`, with a status per key (`ok` / `no_data` / `not_run`). No module reads another module's output.

- **`prot_annot.parquet`** (`layers/prot_annot.py`): one row per protein with its identity (genes, TIS ids, roles), each protein module's dict (JSON, plus readable scalar columns and a status), its mass-spec digest with PSM evidence and `searched` flags, and its ESM-C / SAE / fold / SSE status. Genome-keyed layers stay out (they describe a locus, not a protein).
- **COMPARE** reads protein modules from `prot_annot` and site-level layers directly (`compare/layered.py`, `workflow/steps.py:compare_shard`), and holds every canonical-vs-isoform rule. Mass spec's ORF logic (diagnostic peptides, uniqueness, validation) is `compare/massspec.py:MassSpecCompare`.
- **GPU results are process outputs** (`workflow/gpu.py`, `swissiso gpu link|merge|persist`): GPU_CACHED links each chunk's entries from the shared cache into a root and counts what is missing; ESMC / SAE / FOLD run only on chunks with missing entries, each writing a root of its own (and putting what it computed into the shared cache); GPU_CHUNK overlays them per chunk and GPU_ALL across chunks. Consumers read their root through `SWISSISO_GPU_CACHE`. `--gpu false` runs no GPU step: the roots hold what the cache has.
- **FASTA-only:** `--select 'fasta /abs/path.fa'` builds a protein-only catalog (`write_fasta_catalog`): no shards or peptides, so COLLECT publishes `prot_annot.parquet` alone, with `input_labels` from the FASTA headers.
- **External starts:** `--select 'external-starts /abs/path.tsv [--keep-starts /abs/keep.csv] [--transcript-override GENE=ENST…]… [--evidence /abs/manifest.csv]'` builds a full catalog from another caller's start codons (the table `run_external_starts.py` reads, below) instead of the start list, so every module, genome-keyed ones included, runs on them. The options are `run_external_starts.py`'s `--select` / `--transcript-override` / `--evidence` through the same `external_tis.load_external_starts` (the row filter is `--keep-starts` here, as the workflow's `--select` already means the input mode); paths must be absolute, predict files in the manifest included. The placed rows, evidence columns included, become the catalog's `starts.parquet`, which later steps re-assemble from, so no step re-reads the table or the predict files; the evidence samples become the run's cell lines. `catalog.json` records the table and options under `population.starts`; the placement audit lands beside the outputs. Without `--evidence`, expression stays None.

`scripts/run.py` still runs the same modules in one process for small runs. Work files live in `data/nextflow/<campaign>/`, outputs in `data/output/<campaign>/`.

### External start sites and offline export

- **`scripts/run_external_starts.py`** (and `run.py --external-starts`, the same placement and options as a workflow input mode) runs the pipeline on start codons from outside our Ribo-TISH calls (a MAF-like position table, e.g. a screen's design library). `io/external_tis.py` derives each start's `GenomePos` / `Start` / `AASeq` on its GENCODE transcript (override → same ENST at the GTF's version → the gene's MANE when retired; kept only if the codon is exonic and matches), imputes the canonicals, and the rows enter `runner.run` as `restricted_df`. The start list is never read. Without `--evidence` (Ribo-TISH predict files, matched by genomic site) the rows carry no read evidence, so expression criteria are None. Writes `external_tis_rows.csv` + `external_tis_placements.csv` into the run dir; `export_structures.py --run <run>` re-assembles from the former.
- **`scripts/export/export_static_html.py`** renders a staged site (`prepare_deploy.sh` output) into one offline HTML file: every page from the Flask test client, in its own iframe, with runtime fetches embedded and pages gzipped. For sharing a run without a Railway deploy.

### Not built

- **Full end-to-end on all 6 cell lines.**
- **Cross-validation against published Ribo-seq** (`crossval.py`): dropped, because the available human datasets are cross-species, gene-list-only, or lack GRCh38 coordinates. The replacement is feeding published human Ribo-seq in as additional upstream *inputs*, which is its own unscoped workstream.

## Design Decisions & Gotchas

Rules the code alone won't teach. Build history lives in `git log`, not here.

**Input (the start list)**
- `io/starts.py` is the only bridge from ribotish. Nothing else reads `starts.parquet`; anything that needs the start list (exports, the workflow catalog, generef) calls `load_starts`. Read the release (`<run>/release/`), not `<run>/starts/<selection>/`: ribotish names the release as its downstream interface, and only it carries `release.json` with file md5s.
- The release's GENCODE must match swissisoform's references (`references.GTF` etc., v50); `load_starts` refuses another release.
- Initiation efficiency is ribotish's (`{line}_InitiationEfficiency`), never recomputed here, so the two repos cannot define it differently. None where ribotish has none (no gene RNA-seq reads).
- `references.parquet` rows count as `present_{line}` (`{line}_Role = "reference"`), as imputed canonicals always did. Imputed rows carry no p-values, so they never count toward D1.
- External starts (`run_external_starts.py`, `run.py --external-starts`) bypass the start list through `RunSpec.restricted_df`, and still use swissisoform's own canonical imputation (`io/canonical.py`) and `sourceresolve/mrna.py`.

**Coordinates and canonicals**
- Genomic coordinates are **0-based half-open, plus-strand** throughout (`TranscriptCoordinates`, `coords.py`). mRNA-order concerns live in the walker (`orf_exons_from_skeleton`), not in the data.
- Each TIS's `canonical_protein` comes from **its own transcript's** Annotated row (`_build_canonical_by_tid` in `assembly.py`), not the gene-level longest: Ribo-TISH classifies ORF type relative to each transcript's CDS. `Gene.canonical_protein` stays the gene-level longest. Protein modules run on each TIS's own canonical too (`site.canonical_annotations`), so every `canonical_*` and `cmp_*` column describes the protein the differential region is cut from.
- Clinical fetchers always return `protein_pos=None`. HGVSp is canonical-frame, which is wrong for alternative TIS, so `ConsequenceValidator` is authoritative.

**Not evaluable ≠ absent**
- A value that couldn't be computed is `None`, never `False` or `0`. Keep statuses like `not_run` distinct from `no_hits`. Turning "could not evaluate" into "evidence absent" is the failure the tag layer (issue #30) exists to remove.

**Runs and campaigns**
- `run_workflow.sbatch <campaign>` namespaces the work dir (`data/nextflow/<campaign>/`) and every output. `-resume` reuses a finished task whose inputs and command line are unchanged; it does not see the Python code a task runs. After a code, config or gene-set change, use a new campaign name or `--rerun <step>` (that step and everything after it).
- GPU results (ESM-C, SAE, folds) are keyed by `protein_hash` and shared between campaigns. A step that reads a missing one still finishes, recording `status="no_cache"`; the holes show as `frac_no_cache_*` in `merge_report.tsv`.
- Mass spec searches only isoform-unique diagnostic peptides (`collect_unique_peptides`: the isoform's diagnostic digest minus its canonical's), against the spectra libraries in `data/reference/pepquery/spectra/<dataset>/`: Deep_29 and GTEx mirrored by `python -m swissisoform.setup.databases pepquery-spectra` (~196 GiB), CCLE and Deep_6 indexed from raw files by `scripts/setup/build_spectra_library.sh <dataset>`. An unstaged dataset falls back to PepQuery's on-demand download.
- PepQuery sets a dataset's tolerances and labels only when it downloads it (`-b`), never for a local folder (`-ms`). Each library's settings live in `evidence/d3_mass_spec/libraries.py`; a library without an entry is refused. TMT libraries are searched with the label fixed on lysine and variable at the N-terminus, since an acetylated N-terminus cannot carry it.
- PepQuery's `confident` is per spectrum and shuffled peptides get it about as often as isoform-unique ones, so it never counts as evidence. `validated` means `is_reproduced` (`evidence/d3_mass_spec/massspec.py`): two runs of one dataset, score ≥ 30, mass errors within 3 ppm. D3 needs two such peptides and is None when the isoform has fewer than two unique ones. Adding a library or changing its settings means re-measuring the rule on shuffled peptides.

**Scoring naming (CDLMPS)**
- Criteria are named C/D/L/M/P/S all the way through `ScoringConfig` fields (`c1_pident_min`, `p1_plddt_threshold`, …). **The E/F axis is not criterion numbering and stays**: `"axis": "E"/"F"`, `EXISTENCE_CRITERIA` (C+D) / `FUNCTIONAL_CRITERIA` (L+M+P+S), and the `isoform_scoring_{existence,functional}_*` columns are the two-score framing the site renders.

**Tag layer** (additive, beside `EvidenceScoringModule`, which it never touches)
- Output: `isoform_tags_states` (struct of bool; **null = not-evaluable**), `isoform_tags_citations`, `isoform_tags_registry_version`, `isoform_tags_registry_sha256` (content hash of the tag definitions; `workflow/collect.py` refuses a campaign mixing two builds of one version).
- The registry is **provisioned reference data** in `data/reference/tags/<version>/`, built by `python scripts/setup/build_tag_registry.py --version <v> --cutoffs config`. `v4` is the default: it and distributions v4 were frozen from `full_catalog_20261009`, the genome-wide rerun after the M1 sign flip and gate (2a48f89) and the variant/PepQuery fixes, and v4 carries per-ORF-type cutoffs. `v3` (from the Aug-12 `full_catalog`) stays marked **provisional** and is kept only as the record of earlier runs. `distributions.DEFAULT_VERSION` and `tags.registry.DEFAULT_VERSION` are the two defaults; every reader and builder takes one of them. `v1` is a historical artifact: rebuilding `--version v1` against today's table would emit reviewed contents under the v1 name.
- All sixteen criteria are `derived` tags that call the criterion's own scorer, so they equal the criterion **by construction**. Derived tags fire at the scorer's `ScoringConfig`; a registry `cutoff_overrides` entry is logged, not applied, so a tag and its criterion can never disagree (v3's swept S3 cutoff had given 7 of 50 cheeseman50 rows two S3 answers). Threshold forms dropped gates on 5 of 13 criteria.
- `--cutoffs config` reproduces today's scoring exactly, so build it first: a calibration finding must never be confusable with a wiring bug. Under `--cutoffs distribution`, D1/D3 land between integers and need cutoffs chosen on the integers.
- Firing-time guards apply to every registry version without a rebuild: a `*_ratio` with a `*_shared` sibling is NA where shared ≤ 0 (a negative denominator inverts it); unique-region constraint metrics are valid only off `NO_CANONICAL_BASELINE_ORFS`, M1's own gate, and `Tag.label_for(orf_type)` names the unique region "extension" / "lost region" / "ORF" by ORF type and reads "gained" as "lost" on truncations; a `*_changed` bool with one side present is a change, not-evaluable only when the predictor did not run. Registries carry a per-ORF-type `cutoff_by_stratum` from the sweep (`choose_cutoffs_by_stratum`); the registry builder refuses a candidate table that wasn't re-swept against the distributions version it builds from.
- Tags run **last, over the finished frame** (`runner.annotate` → `_attach_tags`). A **missing registry warns and emits nothing** rather than failing the run.

**Stability model**
- The ensemble is **provisioned reference data** in `data/reference/stability/<version>/` (`model.npz` + `manifest.json`; `SWISSISO_STABILITY_DIR` moves it). Provision it with `setup_databases.py stability`, which trains rather than downloads — drop the Timms 2019 GPS screen CSV in `data/reference/stability/raw/` first and run it on a GPU node; it refuses to train on CPU. It wraps `scripts/setup/build_stability_model.py`, which you can also call directly. A missing model warns and scores every protein None.
- Inference is NumPy so the annotation env needs no torch. `tests/test_stability.py::test_matches_torch` is the only thing holding the NumPy forward pass to the PyTorch model; it skips without torch, so run it in the `[esm]` env after touching either side.
- The split is by gene and the manifest's `held_out` metrics are from genes never trained or tuned on. `cmp_stability_psi_delta` (isoform minus canonical) is the quantity the model was selected for. PSI describes the N-terminus as translated, initiator Met included; it is not a half-life and says nothing about processing after methionine excision.

**Validation**
- The canonical validation set is `cheeseman13` (`presets/cheeseman13.toml`; `python scripts/run.py --preset cheeseman13`). Integration is gated by the snapshot harness `tests/regression/snapshot_paired.py` (`capture` / `compare` on `all_paired.parquet`), not by pytest, which covers fast unit tests only.

## Documentation

| Document | Path | Purpose |
|----------|------|---------|
| Methods | `docs/methods/methods.typ` (+ `methods.bib`) | Publication-ready paper methods section (typst source; renders to `methods.pdf`) |
| Reviews | `docs/reviews/` | Code-review / gap-analysis documents from external reviewers |
| Architecture (current state) | `docs/architecture/` | Code-grounded descriptions of subsystems **as they exist** — no planned changes |
| Plans | `docs/plans/` | Feature/integration plans, each written **against** an architecture doc |

## Working Convention: Scope Before Plan

**Before designing or integrating any new feature, first write down what the
relevant part of the codebase *currently does* — then, and only then, plan the
change.** This separation is mandatory and keeps "what is" from getting tangled
with "what we want."

Two-step workflow:

1. **Scope (current state) → `docs/architecture/`.** Document the existing
   subsystem the feature touches. Rules:
   - Describe **only what exists today**. No proposed changes, no "we should,"
     no aspirational behavior. Planned work goes in step 2, never here.
   - **Ground every claim in code** with `file:line` references so the doc is
     reproducible and checkable against source.
   - Include **how to reproduce/regenerate** any artifact described (the exact
     command), and the **columns/schema** of every file the subsystem produces.
   - Date the doc and note the commit/baseline it was verified against.
   - Prefer updating an existing architecture doc over forking a new one.

2. **Plan (proposed change) → `docs/plans/`.** Only after the scope doc exists.
   The plan references the architecture doc, states the goal, the chosen
   insertion point(s), trade-offs, and the concrete edits. Keep current-state
   facts in the architecture doc; the plan links to them rather than restating.

Rationale: scoping first surfaces the real seams and constraints (where data is
available, what invariants hold) before committing to a design, and produces a
durable, reproducible reference that outlives any single change.

Worked example: `docs/architecture/upstream_filtering_and_dedup.md` scopes the
filter → merge → dedup pipeline (current state) ahead of the splice-aware
filtering feature, whose plan will live in `docs/plans/`.

## Source Repos (Read-Only Reference)

| Repo | Path | What It Contributes |
|------|------|---------------------|
| swissisoform v1 | `../swissisoform/` | BED parsing, translation, mutations, genome handling |
| TIAP | `../tiap/` | Modular annotation pipeline (14 modules), pipeline.py pattern |
| coTISja | `/lab/barcheese01/smaffa/coTISja/` | Ribo-TISH filtering, Kozak, expression normalization |

## Input Data

The start list: ribotish's release at `references.STARTS_DIR` (read in place, never copied).

Reference genome, GENCODE v50, matching the release (download with `bash scripts/setup/download_references.sh`):
- `Gencode_v50_GRCh38.primary_assembly.genome.fa`, `gencode.v50.pc_translations.fa`, `gencode.v50.primary_assembly.annotation.gtf`

## Development

```bash
eval "$(conda shell.bash hook)" && conda activate swissisoform-v2
uv pip install -e ".[dev]"
```

## Architecture

- **Input:** ribotish's release, `starts.parquet` + `references.parquet` (see "Input")
- **Pipeline:** Read start list → Assemble → Annotate (canonical + isoform) → Compare → Serialize
- **Domain objects** in `models.py`: `TranslationInitiationSite`, `Gene`, `DifferentialRegion`, `VariantAnnotation`
- **Modules** expose `annotate(protein) -> dict` (protein modules), `annotate_site(site) -> dict` (site modules) or `annotate_by_gene(name) -> dict` (generef); in the workflow each writes a layer (see "Workflow and layers")
- **Wiring layer** in `pipeline.py`: `AnnotationPipeline` orchestrates ProteinModules on canonical (per-gene) + isoform (per-TIS), SiteModules per TIS, GeneModules per gene
- **Comparison** in `compare/comparator.py`: `Comparator` computes scalar deltas, categorical changes, and the positional subset of hits in the differential region (`hits_in_diff_region`); `compare/paired.py` holds the static `PairedComparison` helpers
- **Serialization** in `io/parquet.py`: round-trip TIS ↔ DataFrame ↔ Parquet

### Annotation → Comparison Design

Per-protein modules run **symmetrically on both canonical and isoform proteins**. A final comparator layer diffs the results.

```
Path 1: Annotate → Compare (per-protein modules)
  canonical_protein → [biophysics, motifs, localization, clinical, conservation] → canonical annotations
  isoform_protein   → [biophysics, motifs, localization, clinical, conservation] → isoform annotations
                                                                                       │
                                                                        comparator ◄───┘
                                                                        ├─ scalar deltas (Δ_pI, location_changed)
                                                                        └─ positional subset (hits in diff region)

Path 2: Gene-level context (no comparison, not diffed)
  gene_name → generef → attached as reference context
```

### Annotation Types

Modules produce two kinds of output:

- **Scalar** — whole-protein aggregate, no position (pI, GRAVY, localization prediction). Compared via delta.
- **Positional** — per-coordinate hits with `pos`/`end` fields (motif matches, variants, conservation per-residue). Compared via subset to differential region coordinates.

**Rule:** everything that CAN be stored per-coordinate SHOULD be. Scalars are only for inherently whole-protein properties. Counts and densities derived from positional hits are computed by the comparator from the filtered hit list, not stored in the module output.

### Differential Region Coordinates

- **Extensions:** `isoform[0 : delta_aa]`
- **Truncations:** `canonical[0 : abs(delta_aa)]` (the lost region)
- **uORFs/altORFs:** entire isoform (no shared region)

## Module Contract

All modules must:
1. Define `MODULE_NAME`, `OUTPUT_COLUMNS`, `SCOPE` as class attributes
2. Read no other module's output: anything that compares canonical and isoform, or combines modules, belongs in compare
3. Give every site a result (the pipeline never drops sites)
4. Use `None` for values that can't be computed

**ProteinModules** additionally:
- Implement `annotate(protein: str) -> dict[str, Any]` as a pure function
- The wiring layer calls this on canonical (→ `gene.canonical_annotations[MODULE_NAME]`) and each isoform (→ `tis.isoform_annotations[MODULE_NAME]`). Anything that needs the canonical, ORF type or differential region is compare's (e.g. `MassSpecCompare`)
- Output format:
  - **Scalar**: plain values (float, str, bool)
  - **Positional**: `{"hits": [{name, pos, end, ...}, ...], "summary": {...}}`

**SiteModules** additionally:
- Implement `annotate_site(site: TranslationInitiationSite) -> dict[str, Any]`
- Use when the module needs TIS metadata (orf_type, kozak_context) beyond just the protein sequence
- Only ever run on TIS sites (never on canonical proteins)

**Rule:** everything that CAN be stored per-coordinate SHOULD be. Scalars are only for inherently whole-protein properties. Counts and densities derived from positional hits are computed by the comparator from the filtered hit list, not stored in the module output.

## Tests

```bash
# Unit tests (gpu/network markers excluded by default; integration is the cheeseman13 snapshot harness)
pytest

# Single module
pytest tests/test_biophysics.py -v
```

## Code Style

- Linter/formatter: `ruff` (line length 100, Google docstrings)
- Type annotations required
- Tests: `pytest` with synthetic fixtures in `conftest.py`
- Module names are single words (no underscores) to avoid Parquet column prefix ambiguity

### No generated `*.md` reports

**Export and build scripts write data, never a prose `report.md` / `summary.md`
companion.** Print the summary to stdout if a human wants it at run time; the
artifact on disk is the CSV/TSV/parquet.

A generated markdown file is a second copy of numbers that already live in the
data file, and it goes stale the moment the data file is edited by hand — which
is routine here, since `tag_candidates.csv` carries a human `decision` column.
Two artifacts then give two answers to the same question and nothing says which
is current. Removed on this basis: `tag_review.md` (`tags/candidates.py`) and
`feature_catalog_summary.md` (`export_feature_catalog.py`).

This does not cover **hand-written** docs (`docs/architecture/`, `docs/plans/`,
this file) or machine-readable provenance sidecars (`_setup.json`,
`merge_report.tsv`) — those are the right way to record the same facts.

### Reuse before you add

Before writing a helper, grep for one that already exists and import it. A
second copy of `_sha256` or a path resolver is not free: the copies drift, and a
fix lands in one of them. Shared spellings and magic strings belong in one
module that both sides import — `metrics.LEN_SUFFIX` is the worked example,
after the profiler and the runtime disagreed about `__len` and silently shipped
a tag that could never fire.
