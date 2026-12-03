#!/usr/bin/env nextflow
/*
 * swissisoform annotation as a Nextflow workflow (docs/plans/nextflow_annotation.md, stage 1).
 *
 * Every process calls the swissisoform package; the science lives there. This file
 * only says what runs on what unit, with which resources, and what waits for what:
 *
 *   CATALOG ─► protein chunks, peptide chunks, gene shards, proteins.fa
 *     ├─► ESMC (GPU) ─► SAE (GPU) ─► VARIANTS (COMPARE reads the esmc/sae layers)
 *     ├─► FOLD (GPU) ─► SSE (per FOLD chunk) ─► COMPARE (structure from the fold, sse layers)
 *     ├─► BIOPHYSICS, MOTIFS, LOCALIZATION, SIGNALP, TARGETP, DOMAINS (per protein chunk) ─┐
 *     ├─► INITIATION, CONSERVATION, CONSERVATIONFRAME (per shard) ─────────────────────────┼─► COMPARE (per shard) ─► MERGE
 *     └─► MASSSPEC_SEARCH (peptide chunk × dataset) ─► PEPQUERY_COLLECT ────────────────────┘
 *
 * LAYERS writes every step's layers as one store, <campaign>/layers/: the positional
 * data the website and the MCP read. The GPU caches stay where they are, read in place.
 *
 * One process per module (modules/steps.nf, included under each module's name).
 * Only the modules that read a GPU cache wait for the GPU processes; everything
 * else starts as soon as the catalog exists.
 *
 *   nextflow run workflow/main.nf -profile slurm --campaign <name> --select 'preset cheeseman_test'
 *   ... -resume                     reuse finished tasks of this campaign
 *   ... -resume --rerun fold        rerun the listed modules (and what follows them)
 *   ... -stub-run -profile local    run the wiring alone: every process writes empty outputs
 */

nextflow.enable.dsl = 2

import groovy.json.JsonSlurper

include { PROTEIN_MODULE as BIOPHYSICS; PROTEIN_MODULE as MOTIFS;
          PROTEIN_MODULE as LOCALIZATION; PROTEIN_MODULE as SIGNALP;
          PROTEIN_MODULE as TARGETP; PROTEIN_MODULE as DOMAINS } from './modules/steps.nf'
include { SHARD_MODULE as VARIANTS; SHARD_MODULE as INITIATION; SHARD_MODULE as CONSERVATION;
          SHARD_MODULE as CONSERVATIONFRAME } from './modules/steps.nf'

params.campaign      = null
params.select        = 'preset cheeseman_test'     // run.py input mode, without its leading --
params.skip          = ''                          // run.py --skip-modules
params.repo          = "${projectDir}/.."
params.outdir        = "${params.repo}/data/output"
params.shard_size    = 100
params.protein_chunk = 1500
params.peptide_chunk = 25                          // best of 25/50/100/250 (benchmark 2026-12-03): fastest, same PSMs and CPU
params.gpu_chunk     = 1500
params.gpu           = true                        // false: read existing GPU caches only
params.datasets      = 'Deep_29_healthy_human_tissues_PXD010154,GTEx_32_Tissues_Proteome_PXD016999'
params.rerun         = ''                          // comma-separated step names to redo
params.rerun_nonce   = new Date().format("yyyyMMdd'T'HHmmss")

if (!params.campaign) { error "--campaign is required (a fresh name per code/config/gene-set change)" }

// A module named in --rerun gets a fresh token, so its task hash changes and -resume reruns it.
def token(step) {
    def rerun = params.rerun.tokenize(',')*.trim()
    rerun.contains(step) ? "${step}@${params.rerun_nonce}" : step
}

// (step, catalog, unit, rerun token) for each protein chunk.
def proteinUnits(chunks, step) {
    chunks.map { c, i -> tuple(step, c, i, token(step)) }
}

// (step, catalog, shard, rerun token, ready) for each shard, once `ready` emits.
def shardUnits(shards, step, ready) {
    shards.combine(ready).map { c, k, r -> tuple(step, c, k, token(step), r) }
}

// Shell prelude of the GPU processes: the esm 3.5 env (swissisoform-v2-esm), importing
// swissisoform from this checkout rather than whatever the env was installed from.
def gpuEnv(label, module) {
    """\
set +u  # conda's activate scripts read unset variables
    eval "\$(conda shell.bash hook)"
    source ${params.repo}/scripts/slurm/activate_gpu_env.sh
    activate_gpu_env ${label} swissisoform-v2-esm ${module}
    export PYTHONPATH=${params.repo}/src"""
}

def catalogMeta(dir) { new JsonSlurper().parse(dir.resolve('catalog.json')) }

process CATALOG {
    tag "${params.campaign}"
    label 'catalog'
    publishDir "${params.outdir}", mode: 'copy', saveAs: { params.campaign }

    input:
    val select

    output:
    path 'catalog'

    script:
    def skip = params.skip ? "--skip-modules ${params.skip}" : ''
    """
    python ${params.repo}/scripts/run.py --${select} ${skip} \\
        --run-name ${params.campaign} --catalog-out catalog \\
        --shard-size ${params.shard_size} \\
        --protein-chunk-size ${params.protein_chunk} \\
        --peptide-chunk-size ${params.peptide_chunk}
    """

    stub:
    """
    mkdir -p catalog/protein_chunks catalog/peptide_chunks catalog/shards
    for i in 0 1 2; do printf '>h%s\\nMKT\\n' \$i > catalog/protein_chunks/chunk_\$i.fa; done
    cat catalog/protein_chunks/*.fa > catalog/proteins.fa
    for i in 0 1; do echo PEPTIDEK > catalog/peptide_chunks/chunk_\$i.txt; echo GENE\$i > catalog/shards/shard_\$i.txt; done
    echo '{"n_protein_chunks": 3, "n_shards": 2, "n_peptides": 2, "n_peptide_chunks": 2}' > catalog/catalog.json
    """
}


process ESMC {
    tag "${chunk.baseName}"
    label 'gpu'

    input:
    tuple path(chunk), val(rerun)

    output:
    path chunk

    script:
    """
    ${gpuEnv('embed', 'esm.models.esmc')}
    python -m swissisoform.plm.cli ${chunk} --model-size 6b
    """

    stub:
    """
    true
    """
}


process SAE {
    tag "${chunk.baseName}"
    label 'gpu'

    input:
    tuple path(chunk), val(rerun)

    output:
    val 'sae'

    script:
    """
    ${gpuEnv('sae', 'esm.models.esmc')}
    python -m swissisoform.plm.sae ${chunk} --model-size 6b --device cuda
    """

    stub:
    """
    true
    """
}


process FOLD {
    tag "${chunk.baseName}"
    label 'gpu'

    input:
    tuple path(chunk), val(rerun)

    output:
    val 'fold'

    script:
    """
    ${gpuEnv('fold', 'esm.models.esmfold2')}
    python -m swissisoform.structure.cli ${chunk} --backend esmfold2
    """

    stub:
    """
    true
    """
}


// P-SEA over every protein FOLD folded (proteins.fa, in FOLD's chunks).
process SSE {
    tag "${chunk.baseName}"
    label 'step'

    input:
    tuple path(chunk), path(catalog), val(rerun), val(ready)

    output:
    path "sse_${chunk.baseName}"

    script:
    """
    swissiso sse --catalog ${catalog} --proteins ${chunk} --out sse_${chunk.baseName}
    """

    stub:
    """
    mkdir sse_${chunk.baseName}
    """
}


process MASSSPEC_SEARCH {
    tag "${dataset} chunk ${chunk}"
    label 'massspec'

    input:
    tuple path(catalog), val(chunk), val(dataset), val(rerun)

    output:
    path "search_${chunk}_${dataset}"

    script:
    """
    swissiso pepquery search --peptides ${catalog}/peptide_chunks/chunk_${chunk}.txt \\
        --dataset ${dataset} --cpu ${task.cpus} --out search_${chunk}_${dataset}
    """

    stub:
    """
    mkdir search_${chunk}_${dataset}
    """
}


process PEPQUERY_COLLECT {
    label 'small'

    input:
    path searches, stageAs: 'searches/*'
    path catalog

    output:
    path 'pepquery'

    script:
    def dirs = searches ? 'searches/*' : ''
    """
    mkdir -p searches
    swissiso pepquery collect --searches searches ${dirs} --catalog ${catalog} --out pepquery
    """

    stub:
    """
    mkdir pepquery
    """
}


// One row per protein of a chunk, from its module, SSE, mass-spec and GPU layers.
process PROT_ANNOT {
    tag "chunk ${chunk}"
    label 'step'

    input:
    tuple val(chunk), path(steps, stageAs: 'steps/*'), path(catalog), path(sse, stageAs: 'sse/*'), path(validated), val(fold_ready), val(sae_ready)

    output:
    path "prot_annot_${chunk}.parquet"

    script:
    """
    swissiso prot-annot --catalog ${catalog} --chunk ${chunk} \\
        --layers steps/* sse/* --pepquery ${validated} --out prot_annot_${chunk}.parquet
    """

    stub:
    """
    touch prot_annot_${chunk}.parquet
    """
}


process COMPARE {
    tag "shard ${shard}"
    label 'compare'
    publishDir "${params.outdir}", mode: 'copy'

    input:
    tuple val(shard), path(shard_results, stageAs: 'shard_results/*'), path(catalog), path(sse, stageAs: 'sse/*'), path(prot_annot, stageAs: 'prot_annot/*'), path(validated), val(gpu_ready)

    output:
    path "${params.campaign}_shard_${shard}"

    script:
    """
    swissiso compare --catalog ${catalog} --shard ${shard} \\
        --layers shard_results/* sse/* --prot-annot prot_annot/* \\
        --pepquery ${validated} --out ${params.campaign}_shard_${shard}
    """

    stub:
    """
    mkdir ${params.campaign}_shard_${shard}
    """
}


// Every step's layers as one store: one part per layer, sorted by key, and layers.json.
process LAYERS {
    label 'merge'
    publishDir "${params.outdir}/${params.campaign}", mode: 'copy'

    input:
    path units, stageAs: 'units/*'

    output:
    path 'layers'

    script:
    """
    swissiso layers consolidate --roots units/* --out layers
    """

    stub:
    """
    mkdir layers
    """
}


// prot_annot.parquet from the chunks, and all_paired.parquet from the shards.
process COLLECT {
    label 'merge'
    publishDir "${params.outdir}/${params.campaign}", mode: 'copy',
        saveAs: { fn -> fn.replaceFirst(/^merged\//, '') }

    input:
    path catalog, stageAs: "${params.campaign}"
    path shards
    path prot_annot, stageAs: 'prot_annot/*'

    output:
    path 'merged/*'

    script:
    """
    python ${params.repo}/workflow/collect.py --campaign ${params.campaign} \\
        --output-root . --dest merged --prot-annot prot_annot/*
    """

    stub:
    """
    mkdir merged && touch merged/all_paired.parquet merged/prot_annot.parquet
    """
}


workflow {
    catalog = CATALOG(Channel.value(params.select))

    // ── GPU: hash caches outside work/, one task per 1,500-protein chunk ──
    gpu_chunks = catalog
        .map { it.resolve('proteins.fa') }
        .splitFasta(by: params.gpu_chunk, file: true)
    if (params.gpu) {
        esmc = ESMC(gpu_chunks.map { tuple(it, token('esmc')) })
        sae_done = SAE(esmc.map { tuple(it, token('sae')) }).collect().map { 'esmc+sae' }
        fold_done = FOLD(gpu_chunks.map { tuple(it, token('fold')) }).collect().map { 'fold' }
    } else {
        sae_done = Channel.value('cache-only')
        fold_done = Channel.value('cache-only')
    }

    // ── Protein modules: once per unique protein, per chunk ──
    chunks = catalog.flatMap { c ->
        (0..<catalogMeta(c).n_protein_chunks).collect { i -> tuple(c, i) }
    }
    protein_units = BIOPHYSICS(proteinUnits(chunks, 'biophysics'))
        .mix(
            MOTIFS(proteinUnits(chunks, 'motifs')),
            LOCALIZATION(proteinUnits(chunks, 'localization')),
            SIGNALP(proteinUnits(chunks, 'signalp')),
            TARGETP(proteinUnits(chunks, 'targetp')),
            DOMAINS(proteinUnits(chunks, 'domains'))
        )
    protein_results = protein_units.groupTuple(size: 6)  // one directory per protein module, per chunk
    sse_units = SSE(gpu_chunks.combine(catalog).combine(fold_done)
            .map { f, c, r -> tuple(f, c, token('sse'), r) })
    sse_results = sse_units.collect().ifEmpty([])

    // ── Shard modules: CPU-only ones start at once, GPU readers wait for their cache ──
    shards = catalog.flatMap { c -> (0..<catalogMeta(c).n_shards).collect { k -> tuple(c, k) } }
    now = Channel.value('none')
    // COMPARE (plm_vep, sae) waits for SAE through VARIANTS.
    shard_units = VARIANTS(shardUnits(shards, 'variants', sae_done))
        .mix(
            INITIATION(shardUnits(shards, 'initiation', now)),
            CONSERVATION(shardUnits(shards, 'conservation', now)),
            CONSERVATIONFRAME(shardUnits(shards, 'conservationframe', now))
        )
    shard_results = shard_units.groupTuple(size: 4)  // one result per shard module

    // ── PepQuery: peptide chunk × dataset on its own partition ──
    datasets = params.datasets.tokenize(',')
    search_units = catalog.flatMap { c ->
        def n = catalogMeta(c).n_peptides ? catalogMeta(c).n_peptide_chunks : 0
        (0..<n).collectMany { i -> datasets.collect { d -> tuple(c, i, d, token('massspec')) } }
    }
    validated = PEPQUERY_COLLECT(MASSSPEC_SEARCH(search_units).collect().ifEmpty([]), catalog)

    // ── prot_annot per protein chunk, once its module, SSE, mass-spec and GPU layers exist ──
    prot_annot = PROT_ANNOT(
        protein_results.combine(catalog).combine(sse_results.map { [it] }).combine(validated)
            .combine(fold_done).combine(sae_done)
    ).collect()

    // ── Compare per shard, then collect prot_annot.parquet and all_paired.parquet ──
    compared = COMPARE(
        shard_results.combine(catalog).combine(sse_results.map { [it] })
            .combine(prot_annot.map { [it] }).combine(validated)
            .combine(fold_done)   // compare reads the fold layers (structure)
    )
    COLLECT(catalog, compared.collect().ifEmpty([]), prot_annot)
    LAYERS(protein_units.map { it[1] }.mix(shard_units.map { it[1] }, sse_units, validated).collect())
}
