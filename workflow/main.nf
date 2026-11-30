#!/usr/bin/env nextflow
/*
 * swissisoform annotation as a Nextflow workflow (docs/plans/nextflow_annotation.md, stage 1).
 *
 * Every process calls the swissisoform package; the science lives there. This file
 * only says what runs on what unit, with which resources, and what waits for what:
 *
 *   CATALOG ─► protein chunks, peptide chunks, gene shards, proteins.fa
 *     ├─► ESMC (GPU) ─► SAE (GPU) ─► shard step variants (COMPARE reads esmc/sae layers)
 *     ├─► FOLD (GPU) ─────────────► shard step structure
 *     ├─► PROTEIN_STEP (per protein chunk) ──────────────┐
 *     ├─► SHARD_STEP (per shard; CPU-only steps at once) ┼─► COMPARE (per shard) ─► MERGE
 *     └─► MASSSPEC_SEARCH (peptide chunk × dataset) ─► PEPQUERY_COLLECT ┘
 *
 * Only the GPU-dependent shard steps wait for the GPU processes; everything else
 * starts as soon as the catalog exists.
 *
 *   nextflow run workflow/main.nf -profile slurm --campaign <name> --select 'preset cheeseman_test'
 *   ... -resume                     reuse finished tasks of this campaign
 *   ... -resume --rerun structure   rerun the listed steps (and what follows them)
 */

nextflow.enable.dsl = 2

import groovy.json.JsonSlurper

params.campaign      = null
params.select        = 'preset cheeseman_test'     // run.py input mode, without its leading --
params.skip          = ''                          // run.py --skip-modules
params.repo          = "${projectDir}/.."
params.outdir        = "${params.repo}/data/output"
params.shard_size    = 100
params.protein_chunk = 1500
params.peptide_chunk = 250
params.gpu_chunk     = 1500
params.gpu           = true                        // false: read existing GPU caches only
params.datasets      = 'Deep_29_healthy_human_tissues_PXD010154,GTEx_32_Tissues_Proteome_PXD016999'
params.rerun         = ''                          // comma-separated step names to redo
params.rerun_nonce   = new Date().format("yyyyMMdd'T'HHmmss")

if (!params.campaign) { error "--campaign is required (a fresh name per code/config/gene-set change)" }

def PROTEIN_STEPS = ['biophysics', 'motifs', 'localization', 'signalp', 'targetp', 'domains']
def SHARD_STEPS_CPU = ['initiation', 'conservation', 'conservationframe', 'generef']
// varianteffect reads aa_logprobs; COMPARE (plm_vep, sae) waits for SAE through this step.
def SHARD_STEPS_ESMC = ['variants']
def SHARD_STEPS_FOLD = ['structure']
// A step named in --rerun gets a fresh token, so its task hash changes and -resume reruns it.
def token(step) {
    def rerun = params.rerun.tokenize(',')*.trim()
    rerun.contains(step) ? "${step}@${params.rerun_nonce}" : step
}

// (step, catalog, shard, rerun token, ready) for each shard × step, once `ready` emits.
def shardUnits(shards, steps, ready) {
    shards.combine(ready).flatMap { c, k, r -> steps.collect { s -> tuple(s, c, k, token(s), r) } }
}

// Shell prelude of the GPU processes: the esm 3.5 env (swissisoform-v2-esm), importing
// swissisoform from this checkout rather than whatever the env was installed from.
def gpuEnv(label, module) {
    """\
set +u  # conda's activate scripts read unset variables
    eval "\$(conda shell.bash hook)"
    source ${params.repo}/scripts/slurm/full_run/activate_gpu_env.sh
    activate_gpu_env ${label} swissisoform-v2-esm ${module}
    export PYTHONPATH=${params.repo}/src"""
}

def catalogMeta(dir) { new JsonSlurper().parse(dir.resolve('catalog.json')) }

// Resources per step: [cpus, memory GB (multiplied by the attempt), hours].
def stepResources(step) {
    [
        biophysics: [1, 8, 4], motifs: [1, 8, 4],
        localization: [8, 32, 24], signalp: [8, 32, 24], targetp: [2, 16, 12],
        domains: [8, 48, 48],
        initiation: [2, 32, 12], conservation: [2, 32, 12], generef: [2, 32, 12],
        structure: [2, 32, 12],
        variants: [2, 48, 24], conservationframe: [2, 32, 48],
    ][step] ?: [1, 16, 12]
}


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
}


process PROTEIN_STEP {
    tag "${step} chunk ${chunk}"
    label 'step'
    cpus { stepResources(step)[0] }
    memory { "${stepResources(step)[1] * task.attempt} GB" }
    time { "${stepResources(step)[2]}h" }

    input:
    tuple val(step), path(catalog), val(chunk), val(rerun)

    output:
    path "${step}_chunk_${chunk}.parquet"

    script:
    """
    swissiso module run ${step} --catalog ${catalog} --unit ${chunk} \\
        --out ${step}_chunk_${chunk}.parquet
    """
}


process SHARD_STEP {
    tag "${step} shard ${shard}"
    label 'step'
    cpus { stepResources(step)[0] }
    memory { "${stepResources(step)[1] * task.attempt} GB" }
    time { "${stepResources(step)[2]}h" }

    input:
    tuple val(step), path(catalog), val(shard), val(rerun), val(ready)

    output:
    tuple val(shard), path("${step}_shard_${shard}.parquet")

    script:
    """
    swissiso module run ${step} --catalog ${catalog} --unit ${shard} \\
        --out ${step}_shard_${shard}.parquet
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
}


process PEPQUERY_COLLECT {
    label 'small'

    input:
    path searches, stageAs: 'searches/*'

    output:
    path 'validated.json'

    script:
    def dirs = searches ? 'searches/*' : ''
    """
    mkdir -p searches
    swissiso pepquery collect --searches searches ${dirs} --out validated.json
    """
}


process COMPARE {
    tag "shard ${shard}"
    label 'compare'
    publishDir "${params.outdir}", mode: 'copy'

    input:
    tuple val(shard), path(shard_results, stageAs: 'shard_results/*'), path(catalog), path(protein_results, stageAs: 'protein_results/*'), path(validated)

    output:
    path "${params.campaign}_shard_${shard}"

    script:
    """
    swissiso compare --catalog ${catalog} --shard ${shard} \\
        --results shard_results/* protein_results/* \\
        --pepquery ${validated} --out ${params.campaign}_shard_${shard}
    """
}


process MERGE {
    label 'merge'
    publishDir "${params.outdir}/${params.campaign}", mode: 'copy',
        saveAs: { fn -> fn.replaceFirst(/^merged\//, '') }

    input:
    path catalog, stageAs: "${params.campaign}"
    path shards

    output:
    path 'merged/*'

    script:
    """
    python ${params.repo}/scripts/slurm/full_run/merge.py --campaign ${params.campaign} \\
        --output-root . --dest merged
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

    // ── Protein steps: once per unique protein, per chunk ──
    protein_units = catalog.flatMap { c ->
        def n = catalogMeta(c).n_protein_chunks
        PROTEIN_STEPS.collectMany { s -> (0..<n).collect { i -> tuple(s, c, i, token(s)) } }
    }
    protein_results = PROTEIN_STEP(protein_units).collect()

    // ── Shard steps: CPU-only ones start at once, GPU readers wait for their cache ──
    shards = catalog.flatMap { c -> (0..<catalogMeta(c).n_shards).collect { k -> tuple(c, k) } }
    shard_units = shardUnits(shards, SHARD_STEPS_CPU, Channel.value('none'))
        .mix(shardUnits(shards, SHARD_STEPS_ESMC, sae_done))
        .mix(shardUnits(shards, SHARD_STEPS_FOLD, fold_done))
    n_shard_steps = SHARD_STEPS_CPU.size() + SHARD_STEPS_ESMC.size() + SHARD_STEPS_FOLD.size()
    shard_results = SHARD_STEP(shard_units).groupTuple(size: n_shard_steps)

    // ── PepQuery: peptide chunk × dataset on its own partition ──
    datasets = params.datasets.tokenize(',')
    search_units = catalog.flatMap { c ->
        def n = catalogMeta(c).n_peptides ? catalogMeta(c).n_peptide_chunks : 0
        (0..<n).collectMany { i -> datasets.collect { d -> tuple(c, i, d, token('massspec')) } }
    }
    validated = PEPQUERY_COLLECT(MASSSPEC_SEARCH(search_units).collect().ifEmpty([]))

    // ── Compare per shard, then merge ──
    compared = COMPARE(
        shard_results.combine(catalog).combine(protein_results.map { [it] }).combine(validated)
    )
    MERGE(catalog, compared.collect())
}
