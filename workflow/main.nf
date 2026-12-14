#!/usr/bin/env nextflow
/*
 * swissisoform annotation as a Nextflow workflow (docs/plans/nextflow_annotation.md, stage 1).
 *
 * Every process calls the swissisoform package; the science lives there. This file
 * only says what runs on what unit, with which resources, and what waits for what:
 *
 *   CATALOG ─► protein chunks, peptide chunks, gene shards
 *     ├─► per protein chunk: BIOPHYSICS, MOTIFS, LOCALIZATION, SIGNALP, TARGETP, DOMAINS ─┐
 *     ├─► per protein chunk: ESMC (GPU) ─► SAE (GPU) ─────────────────────────────────────┼─► PROT_ANNOT (per chunk)
 *     ├─► per protein chunk: FOLD (GPU) ─► SSE ───────────────────────────────────────────┤
 *     ├─► MASSSPEC_SEARCH (peptide chunk × dataset) ─► MASSSPEC_COLLECT ──────────────────┘
 *     └─► per shard: VARIANTS, INITIATION, CONSERVATION, CONSERVATIONFRAME ─► COMPARE (per shard) ─► COLLECT
 *
 * One process per module (modules/steps.nf, included under each module's name).
 * The GPU steps and the protein modules run over the same protein chunks, so a
 * chunk's PROT_ANNOT waits for that chunk's GPU tasks and no other's. COMPARE reads
 * proteins from every chunk, so it waits for all of them.
 *
 * LAYERS writes every step's layers as one store, <campaign>/layers/: the positional
 * data the website and the MCP read. The GPU caches stay where they are, read in place.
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
params.fold_model    = 'ef2-fast'                  // structure/cfmodels.py:MODELS: ef2-fast, boltz2, chai1, protenix2, af2
params.repo          = "${projectDir}/.."
params.outdir        = "${params.data}/output"
params.shard_size    = 100
params.protein_chunk = 1500
params.peptide_chunk = 25                          // best of 25/50/100/250 (benchmark 2026-12-03): fastest, same PSMs and CPU
params.module_chunk  = ''                          // per module, e.g. 'motifs:15000,biophysics:15000': a multiple of protein_chunk / shard_size
params.gpu           = true                        // false: read existing GPU caches only
params.datasets      = 'Deep_29_healthy_human_tissues_PXD010154,GTEx_32_Tissues_Proteome_PXD016999'  // false: no searches, digests only
params.rerun         = ''                          // comma-separated step names to redo
params.rerun_nonce   = new Date().format("yyyyMMdd'T'HHmmss")

if (!params.campaign) { error "--campaign is required (a fresh name per code/config/gene-set change)" }

// A module named in --rerun gets a fresh token, so its task hash changes and -resume reruns it.
def token(step) {
    def rerun = params.rerun.tokenize(',')*.trim()
    rerun.contains(step) ? "${step}@${params.rerun_nonce}" : step
}

// Base units (protein chunks or shards) per task of a step: its --module_chunk size
// over the base size, 1 unless set.
def perTask(step, base) {
    def steps = ['biophysics', 'motifs', 'localization', 'signalp', 'targetp', 'domains',
                 'variants', 'initiation', 'conservation', 'conservationframe']
    def sizes = (params.module_chunk ?: '').toString().tokenize(',')*.trim()
        .collectEntries { def kv = it.tokenize(':'); [(kv[0]): kv[1] as int] }
    if (sizes.keySet() - steps) {
        error "--module_chunk: unknown steps ${sizes.keySet() - steps}; steps: ${steps.join(', ')}"
    }
    def size = sizes.get(step, base)
    if (size < base || size % base) {
        error "--module_chunk ${step}:${size} is not a multiple of its base chunk size ${base}"
    }
    size.intdiv(base)
}

// (step, catalog, chunks, rerun token) for each task's protein chunks.
def proteinUnits(chunks, step) {
    chunks.buffer(size: perTask(step, params.protein_chunk), remainder: true)
        .map { b -> tuple(step, b[0][0], b.collect { it[1] }, token(step)) }
}

// (step, catalog, shards, rerun token, ready) for each task's shards, once `ready` emits.
def shardUnits(shards, step, ready) {
    shards.buffer(size: perTask(step, params.shard_size), remainder: true)
        .map { b -> tuple(b[0][0], b.collect { it[1] }) }
        .combine(ready).map { c, ks, r -> tuple(step, c, ks, token(step), r) }
}

// (unit, directory) for every unit a module's tasks wrote (<step>_<chunk|shard>_<i>.parquet).
def byUnit(dirs) {
    dirs.flatMap { d -> (d instanceof List ? d : [d]).collect { p ->
        tuple(p.name.tokenize('_.')[-2] as int, p) } }
}

// Shell prelude of the GPU processes: the esm 3.5 env (swissisoform-v2-esm), importing
// swissisoform from this checkout rather than whatever the env was installed from.
def gpuEnv(label, module, env = 'swissisoform-v2-esm') {
    """\
set +u  # conda's activate scripts read unset variables
    eval "\$(conda shell.bash hook)"
    source ${params.repo}/scripts/slurm/activate_gpu_env.sh
    activate_gpu_env ${label} ${env} ${module}
    export PYTHONPATH=${params.repo}/src"""
}

// A chunk's FASTA inside the catalog.
def chunkFasta(catalog, i) { catalog.resolve("protein_chunks/chunk_${i}.fa") }

// (i, token) for every chunk: the GPU task's own token, or 'failed' for a chunk whose
// task gave up (errorStrategy ignore), so what reads the cache still runs and records
// the hole. A token carries the --rerun nonce, so a rerun GPU step reruns its readers.
def gpuReady(chunk_ids, done) {
    chunk_ids.map { tuple(it, 'failed') }.mix(done)
        .groupTuple(size: 2, remainder: true)
        .map { i, ts -> tuple(i, ts.find { it != 'failed' } ?: 'failed') }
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
    python ${params.repo}/scripts/run.py --${select} ${skip} --fold-model ${params.fold_model} \\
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
    tuple val(i), path(chunk), val(rerun)

    output:
    tuple val(i), path(chunk), val(rerun)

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
    tuple val(i), path(chunk), val(esmc), val(rerun)

    output:
    tuple val(i), val("${esmc}+${rerun}")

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
    tuple val(i), path(chunk), val(rerun)

    output:
    tuple val(i), val(rerun)

    script:
    """
    ${gpuEnv('fold', 'biotite', params.conda_env)}
    python -m swissisoform.structure.cli ${chunk} --backend ${params.fold_model}
    """

    stub:
    """
    true
    """
}


// P-SEA over the folded proteins of one protein chunk.
process SSE {
    tag "${chunk.baseName}"
    label 'step'

    input:
    tuple val(i), path(chunk), path(catalog), val(rerun), val(ready)

    output:
    tuple val(i), path("sse_${chunk.baseName}")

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
    swissiso massspec search --peptides ${catalog}/peptide_chunks/chunk_${chunk}.txt \\
        --dataset ${dataset} --cpu ${task.cpus} --out search_${chunk}_${dataset}
    """

    stub:
    """
    mkdir search_${chunk}_${dataset}
    """
}


process MASSSPEC_COLLECT {
    label 'small'

    input:
    path searches, stageAs: 'searches/*'
    path catalog

    output:
    path 'massspec'

    script:
    def dirs = searches ? 'searches/*' : ''
    """
    swissiso massspec collect --searches ${dirs} --catalog ${catalog} --out massspec
    """

    stub:
    """
    mkdir massspec
    """
}


// One row per protein of a chunk, from its module, SSE, mass-spec and GPU layers.
process PROT_ANNOT {
    tag "chunk ${chunk}"
    label 'step'

    input:
    tuple val(chunk), path(steps, stageAs: 'steps/*'), path(sse, stageAs: 'sse/*'), val(sae_ready), path(catalog), path(massspec)

    output:
    path "prot_annot_${chunk}.parquet"

    script:
    """
    swissiso prot-annot --catalog ${catalog} --chunk ${chunk} \\
        --layers steps/* sse/* --massspec ${massspec} --out prot_annot_${chunk}.parquet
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
    tuple val(shard), path(shard_results, stageAs: 'shard_results/*'), path(catalog), path(sse, stageAs: 'sse/*'), path(prot_annot, stageAs: 'prot_annot/*'), path(massspec), val(gpu_ready)

    output:
    path "${params.campaign}_shard_${shard}"

    script:
    """
    swissiso compare --catalog ${catalog} --shard ${shard} \\
        --layers shard_results/* sse/* --prot-annot prot_annot/* \\
        --massspec ${massspec} --out ${params.campaign}_shard_${shard}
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

    chunks = catalog.flatMap { c ->
        (0..<catalogMeta(c).n_protein_chunks).collect { i -> tuple(c, i) }
    }
    chunk_ids = chunks.map { c, i -> i }

    // ── GPU: hash caches outside work/, one task per protein chunk ──
    if (params.gpu) {
        gpu_chunks = chunks.map { c, i -> tuple(i, chunkFasta(c, i)) }
        esmc = ESMC(gpu_chunks.map { i, f -> tuple(i, f, token('esmc')) })
        sae_ready = gpuReady(chunk_ids, SAE(esmc.map { i, f, t -> tuple(i, f, t, token('sae')) }))
        fold_ready = gpuReady(chunk_ids, FOLD(gpu_chunks.map { i, f -> tuple(i, f, token('fold')) }))
    } else {
        sae_ready = chunk_ids.map { tuple(it, 'cache-only') }
        fold_ready = chunk_ids.map { tuple(it, 'cache-only') }
    }
    // What COMPARE waits for: every chunk's GPU tasks, as one value that changes on a rerun.
    gpu_ready = sae_ready.mix(fold_ready).map { it[1] }.unique().toSortedList().map { it.join(',') }

    // ── Protein modules: once per unique protein, per chunk ──
    protein_units = byUnit(BIOPHYSICS(proteinUnits(chunks, 'biophysics'))
        .mix(
            MOTIFS(proteinUnits(chunks, 'motifs')),
            LOCALIZATION(proteinUnits(chunks, 'localization')),
            SIGNALP(proteinUnits(chunks, 'signalp')),
            TARGETP(proteinUnits(chunks, 'targetp')),
            DOMAINS(proteinUnits(chunks, 'domains'))
        ))
    protein_results = protein_units.groupTuple(size: 6)  // one directory per protein module, per chunk
    sse_units = SSE(chunks.map { c, i -> tuple(i, c) }.join(fold_ready)
            .map { i, c, r -> tuple(i, chunkFasta(c, i), c, token('sse'), r) })
    sse_results = sse_units.map { it[1] }.collect().ifEmpty([])

    // ── Shard modules: none reads a GPU cache, so all start with the catalog ──
    shards = catalog.flatMap { c -> (0..<catalogMeta(c).n_shards).collect { k -> tuple(c, k) } }
    now = Channel.value('none')
    shard_units = byUnit(VARIANTS(shardUnits(shards, 'variants', now))
        .mix(
            INITIATION(shardUnits(shards, 'initiation', now)),
            CONSERVATION(shardUnits(shards, 'conservation', now)),
            CONSERVATIONFRAME(shardUnits(shards, 'conservationframe', now))
        ))
    shard_results = shard_units.groupTuple(size: 4)  // one result per shard module

    // ── PepQuery: peptide chunk × dataset on its own partition ──
    datasets = params.datasets instanceof CharSequence ? params.datasets.tokenize(',') : []
    search_units = catalog.flatMap { c ->
        def n = catalogMeta(c).n_peptides ? catalogMeta(c).n_peptide_chunks : 0
        (0..<n).collectMany { i -> datasets.collect { d -> tuple(c, i, d, token('massspec')) } }
    }
    massspec = MASSSPEC_COLLECT(MASSSPEC_SEARCH(search_units).collect().ifEmpty([]), catalog)

    // ── prot_annot per protein chunk, once that chunk's module, SSE and GPU layers exist ──
    prot_annot = PROT_ANNOT(
        protein_results.join(sse_units).join(sae_ready).combine(catalog).combine(massspec)
    ).collect()

    // ── Compare per shard, then collect prot_annot.parquet and all_paired.parquet ──
    compared = COMPARE(
        shard_results.combine(catalog).combine(sse_results.map { [it] })
            .combine(prot_annot.map { [it] }).combine(massspec)
            .combine(gpu_ready)   // compare reads the esmc, sae and fold layers
    )
    COLLECT(catalog, compared.collect().ifEmpty([]), prot_annot)
    LAYERS(protein_units.map { it[1] }.mix(shard_units.map { it[1] }, sse_units.map { it[1] }, massspec).collect())
}
