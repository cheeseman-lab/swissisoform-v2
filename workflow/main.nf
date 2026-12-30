#!/usr/bin/env nextflow
/*
 * swissisoform annotation as a Nextflow workflow (docs/plans/nextflow_annotation.md, stage 1).
 *
 * Every process calls the swissisoform package; the science lives there. This file
 * only says what runs on what unit, with which resources, and what waits for what:
 *
 *   CATALOG ─► protein chunks, peptide chunks, gene shards
 *     ├─► per protein chunk: BIOPHYSICS, MOTIFS, STABILITY, LOCALIZATION, SIGNALP, TARGETP, DOMAINS ─┐
 *     ├─► per protein chunk: GPU_CACHED ─► ESMC (GPU) ─► SAE (GPU) ─► GPU_CHUNK ──────────────────────┼─► PROT_ANNOT (per chunk)
 *     │                                  └► FOLD (GPU) ─┴► SSE, RIGID ────────────────────────────────┤
 *     ├─► MASSSPEC_SEARCH (peptide chunk × dataset) ─► MASSSPEC_COLLECT ─────────────────────────────┘
 *     └─► per shard: VARIANTS, INITIATION, CONSERVATION, CONSERVATIONFRAME ─► COMPARE (per shard) ─► COLLECT
 *                                                    every chunk's GPU_CHUNK ─► GPU_ALL ─┘
 *
 * One process per module (modules/steps.nf, included under each module's name).
 * The GPU steps and the protein modules run over the same protein chunks, so a
 * chunk's PROT_ANNOT waits for that chunk's GPU tasks and no other's. COMPARE reads
 * proteins from every chunk, so it waits for all of them.
 *
 * The GPU results are process outputs: a root per chunk and step, laid out like the
 * shared cache and read through SWISSISO_GPU_CACHE (workflow/gpu.py). GPU_CACHED links
 * the entries the shared cache already holds; a GPU step runs only on a chunk the cache
 * lacks entries for, and puts what it computed into the cache. With --gpu false the
 * cache's entries are all there is.
 *
 * LAYERS writes every step's layers as one store, <campaign>/layers/: the positional
 * data the website and the MCP read. The GPU layers are read from the GPU roots.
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
          PROTEIN_MODULE as TARGETP; PROTEIN_MODULE as DOMAINS;
          PROTEIN_MODULE as STABILITY } from './modules/steps.nf'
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
params.gpu           = true                        // false: read the shared GPU cache only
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
    def steps = ['biophysics', 'motifs', 'stability', 'localization', 'signalp', 'targetp',
                 'domains', 'variants', 'initiation', 'conservation', 'conservationframe']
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

// Shell lines that start a GPU step's root: the chunk's entries from the shared cache
// (with what an earlier attempt put there), the step's readers and writers pointed at
// it, and what the step computed put into the shared cache however the task ends.
def gpuRoot(kind, i, chunk) {
    """\
python -m swissisoform.workflow.cli gpu link --proteins ${chunk} --kinds ${kind} --out ${kind}_${i}
    trap 'python -m swissisoform.workflow.cli gpu persist --root ${kind}_${i} --kinds ${kind} || true' EXIT
    export SWISSISO_GPU_CACHE=\$PWD/${kind}_${i}"""
}

// (i, fasta, rerun token) for every chunk the cache lacks `step` entries for.
def gpuTodo(fastas, cached, step) {
    cached.filter { i, r, n -> n[step] }.join(fastas).map { i, r, n, f -> tuple(i, f, token(step)) }
}

// (i, roots) for every chunk: [root] of its GPU task, or [] when the cache held every
// entry or the task gave up (errorStrategy ignore), so what reads the chunk still runs
// on the cache's entries and records the holes. A rerun GPU task's root is a new path,
// so its readers rerun.
def gpuResults(cached, step, done) {
    def ran = cached.filter { i, r, n -> n[step] }.map { i, r, n -> tuple(i, []) }
        .mix(done.map { i, r -> tuple(i, [r]) })
        .groupTuple(size: 2, remainder: true)
        .map { i, rs -> tuple(i, rs.collectMany { it }) }
    cached.filter { i, r, n -> !n[step] }.map { i, r, n -> tuple(i, []) }.mix(ran)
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


// A protein chunk's entries in the shared GPU cache, linked into one root, and how many
// proteins each GPU step would compute (the model size and backend the steps below use).
process GPU_CACHED {
    tag "${chunk.baseName}"
    label 'small'

    input:
    tuple val(i), path(chunk), val(rerun)

    output:
    tuple val(i), path("cached_${i}"), path("missing_${i}.json")

    script:
    """
    swissiso gpu link --proteins ${chunk} --out cached_${i} --missing missing_${i}.json \\
        --model-size 6b --backend ${params.fold_model}
    """

    stub:
    """
    mkdir cached_${i}
    n=\$([ ${i} -eq 0 ] && echo 0 || echo 1)  # chunk 0 fully cached: the stub takes both paths
    echo "{\\"esmc\\": \$n, \\"fold\\": \$n, \\"sae\\": \$n}" > missing_${i}.json
    """
}


process ESMC {
    tag "${chunk.baseName}"
    label 'gpu'

    input:
    tuple val(i), path(chunk), val(rerun)

    output:
    tuple val(i), path("esmc_${i}")

    script:
    """
    ${gpuEnv('embed', 'esm.models.esmc')}
    ${gpuRoot('esmc', i, chunk)}
    python -m swissisoform.plm.cli ${chunk} --model-size 6b
    """

    stub:
    """
    mkdir esmc_${i}
    """
}


// Reads the chunk's embeddings from its ESMC root, or from the cache's when ESMC had nothing to do.
process SAE {
    tag "${chunk.baseName}"
    label 'gpu'

    input:
    tuple val(i), path(chunk), path(cached), path(esmc, stageAs: 'esmc/*'), val(rerun)

    output:
    tuple val(i), path("sae_${i}")

    script:
    def plm = esmc ? 'esmc/*' : ''
    """
    ${gpuEnv('sae', 'esm.models.esmc')}
    python -m swissisoform.workflow.cli gpu merge --out sae_${i} --esmc ${cached} ${plm}
    ${gpuRoot('sae', i, chunk)}
    python -m swissisoform.plm.sae ${chunk} --model-size 6b --device cuda
    rm -r sae_${i}/plm_esmc
    """

    stub:
    """
    mkdir sae_${i}
    """
}


process FOLD {
    tag "${chunk.baseName}"
    label 'gpu'

    input:
    tuple val(i), path(chunk), val(rerun)

    output:
    tuple val(i), path("fold_${i}")

    script:
    """
    ${gpuEnv('fold', 'biotite', params.conda_env)}
    ${gpuRoot('fold', i, chunk)}
    python -m swissisoform.structure.cli ${chunk} --backend ${params.fold_model}
    """

    stub:
    """
    mkdir fold_${i}
    """
}


// One chunk's GPU results as one root: the cache's entries, then what its GPU steps computed.
process GPU_CHUNK {
    tag "chunk ${i}"
    label 'small'

    input:
    tuple val(i), path(cached), path(esmc, stageAs: 'esmc/*'), path(sae, stageAs: 'sae/*'), path(fold, stageAs: 'fold/*')

    output:
    tuple val(i), path("gpu_${i}")

    script:
    def ran = { roots, dir -> roots ? "${dir}/*" : '' }
    """
    swissiso gpu merge --out gpu_${i} --esmc ${cached} ${ran(esmc, 'esmc')} \\
        --sae ${cached} ${ran(sae, 'sae')} --fold ${cached} ${ran(fold, 'fold')}
    """

    stub:
    """
    mkdir gpu_${i}
    """
}


// Every chunk's GPU results as one root, for COMPARE (a shard's proteins span chunks).
process GPU_ALL {
    label 'small'

    input:
    path chunks, stageAs: 'chunks/*'

    output:
    path 'gpu'

    script:
    """
    swissiso gpu merge --out gpu --esmc chunks/* --sae chunks/* --fold chunks/*
    """

    stub:
    """
    mkdir gpu
    """
}


// P-SEA over the folded proteins of one protein chunk.
process SSE {
    tag "${chunk.baseName}"
    label 'step'

    input:
    tuple val(i), path(chunk), path(catalog), val(rerun), path(cached), path(fold, stageAs: 'fold/*')

    output:
    tuple val(i), path("sse_${chunk.baseName}")

    script:
    def folds = fold ? 'fold/*' : ''
    """
    swissiso gpu merge --out gpu --fold ${cached} ${folds}
    SWISSISO_GPU_CACHE=\$PWD/gpu swissiso sse --catalog ${catalog} --proteins ${chunk} --out sse_${chunk.baseName}
    """

    stub:
    """
    mkdir sse_${chunk.baseName}
    """
}


// Rigid blocks (pLDDT floor + PAE communities) of the folded proteins of one protein chunk.
process RIGID {
    tag "${chunk.baseName}"
    label 'step'

    input:
    tuple val(i), path(chunk), path(catalog), val(rerun), path(cached), path(fold, stageAs: 'fold/*')

    output:
    tuple val(i), path("rigid_${chunk.baseName}")

    script:
    def folds = fold ? 'fold/*' : ''
    """
    swissiso gpu merge --out gpu --fold ${cached} ${folds}
    SWISSISO_GPU_CACHE=\$PWD/gpu swissiso rigid --catalog ${catalog} --proteins ${chunk} --out rigid_${chunk.baseName}
    """

    stub:
    """
    mkdir rigid_${chunk.baseName}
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


// One row per protein of a chunk, from its module, SSE, rigid-block, mass-spec and GPU layers.
process PROT_ANNOT {
    tag "chunk ${chunk}"
    label 'step'

    input:
    tuple val(chunk), path(steps, stageAs: 'steps/*'), path(sse, stageAs: 'sse/*'), path(rigid, stageAs: 'rigid/*'), path(gpu), path(catalog), path(massspec)

    output:
    path "prot_annot_${chunk}.parquet"

    script:
    """
    SWISSISO_GPU_CACHE=\$PWD/${gpu} swissiso prot-annot --catalog ${catalog} --chunk ${chunk} \\
        --layers steps/* sse/* rigid/* --massspec ${massspec} --out prot_annot_${chunk}.parquet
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
    tuple val(shard), path(shard_results, stageAs: 'shard_results/*'), path(catalog), path(sse, stageAs: 'sse/*'), path(rigid, stageAs: 'rigid/*'), path(prot_annot, stageAs: 'prot_annot/*'), path(massspec), path(gpu)

    output:
    path "${params.campaign}_shard_${shard}"

    script:
    """
    SWISSISO_GPU_CACHE=\$PWD/gpu swissiso compare --catalog ${catalog} --shard ${shard} \\
        --layers shard_results/* sse/* rigid/* --prot-annot prot_annot/* \\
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

    // ── GPU: one root per protein chunk and step; a step runs where the cache lacks entries ──
    fastas = chunks.map { c, i -> tuple(i, chunkFasta(c, i)) }
    cached = GPU_CACHED(fastas.map { i, f -> tuple(i, f, ['esmc', 'sae', 'fold'].collect { token(it) }.join(',')) })
        // (i, root, {step: proteins to compute}), as a plain map: a LazyMap read from many threads is not safe
        .map { i, r, m -> tuple(i, r, new JsonSlurper().parse(m).collectEntries { k, v -> [(k): v as int] }) }
    if (params.gpu) {
        esmc_out = ESMC(gpuTodo(fastas, cached, 'esmc'))
        esmc = gpuResults(cached, 'esmc', esmc_out)
        // SAE encodes what ESMC embedded, so a chunk whose ESMC gave up gets no SAE task.
        plm = esmc_out.map { i, r -> tuple(i, [r]) }
            .mix(cached.filter { i, r, n -> !n.esmc }.map { i, r, n -> tuple(i, []) })
        sae = gpuResults(cached, 'sae', SAE(
            gpuTodo(fastas, cached, 'sae').join(cached).join(plm).map { i, f, t, r, n, e -> tuple(i, f, r, e, t) }
        ))
        fold = gpuResults(cached, 'fold', FOLD(gpuTodo(fastas, cached, 'fold')))
    } else {
        esmc = sae = fold = cached.map { i, r, n -> tuple(i, []) }
    }
    gpu_chunks = GPU_CHUNK(cached.map { i, r, n -> tuple(i, r) }.join(esmc).join(sae).join(fold))

    // ── Protein modules: once per unique protein, per chunk ──
    protein_units = byUnit(BIOPHYSICS(proteinUnits(chunks, 'biophysics'))
        .mix(
            MOTIFS(proteinUnits(chunks, 'motifs')),
            LOCALIZATION(proteinUnits(chunks, 'localization')),
            SIGNALP(proteinUnits(chunks, 'signalp')),
            TARGETP(proteinUnits(chunks, 'targetp')),
            DOMAINS(proteinUnits(chunks, 'domains')),
            STABILITY(proteinUnits(chunks, 'stability'))
        ))
    protein_results = protein_units.groupTuple(size: 7)  // one directory per protein module, per chunk
    sse_units = SSE(chunks.map { c, i -> tuple(i, c) }.join(cached).join(fold)
            .map { i, c, r, n, f -> tuple(i, chunkFasta(c, i), c, token('sse'), r, f) })
    sse_results = sse_units.map { it[1] }.collect().ifEmpty([])
    rigid_units = RIGID(chunks.map { c, i -> tuple(i, c) }.join(cached).join(fold)
            .map { i, c, r, n, f -> tuple(i, chunkFasta(c, i), c, token('rigid'), r, f) })
    rigid_results = rigid_units.map { it[1] }.collect().ifEmpty([])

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

    // ── prot_annot per protein chunk, once that chunk's module, SSE, rigid and GPU layers exist ──
    prot_annot = PROT_ANNOT(
        protein_results.join(sse_units).join(rigid_units).join(gpu_chunks).combine(catalog).combine(massspec)
    ).collect()

    // ── Compare per shard, then collect prot_annot.parquet and all_paired.parquet ──
    compared = COMPARE(
        shard_results.combine(catalog).combine(sse_results.map { [it] }).combine(rigid_results.map { [it] })
            .combine(prot_annot.map { [it] }).combine(massspec)
            .combine(GPU_ALL(gpu_chunks.map { it[1] }.collect()))   // compare reads the esmc, sae and fold layers
    )
    COLLECT(catalog, compared.collect().ifEmpty([]), prot_annot)
    LAYERS(protein_units.map { it[1] }.mix(shard_units.map { it[1] }, sse_units.map { it[1] }, rigid_units.map { it[1] }, massspec).collect())
}
