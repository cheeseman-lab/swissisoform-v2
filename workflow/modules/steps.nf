/*
 * The two module process bodies. main.nf includes each once per module, under the
 * module's name (BIOPHYSICS, VARIANTS, …), so every module is its own process:
 * its own resources (nextflow.config, withName), trace rows and task hashes.
 * The science is in `swissiso module run <step>` (workflow/steps.py).
 */

// A protein module over one protein chunk.
process PROTEIN_MODULE {
    tag "${step} chunk ${chunk}"
    label 'step'

    input:
    tuple val(step), path(catalog), val(chunk), val(rerun)

    output:
    tuple val(chunk), path("${step}_chunk_${chunk}.parquet")

    script:
    """
    swissiso module run ${step} --catalog ${catalog} --unit ${chunk} \\
        --out ${step}_chunk_${chunk}.parquet
    """

    stub:
    """
    mkdir ${step}_chunk_${chunk}.parquet
    """
}

// A shard module over one gene shard, once `ready` (its GPU cache) has emitted.
process SHARD_MODULE {
    tag "${step} shard ${shard}"
    label 'step'

    input:
    tuple val(step), path(catalog), val(shard), val(rerun), val(ready)

    output:
    tuple val(shard), path("${step}_shard_${shard}.parquet")

    script:
    """
    swissiso module run ${step} --catalog ${catalog} --unit ${shard} \\
        --out ${step}_shard_${shard}.parquet
    """

    stub:
    """
    mkdir ${step}_shard_${shard}.parquet
    """
}
