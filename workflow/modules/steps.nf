/*
 * The two module process bodies. main.nf includes each once per module, under the
 * module's name (BIOPHYSICS, VARIANTS, …), so every module is its own process:
 * its own resources (nextflow.config, withName), trace rows and task hashes.
 * The science is in `swissiso module run <step>` (workflow/steps.py).
 */

// A protein module over one or more protein chunks (main.nf's params.module_chunk),
// one output directory per chunk.
process PROTEIN_MODULE {
    tag "${step} chunk ${chunks.join(',')}"
    label 'step'

    input:
    tuple val(step), path(catalog), val(chunks), val(rerun)

    output:
    path "${step}_chunk_*.parquet"

    script:
    """
    for i in ${chunks.join(' ')}; do
        swissiso module run ${step} --catalog ${catalog} --unit \$i \\
            --out ${step}_chunk_\$i.parquet
    done
    """

    stub:
    """
    for i in ${chunks.join(' ')}; do mkdir ${step}_chunk_\$i.parquet; done
    """
}

// A shard module over one or more gene shards, once `ready` (its GPU cache) has
// emitted; one output directory per shard.
process SHARD_MODULE {
    tag "${step} shard ${shards.join(',')}"
    label 'step'

    input:
    tuple val(step), path(catalog), val(shards), val(rerun), val(ready)

    output:
    path "${step}_shard_*.parquet"

    script:
    """
    for k in ${shards.join(' ')}; do
        swissiso module run ${step} --catalog ${catalog} --unit \$k \\
            --out ${step}_shard_\$k.parquet
    done
    """

    stub:
    """
    for k in ${shards.join(' ')}; do mkdir ${step}_shard_\$k.parquet; done
    """
}
