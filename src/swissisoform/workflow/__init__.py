"""Annotation split into steps that run alone (the Nextflow workflow's units).

``scripts/run.py --catalog-out <dir>`` writes the catalog once (the restricted
start frame, gene shards, protein and peptide chunks); ``swissiso module run``
runs one step over one shard or protein chunk and writes its results;
``swissiso pepquery search`` runs one PepQuery search; ``swissiso compare``
attaches every step's results to the shard's genes and runs today's compare →
score → tags → write (``runner.finish`` / ``runner.write_outputs``).

Stage 1 of ``docs/plans/nextflow_annotation.md``: each step stores exactly what
its module returns today, so a shard compared from step results equals the same
shard run by ``scripts/run.py``.
"""
