"""Train the N-terminal stability ensemble and write it as reference data.

The product is ``data/reference/stability/<version>/``: ``model.npz`` with one
weight set per ensemble member, and ``manifest.json`` recording the version, the
architecture the weights belong to, the training data's checksum, the gene split
and the held-out metrics. ``modules/stability.py`` reads both and does inference
in NumPy.

Provisioned, not computed per run: training needs torch and a GPU, and the same
inputs always give the same weights, so this follows the tag registry's pattern
(a versioned artifact built once, checked by hash) rather than the pipeline's
fresh-rerun contract.

The split is by gene, not by row: the two N-termini of one gene differ by a
single shifted residue, so a random row split lets a gene's second N-terminus
leak into training. The test genes here are scored once and never tuned against.

  python scripts/setup/build_stability_model.py --dataset <csv> --version v1

Requires the ``swissisoform-v2-esm`` environment (torch). Run it on a GPU node:

  sbatch --partition=nvidia-A100-20 --gres=gpu:1 ... --wrap="python ..."
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}
LEN = 23
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Arch:
    """The architecture the shipped weights belong to.

    Chosen by a greedy champion/challenger search on gene-held-out within-gene
    delta PSI; the record of that search is in the pull request, not here. CLS
    pooling rather than mean because mean over 23 positions dilutes residue 1,
    which the N-end rule makes the strongest single predictor.
    """

    d_model: int = 128
    layers: int = 3
    heads: int = 8
    dropout: float = 0.0
    lr: float = 3e-3
    weight_decay: float = 1e-2
    batch: int = 256
    steps: int = 48_000


class PSITransformer(nn.Module):
    """Encoder over the first 23 residues, read out at a prepended CLS token."""

    def __init__(self, arch: Arch) -> None:
        """Build the encoder and head for *arch*."""
        super().__init__()
        d = arch.d_model
        self.arch = arch
        self.residue = nn.Embedding(20, d)
        self.position = nn.Embedding(LEN + 1, d)
        self.cls = nn.Parameter(torch.randn(d) * d**-0.5)
        layer = nn.TransformerEncoderLayer(
            d,
            arch.heads,
            dim_feedforward=4 * d,
            dropout=arch.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, arch.layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(arch.dropout),
            nn.Linear(d, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predicted PSI for tokenised N-termini, shape ``(batch, 23)``."""
        h = self.residue(x)
        h = torch.cat([self.cls.expand(len(x), 1, -1), h], dim=1)
        pos = torch.arange(h.shape[1], device=x.device).unsqueeze(0)
        h = self.encoder(h + self.position(pos))
        return self.head(h[:, 0]).squeeze(-1)


def tokenise(seqs) -> np.ndarray:
    """Sequences to index arrays, truncated to the measured 23 residues."""
    return np.stack([[IDX[c] for c in s[:LEN]] for s in seqs])


def load_dataset(path: Path) -> tuple[pd.DataFrame, str]:
    """The GPS measurements, plus the file's sha256 for the manifest.

    Columns: ``Gene Symbol``, ``PSI``, ``Amino Acid Sequence``. Sequences are 23
    or 24 residues, the longer ones carrying the initiator methionine; the
    ``with_met`` flag keeps the two forms of one N-terminus distinguishable,
    because dropping the Met exposes a new residue 1 and so a genuinely
    different peptide rather than a replicate.
    """
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = pd.read_csv(path)
    raw = raw.rename(
        columns={
            "Gene Symbol": "gene",
            "PSI": "psi",
            "Amino Acid Sequence": "seq",
        }
    )
    raw = raw[raw.seq.notna() & raw.psi.notna()].copy()
    raw["with_met"] = raw.seq.str.len() > LEN
    raw["seq"] = raw.seq.str[:LEN]
    raw = raw[raw.seq.str.fullmatch(f"[{AA}]{{{LEN}}}")]
    return raw.reset_index(drop=True), digest


def gene_split(genes: np.ndarray, seed: int = 0) -> dict[str, set[str]]:
    """70 / 15 / 15 split of the distinct genes."""
    unique = np.array(sorted(set(genes)))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    a, b = int(0.70 * len(unique)), int(0.85 * len(unique))
    return {
        "train": set(unique[order[:a]]),
        "val": set(unique[order[a:b]]),
        "test": set(unique[order[b:]]),
    }


def train_member(arch: Arch, x_fit, y_fit, x_val, y_val, seed: int) -> PSITransformer:
    """Fit one member, keeping the weights that scored best on the inner split."""
    torch.manual_seed(seed)
    model = PSITransformer(arch).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=arch.lr, weight_decay=arch.weight_decay)
    per_epoch = max(1, len(x_fit) // arch.batch)
    epochs = max(1, -(-arch.steps // per_epoch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=arch.lr, total_steps=arch.steps)
    mse = nn.MSELoss()

    best, best_state, step = -np.inf, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x_fit), device=DEV)
        for i in range(0, len(perm) - arch.batch + 1, arch.batch):
            if step >= arch.steps:
                break
            batch = perm[i : i + arch.batch]
            opt.zero_grad()
            mse(model(x_fit[batch]), y_fit[batch]).backward()
            opt.step()
            if step < arch.steps - 1:
                sched.step()
            step += 1
        model.eval()
        with torch.inference_mode():
            pred = model(x_val)
            score = (
                1 - ((pred - y_val) ** 2).sum().item() / ((y_val - y_val.mean()) ** 2).sum().item()
            )
        if score > best:
            best = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.inference_mode()
def predict(model: PSITransformer, x: torch.Tensor, batch: int = 4096) -> np.ndarray:
    """Predictions for a tensor of tokenised N-termini."""
    return np.concatenate([model(x[i : i + batch]).cpu().numpy() for i in range(0, len(x), batch)])


def delta_metrics(frame: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """Accuracy on the within-gene difference, the quantity the pipeline asks for.

    Restricted to N-termini measured both with and without the initiator Met,
    where both members are held out. Absolute PSI is partly predictable from
    gross composition; the difference between two N-termini of one gene is the
    harder question and the one an isoform comparison actually poses.
    """
    local = frame.reset_index(drop=True).assign(pred=pred, row=lambda f: np.arange(len(f)))
    local["nterm"] = (
        local.gene + "|" + np.where(local.with_met, local.seq.str[1:], local.seq.str[:-1])
    )
    both = local.groupby("nterm").filter(lambda g: len(g) == 2 and g.with_met.nunique() == 2)
    rows = both.sort_values(["nterm", "with_met"]).groupby("nterm")["row"].apply(list)
    if len(rows) < 2:
        return {}
    left = np.array([r[0] for r in rows])
    right = np.array([r[1] for r in rows])
    measured = local.psi.values[left] - local.psi.values[right]
    predicted = pred[left] - pred[right]
    ss_tot = ((measured - measured.mean()) ** 2).sum()
    big = np.abs(measured) >= 1.0
    return {
        "pairs": int(len(rows)),
        "delta_r2": float(1 - ((predicted - measured) ** 2).sum() / ss_tot),
        "delta_rho": float(spearmanr(measured, predicted)[0]),
        "delta_mae": float(np.abs(predicted - measured).mean()),
        "delta_direction": float(np.mean(np.sign(measured) == np.sign(predicted))),
        "delta_direction_big": float(np.mean(np.sign(measured[big]) == np.sign(predicted[big]))),
        "pairs_big": int(big.sum()),
    }


def main() -> None:
    """Train the ensemble, score it on the held-out genes, and write the artifact."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True, help="the GPS measurements CSV")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--members", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None, help="defaults to the reference-data dir")
    args = ap.parse_args()

    if args.out is None:
        # Resolved before training, not after: this import fails in the GPU
        # environment, which carries torch but not the swissisoform package, and
        # failing here costs a second instead of discarding a trained ensemble.
        # Pass --out explicitly to build there.
        from swissisoform import references

        args.out = references.STABILITY_DIR / args.version
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    arch = Arch()
    frame, digest = load_dataset(args.dataset)
    split = gene_split(frame.gene.values)
    part = {k: frame.index[frame.gene.isin(v)].to_numpy() for k, v in split.items()}
    print(
        f"{len(frame)} measurements over {frame.gene.nunique()} genes; "
        f"train {len(part['train'])} / val {len(part['val'])} / test {len(part['test'])} rows",
        flush=True,
    )

    x = torch.tensor(tokenise(frame.seq), dtype=torch.long, device=DEV)
    y = torch.tensor(frame.psi.values.astype(np.float32), device=DEV)

    members, test_preds = [], []
    for seed in range(args.members):
        model = train_member(
            arch, x[part["train"]], y[part["train"]], x[part["val"]], y[part["val"]], seed
        )
        members.append(model)
        test_preds.append(predict(model, x[part["test"]]))
        print(f"  member {seed} trained", flush=True)

    truth = frame.psi.values[part["test"]]
    stacked = np.stack(test_preds)
    mean = stacked.mean(axis=0)
    ss_tot = ((truth - truth.mean()) ** 2).sum()
    metrics = {
        "test_genes": len(split["test"]),
        "test_rows": int(len(truth)),
        "r2_ensemble": float(1 - ((mean - truth) ** 2).sum() / ss_tot),
        "r2_member_mean": float(np.mean([1 - ((p - truth) ** 2).sum() / ss_tot for p in stacked])),
        "rho_ensemble": float(spearmanr(truth, mean)[0]),
        "mae_ensemble": float(np.abs(mean - truth).mean()),
        "mean_spread": float(stacked.std(axis=0).mean()),
        **delta_metrics(frame.loc[part["test"]], mean),
    }
    print(json.dumps(metrics, indent=2), flush=True)

    arrays = {
        f"m{i}/{k}": v.detach().cpu().numpy()
        for i, m in enumerate(members)
        for k, v in m.state_dict().items()
    }
    np.savez(out / "model.npz", **arrays)
    manifest = {
        "version": args.version,
        "members": len(members),
        "d_model": arch.d_model,
        "layers": arch.layers,
        "heads": arch.heads,
        "pooling": "cls",
        "nterm_len": LEN,
        "dataset": args.dataset.name,
        "dataset_sha256": digest,
        "rows": int(len(frame)),
        "genes": int(frame.gene.nunique()),
        "split_seed": 0,
        "steps": arch.steps,
        "held_out": metrics,
        "model_sha256": hashlib.sha256((out / "model.npz").read_bytes()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out}/model.npz and manifest.json", flush=True)


if __name__ == "__main__":
    main()
