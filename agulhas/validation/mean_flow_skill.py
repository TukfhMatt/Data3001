"""
Agulhas Region — Mean-Flow Skill
How much of a one-step move the mean flow of its cell explains, and how that
depends on how strong the flow is. For each drogue type, every move over τ is
predicted by the mean move from that cell of the drifters outside its fold (the
same folds of whole drifters as held_out, cells with at least MIN_DRIFTERS
training drifters), and the score is R² = 1 − Σ|move − prediction|² / Σ|move|²:
the share of the squared displacement the cell's mean removes. Moves are split by
the speed of that mean (SPEED_BANDS, in m/s), which shows whether a region's skill
is low because its flow is weak or because its moves are less predictable at the
same flow. Intervals come from N_BOOT resamples of whole drifters (the training
means stay as they are, as in a held-out score).

    python -m agulhas mean_flow_skill --res 1 --tau 3.5
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from agulhas.config import DROGUE_TYPES, MIN_DRIFTERS, parse_args, region_prefix, setting_tag
from agulhas.drifters import Drifters
from agulhas.moves import MoveSet
from agulhas.plotting import save_figure
from agulhas.stats import interval
from agulhas.validation.held_out import K_FOLDS, SEED

N_BOOT = 1000
KM_PER_DEG = 111.2                       # local flat-earth approximation of a move's length
SPEED_BANDS = ((0.0, 0.1), (0.1, 0.2), (0.2, np.inf))
COLORS = {"drogued": "#2a78d6", "undrogued": "#eb6834"}


# ── Moves and predictions ────────────────────────────────────────────────────
def band_label(lo, hi):
    return f"below {hi:g} m/s" if lo == 0 else f"above {lo:g} m/s" if np.isinf(hi) else f"{lo:g}–{hi:g} m/s"


def displacements(drifters, moves, flag):
    """Ordinary moves of one drogue type: (east, north displacement in km, start cell, drifter)."""
    ordinary = moves.of_type_mask(flag) & ~moves.stranded
    start, end = moves.start[ordinary], moves.end[ordinary]
    lat = np.radians((drifters.lat[start] + drifters.lat[end]) / 2)
    d = np.stack([(drifters.lon[end] - drifters.lon[start]) * KM_PER_DEG * np.cos(lat),
                  (drifters.lat[end] - drifters.lat[start]) * KM_PER_DEG], axis=1)
    return d, moves.cell_flat[start].astype(int), drifters.traj_idx[start]


def fold_assignment(drifters, in_R, rng):
    """Fold of each drifter per drogue type, drawn as held_out draws them: {name: fold per drifter}."""
    out = {}
    for name, flag in DROGUE_TYPES.items():
        trajs = np.unique(drifters.traj_idx[in_R & (drifters.drogue == flag)])
        out[name] = np.full(drifters.ds.sizes["traj"], -1)
        for f, part in enumerate(np.array_split(rng.permutation(trajs), K_FOLDS)):
            out[name][part] = f
    return out


def held_out_means(d, cell, traj, fold, n_cells):
    """Each move's prediction, the mean move of its cell among the other folds' drifters, and
    whether that cell has MIN_DRIFTERS of them."""
    pred = np.zeros_like(d)
    scored = np.zeros(len(d), bool)
    for f in range(K_FOLDS):
        train, test = fold != f, fold == f
        n = np.bincount(cell[train], minlength=n_cells)
        pairs = np.unique(cell[train].astype(np.int64) * (traj.max() + 1) + traj[train])
        n_drifters = np.bincount(pairs // (traj.max() + 1), minlength=n_cells)
        mean = np.stack([np.bincount(cell[train], d[train, k], n_cells) / np.maximum(n, 1) for k in (0, 1)], axis=1)
        use = test & (n_drifters >= MIN_DRIFTERS)[cell]
        pred[use], scored[use] = mean[cell[use]], True
    return pred, scored


# ── Scores ───────────────────────────────────────────────────────────────────
def drifter_sums(d, pred, traj, speed):
    """Per drifter and band (the last row is all moves): squared miss, squared move, number of moves."""
    ids, idx = np.unique(traj, return_inverse=True)
    miss, size = ((d - pred) ** 2).sum(axis=1), (d ** 2).sum(axis=1)
    rows = [(speed >= lo) & (speed < hi) for lo, hi in SPEED_BANDS] + [np.ones(len(d), bool)]
    return [np.array([np.bincount(idx[m], w[m], len(ids)) for m in rows]) for w in (miss, size, np.ones(len(d)))]


def scores_with_intervals(miss, size, count, rng):
    """R² and share of moves per band, with 95% intervals from resampled drifters: {band row: ...}."""
    n = miss.shape[1]
    def score(w):
        return 1 - (miss @ w) / (size @ w), (count @ w) / (count[-1] @ w)
    full = score(np.ones(n))
    draws = [score(np.bincount(rng.integers(n, size=n), minlength=n)) for _ in range(N_BOOT)]
    r2_lo, r2_hi = interval([x[0] for x in draws])
    sh_lo, sh_hi = interval([x[1] for x in draws])
    return full, (r2_lo, r2_hi), (sh_lo, sh_hi)


def score_rows(name, miss, size, count, rng):
    """One table row per speed band and for all moves of a drogue type."""
    (r2, share), (r2_lo, r2_hi), (sh_lo, sh_hi) = scores_with_intervals(miss, size, count, rng)
    labels = [band_label(lo, hi) for lo, hi in SPEED_BANDS] + ["all moves"]
    return [{"drogue": name, "band": labels[i], "moves": int(count[i].sum()), "share": share[i],
             "share_lo": sh_lo[i], "share_hi": sh_hi[i], "r2": r2[i], "r2_lo": r2_lo[i], "r2_hi": r2_hi[i]}
            for i in range(len(labels))]


def skill_table(drifters, moves, args, rng):
    """R² and share of moves by speed band, per drogue type."""
    folds = fold_assignment(drifters, moves.in_R, np.random.default_rng(SEED))
    rows = []
    for name, flag in DROGUE_TYPES.items():
        d, cell, traj = displacements(drifters, moves, flag)
        fold = folds[name][traj]
        pred, scored = held_out_means(d, cell, traj, fold, moves.grid.n_cells)
        d, pred, traj = d[scored], pred[scored], traj[scored]
        speed = np.hypot(pred[:, 0], pred[:, 1]) / (args.tau * 86.4)
        rows += score_rows(name, *drifter_sums(d, pred, traj, speed), rng)
    return pd.DataFrame(rows)


# ── Output ───────────────────────────────────────────────────────────────────
def print_table(table, args):
    pd.set_option("display.width", 200)
    print(f"Mean-flow skill, {args.res:g}°, τ = {args.tau:g} d, folds of whole drifters, 95% intervals")
    out = table.assign(share=lambda t: [f"{s:.0%} ({lo:.0%}–{hi:.0%})" for s, lo, hi in zip(t.share, t.share_lo, t.share_hi)],
                       r2=lambda t: [f"{r:.3f} ({lo:.3f}–{hi:.3f})" for r, lo, hi in zip(t.r2, t.r2_lo, t.r2_hi)])
    print(out[["drogue", "band", "moves", "share", "r2"]].to_string(index=False))


def plot_table(table, path):
    bands = table[table["band"] != "all moves"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, col, title in zip(axes, ("share", "r2"), ("Share of moves", "R² of the cell's mean move")):
        for k, (name, color) in enumerate(COLORS.items()):
            g = bands[bands["drogue"] == name]
            x = np.arange(len(g)) + (k - 0.5) * 0.35
            ax.bar(x, g[col], 0.35, color=color, label=name.capitalize(),
                   yerr=[g[col] - g[f"{col}_lo"], g[f"{col}_hi"] - g[col]], capsize=3)
        ax.set_xticks(range(len(g)), g["band"], fontsize=8)
        ax.set_xlabel("Mean speed of the cell")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=9)
    save_figure(path)


def main(argv=None):
    args = parse_args(__doc__, grid=True, lag=True, argv=argv)
    tag = setting_tag(args.res, args.tau, args.box)
    out_csv = f"data/mean_flow_skill_{tag}.csv"
    out_png = f"figures/{region_prefix(args.data)}_mean_flow_skill_{tag}.png"

    drifters = Drifters(args.data)
    moves = MoveSet(drifters, args.box, args.res, args.tau)
    table = skill_table(drifters, moves, args, np.random.default_rng(SEED))

    table.to_csv(out_csv, index=False)
    plot_table(table, out_png)
    print_table(table, args)
    print(f"\nSaved → {out_csv}, {out_png}")


if __name__ == "__main__":
    main()
