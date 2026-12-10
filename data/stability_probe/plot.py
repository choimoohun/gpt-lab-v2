"""Render presentation figures from saved stability-probe JSON only."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "stability_probe"
OUT = ROOT / "assets" / "presentation"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2374AB"
ORANGE = "#D46A28"
GREY = "#727C87"
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def setup(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.23)
    ax.set_axisbelow(True)


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


def epoch_losses(condition, field):
    epochs = condition["epochs"]
    xs = [e["epoch"] for e in epochs]
    ys = [e[field] for e in epochs]
    assert xs == list(range(1, len(xs) + 1))
    return xs, ys


def plot_scale(lm, forward, model_name="Smoke", output="stability_scale.png"):
    baseline = lm["conditions"]["baseline"]
    removed = lm["conditions"]["no_scale"]
    scaled = forward["conditions"]["scaled"]
    unscaled = forward["conditions"]["unscaled"]
    assert scaled["rows"] == unscaled["rows"] > 0

    fig, (left, right) = plt.subplots(1, 2, figsize=(13.4, 4.3), layout="constrained")
    heights = [scaled["mean_largest_weight"], unscaled["mean_largest_weight"]]
    left.bar([0, 1], heights, color=[BLUE, ORANGE], width=0.55)
    left.set_xticks([0, 1], ["Scaled", "No scaling"])
    left.set_ylim(0, min(1, max(heights) * 1.26))
    setup(left, "Mean largest attention weight")
    left.set_title(f"Fixed {model_name} checkpoint / {scaled['rows']} attention rows")
    for x, y in enumerate(heights):
        left.text(x, y + max(heights) * 0.04, f"{y:.3f}", ha="center", weight="bold")

    for item, label, color in [(baseline, "Scaled", BLUE), (removed, "No scaling", ORANGE)]:
        xs, ys = epoch_losses(item, "val_full_loss")
        right.plot(xs, ys, "o-", lw=2.2, ms=6, color=color, label=label)
        right.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(-6, 28 if label == "No scaling" else -18),
                       textcoords="offset points", color=color, weight="bold")
    right.xaxis.set_major_locator(MaxNLocator(integer=True))
    right.set_xlim(0.8, len(baseline["epochs"]) + 0.55)
    right.set_xlabel("Epoch")
    setup(right, "Full-slice validation loss")
    right.set_title(f"Fresh {len(baseline['epochs'])}-epoch {model_name} training")
    right.legend(loc="upper right", frameon=False)
    save(fig, output)


def plot_clip(lm, model_name="Smoke", output="stability_clip.png"):
    baseline = lm["conditions"]["baseline"]
    removed = lm["conditions"]["no_clip"]
    steps = baseline["steps"]
    over = baseline["preclip_norm_over_1"]
    assert steps == removed["steps"] > 0 and 0 <= over <= steps

    fig, (left, right) = plt.subplots(1, 2, figsize=(13.4, 4.3), layout="constrained")
    left.barh([0], [steps - over], color=GREY, height=0.43, label="At or below 1.0")
    left.barh([0], [over], left=[steps - over], color=ORANGE, height=0.43, label="Above 1.0")
    left.set_yticks([0], ["Gradient updates"])
    left.set_xlim(0, steps)
    left.set_xlabel("Update count")
    left.set_title(f"Before clipping / {model_name} baseline")
    left.text(steps - over / 2 if over else steps / 2, 0,
              f"{over} / {steps} above 1.0" if not over else f"{over} / {steps}",
              ha="center", va="center",
              color="white", weight="bold")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, 0.94), frameon=False)

    for item, label, color, marker, style in [
        (baseline, "Clipping at 1.0", BLUE, "o", "-"),
        (removed, "No clipping", ORANGE, "x", "--"),
    ]:
        xs, ys = epoch_losses(item, "val_full_loss")
        right.plot(xs, ys, marker=marker, linestyle=style, lw=2.1, ms=7,
                   color=color, label=label, zorder=3 if marker == "x" else 2)
    right.xaxis.set_major_locator(MaxNLocator(integer=True))
    right.set_xlim(0.8, len(baseline["epochs"]) + 0.35)
    right.set_xlabel("Epoch")
    setup(right, "Full-slice validation loss")
    right.set_title(f"Fresh {len(baseline['epochs'])}-epoch {model_name} training")
    right.legend(loc="upper right", frameon=False)
    right.text(0.02, 0.09,
               f"Final: clip {baseline['epochs'][-1]['val_full_loss']:.4f}  |  "
               f"no clip {removed['epochs'][-1]['val_full_loss']:.4f}",
               transform=right.transAxes, ha="left", color="#343B42",
               bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    save(fig, output)


def plot_dropout(classifier):
    applied = classifier["conditions"]["dropout_0_1"]["epochs"]
    removed = classifier["conditions"]["dropout_0"]["epochs"]
    assert [e["epoch"] for e in applied] == [e["epoch"] for e in removed] == [1, 2, 3, 4, 5]

    fig, (left, right) = plt.subplots(1, 2, figsize=(13.4, 4.3), layout="constrained")
    for ax, split, title in [(left, "train_full", "Training reviews / all 4,000"),
                             (right, "val_full", "Validation reviews / all 800")]:
        for epochs, label, color in [(applied, "Dropout 0.1", BLUE), (removed, "No dropout", ORANGE)]:
            xs = [e["epoch"] for e in epochs]
            ys = [e[split]["loss"] for e in epochs]
            ax.plot(xs, ys, "o-", lw=2.2, ms=6, color=color, label=label)
            ax.annotate(f"{ys[-1]:.3f}", (5, ys[-1]), xytext=(7, 0),
                        textcoords="offset points", color=color, ha="left", va="center", weight="bold")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(0.8, 5.65)
        ax.margins(y=0.13)
        ax.set_xlabel("Epoch")
        setup(ax, "Full-set loss")
        ax.set_title(title)
        ax.legend(loc="upper left" if split == "val_full" else "upper right", frameon=False)
    save(fig, "stability_dropout.png")


def plot_layernorm(training, forward):
    baseline = training["conditions"]["baseline"]
    removed = training["conditions"]["no_block_norm"]
    before = forward["conditions"]["input"]
    after = forward["conditions"]["output"]
    assert before["tokens"] == after["tokens"] > 0
    assert len(baseline["epochs"]) == len(removed["epochs"]) == 16

    fig, (left, right) = plt.subplots(1, 2, figsize=(13.4, 4.3), layout="constrained")
    heights = [before["mean_feature_std"], after["mean_feature_std"]]
    left.bar([0, 1], heights, color=[GREY, BLUE], width=0.55)
    left.set_xticks([0, 1], ["Before norm1", "After norm1"])
    left.set_ylim(0, max(heights) * 1.26)
    setup(left, "Mean per-token feature std")
    left.set_title(f"Fixed Light checkpoint / {before['tokens']:,} tokens")
    for x, y in enumerate(heights):
        left.text(x, y + max(heights) * 0.04, f"{y:.3f}", ha="center", weight="bold")

    for item, label, color, offset in ((baseline, "With block LayerNorm", BLUE, 42),
                                       (removed, "No block LayerNorm", ORANGE, 18)):
        xs, ys = epoch_losses(item, "val_full_loss")
        right.plot(xs, ys, "o-", lw=2.2, ms=5, color=color, label=label)
        right.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(-4, offset),
                       textcoords="offset points", ha="right", color=color, weight="bold")
    right.xaxis.set_major_locator(MaxNLocator(integer=True))
    right.set_xlim(0.8, 16.35)
    right.set_xlabel("Epoch")
    setup(right, "Full-slice validation loss")
    right.set_title("Fresh 16-epoch Light training")
    right.legend(loc="upper right", frameon=False)
    save(fig, "stability_light_layernorm.png")


if __name__ == "__main__":
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] not in ("light", "long", "layernorm")):
        raise SystemExit("usage: plot.py [light|long|layernorm]")
    if len(sys.argv) == 2 and sys.argv[1] == "layernorm":
        plot_layernorm(load("light_layernorm.json"), load("light_layernorm_forward.json"))
        raise SystemExit(0)
    long = len(sys.argv) == 2 and sys.argv[1] == "long"
    model_name = "Light" if len(sys.argv) == 2 else "Smoke"
    prefix = "light_" if model_name == "Light" else ""
    lm = load("light_lm_long.json" if long else (prefix + "lm.json" if prefix else "smoke.json"))
    suffix = "_long" if long else ""
    plot_scale(lm, load(prefix + "forward.json" if prefix else "forward.json"),
               model_name, f"stability_{prefix}scale{suffix}.png")
    plot_clip(lm, model_name, f"stability_{prefix}clip{suffix}.png")
    if not long:
        plot_dropout(load("classifier.json"))
