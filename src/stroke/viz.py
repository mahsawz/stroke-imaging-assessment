"""Plotting helpers shared by all tasks."""
import matplotlib

matplotlib.use("Agg")  # no screen on the cluster: draw straight to files
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# One fixed colour per hemorrhage subtype (index = BHSD label value).
SUBTYPE_COLORS = ["none", "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4"]


def show(ax, img, title=None, cmap="gray", vmin=None, vmax=None):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)


def overlay(ax, img, mask, color="#ff3030", alpha=0.45, title=None, contour=False, vmin=None, vmax=None):
    """Grey image with a binary mask drawn on top (filled, or just its outline)."""
    show(ax, img, title, vmin=vmin, vmax=vmax)
    m = mask > 0
    if not m.any():
        return
    if contour:
        ax.contour(m, levels=[0.5], colors=[color], linewidths=0.9)
    else:
        ax.imshow(np.ma.masked_where(~m, m), cmap=ListedColormap([color]), alpha=alpha, interpolation="nearest")


def overlay_multiclass(ax, img, label, alpha=0.5, title=None):
    """Grey CT with each hemorrhage subtype filled in its own colour."""
    show(ax, img, title)
    for v in range(1, len(SUBTYPE_COLORS)):
        m = label == v
        if m.any():
            ax.imshow(np.ma.masked_where(~m, m), cmap=ListedColormap([SUBTYPE_COLORS[v]]), alpha=alpha,
                      interpolation="nearest")


def save(fig, path, dpi=150):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path}")
