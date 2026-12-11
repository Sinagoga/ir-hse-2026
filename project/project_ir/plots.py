import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import REPORTS


def plot(results):
    ax = results.plot.barh(xlim=(0, 1), xlabel="nDCG@10")
    ax.bar_label(ax.containers[0], fmt="%.4f")
    plt.tight_layout()
    plt.savefig(REPORTS / "figures" / "validation.png", dpi=150)
    plt.close()
