"""Deux figures : l'inflation globale, et l'inflation classe par classe
rapportée au taux de contamination de chaque classe."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NOMS = {"akiec": "kératoses actiniques", "bcc": "carcinome basocellulaire",
        "bkl": "kératoses bénignes", "df": "dermatofibrome", "mel": "mélanome",
        "nv": "nævus", "vasc": "lésions vasculaires"}
# décalages manuels, pour que les étiquettes ne se chevauchent pas
DECAL = {"akiec": (6, 8), "bcc": (6, -14), "bkl": (6, 5), "df": (-8, -16),
         "mel": (-10, 10), "nv": (8, 2), "vasc": (6, 5)}


def main(a):
    an = json.load(open(os.path.join(a.results, "analyse.json"), encoding="utf-8"))
    st = json.load(open(os.path.join(a.data, "stats_donnees.json"), encoding="utf-8"))
    img = an["image"]["agrege"]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))

    # 1. exactitude équilibrée des trois vues du même test
    vues = [("Test entier\n(chiffre publié\npar un protocole naïf)", "test_rapporte"),
            ("Strate contaminée\n(lésion vue à\nl'entraînement)", "test_contamine"),
            ("Strate propre\n(lésion jamais\nvue)", "test_propre")]
    vals = [img[k]["exactitude_equilibree"]["moyenne"] for _, k in vues]
    errs = [img[k]["exactitude_equilibree"]["ecart_type"] for _, k in vues]
    cols = ["#5b6670", "#c4452f", "#2f6fa8"]
    b = ax[0].bar([v[0] for v in vues], vals, yerr=errs, capsize=4, color=cols, width=0.6)
    for r, v in zip(b, vals):
        ax[0].text(r.get_x() + r.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=10)
    ax[0].set_ylabel("exactitude équilibrée")
    ax[0].set_ylim(0, max(vals) * 1.25)
    ax[0].set_title("Un seul modèle, un seul jeu de test, trois lectures", fontsize=10)
    ax[0].tick_params(axis="x", labelsize=8)
    ax[0].grid(axis="y", alpha=.3)

    # 2. écart de rappel par classe contre taux de contamination de la classe
    xs, ys, labs = [], [], []
    for c in CLASSES:
        d = img["difference_par_classe"].get(c)
        if d is None:
            continue
        xs.append(st["contamination_par_classe"][c]["part"] * 100)
        ys.append(d["moyenne"] * 100)
        labs.append(c)
    ax[1].axhline(0, color="#999", lw=.8)
    ax[1].scatter(xs, ys, s=60, color="#c4452f", zorder=3)
    for x, y, l in zip(xs, ys, labs):
        ha = "right" if DECAL.get(l, (6, 4))[0] < 0 else "left"
        ax[1].annotate(NOMS[l], (x, y), textcoords="offset points",
                       xytext=DECAL.get(l, (6, 4)), fontsize=8, ha=ha)
    if len(xs) > 2:
        k = np.polyfit(xs, ys, 1)
        gx = np.linspace(min(xs), max(xs), 10)
        ax[1].plot(gx, np.polyval(k, gx), color="#2f6fa8", lw=1, ls="--",
                   label=f"pente {k[0]:.2f}, r = {np.corrcoef(xs, ys)[0, 1]:.2f}")
        ax[1].legend(fontsize=8)
    ax[1].set_xlabel("part des images de test de la classe dont la lésion\nest vue à l'entraînement (%)")
    ax[1].set_xlim(min(xs) - 4, max(xs) + 6)
    ax[1].set_ylabel("rappel contaminé moins\nrappel propre (points)")
    ax[1].set_title("L'inflation suit-elle le taux de duplication ?", fontsize=10)
    ax[1].grid(alpha=.3)

    fig.tight_layout()
    p = os.path.join(a.results, "figure.png")
    fig.savefig(p, dpi=140)
    print("figure écrite :", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data")
    main(ap.parse_args())
