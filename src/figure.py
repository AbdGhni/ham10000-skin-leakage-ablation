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
DECAL = {"akiec": (-8, 6), "bcc": (6, -15), "bkl": (6, 6), "df": (-8, -16),
         "mel": (7, 2), "nv": (8, 2), "vasc": (6, 6)}


def depuis_resume(ch):
    """Replie sur results/resume.json, qui contient les agregats publies."""
    r = json.load(open(ch, encoding="utf-8"))
    si, d = r["split_image"], r["donnees"]
    barres = [("Test entier\n(chiffre publié\npar un protocole naïf)", si["test_rapporte"]["ba"]),
              ("Strate contaminée\n(lésion vue à\nl'entraînement)", si["test_contamine"]["ba"]),
              ("Strate propre\n(lésion jamais\nvue)", si["test_propre"]["ba"])]
    pts = [(d["contamination_par_classe_pct"][c], v * 100, c)
           for c, v in si["difference_rappel_par_classe"].items()]
    return barres, pts


def main(a):
    chemin_an = os.path.join(a.results, "analyse.json")
    if os.path.exists(chemin_an):
        an = json.load(open(chemin_an, encoding="utf-8"))
        st = json.load(open(os.path.join(a.data, "stats_donnees.json"), encoding="utf-8"))
        img = an["image"]["agrege"]
        barres = [("Test entier\n(chiffre publié\npar un protocole naïf)", "test_rapporte"),
                  ("Strate contaminée\n(lésion vue à\nl'entraînement)", "test_contamine"),
                  ("Strate propre\n(lésion jamais\nvue)", "test_propre")]
        barres = [(t, [img[k]["exactitude_equilibree"]["moyenne"],
                       img[k]["exactitude_equilibree"]["ecart_type"]]) for t, k in barres]
        pts = [(st["contamination_par_classe"][c]["part"] * 100,
                img["difference_par_classe"][c]["moyenne"] * 100, c)
               for c in CLASSES if img["difference_par_classe"].get(c)]
    else:
        barres, pts = depuis_resume(os.path.join(a.results, "resume.json"))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))

    # 1. exactitude équilibrée des trois lectures du même test
    vals = [v[0] for _, v in barres]
    errs = [v[1] for _, v in barres]
    b = ax[0].bar([t for t, _ in barres], vals, yerr=errs, capsize=4,
                  color=["#5b6670", "#c4452f", "#2f6fa8"], width=0.6)
    for r, v in zip(b, vals):
        ax[0].text(r.get_x() + r.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=10)
    ax[0].set_ylabel("exactitude équilibrée")
    ax[0].set_ylim(0, max(vals) * 1.25)
    ax[0].set_title("Un seul modèle, un seul jeu de test, trois lectures", fontsize=10)
    ax[0].tick_params(axis="x", labelsize=8)
    ax[0].grid(axis="y", alpha=.3)

    # 2. écart de rappel par classe contre taux de duplication de la classe.
    # Pas de droite ajustée : avec sept classes la pente n'est pas significative
    # et change de signe si l'on retire le nævus. Le nuage est montré tel quel.
    xs = [x for x, _, _ in pts]
    ys = [y for _, y, _ in pts]
    ax[1].axhline(0, color="#999", lw=.8)
    ax[1].scatter(xs, ys, s=60, zorder=3,
                  color=["#c4452f" if y > 0 else "#2f6fa8" for y in ys])
    for x, y, l in pts:
        dx, dy = DECAL.get(l, (6, 4))
        ax[1].annotate(NOMS[l], (x, y), textcoords="offset points", xytext=(dx, dy),
                       fontsize=8, ha="right" if dx < 0 else "left")
    ax[1].set_xlabel("part des images de test de la classe dont la lésion\nest vue à l'entraînement (%)")
    ax[1].set_xlim(min(xs) - 6, max(xs) + 14)
    ax[1].set_ylim(min(ys) - 6, max(ys) + 8)
    ax[1].set_ylabel("rappel contaminé moins\nrappel propre (points)")
    ax[1].set_title("Classe par classe, le gain ne suit pas\nle taux de duplication", fontsize=10)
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
