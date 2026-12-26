"""Calcule les contrastes à partir des prédictions brutes, sans réentraîner.

Résultat principal, contraste intra-test apparié : un seul modèle, un seul jeu
de test, découpé après coup en deux strates selon que la lésion de l'image a été
vue ou non à l'entraînement. L'écart entre les deux strates ne peut donc pas
venir d'une différence d'entraînement ni de graine.

Les deux strates n'ont pas la même composition : la strate propre est enrichie
en lésions photographiées une seule fois, et celles-ci ne se répartissent pas
comme les autres entre classes et modes de confirmation du diagnostic. Les
métriques sont donc aussi données après repondération de la strate contaminée
sur la distribution (classe x dx_type) de la strate propre.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEL = CLASSES.index("mel")


def weighted_recalls(y, pred, w, classes):
    out = {}
    for c in classes:
        m = y == c
        if m.sum() == 0 or w[m].sum() == 0:
            continue
        out[CLASSES[c]] = float((w[m] * (pred[m] == c)).sum() / w[m].sum())
    return out


def ece(y, p, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    ok = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def recall_at_specificity(y, p, target=0.90):
    """Rappel du mélanome au seuil qui donne la spécificité visée. L'argmax n'est
    pas un point d'opération clinique ; une spécificité fixée en est un."""
    s = p[:, MEL]
    pos, neg = s[y == MEL], s[y != MEL]
    if len(pos) == 0 or len(neg) == 0:
        return None
    thr = float(np.quantile(neg, target))
    return {"seuil": round(thr, 4), "specificite": round(float((neg <= thr).mean()), 4),
            "rappel_melanome": round(float((pos > thr).mean()), 4)}


def block(y, p, w=None, classes=None):
    classes = classes if classes is not None else sorted(set(y.tolist()))
    pred = p.argmax(1)
    w = np.ones(len(y)) if w is None else w
    rec = weighted_recalls(y, pred, w, classes)
    out = {"n": int(len(y)),
           "exactitude_equilibree": round(float(np.mean(list(rec.values()))), 4) if rec else None,
           "rappel_par_classe": {k: round(v, 4) for k, v in rec.items()},
           "effectifs_par_classe": {CLASSES[c]: int((y == c).sum()) for c in classes},
           "ece": round(ece(y, p), 4)}
    if len(set(y.tolist())) > 1:
        sub = sorted(set(y.tolist()))
        out["auroc_macro_ovr"] = round(float(roc_auc_score(
            y, p[:, sub] / p[:, sub].sum(1, keepdims=True),
            multi_class="ovr", average="macro", labels=sub)), 4)
    if MEL in set(y.tolist()) and len(set(y.tolist())) > 1:
        out["auroc_melanome"] = round(float(roc_auc_score((y == MEL).astype(int), p[:, MEL])), 4)
        out["melanome_a_specificite_90"] = recall_at_specificity(y, p)
    return out


def matching_weights(meta_a, meta_b):
    """Poids sur A pour que sa distribution (classe x dx_type) soit celle de B."""
    ka = meta_a.dx.astype(str) + "|" + meta_a.dx_type.astype(str)
    kb = meta_b.dx.astype(str) + "|" + meta_b.dx_type.astype(str)
    pa, pb = ka.value_counts(normalize=True), kb.value_counts(normalize=True)
    w = ka.map(lambda k: pb.get(k, 0.0) / pa.get(k, 1.0)).values.astype(float)
    return w / w.mean() if w.sum() > 0 else np.ones(len(ka))


def balanced_acc(y, pred, w):
    rec = weighted_recalls(y, pred, w, sorted(set(y.tolist())))
    return float(np.mean(list(rec.values()))) if rec else np.nan


def paired_bootstrap(meta, y, p, mask, n=2000, seed=0):
    """Intervalle de confiance sur la différence contaminée moins propre.

    Les lésions sont rééchantillonnées avec remise, et les deux strates sont
    recalculées sur le même tirage : l'intervalle porte sur l'écart, ce qui est
    la quantité d'intérêt. Deux intervalles séparés qui se recouvrent ne diraient
    rien sur l'écart.
    """
    rng = np.random.default_rng(seed)
    les = meta.lesion_id.values
    uniq = np.unique(les)
    idx_by = {g: np.where(les == g)[0] for g in uniq}
    pred = p.argmax(1)
    deltas, cont, prop = [], [], []
    for _ in range(n):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in take])
        mc, mp = mask[idx], ~mask[idx]
        if mc.sum() < 20 or mp.sum() < 20:
            continue
        a = balanced_acc(y[idx][mc], pred[idx][mc], np.ones(int(mc.sum())))
        b = balanced_acc(y[idx][mp], pred[idx][mp], np.ones(int(mp.sum())))
        if np.isnan(a) or np.isnan(b):
            continue
        cont.append(a); prop.append(b); deltas.append(a - b)
    q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return {"tirages_retenus": len(deltas),
            "contaminee_ic95": q(cont), "propre_ic95": q(prop),
            "difference_moyenne": round(float(np.mean(deltas)), 4),
            "difference_ic95": q(deltas)}


def load(res_dir, split):
    out = []
    for f in sorted(glob.glob(os.path.join(res_dir, f"predictions_{split}_graine*.npz"))):
        d = np.load(f, allow_pickle=True)
        out.append((int(f.split("graine")[-1].split(".")[0]), d))
    return out


def mean_sd(values):
    v = [x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return None
    return {"moyenne": round(float(np.mean(v)), 4),
            "ecart_type": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0,
            "graines": [round(float(x), 4) for x in v]}


def main(a):
    idx = pd.read_csv(os.path.join(a.root, "index.csv")).set_index("image_id")
    report = {"note": "exactitude equilibree = moyenne des rappels par classe"}

    for split in ("image", "lesion"):
        runs = load(a.results, split)
        if not runs:
            continue
        per_seed, bs = [], []
        for seed, d in runs:
            ids = pd.Index(d["image_id"])
            meta = idx.loc[ids].reset_index()
            y, p = d["y"], d["p"]
            entry = {"graine": seed, "test_rapporte": block(y, p)}
            histo = (meta.dx_type == "histo").values
            if histo.sum() > 30:
                entry["test_rapporte_histo_seulement"] = block(y[histo], p[histo])
            if split == "image":
                m = meta.contamine.values.astype(bool)
                entry["test_contamine"] = block(y[m], p[m])
                entry["test_propre"] = block(y[~m], p[~m])
                w = matching_weights(meta[m], meta[~m])
                entry["test_contamine_apparie"] = block(
                    y[m], p[m], w, classes=sorted(set(y[m].tolist())))
                entry["confusion_contaminee"] = confusion_matrix(
                    y[m], p[m].argmax(1), labels=range(len(CLASSES))).tolist()
                entry["confusion_propre"] = confusion_matrix(
                    y[~m], p[~m].argmax(1), labels=range(len(CLASSES))).tolist()
                bs.append(paired_bootstrap(meta, y, p, m, n=a.boot, seed=seed))
                entry["bootstrap_appaire"] = bs[-1]
            per_seed.append(entry)

        agg = {"graines": [e["graine"] for e in per_seed],
               "test_rapporte": {
                   "exactitude_equilibree": mean_sd([e["test_rapporte"]["exactitude_equilibree"] for e in per_seed]),
                   "auroc_macro_ovr": mean_sd([e["test_rapporte"].get("auroc_macro_ovr") for e in per_seed]),
                   "auroc_melanome": mean_sd([e["test_rapporte"].get("auroc_melanome") for e in per_seed]),
                   "ece": mean_sd([e["test_rapporte"]["ece"] for e in per_seed])}}
        if split == "image":
            for k in ("test_contamine", "test_propre", "test_contamine_apparie"):
                agg[k] = {
                    "exactitude_equilibree": mean_sd([e[k]["exactitude_equilibree"] for e in per_seed]),
                    "auroc_macro_ovr": mean_sd([e[k].get("auroc_macro_ovr") for e in per_seed]),
                    "ece": mean_sd([e[k]["ece"] for e in per_seed]),
                    "n": per_seed[0][k]["n"]}
            agg["difference_contaminee_moins_propre"] = {
                "brute": mean_sd([e["test_contamine"]["exactitude_equilibree"]
                                  - e["test_propre"]["exactitude_equilibree"] for e in per_seed]),
                "apres_appariement": mean_sd([e["test_contamine_apparie"]["exactitude_equilibree"]
                                              - e["test_propre"]["exactitude_equilibree"] for e in per_seed]),
                "bootstrap_appaire_par_graine": bs}
            agg["difference_par_classe"] = {
                c: mean_sd([e["test_contamine"]["rappel_par_classe"].get(c, np.nan)
                            - e["test_propre"]["rappel_par_classe"].get(c, np.nan)
                            for e in per_seed]) for c in CLASSES}
        report[split] = {"par_graine": per_seed, "agrege": agg}

    with open(os.path.join(a.results, "analyse.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    short = {s: report[s]["agrege"] for s in ("image", "lesion") if s in report}
    print("ANALYSE " + json.dumps(short, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--boot", type=int, default=2000)
    main(ap.parse_args())
