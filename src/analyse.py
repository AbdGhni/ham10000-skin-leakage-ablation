"""Calcule les contrastes à partir des prédictions brutes, sans réentraîner.

Résultat principal : un seul modèle, un seul jeu de test, découpé après coup en
strate contaminée (la lésion de l'image apparaît dans l'entraînement) et strate
propre. L'écart ne peut donc venir ni d'un entraînement différent, ni d'une
graine différente, ni d'un jeu de test différent.

Précautions, toutes issues de la relecture du code :
  - un jeu de classes COMMUN aux deux strates est figé avant tout calcul. Sans
    cela on soustrairait une moyenne sur six classes à une moyenne sur sept.
  - l'AUROC macro est calculée classe par classe sur les probabilités brutes.
    Renormaliser les probabilités sur un sous-ensemble de classes change le
    classement des scores, donc l'AUROC elle-même.
  - les bornes de l'ECE sont des quantiles calculés une fois sur le test entier
    et appliqués aux deux strates, sinon la plus petite strate paraît moins bien
    calibrée par simple effet de découpage en classes.
  - le seuil du mélanome vient de la validation, jamais du test, et le même
    seuil sert aux deux strates.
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
            out[CLASSES[c]] = None
            continue
        out[CLASSES[c]] = float((w[m] * (pred[m] == c)).sum() / w[m].sum())
    return out


def balanced_acc(y, pred, w, classes):
    """Moyenne des rappels sur un jeu de classes FIXÉ. Renvoie nan si une classe
    du jeu est absente, pour que le tirage soit rejeté plutôt que biaisé."""
    v = list(weighted_recalls(y, pred, w, classes).values())
    return np.nan if any(x is None for x in v) or not v else float(np.mean(v))


def auroc_macro(y, p, classes, w=None):
    """Un-contre-tous sur les probabilités brutes, moyenné sur les classes
    réellement évaluables. Le nombre de classes utilisées est renvoyé : une
    AUROC sur six classes et une sur sept ne se comparent pas."""
    vals = []
    for c in classes:
        yb = (y == c).astype(int)
        if yb.min() == yb.max():
            continue
        vals.append(roc_auc_score(yb, p[:, c], sample_weight=w))
    return (round(float(np.mean(vals)), 4), len(vals)) if vals else (None, 0)


def ece(y, p, w=None, edges=None, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    ok = (pred == y).astype(float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    if edges is None:
        edges = np.quantile(conf, np.linspace(0, 1, bins + 1))
    e_ = np.array(edges, float).copy()
    e_[0], e_[-1] = -np.inf, np.inf
    W, tot = w.sum(), 0.0
    for i in range(len(e_) - 1):
        m = (conf > e_[i]) & (conf <= e_[i + 1])
        ws = w[m].sum()
        if ws > 0:
            tot += (ws / W) * abs((w[m] * ok[m]).sum() / ws - (w[m] * conf[m]).sum() / ws)
    return round(float(tot), 4)


def melanome_au_seuil(y, p, thr, w=None):
    """Point d'opération fixé sur la validation : l'argmax n'a pas de sens clinique."""
    pos, neg = p[y == MEL, MEL], p[y != MEL, MEL]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return {"seuil_issu_de_la_validation": round(float(thr), 4),
            "specificite_obtenue": round(float((neg <= thr).mean()), 4),
            "rappel_melanome": round(float((pos > thr).mean()), 4)}


def block(y, p, classes, w=None, edges=None, thr=None):
    pred = p.argmax(1)
    w1 = np.ones(len(y)) if w is None else np.asarray(w, float)
    rec = weighted_recalls(y, pred, w1, classes)
    ba = balanced_acc(y, pred, w1, classes)
    out = {"n": int(len(y)),
           "classes_utilisees": [CLASSES[c] for c in classes],
           "exactitude_equilibree": None if np.isnan(ba) else round(ba, 4),
           "rappel_par_classe": {k: (round(v, 4) if v is not None else None) for k, v in rec.items()},
           "effectifs_par_classe": {CLASSES[c]: int((y == c).sum()) for c in classes},
           "ece": ece(y, p, w, edges)}
    out["auroc_macro_ovr"], out["auroc_classes_utilisees"] = auroc_macro(y, p, classes, w)
    if (y == MEL).any() and (y != MEL).any():
        out["auroc_melanome"] = round(float(roc_auc_score(
            (y == MEL).astype(int), p[:, MEL], sample_weight=w)), 4)
        if thr is not None:
            out["melanome_au_seuil_de_validation"] = melanome_au_seuil(y, p, thr, w)
    return out


def matching_weights(meta_a, meta_b):
    """Poids sur A pour que sa composition (classe x dx_type) soit celle de B.

    Pour une exactitude équilibrée, le facteur de classe se simplifie à
    l'intérieur de chaque classe : l'appariement corrige donc la composition en
    dx_type à l'intérieur de chaque classe, pas la composition en classes, qui
    est déjà neutralisée par la moyenne des rappels.
    """
    ka = (meta_a.dx.astype(str) + "|" + meta_a.dx_type.astype(str)).reset_index(drop=True)
    kb = (meta_b.dx.astype(str) + "|" + meta_b.dx_type.astype(str)).reset_index(drop=True)
    pa, pb = ka.value_counts(normalize=True), kb.value_counts(normalize=True)
    w = ka.map(lambda k: pb.get(k, 0.0) / pa.get(k, 1.0)).values.astype(float)
    diag = {"masse_de_la_strate_propre_non_couverte":
            round(float(1 - pb[pb.index.isin(set(ka))].sum()), 4),
            "cellules_a_poids_nul": int((w == 0).sum()),
            "poids_max_sur_moyen": round(float(w.max() / max(w.mean(), 1e-12)), 2) if w.sum() else None}
    return (w / w.mean() if w.sum() > 0 else np.ones(len(ka))), diag


def paired_bootstrap(meta, y, p, mask, classes, n=2000, seed=0, mini=20):
    """Intervalle sur la DIFFÉRENCE, les mêmes lésions étant retirées au sort
    pour les deux strates à chaque tirage.

    La contamination est décidée au niveau de la lésion, donc les deux strates
    portent sur des lésions disjointes : il n'y a pas d'appariement observation
    par observation, et cet intervalle est en pratique celui d'une comparaison
    non appariée. L'appariement réel du dessin tient au fait qu'il n'y a qu'un
    modèle et qu'un jeu de test.
    """
    rng = np.random.default_rng(seed)
    les = meta.lesion_id.values
    uniq, inv = np.unique(les, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    start = np.searchsorted(inv[order], np.arange(len(uniq)))
    stop = np.searchsorted(inv[order], np.arange(len(uniq)), side="right")
    pred = p.argmax(1)
    brut, appa, rejets = [], [], 0
    for _ in range(n):
        take = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[start[g]:stop[g]] for g in take])
        mc, mp = mask[idx], ~mask[idx]
        if mc.sum() < mini or mp.sum() < mini:
            rejets += 1
            continue
        a = balanced_acc(y[idx][mc], pred[idx][mc], np.ones(int(mc.sum())), classes)
        b = balanced_acc(y[idx][mp], pred[idx][mp], np.ones(int(mp.sum())), classes)
        if np.isnan(a) or np.isnan(b):
            rejets += 1
            continue
        brut.append(a - b)
        wa, _ = matching_weights(meta.iloc[idx][mc], meta.iloc[idx][mp])
        aa = balanced_acc(y[idx][mc], pred[idx][mc], wa, classes)
        appa.append(aa - b if not np.isnan(aa) else np.nan)
    if not brut:
        return {"tirages_retenus": 0, "tirages_rejetes": rejets,
                "avertissement": "aucun tirage valide, une classe du jeu commun manque trop souvent"}
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 4),
                   round(float(np.nanpercentile(v, 97.5)), 4)]
    out = {"tirages_retenus": len(brut), "tirages_rejetes": rejets,
           "difference_brute_ic95": q(brut),
           "difference_brute_moyenne_bootstrap": round(float(np.mean(brut)), 4)}
    if np.isfinite(appa).any():
        out["difference_apres_appariement_ic95"] = q(appa)
        out["difference_apres_appariement_moyenne_bootstrap"] = round(float(np.nanmean(appa)), 4)
    return out


def mean_sd(values):
    v = [x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return None
    return {"moyenne": round(float(np.mean(v)), 4),
            "ecart_type": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0,
            "graines_utilisees": len(v),
            "valeurs": [round(float(x), 4) for x in v]}


def main(a):
    idx = pd.read_csv(os.path.join(a.root, "index.csv"))
    assert idx.image_id.is_unique, "image_id dupliqué dans index.csv"
    idx["contamine_image"] = idx.contamine_image.map(
        {True: True, False: False, "True": True, "False": False})
    assert idx.contamine_image.notna().all(), "colonne contamine_image non booléenne"
    idx["contamine_image"] = idx.contamine_image.astype(bool)
    lesions_entrainement_lesion = set(idx.loc[idx.split_lesion == "train", "lesion_id"])
    idx = idx.set_index("image_id")

    report = {"note": ("exactitude equilibree = moyenne des rappels sur un jeu de classes commun "
                       "aux deux strates ; les 3 graines font varier l'initialisation et l'ordre "
                       "des lots, pas le decoupage, qui est fige une fois")}

    for split in ("image", "lesion"):
        files = sorted(glob.glob(os.path.join(a.results, f"predictions_{split}_graine*.npz")))
        if not files:
            continue
        per_seed, bs = [], []
        for f in files:
            seed = int(f.split("graine")[-1].split(".")[0])
            d = np.load(f, allow_pickle=True)
            meta = idx.loc[pd.Index(d["image_id"])].reset_index()
            y, p = d["y"], d["p"]
            assert len(y) == len(meta), (len(y), len(meta))
            assert (y == np.array([CLASSES.index(x) for x in meta.dx])).all(), \
                "predictions et index.csv desalignes"
            # seuil mélanome calibré sur la validation, jamais sur le test
            vneg = d["val_p"][d["val_y"] != MEL, MEL]
            thr = float(np.quantile(vneg, 0.90)) if len(vneg) else None
            edges = np.quantile(p.max(1), np.linspace(0, 1, 16))

            if split == "lesion":
                # contrôle négatif : aucune lésion du test groupé ne doit être
                # apparue dans l'entraînement du même découpage
                assert not meta.lesion_id.isin(lesions_entrainement_lesion).any(), \
                    "controle negatif echoue : une lesion de test est dans l'entrainement groupe"
                classes_c = sorted(set(y.tolist()))
                entry = {"graine": seed,
                         "test_rapporte": block(y, p, classes_c, edges=edges, thr=thr)}
            else:
                m = meta.contamine_image.values
                classes_c = sorted(set(y[m].tolist()) & set(y[~m].tolist()))
                w, diag = matching_weights(meta[m], meta[~m])
                entry = {
                    "graine": seed,
                    "classes_communes": [CLASSES[c] for c in classes_c],
                    "classes_exclues_du_contraste": [c for c in CLASSES
                                                     if CLASSES.index(c) not in classes_c],
                    "test_rapporte": block(y, p, sorted(set(y.tolist())), edges=edges, thr=thr),
                    "test_contamine": block(y[m], p[m], classes_c, edges=edges, thr=thr),
                    "test_propre": block(y[~m], p[~m], classes_c, edges=edges, thr=thr),
                    "test_contamine_apparie": block(y[m], p[m], classes_c, w, edges, thr),
                    "diagnostic_appariement": diag,
                    "confusion_contaminee": confusion_matrix(
                        y[m], p[m].argmax(1), labels=range(len(CLASSES))).tolist(),
                    "confusion_propre": confusion_matrix(
                        y[~m], p[~m].argmax(1), labels=range(len(CLASSES))).tolist(),
                }
                entry["bootstrap"] = paired_bootstrap(meta, y, p, m, classes_c,
                                                      n=a.boot, seed=seed)
                bs.append(entry["bootstrap"])
            per_seed.append(entry)

        g = lambda k, sub: mean_sd([e[sub].get(k) for e in per_seed])
        diff = lambda ka, kb, m_: mean_sd(
            [None if e[ka].get(m_) is None or e[kb].get(m_) is None
             else e[ka][m_] - e[kb][m_] for e in per_seed])
        agg = {"graines": [e["graine"] for e in per_seed],
               "test_rapporte": {k: g(k, "test_rapporte") for k in
                                 ("exactitude_equilibree", "auroc_macro_ovr",
                                  "auroc_melanome", "ece")}}
        if split == "image":
            for k in ("test_contamine", "test_propre", "test_contamine_apparie"):
                agg[k] = {m_: g(m_, k) for m_ in ("exactitude_equilibree", "auroc_macro_ovr", "ece")}
                agg[k]["n"] = per_seed[0][k]["n"]
            agg["difference_contaminee_moins_propre"] = {
                "brute": diff("test_contamine", "test_propre", "exactitude_equilibree"),
                "apres_appariement": diff("test_contamine_apparie", "test_propre",
                                          "exactitude_equilibree"),
                "auroc_brute": diff("test_contamine", "test_propre", "auroc_macro_ovr"),
                "bootstrap_par_graine": bs}
            agg["difference_par_classe"] = {
                c: mean_sd([np.nan if e["test_contamine"]["rappel_par_classe"].get(c) is None
                            or e["test_propre"]["rappel_par_classe"].get(c) is None
                            else e["test_contamine"]["rappel_par_classe"][c]
                            - e["test_propre"]["rappel_par_classe"][c]
                            for e in per_seed]) for c in CLASSES}
        report[split] = {"par_graine": per_seed, "agrege": agg}

    with open(os.path.join(a.results, "analyse.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print("ANALYSE " + json.dumps(
        {s: report[s]["agrege"] for s in ("image", "lesion") if s in report}, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--boot", type=int, default=2000)
    main(ap.parse_args())
