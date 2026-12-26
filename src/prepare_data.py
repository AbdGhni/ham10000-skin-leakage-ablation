"""Télécharge HAM10000, redimensionne les images une fois, et construit les découpages.

Deux découpages sont écrits dans index.csv :
  split_image   aléatoire par image, stratifié par classe. C'est la pratique naïve.
  split_lesion  groupé par lésion, stratifié par classe au niveau lésion.

Le découpage par image est ensuite annoté : une image de test est dite contaminée
quand sa lésion apparaît aussi dans l'entraînement du même découpage.

Les images sont redimensionnées une fois (petit côté 256, JPEG qualité 92) parce
que le décodage des JPEG 600x450 d'origine est le goulot d'étranglement, pas le GPU.

Source principale : Harvard Dataverse (DOI 10.7910/DVN/DBW86T, CC BY-NC 4.0).
Bascule automatique sur la copie d'archive Zenodo si l'API refuse le téléchargement.
"""
import argparse
import io
import json
import os
import random
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

DOI = "doi:10.7910/DVN/DBW86T"
DV = "https://dataverse.harvard.edu/api"
ZENODO = "https://zenodo.org/api/records/17702692"
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SHORT_SIDE = 256


def get(url, timeout=900):
    req = urllib.request.Request(url, headers={"User-Agent": "ham10000-prep"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def get_to_file(url, timeout=900):
    """Écrit la réponse dans un fichier temporaire : garder une archive de 1,3 Go
    en mémoire puis en faire une copie pour zipfile suffit à faire tomber la VM."""
    req = urllib.request.Request(url, headers={"User-Agent": "ham10000-prep"})
    fd, path = tempfile.mkstemp(suffix=".zip")
    with urllib.request.urlopen(req, timeout=timeout) as r, os.fdopen(fd, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    return path


def write_resized(path, out):
    """Déballe une archive et écrit chaque image redimensionnée. Renvoie le nombre d'images."""
    n = 0
    with zipfile.ZipFile(path) as z:
        for m in z.namelist():
            base = os.path.basename(m)
            if not base.lower().endswith((".jpg", ".jpeg", ".png")) or base.startswith("."):
                continue
            with z.open(m) as f:
                img = Image.open(io.BytesIO(f.read())).convert("RGB")
            w, h = img.size
            s = SHORT_SIDE / min(w, h)
            if s < 1:
                img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
            img.save(os.path.join(out, os.path.splitext(base)[0] + ".jpg"), quality=92)
            n += 1
    os.remove(path)
    return n


def from_dataverse(img_dir):
    meta = json.loads(get(f"{DV}/datasets/:persistentId/?persistentId={DOI}"))
    files = {f["dataFile"]["filename"]: f["dataFile"]["id"]
             for f in meta["data"]["latestVersion"]["files"]}
    name_meta = next(k for k in files if k.startswith("HAM10000_metadata"))
    zips = sorted(k for k in files if k.startswith("HAM10000_images_part"))
    if len(zips) != 2:
        raise RuntimeError(f"archives d'images inattendues : {zips}")
    df = pd.read_csv(io.BytesIO(get(f"{DV}/access/datafile/{files[name_meta]}")),
                     sep=None, engine="python")
    n = sum(write_resized(get_to_file(f"{DV}/access/datafile/{files[z]}"), img_dir) for z in zips)
    return df, n


def from_zenodo(img_dir):
    rec = json.loads(get(ZENODO))
    urls = {f["key"]: f["links"]["self"] for f in rec["files"]}
    df = pd.read_csv(io.BytesIO(get(urls[next(k for k in urls if k.lower().endswith(".csv"))])))
    n = write_resized(get_to_file(urls[next(k for k in urls if k.lower().endswith(".zip"))]), img_dir)
    return df, n


def stratified_order(keys, labels, rng):
    """Ordonne les clés de sorte que chaque tranche contiguë ait à peu près la
    composition de classes du tout : à l'intérieur de chaque classe les clés sont
    mélangées, puis toutes les classes sont entrelacées par position relative."""
    by_class = {}
    for k, y in zip(keys, labels):
        by_class.setdefault(y, []).append(k)
    order = []
    for y in sorted(by_class):
        v = by_class[y][:]
        rng.shuffle(v)
        order.extend(((i + 0.5) / len(v), y, k) for i, k in enumerate(v))
    order.sort()
    return [k for _, _, k in order]


def assign(order, fractions=(0.7, 0.1, 0.2)):
    a = int(round(len(order) * fractions[0]))
    b = int(round(len(order) * (fractions[0] + fractions[1])))
    return {k: ("train" if i < a else "valid" if i < b else "test") for i, k in enumerate(order)}


def dhash(path, size=8):
    """Empreinte perceptuelle, pour repérer les quasi-doublons que lesion_id ne groupe pas."""
    img = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def near_duplicates(paths, ids, max_dist=5):
    """Paires d'images dont l'empreinte diffère d'au plus max_dist bits."""
    h = np.ascontiguousarray(np.array([dhash(p) for p in paths], dtype=np.uint64))
    b = h.view(np.uint8).reshape(len(h), 8)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    pairs = []
    for i in range(len(h)):
        d = lut[np.bitwise_xor(b[i + 1:], b[i])].sum(1)
        for j in np.where(d <= max_dist)[0]:
            pairs.append((ids[i], ids[i + 1 + j], int(d[j])))
    return pairs


def main(out_dir, seed, do_phash):
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    source = "dataverse"
    cached = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]
    if len(cached) >= 10000 and os.path.exists(os.path.join(out_dir, "metadata.csv")):
        # images déjà téléchargées et redimensionnées : on ne refait que les découpages
        df = pd.read_csv(os.path.join(out_dir, "metadata.csv"))
        source = open(os.path.join(out_dir, "source.txt")).read().strip()
        print(f"cache : {len(cached)} images déjà présentes, source {source}")
        return finish(out_dir, img_dir, df, source, seed, do_phash)
    try:
        df, n_img = from_dataverse(img_dir)
    except Exception as e:                       # noqa: BLE001 — la raison doit rester dans le log
        print("Dataverse indisponible :", repr(e)[:300])
        source = "zenodo"
        df, n_img = from_zenodo(img_dir)
    print(f"source : {source}, {n_img} images écrites en petit côté {SHORT_SIDE}")
    df.to_csv(os.path.join(out_dir, "metadata.csv"), index=False)
    open(os.path.join(out_dir, "source.txt"), "w").write(source)
    return finish(out_dir, img_dir, df, source, seed, do_phash)


def finish(out_dir, img_dir, df, source, seed, do_phash):
    df.columns = [c.strip() for c in df.columns]
    df = df[["lesion_id", "image_id", "dx", "dx_type", "age", "sex", "localization"]].copy()
    have = {os.path.splitext(f)[0] for f in os.listdir(img_dir)}
    before = len(df)
    df = df[df.image_id.isin(have)].reset_index(drop=True)
    if len(df) != before:
        print(f"{before - len(df)} lignes de métadonnées sans image, retirées")
    assert set(df.dx) <= set(CLASSES), sorted(set(df.dx) - set(CLASSES))

    rng = random.Random(seed)
    df["split_image"] = df.image_id.map(assign(stratified_order(list(df.image_id), list(df.dx), rng)))
    lesions = df.groupby("lesion_id").dx.first()
    df["split_lesion"] = df.lesion_id.map(
        assign(stratified_order(list(lesions.index), list(lesions.values), rng)))

    train_lesions = set(df.loc[df.split_image == "train", "lesion_id"])
    df["contamine_image"] = (df.split_image == "test") & df.lesion_id.isin(train_lesions)

    cols = ["image_id", "lesion_id", "dx", "dx_type", "split_image", "split_lesion", "contamine_image"]
    df[cols].to_csv(os.path.join(out_dir, "index.csv"), index=False)

    per_lesion = df.groupby("lesion_id").size()
    te = df[df.split_image == "test"]
    stats = {
        "source": source,
        "images": int(len(df)),
        "lesions": int(df.lesion_id.nunique()),
        "lesions_a_plusieurs_images": int((per_lesion > 1).sum()),
        "images_en_trop_par_rapport_aux_lesions": int(len(df) - df.lesion_id.nunique()),
        "images_max_par_lesion": int(per_lesion.max()),
        "classes": {k: int(v) for k, v in df.dx.value_counts().items()},
        "dx_type": {k: int(v) for k, v in df.dx_type.value_counts().items()},
        "effectifs_reels": {
            s: {b: {k: int(v) for k, v in df[df["split_" + s] == b].dx.value_counts().items()}
                for b in ("train", "valid", "test")} for s in ("image", "lesion")},
        "test_image_total": int(len(te)),
        "test_image_contamine": int(te.contamine_image.sum()),
        "contamination_par_classe": {
            c: {"test": int((te.dx == c).sum()),
                "contamine": int(((te.dx == c) & te.contamine_image).sum()),
                "part": round(float(((te.dx == c) & te.contamine_image).sum() / max((te.dx == c).sum(), 1)), 4)}
            for c in CLASSES},
        "contamination_par_dx_type": {
            t: {"test": int((te.dx_type == t).sum()),
                "contamine": int(((te.dx_type == t) & te.contamine_image).sum())}
            for t in sorted(df.dx_type.unique())},
    }
    stats["part_contaminee_du_test_image"] = round(
        stats["test_image_contamine"] / max(stats["test_image_total"], 1), 4)

    if do_phash:
        paths = [os.path.join(img_dir, i + ".jpg") for i in df.image_id]
        pairs = near_duplicates(paths, list(df.image_id))
        les = dict(zip(df.image_id, df.lesion_id))
        def crossing(col):
            sp = dict(zip(df.image_id, df[col]))
            return [q for q in pairs if sp[q[0]] != sp[q[1]] and les[q[0]] != les[q[1]]]
        c_les, c_img = crossing("split_lesion"), crossing("split_image")
        stats["quasi_doublons"] = {
            "paires_sous_seuil_5_bits": len(pairs),
            "lesions_differentes_traversant_le_decoupage_par_lesion": len(c_les),
            "lesions_differentes_traversant_le_decoupage_par_image": len(c_img),
            "exemples": c_les[:10],
        }

    with open(os.path.join(out_dir, "stats_donnees.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in stats.items() if k != "effectifs_reels"},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phash", action="store_true")
    a = ap.parse_args()
    main(a.out, a.seed, a.phash)
