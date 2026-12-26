"""Entraîne EfficientNet-B0 sur HAM10000 pour un découpage et une graine donnés.

Choix fixés par la relecture méthodologique du protocole :
  - nombre d'époques figé à l'avance, et point de contrôle final retenu. Aucune
    sélection sur la validation : dans le découpage par image la validation est
    elle-même contaminée, et sélectionner dessus ajouterait une seconde fuite à
    celle que l'on cherche à mesurer.
  - déséquilibre traité par pondération de la perte, et non par rééchantillonnage :
    un échantillonnage équilibré change le nombre de fois qu'une lésion est revue,
    donc l'exposition aux doublons, donc l'amplitude de l'effet mesuré.
  - préentraînement ImageNet uniquement. Aucun poids préentraîné sur des images
    de dermoscopie, qui recouvriraient HAM10000 et rejoueraient la fuite dénoncée.

Le script n'écrit que les prédictions brutes sur le test. Tous les contrastes
sont calculés par analyse.py, pour pouvoir les refaire sans réentraîner.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class Lesions(Dataset):
    """Entraînement : recadrage aléatoire et retournements. La variation de
    couleur reste faible et chiffrée, parce qu'en dermoscopie la couleur porte
    du signal diagnostique."""

    def __init__(self, rows, img_dir, train):
        self.ids = list(rows.image_id)
        self.y = [CLASSES.index(d) for d in rows.dx]
        self.dir = img_dir
        self.tf = transforms.Compose(
            [transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
             transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
             transforms.ColorJitter(brightness=0.10, contrast=0.10),
             transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
            if train else
            [transforms.Resize(224), transforms.CenterCrop(224),
             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.dir, self.ids[i] + ".jpg")).convert("RGB")
        return self.tf(img), self.y[i]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", enabled=device == "cuda"):
            p = model(x.to(device, non_blocking=True).to(memory_format=torch.channels_last))
        probs.append(p.float().softmax(1).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def main(a):
    seed_all(a.seed)
    torch.backends.cudnn.benchmark = True   # tailles d'entree fixes
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(os.path.join(a.root, "index.csv"))
    col = "split_" + a.split
    tr, va, te = (df[df[col] == s].reset_index(drop=True) for s in ("train", "valid", "test"))
    if a.limit:
        tr, va, te = tr.head(a.limit), va.head(a.limit), te.head(a.limit)
    print(f"{a.split}, graine {a.seed} : {len(tr)} entraînement, {len(va)} validation, {len(te)} test")

    img_dir = os.path.join(a.root, "images")
    mk = lambda rows, train: DataLoader(
        Lesions(rows, img_dir, train), batch_size=a.batch, shuffle=train, drop_last=train,
        num_workers=a.workers, pin_memory=True,
        persistent_workers=train and a.workers > 0,
        prefetch_factor=4 if a.workers else None)
    ltr, lva, lte = mk(tr, True), mk(va, False), mk(te, False)
    assert len(ltr) > 0, "lot trop grand pour la taille d'entrainement"

    ytr = np.array([CLASSES.index(d) for d in tr.dx])
    freq = np.bincount(ytr, minlength=len(CLASSES)).astype(float)
    # pondération par l'inverse de la fréquence, normalisée pour garder l'échelle de la perte
    w = np.where(freq > 0, 1.0 / np.maximum(freq, 1), 0.0)
    w = w / w.sum() * (freq > 0).sum()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device),
                               label_smoothing=0.05)

    model = timm.create_model("efficientnet_b0", pretrained=bool(a.pretrained),
                              num_classes=len(CLASSES)).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * max(len(ltr), 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    history, t0 = [], time.time()
    pv, yv = np.zeros((0, len(CLASSES)), dtype=np.float32), np.zeros(0, dtype=np.int64)
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for x, y in ltr:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.detach() * len(y)          # pas de synchronisation par pas
        row = {"epoque": ep + 1, "perte": round(float(tot) / max(len(ltr.dataset), 1), 4)}
        if (ep + 1) % 3 == 0 or ep == a.epochs - 1:   # aucune decision ne depend de la validation
            pv, yv = predict(model, lva, device)
            row["val_exactitude"] = round(float((pv.argmax(1) == yv).mean()), 4)
        history.append(row)
        print(row, flush=True)

    # point de contrôle final, pas de sélection sur la validation
    pt, yt = predict(model, lte, device)
    assert len(yt) == len(te), (len(yt), len(te))
    assert (yt == np.array([CLASSES.index(d) for d in te.dx])).all(), "ordre du test desaligne"
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.split}_graine{a.seed}"
    np.savez_compressed(os.path.join(a.out, f"predictions_{tag}.npz"),
                        image_id=np.array(te.image_id), y=yt, p=pt,
                        val_image_id=np.array(va.image_id), val_y=yv, val_p=pv)
    with open(os.path.join(a.out, f"entrainement_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({"decoupage": a.split, "graine": a.seed, "epoques": a.epochs,
                   "lr": a.lr, "batch": a.batch, "secondes": round(time.time() - t0, 1),
                   "poids_de_classe": {c: round(float(x), 4) for c, x in zip(CLASSES, w)},
                   "historique": history}, f, indent=1, ensure_ascii=False)
    print(f"FINI {tag} en {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--split", choices=["image", "lesion"], required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(2, os.cpu_count() or 2))
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    main(ap.parse_args())
