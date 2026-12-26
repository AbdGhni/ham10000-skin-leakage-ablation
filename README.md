# Combien de points de performance une fuite de données vaut-elle ? (HAM10000)

HAM10000 contient 10 015 images dermatoscopiques pour **7 470 lésions seulement** :
1 956 lésions sont photographiées plusieurs fois (jusqu'à 6 fois). Un découpage
train/test tiré **au niveau de l'image** place donc une partie des images de test
à côté d'autres vues de la *même* lésion dans l'entraînement.

Ce dépôt mesure ce que cette fuite coûte en points de performance. Il ne compare
pas deux modèles : il prend **un seul modèle**, **un seul jeu de test**, et le lit
de trois façons.

![résultats](results/figure.png)

## Le protocole

Le piège classique est d'entraîner deux modèles (un par découpage) et d'attribuer
l'écart à la fuite. Il ne mesure pas que ça : les deux modèles n'ont pas vu les
mêmes images, ni le même nombre de lésions distinctes, et les deux jeux de test
n'ont pas la même difficulté intrinsèque.

Le contraste principal est donc **intra-test** :

1. On entraîne un modèle avec le découpage naïf, par image.
2. On découpe son jeu de test en deux strates :
   - **strate contaminée** (713 images) : la lésion apparaît aussi dans
     l'entraînement, par une autre photo ;
   - **strate propre** (1 290 images) : la lésion n'a jamais été vue.
3. On compare les deux lectures. Même modèle, mêmes poids, même jour : la seule
   différence entre les strates est la fuite.

Un modèle entraîné avec un découpage par lésion sert de repère secondaire.

Décidé avant de lancer quoi que ce soit, et non modifié ensuite :

- 12 époques fixes, **aucune sélection sur une métrique de validation** (sinon le
  choix du point d'arrêt redevient une fuite) ;
- 3 graines (0, 1, 2) par protocole, soit 6 entraînements ;
- déséquilibre traité par **pondération de la perte**, pas par ré-échantillonnage,
  qui dupliquerait encore les lésions ;
- critère principal déclaré : exactitude équilibrée, contaminée moins propre ;
- EfficientNet-B0 pré-entraîné ImageNet, 224 px, AdamW, cosinus.

## Résultats

Moyenne ± écart-type sur 3 graines.

| Lecture du **même** jeu de test | n | Exactitude équilibrée | AUROC | ECE |
|---|---|---|---|---|
| Test entier — *le chiffre qu'un protocole naïf publie* | 2 003 | **0,808 ± 0,007** | 0,958 ± 0,002 | 0,226 ± 0,010 |
| Strate contaminée | 713 | 0,830 ± 0,016 | 0,965 ± 0,001 | 0,127 ± 0,010 |
| Strate propre | 1 290 | **0,772 ± 0,001** | 0,946 ± 0,003 | 0,285 ± 0,013 |
| Strate contaminée, appariée sur la strate propre | 713 | 0,840 ± 0,015 | 0,970 ± 0,001 | 0,123 ± 0,009 |

| Écart contaminée − propre | Valeur |
|---|---|
| Exactitude équilibrée, brute | **+0,058 ± 0,015** |
| Exactitude équilibrée, après appariement | +0,068 ± 0,014 |
| AUROC | +0,019 ± 0,003 |

Pour mémoire, un modèle entraîné avec un découpage par lésion rapporte
0,698 ± 0,014 d'exactitude équilibrée — mais cet écart-là mélange plusieurs causes
(moins de lésions vues, test différent) et n'est pas le résultat de ce dépôt.

### Ce que ça dit

**Le chiffre publié n'est pas celui des lésions nouvelles.** Les 0,808 annoncés par
le protocole naïf sont une moyenne entre 0,830 sur des lésions déjà vues et 0,772
sur des lésions inédites. Comme c'est la seconde situation qui ressemble à un usage
réel, le protocole naïf surestime d'environ 3,6 points ici — et l'écart entre les
deux strates est de 5,8 points.

**La fuite flatte surtout la calibration.** L'ECE passe de 0,285 sur les lésions
inédites à 0,127 sur les lésions déjà vues : plus du double. Le modèle n'est pas
seulement plus souvent juste sur ce qu'il a déjà vu, il est aussi beaucoup moins
sûr de lui à tort. Un travail qui ne rapporterait que l'AUROC (+0,019, l'écart le
plus discret des trois) passerait presque complètement à côté.

**L'inflation suit le taux de duplication, sauf pour les nævus.** En croisant, par
classe, le taux de contamination et le gain de rappel, la pente vaut 1,06 (r = 0,61) :
plus une classe est dupliquée, plus elle est flattée. Le dermatofibrome, dupliqué
à 47,8 %, gagne 27,8 points de rappel. Le nævus fait exception avec −25,0 points,
pour une raison qui n'est pas la fuite : c'est la classe majoritaire (6 705 images),
la strate contaminée est enrichie en classes rares, et la pondération de la perte
pousse le modèle à leur donner raison plus souvent dans cette strate.

**Le mélanome est flatté comme le reste.** Au seuil fixé sur la validation (0,235),
le rappel mélanome vaut 0,843 sur la strate contaminée et 0,775 sur la strate propre.
Attention toutefois : à seuil identique, la spécificité atteinte diffère
(0,803 contre 0,926), donc ces deux rappels ne sont pas comparables tels quels.

## Limites

- **L'intervalle de confiance passe par zéro pour 2 graines sur 3.** Le bootstrap
  par lésion donne, selon la graine, [−0,013 ; +0,118], [+0,014 ; +0,134] et
  [−0,014 ; +0,110]. Les trois graines vont dans le même sens et l'écart-type
  inter-graines est faible (0,015), mais un jeu de test de 2 003 images ne suffit
  pas à séparer nettement cet effet du bruit. Le sens de l'effet est solide,
  sa taille exacte ne l'est pas.
- **L'appariement couvre mal la strate propre.** L'appariement par
  (classe × méthode de diagnostic) laisse 57,0 % de la masse de la strate propre
  dans des cases absentes de la strate contaminée, et le poids le plus fort vaut
  15,4 fois le poids moyen. Le chiffre apparié (+0,068) repose donc sur peu
  d'images : c'est un contrôle de robustesse, pas le résultat principal.
- **Un seul jeu de données, une seule architecture.** Rien ici ne dit que
  l'amplitude se transpose à une autre base ou à un autre modèle.
- **Pas de test externe.** Toutes les images viennent de HAM10000.
- **Les deux strates ne sont pas un essai randomisé.** Une lésion photographiée
  plusieurs fois l'est souvent pour une raison clinique ; l'appariement en corrige
  une partie, pas tout.
- **Aucune valeur diagnostique.** Travail de méthodologie, pas un dispositif médical.

## Reproduire

```bash
pip install -r requirements.txt
python src/prepare_data.py --out data            # téléchargement + index + doublons
python src/train_eval.py --data data --split image  --seed 0 --out results
python src/train_eval.py --data data --split lesion --seed 0 --out results
# ... graines 1 et 2
python src/analyse.py --data data --results results   # tous les contrastes
python src/figure.py  --data data --results results
```

Entraînement sur un GPU T4 (Colab) : environ 8 minutes par entraînement,
~50 minutes pour les six. `analyse.py` ne réentraîne rien.

## Données

HAM10000, Tschandl, Rosendahl & Kittler (2018), *Scientific Data* 5:180161.
DOI du jeu original : 10.7910/DVN/DBW86T (Harvard Dataverse), licence CC BY-NC 4.0.
Le script utilise la copie archivée sur Zenodo (dépôt 17702692), le point d'accès
Dataverse ayant refusé les téléchargements automatisés au moment des essais.
Usage non commercial uniquement.

## Contenu

```
src/prepare_data.py   téléchargement, redimensionnement, index, découpages, doublons perceptuels
src/train_eval.py     entraînement (12 époques fixes) et sauvegarde des prédictions
src/analyse.py        strates, appariement, bootstrap par lésion, ECE, seuil mélanome
src/figure.py         figure des résultats
results/resume.json   agrégats repris dans ce README
results/figure.png
```
