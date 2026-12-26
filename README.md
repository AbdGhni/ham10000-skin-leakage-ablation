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
3. On compare les deux lectures. Même modèle, mêmes poids, même jeu de test :
   l'écart ne peut venir ni d'un entraînement différent, ni d'une graine
   différente, ni d'un test différent. En revanche les deux strates restent deux
   populations de lésions différentes — composition en classes et en méthode de
   diagnostic incluse. Ce contraste isole la fuite des facteurs d'entraînement,
   pas de la sélection des lésions (voir Limites).

Un modèle entraîné avec un découpage par lésion sert de repère secondaire.

Décidé avant de lancer quoi que ce soit, et non modifié ensuite :

- 12 époques fixes, **aucune sélection sur une métrique de validation** (sinon le
  choix du point d'arrêt redevient une fuite) ;
- 3 graines (0, 1, 2) par protocole, soit 6 entraînements ;
- déséquilibre traité par **pondération de la perte**, pas par ré-échantillonnage,
  qui dupliquerait encore les lésions ; lissage d'étiquettes 0,05 — il déplace la
  calibration absolue, donc les ECE ci-dessous se comparent entre strates et ne
  sont pas des valeurs de calibration intrinsèques ;
- critère principal déclaré : exactitude équilibrée, contaminée moins propre ;
- EfficientNet-B0 pré-entraîné ImageNet, 224 px, AdamW (lr 3e-4), lots de 64, cosinus.

## Résultats

Moyenne ± écart-type sur 3 graines. Les « ± » décrivent la dispersion entre
graines ; ce ne sont pas des intervalles de confiance (voir Limites).

| Lecture du **même** jeu de test | n | Exactitude équilibrée | AUROC | ECE |
|---|---|---|---|---|
| Test entier — *le chiffre qu'un protocole naïf publie* | 2 003 | **0,808 ± 0,007** | 0,958 ± 0,002 | 0,226 ± 0,010 |
| Strate contaminée | 713 | 0,830 ± 0,016 | 0,965 ± 0,001 | 0,127 ± 0,010 |
| Strate propre | 1 290 | **0,772 ± 0,001** | 0,946 ± 0,003 | 0,285 ± 0,013 |
| Strate contaminée repondérée vers la strate propre — *contrôle de robustesse, voir Limites* | 713 (effectif efficace bien plus faible) | 0,840 ± 0,015 | 0,970 ± 0,001 | 0,123 ± 0,009 |

| Écart contaminée − propre | Valeur |
|---|---|
| Exactitude équilibrée, brute — *critère principal* | **+0,058 ± 0,015** |
| Exactitude équilibrée, après repondération | +0,068 ± 0,014 |
| AUROC | +0,019 ± 0,003 |

Pour mémoire, un modèle entraîné avec un découpage par lésion rapporte
0,698 ± 0,014 d'exactitude équilibrée — mais cet écart-là mélange plusieurs causes
(moins de lésions distinctes vues, test différent) et n'est pas le résultat de ce dépôt.

### Ce que ça dit

**Le chiffre publié n'est pas celui des lésions nouvelles.** Le critère déclaré
d'avance est l'écart entre strates : 5,8 points d'exactitude équilibrée.
Conséquence sur le chiffre affiché : les 0,808 du protocole naïf se situent entre
0,830 sur des lésions déjà vues et 0,772 sur des lésions inédites. Comme c'est la
seconde situation qui ressemble à un usage réel, le chiffre publié dépasse ici de
3,6 points celui mesuré sur les seules lésions inédites. Ces 3,6 points ne sont
pas une constante : ils dépendent du taux de contamination de ce découpage
(35,6 % des images de test), et la strate propre reste un sous-ensemble du même
test, pas un jeu externe.

**La fuite déforme surtout la calibration.** L'ECE vaut 0,285 sur les lésions
inédites contre 0,127 sur les lésions déjà vues, soit un rapport de 2,3 entre les
deux estimations ponctuelles. L'ECE étant une moyenne d'écarts en valeur absolue,
elle dit l'amplitude du défaut de calibration, pas son sens : nous ne pouvons pas
affirmer que le modèle est surconfiant d'un côté plutôt que de l'autre. Un travail
qui ne rapporterait que l'AUROC (+0,019, l'écart le plus discret des trois)
passerait presque complètement à côté de cette déformation.

**Classe par classe, le gain ne suit pas le taux de duplication.** Croiser, par
classe, le taux de contamination et l'écart de rappel donne une pente de 1,06
point par point (r = 0,61, n = 7, p ≈ 0,14). Ce n'est pas une relation
exploitable : elle n'est pas significative, elle tient entièrement au nævus, et
en la retirant la corrélation change de signe (r = −0,27). Les contre-exemples
sont directs : le mélanome est la classe la plus dupliquée (60,1 %) et ne gagne
que 9,3 points de rappel, le dermatofibrome (47,8 %) en gagne 27,8. Avec sept
classes, trois graines et aucun intervalle, ce croisement est descriptif et ne
soutient aucune conclusion — la figure le montre donc sans droite ajustée.

**Le nævus va en sens inverse, et nous ne savons pas pourquoi.** Le nævus perd
25,0 points de rappel dans la strate contaminée, les lésions vasculaires 7,1.
Nous n'avons pas testé d'explication. Une piste, qui reste une hypothèse non
vérifiée ici : un nævus photographié plusieurs fois l'est souvent dans un suivi
clinique, donc les nævus de la strate contaminée ne sont pas un échantillon
aléatoire des nævus — un effet de sélection sur les lésions, et non un effet de la
fuite. Nous écartons en revanche une explication qu'on pourrait croire évidente :
la pondération de la perte ne peut pas être en cause strate par strate, puisque le
modèle prédit image par image, sans connaître la strate.

**Pour le mélanome, nous ne concluons pas.** Au seuil fixé sur la validation
(0,235 ; ligne non moyennée sur les graines), le rappel mélanome vaut 0,843 sur la
strate contaminée et 0,775 sur la strate propre — mais la spécificité atteinte au
même seuil n'est pas la même (0,803 contre 0,926). Les deux strates sont donc lues
à deux points d'opération différents, et un écart de rappel de cet ordre s'explique
entièrement par ce décalage, fuite ou pas. Tant que la comparaison n'est pas refaite
à spécificité appariée, ce dépôt ne dit rien sur le mélanome en particulier.

## Limites

- **Les intervalles bootstrap passent par zéro pour 2 graines sur 3.** Le bootstrap
  par lésion (2 000 tirages, les mêmes lésions retirées au sort pour les deux
  strates) donne, selon la graine, [−0,013 ; +0,118], [+0,014 ; +0,134] et
  [−0,014 ; +0,110] ; après repondération, [−0,003 ; +0,124], [+0,025 ; +0,137] et
  [−0,003 ; +0,116]. Ces intervalles sont par graine : aucun intervalle combiné
  n'est calculé, et nous n'en proposons pas. Le signe est le même pour les trois
  graines, mais sur ce jeu de test de 2 003 images l'hypothèse d'un effet nul n'est
  pas rejetée au seuil de 5 % pour deux graines sur trois. L'écart-type
  inter-graines (0,015) ne dit rien de cette incertitude : il ne mesure que la
  variabilité d'initialisation et d'ordre des lots, à découpage et jeu de test
  fixés. **Le sens observé est le même partout, l'amplitude n'est pas établie, et
  ce dépôt ne démontre pas que l'effet est non nul.**
- **Un seul découpage.** Le tirage train/valid/test est figé une fois pour toutes ;
  les trois graines ne le font pas varier. Toutes les valeurs rapportées,
  écarts-types compris, sont conditionnelles à cette réalisation unique. Refaire
  l'expérience avec d'autres découpages changerait vraisemblablement l'amplitude
  plus que les graines ne le font.
- **La repondération couvre mal la strate propre.** L'appariement par
  (classe × méthode de diagnostic) laisse 57,0 % de la masse de la strate propre
  dans des cases absentes de la strate contaminée, et le poids le plus fort vaut
  15,4 fois le poids moyen. Pour 57 % de la masse cible, la repondération ne
  reconstitue donc pas la composition de la strate propre mais celle de la
  fraction couverte : c'est un contrôle de robustesse, pas le résultat principal.
  Pour une exactitude équilibrée, le facteur de classe se simplifie ; en pratique
  la repondération ne corrige que la composition en méthode de diagnostic à
  l'intérieur de chaque classe.
- **La validation du découpage par image est elle-même contaminée.** C'est la
  raison pour laquelle aucune décision ne dépend d'elle. Le seuil mélanome fait
  exception : il est calibré sur cette validation, donc dans un régime déjà
  contaminé. Une raison de plus de ne pas conclure sur le mélanome.
- **« Propre » veut dire : autre `lesion_id`.** Une recherche de quasi-doublons
  perceptuels (dHash 64 bits, distance de Hamming ≤ 5) relève 37 056 paires sous
  le seuil, dont 16 981 entre images de lésions *différentes* traversant le
  découpage par lésion. À ce seuil, le dHash est peu spécifique sur des images
  dermatoscopiques, qui partagent toutes une structure globale (lésion sombre
  centrée sur fond de peau) : ce chiffre est une borne supérieure, pas un décompte
  de vrais doublons. Le contrôle est donc non concluant, et la strate propre n'est
  propre qu'au sens de l'identifiant de lésion.
- **Comparaisons multiples.** Exactitude équilibrée, AUROC, ECE, sept rappels par
  classe et un point d'opération mélanome, sans aucune correction de multiplicité :
  seul le premier est déclaré d'avance, les autres sont exploratoires.
- **Les AUROC des deux strates ne sont pas librement comparables** : chaque AUROC
  un-contre-tous est calculée sur les négatifs de sa propre strate, dont la
  composition diffère ; et la ligne repondérée est une AUROC pondérée comparée à
  des AUROC non pondérées.
- **Un seul jeu de données, une seule architecture, pas de test externe.** Rien ici
  ne dit que l'amplitude se transpose à une autre base ou à un autre modèle.
- **Aucune valeur diagnostique.** Travail de méthodologie, pas un dispositif médical.

## Reproduire

```bash
pip install -r requirements.txt
python src/prepare_data.py --out data --phash             # téléchargement, index, quasi-doublons
python src/train_eval.py --root data --split image  --seed 0 --out results
python src/train_eval.py --root data --split lesion --seed 0 --out results
# ... graines 1 et 2
python src/analyse.py --root data --results results       # tous les contrastes
python src/figure.py  --data data --results results
```

Entraînement sur un GPU T4 (Colab) : environ 8 minutes par entraînement,
~50 minutes pour les six. `analyse.py` ne réentraîne rien. Sans `results/analyse.json`,
`figure.py` reconstruit la figure à partir de `results/resume.json`.

## Données

HAM10000, Tschandl, Rosendahl & Kittler (2018), *Scientific Data* 5:180161
(DOI 10.1038/sdata.2018.161). Dépôt d'origine : Harvard Dataverse,
DOI 10.7910/DVN/DBW86T, dont les conditions d'utilisation réservent le jeu à un
usage non commercial et doivent être acceptées avant téléchargement.

Le script télécharge en réalité la copie archivée sur Zenodo
(enregistrement 17702692, « Raw HAM10000 dataset »), le point d'accès Dataverse
ayant refusé les téléchargements automatisés au moment des essais. Cette copie
déclare la licence CC BY 4.0 tout en précisant que l'usage reste soumis aux
conditions du jeu d'origine : **on s'en tient donc à l'usage non commercial**.

Le code de ce dépôt est sous licence MIT (voir `LICENSE`) ; les données ne le sont
pas. Aucune image n'est redistribuée ici.

## Contenu

```
src/prepare_data.py   téléchargement, redimensionnement, index, découpages, quasi-doublons
src/train_eval.py     entraînement (12 époques fixes) et sauvegarde des prédictions
src/analyse.py        strates, repondération, bootstrap par lésion, ECE, seuil mélanome
src/figure.py         figure des résultats
requirements.txt
LICENSE               MIT, pour le code uniquement
results/resume.json   agrégats repris dans ce README
results/figure.png
```
