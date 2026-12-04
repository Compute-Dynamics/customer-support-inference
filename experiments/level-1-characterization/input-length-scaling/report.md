# Input Length Scaling sur M3 Pro

Compute Dynamics · 4 décembre 2026 · Qwen3-4B-4bit · MLX-LM 0.32.2

## Résultats clés

Sur ce M3 Pro, le TTFT médian passe de **126 ms à 46 tokens** à **15,09 s à 8 192 tokens**. Le débit du prefill reste voisin de **700 tok/s entre 256 et 1 024 tokens**, puis recule. Le doublement **4 096 → 8 192** est le premier qui franchit la borne ×2,2 dans les deux sessions. À 46 tokens, une ablation du découpage retire **11,01 ms** avec le même token généré.

<div align="center">
<img src="figures/scaling.png" width="950" alt="Six graphiques comparant les deux sessions sur la latence, le prefill, le débit, la mémoire et le decode">
</div>
<p align="center"><sub><em>Figure 1. Médianes par longueur de prompt dans le run principal (8 blocs) et sa réplication (5 blocs). L’axe horizontal est logarithmique. Le pointillé marque 2 049 tokens, le dernier point avant l’ajout d’un bloc avec la taille par défaut de 2 048.</em></sub></p>

[Figure vectorielle](figures/scaling.svg) · [Analyse et intervalles](figures/analysis.json) · [Protocole et reproduction](README.md)

## Sommaire

- [Configuration et pilote](#ce-que-mesure-le-benchmark)
- [Run principal](#run-principal)
- [Ablation à 46 tokens](#le-prompt-de-46-tokens)
- [Test des frontières de blocs](#le-saut-près-dune-frontière-de-bloc)
- [Réplication](#réplication-et-seuil-observé)
- [Profil GPU](#profil-gpu-à-512-et-8-192-tokens)
- [Interprétation et limites](#comment-interpréter-la-courbe)

## Ce que mesure le benchmark

Une requête de rédaction à la fois, 32 tokens de sortie forcés, avec le modèle Qwen3-4B-4bit, MLX 0.32.5 et MLX-LM 0.32.2 sur M3 Pro, 18 Gio, sur secteur. Le contexte est construit à partir d’un ticket de référence et d’un remplissage répétitif. Les résultats décrivent la latence locale du moteur dans cette configuration.

## Pilote

Cinq blocs, quatre longueurs et quatre variantes. Les 32 IDs de sortie concordent dans les 60 comparaisons des variantes avec le texte normal.

| L | Tokenisation seule (ms) | Δ TTFT pré-tokenisé (ms) | Δ TTFT callback (ms) | Δ TTFT sonde synchronisée (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 46 | 0,14 | −2,05 | −1,93 | −1,51 |
| 512 | 0,65 | −3,20 | −1,89 | −0,39 |
| 2 049 | 2,25 | −0,33 | +6,12 | +2,25 |
| 2 050 | 3,75 | −5,59 | −3,90 | −3,36 |

Les deltas sont des différences de médianes par rapport à la variante texte. Le bootstrap apparié du rapport de TTFT avec callback reste à l’intérieur de ±1,4 % aux longues tailles du pilote. À 46 tokens, l’intervalle est plus large, de −7,7 % à +8,3 %. Les variantes de l’ablation à 46 tokens utilisent donc toutes deux des chronomètres sans callback. Le chemin texte instrumenté par callback sert au run principal. La sonde synchronisée place la fin du dernier forward environ 24 à 38 ms après la réception du callback L−1, selon la longueur du pilote. Cet intervalle comprend la transition vers le dernier forward et la synchronisation de la sonde.

Le passage initial à 8 192 a confirmé que le modèle tenait en mémoire avant de recentrer le pilote comparatif. Le journal d’échauffement est conservé séparément.

[Requêtes pilote](runs/20261204-111007/requests.jsonl) · [Passage initial interrompu](runs/20261204-110829/requests.jsonl)

## Run principal

Huit blocs randomisés, 80 requêtes mesurées, toutes avec 32 tokens de sortie. Le débit du prefill porte sur les L−1 tokens observés par les callbacks. Toutes les valeurs du tableau sont des médianes.

| L (tokens) | TTFT (ms) | Prefill L−1 (ms) | Débit (tok/s) | Decode (ms/token) | Pic MLX (Go) | KV alloué (Mo) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46 | 126.1 | 96.2 | 468 | 19.60 | 2.53 | 37.7 |
| 128 | 219.9 | 188.6 | 673 | 19.68 | 2.68 | 37.7 |
| 256 | 402.3 | 366.7 | 695 | 19.82 | 2.85 | 75.5 |
| 512 | 765.3 | 727.3 | 703 | 20.09 | 2.99 | 113.2 |
| 1 024 | 1513.9 | 1472.9 | 695 | 21.09 | 3.12 | 188.7 |
| 2 048 | 3099.1 | 3053.4 | 670 | 22.22 | 3.30 | 339.7 |
| 2 049 | 3093.0 | 3043.3 | 673 | 22.23 | 3.37 | 339.7 |
| 2 050 | 3113.3 | 3078.2 | 666 | 22.24 | 3.37 | 339.7 |
| 4 096 | 6629.9 | 6568.3 | 623 | 24.80 | 3.67 | 641.7 |
| 8 192 | 15089.7 | 14998.0 | 546 | 29.53 | 4.12 | 1245.7 |

| Doublement | TTFT, rapport [IC 95 %] | Prefill L−1, rapport [IC 95 %] |
| --- | ---: | ---: |
| 128 → 256 | 1.830 [1.813–1.859] | 1.945 [1.938–1.963] |
| 256 → 512 | 1.902 [1.883–1.910] | 1.983 [1.967–1.984] |
| 512 → 1 024 | 1.978 [1.972–1.984] | 2.025 [2.024–2.027] |
| 1 024 → 2 048 | 2.047 [2.044–2.048] | 2.073 [2.071–2.074] |
| 2 048 → 4 096 | 2.139 [2.138–2.144] | 2.151 [2.150–2.155] |
| 4 096 → 8 192 | 2.276 [2.275–2.278] | 2.283 [2.283–2.285] |

Les rapports sont des rapports de médianes. Les intervalles bootstrap à 95 % rééchantillonnent les blocs appariés. Ils reflètent la variabilité dans cette session.

À 8 192 tokens, les intervalles médians entre callbacks sont de 3,04 s pour le premier bloc de 2 048 tokens, puis 3,53 s et 3,98 s pour les deux suivants de même taille. Le dernier bloc de 2 047 tokens prend 4,45 s. Le temps par bloc augmente donc au sein de la même requête, à mesure que le contexte accumulé grandit.

Le débit atteint environ 695–703 tok/s entre 256 et 1 024 tokens, puis descend à 623 à 4 096 et à 546 à 8 192. Sur les points tenus à l’écart (256, 1 024 et 4 096), l’ajustement affine du TTFT fait des erreurs de −27 %, +13 % et +12 %. Son intercept est d’environ −180 ms. Il reflète ici la courbure de la mesure. À 46 tokens, le résidu médian TTFT moins le temps des L−1 premiers tokens est de l’ordre de 30 ms. Il comprend notamment le calcul du dernier token du prompt et la production du premier token de sortie.

[Configuration](runs/20261204-111457/config.json) · [Environnement](runs/20261204-111457/env.json) · [Requêtes brutes](runs/20261204-111457/requests.jsonl)

## Le prompt de 46 tokens

En conservant le patch de *Pipelining Ablation* pour la sortie d’un token, on remplace les appels modèle séparés pour les 45 premiers tokens et le dernier token par un seul appel sur les 46 tokens. Le TTFT médian descend de **119,72 à 108,71 ms**, soit **−11,01 ms** (IC bootstrap à 95 % −11,16 à −10,64 ms). Les IDs générés concordent dans les huit blocs. Le changement de découpage reproduit l’ordre de grandeur des 10,7 ms encore en suspens dans la comparaison historique.

[Requêtes de l’ablation](runs/20261204-112151/requests.jsonl) · [Résultat historique](../pipelining-ablation/report.md#ttft-the-open-question-is-only-partly-explained)

## Le saut près d’une frontière de bloc

Avec des blocs de 2 048, le run principal mesure **+20,3 ms** de TTFT entre 2 049 et 2 050 tokens (IC à 95 % +14,8 à +27,1 ms). Les callbacks isolent le trajet des 2 048 premiers tokens, qui prend environ 3,04 s dans les deux cas. À 2 050 tokens, un bloc d’un token ajoute une étape d’environ 35 ms dans la trace, tandis que le temps restant avant le premier token change aussi.

La première comparaison avec des blocs de 1 024 partageait la frontière à 2 049–2 050, puisque 2 048 est un multiple de 1 024. Le test croisé suivant utilise deux frontières distinctes.

| Taille de bloc | Δ TTFT 1 537 → 1 538 ms [IC 95 %] | Δ TTFT 2 049 → 2 050 ms [IC 95 %] |
| ---: | ---: | ---: |
| 1 536 | +21,6 [+19,1 à +44,9] | +42,6 [−20,0 à +44,5] |
| 2 048 | +37,5 [+31,1 à +60,1] | +24,2 [+4,8 à +52,7] |

Le saut ne suit pas exclusivement la frontière. Il apparaît de 1 537 à 1 538 même à taille de bloc 2 048, où le nombre de blocs reste constant. L’expérience confirme un changement dans le travail planifié à 2 050 et laisse une part liée à la longueur ou à la forme des calculs à identifier. Les variantes produisent les mêmes 32 IDs aux autres longueurs du test croisé. À 2 050, le premier token et les 27 suivants concordent, puis les séquences divergent.

[Première comparaison](runs/20261204-112151/requests.jsonl) · [Test croisé](runs/20261204-112608/requests.jsonl)

## Réplication et seuil observé

Le processus de réplication recharge le même modèle et exécute cinq blocs complets dans un nouvel ordre (seed 19). Les mesures couvrent 50 requêtes, sans erreur. Au-delà du plateau proche de 700 tok/s, la baisse est déjà visible à 1 024 tokens dans les deux sessions (703 → 695 tok/s dans la première, 696 → 686 dans la seconde). La première dégradation qui franchit le seuil prédéfini de ×2,2 se situe au doublement de **4 096 à 8 192 tokens**.

| 4 096 → 8 192 | Run principal | Réplication |
| --- | ---: | ---: |
| Rapport de TTFT [IC 95 %] | 2,276 [2,275–2,278] | 2,289 [2,277–2,304] |
| Rapport de prefill L−1 [IC 95 %] | 2,283 [2,283–2,285] | 2,293 [2,284–2,314] |
| Débit final (tok/s) | 546 | 544 |
| Intervalle de decode final (ms) | 29,53 | 28,20 |

La réplication mesure également le saut de 2 049 à 2 050 tokens à **+25,4 ms** (IC 95 % +20,6 à +32,7 ms). Le seuil de ×2,2 est un critère d’expérience sur le coût du doublement. Le seuil de latence acceptable et la longueur maximale à servir relèvent du produit. Le benchmark s’arrête à 8 192 tokens.

[Requêtes de réplication](runs/20261204-112934/requests.jsonl) · [Courbes comparées](figures/scaling.svg)

## Profil GPU à 512 et 8 192 tokens

Une capture *Metal System Trace* s’est attachée au processus Python déjà lancé. Les intervalles Metal actifs de type `Compute` sont filtrés sur le PID du benchmark, alignés sur les callbacks et fusionnés pour éviter de compter plusieurs fois le même instant.

| Longueur | Fenêtre de prefill L−1 | Temps couvert par des intervalles de calcul GPU | Part |
| ---: | ---: | ---: | ---: |
| 512 | 736,93 ms | 729,94 ms | 99,05 % |
| 8 192 | 15 030,04 ms | 14 984,61 ms | 99,70 % |

Le GPU exécute des commandes pendant la quasi-totalité de la fenêtre aux deux tailles. Des pauses entre soumissions CPU ont donc peu de place pour expliquer l’allongement observé. La présence d’une commande active ne mesure ni l’occupation des unités de calcul ni le débit DRAM. La capture n’a pas fourni de comparaison exploitable de ces deux compteurs. Le profil établit la durée d’activité GPU et laisse ouverte l’attribution entre attention, autres kernels et bande passante.

Les artefacts publiés contiennent les mesures du benchmark profilé et les intervalles du processus Python extraits de la capture. L’export exhaustif des compteurs a été arrêté en raison de son volume.

[Requêtes profilées](profile/requests.jsonl) · [Intervalles GPU](profile/gpu-compute-intervals.csv) · [Résumé GPU](profile/gpu-summary.json) · [Script de calcul](profile/summarize.py)

## Comment interpréter la courbe

- **TTFT.** De l’entrée du texte à la première réponse. La tokenisation, la préparation du runtime, le dernier forward du prompt, le sampling et la restitution du premier token contribuent à ce temps. Le chronomètre MLX-LM dérivé de `prompt_tps` se termine à l’intérieur de cette fenêtre, après la soumission anticipée du pas suivant.
- **Prefill.** Le callback du moteur observe la fin des blocs dont les états KV sont déjà évalués par MLX. L’intervalle entre les callbacks 0 et L−1 couvre les L−1 premiers tokens, avec le coût des transitions entre blocs. La sonde synchronisée du pilote s’arrête aux logits du dernier token et permet d’évaluer la part qui reste hors de l’intervalle léger.
- **Croissance et débit.** Avec L tokens et une architecture fixe, les projections et le MLP font un travail proportionnel à L. L’attention causale dense a L(L+1)/2 paires de positions à considérer par tête. La latence observée dépend aussi de la forme des kernels, du cache et des frais du runtime. La figure 4 de Sarathi-Serve donne un exemple où les couches linéaires dominent encore la mesure sur une autre plateforme. [Sarathi-Serve, §3.1](https://arxiv.org/html/2403.02310v3#S3.S1)
- **Mémoire et decode.** Chaque token de contexte ajoute des clés et valeurs. Avec 36 couches, 8 têtes KV, 128 valeurs par tête et 2 octets par valeur, la charge logique vaut `2 × 36 × 8 × 128 × 2 = 147 456 octets` par token. Les poids sont en 4 bits, tandis que le cache KV de ce run reste à 16 bits. Le cache alloué mesuré inclut les réserves du moteur et les tokens générés. À chaque pas de decode, l’attention consulte un contexte plus long. Ce mécanisme est compatible avec des intervalles qui augmentent, tandis qu’une attribution de la latence à la bande passante demanderait des mesures GPU adaptées.
- **Découpage.** Le moteur conserve le dernier token du prompt pour produire les logits et traite les L−1 autres en blocs. Avec un bloc de taille S, `L = S + 1` remplit exactement un bloc et `L = S + 2` ajoute un bloc d’un token. DistServe discute le coût potentiel de la relecture du KV entre blocs. L’ablation locale teste le mécanisme de découpage sur MLX et une seule requête. [DistServe, §2.3](https://arxiv.org/html/2401.09670v3#S2.S3)

[Protocole et commandes de reproduction](README.md)
