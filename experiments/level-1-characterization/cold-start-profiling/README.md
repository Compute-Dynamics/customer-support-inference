# Cold Start Profiling

L’expérience décompose le coût d’un premier ticket après un redémarrage du processus MLX, puis mesure la pénalité de première exposition à deux longueurs de prompt. Le modèle et le ticket de référence viennent de [Runtime Stability](../runtime-stability/README.md). L’expérience s’exécute hors ligne avec le snapshot déjà en cache.

[Rapport et résultats](report.md)

## Reproduire

Depuis la racine du dépôt, sur un Mac avec Metal accessible au processus.

```sh
uv run --offline python -m customer_support_inference.benchmarks.cold_start
uv run --offline python -m customer_support_inference.benchmarks.cold_start --intervention prewired
uv run --offline python -m customer_support_inference.benchmarks.cold_start --trace host
```

La commande principale exécute trois blocs pilotes, puis entre 7 et 21 blocs de confirmation. Chaque bloc lance les sept conditions une fois, séquentiellement, dans un ordre défini par la graine. Les rotations équilibrent les positions sur sept blocs. Le dimensionnement vise une demi-largeur de 5 ms, d’après l’écart-type pilote maximal des cellules et des contrastes. Le plafond de 21 blocs borne le temps de calcul.

| Condition | Warm-up | Premier ticket mesuré |
| --- | --- | --- |
| `zero` | Aucun | Ticket de référence, 48 tokens |
| `one` | Ticket de référence, une fois | Ticket de référence, 48 tokens |
| `three` | Ticket de référence, trois fois | Ticket de référence, 48 tokens |
| `new_short` | Ticket de référence, une fois | Ticket différent, 48 tokens |
| `new_length` | Ticket de référence, une fois | Ticket de référence avec contexte système, 512 tokens |
| `matched_length` | Ticket différent avec contexte système, 512 tokens | Même cible que `new_length` |
| `cold_long` | Aucun | Même cible que `new_length` |

Chaque première requête mesurée est suivie de cinq répétitions consécutives du même prompt. La pénalité est son TTFT moins la médiane de ces cinq répétitions dans le même processus. Les intervalles percentiles à 95 % rééchantillonnent les processus par condition et les écarts par bloc pour les contrastes. La marge de ±10 ms est fixée avant la confirmation et sert de seuil expérimental. Un intervalle entièrement inclus dans cette marge satisfait le critère sur la **pénalité moyenne**. Les intervalles ne constituent pas une estimation des pires cas d’un SLO.

Le modèle est chargé et les paramètres sont matérialisés comme dans Runtime Stability. Les prompts sont rendus et vérifiés dans le parent. L’enfant reçoit du texte brut et appelle le backend de référence. Les passages de 512 tokens ajoutent du contexte système au même ticket, donc la généralisation porte sur cette construction de prompt. Tous les tickets sont traités à concurrence 1, avec un budget de 128 tokens et un arrêt sur EOS.

Le lanceur et l’enfant utilisent `perf_counter_ns`. La comparaison vérifie le même mécanisme d’horloge et borne les événements de l’enfant par les timestamps parent. Le total est recalculé en nanosecondes à partir de cinq segments. Le délai jusqu’au ticket servi ajoute les warm-ups éventuels et les frais de boucle du lanceur de requêtes. Le snapshot Hugging Face, les métadonnées des fichiers et l’état observable de deux emplacements de cache Metal sont consignés. Les caches OS restent dans leur état normal entre les processus.

### Tracer avec Instruments

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
exp=experiments/level-1-characterization/cold-start-profiling
clang -dynamiclib "$exp/signposts.c" -o /tmp/customer-support-cold-start-signposts.dylib
uv run --offline python -m customer_support_inference.benchmarks.cold_start \
  --trace 'Metal System Trace' --signposts /tmp/customer-support-cold-start-signposts.dylib
```

Sur le chemin de trace affiché, exporter les tables d’intérêt, puis sélectionner les événements du PID de l’enfant entre l’entrée et le premier token de chacune des deux requêtes.

```sh
trace=/chemin/vers/le/run/trace
xcrun xctrace export --input "$trace/capture.trace" \
  --xpath '/trace-toc/run/data/table[@schema="os-signpost-interval" or @schema="os-signpost" or @schema="graphics-compiler-activity-intervals" or @schema="metal-gpu-intervals" or @schema="metal-driver-event-intervals" or @schema="time-profile"]' \
  --output /tmp/customer-support-cold-start-metal.xml
python3 "$exp/analyze_trace.py" /tmp/customer-support-cold-start-metal.xml "$trace"
```

Les unions d’intervalles par famille représentent du temps observé dans la fenêtre. Les familles peuvent se chevaucher. La trace hôte enregistre les transitions de ligne dans les fonctions MLX-LM ciblées et sert à localiser les appels bloquants. Les TTFT de confirmation proviennent de processus sans trace. L’intervention `prewired` appelle le réglage de la mémoire câblée après le chargement, restaure la valeur précédente, puis lance la requête normale.

### Journal des mesures

Chaque processus dispose de `config.json`, `env.json`, `requests.jsonl`, `startup.json`, `summary.json` et du journal de sortie. `summary.json` au niveau de la campagne contient les résultats de confirmation. Une tentative échouée peut garder des données partielles et porte le statut `failed` dans le résumé du processus.

On peut relever les métadonnées des caches Metal système et Python pendant une campagne depuis un autre terminal. Le relevé se termine à l’apparition du résumé de campagne ou après vingt minutes.

```sh
python3 "$exp/sample_cache.py" /chemin/vers/la/campagne
uv run --offline python "$exp/audit.py" /chemin/vers/la/campagne
```

Pour régénérer la figure du rapport à partir des résultats publiés, exécuter la commande suivante depuis la racine du dépôt.

```sh
MPLBACKEND=Agg uv run --offline python experiments/level-1-characterization/cold-start-profiling/figures/plot.py
```
