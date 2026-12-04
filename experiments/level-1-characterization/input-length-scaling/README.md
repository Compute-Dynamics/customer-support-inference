# Input Length Scaling

Comment évoluent le temps jusqu’au premier token (TTFT), le débit de prefill, la mémoire et le decode de Qwen3-4B-4bit quand on augmente la longueur du prompt ?

## Protocole

Une requête à la fois, moteur pipeliné MLX-LM, sampling greedy avec EOS masqué et cache KV neuf. La courbe principale produit exactement 32 tokens. Le point de départ reprend le ticket de rédaction utilisé par *Output Length Scaling*. Les autres entrées insèrent un remplissage textuel reproductible avant le ticket. Le runner vérifie le nombre de tokens après le chat template et conserve les IDs d’entrée et de sortie.

Deux passages d’échauffement par cellule précèdent les répétitions. Chaque bloc mesuré exécute toutes ses cellules dans un ordre aléatoire déterministe. Le run principal utilise huit blocs et une bande de ×1,8 à ×2,2 pour tester la croissance approximativement linéaire. Un doublement au-dessus de cette bande est considéré comme une dégradation étayée si son intervalle bootstrap est entièrement au-dessus de ×2,2 dans les deux sessions. La frontière de découpage est évaluée séparément sur les longueurs adjacentes et par déplacement de la taille de bloc. L’ajustement affine utilise les tailles 46, 128, 512, 2 048 et 8 192, puis prédit 256, 1 024 et 4 096.

## Frontières de mesure

| Champ | Mesure |
|---|---|
| `ttft_ms` | Début de l’appel à la première réponse de `stream_generate`, incluant la tokenisation sur le chemin texte |
| `prefill_ms` | `1000 × L / prompt_tps`, chronomètre MLX-LM depuis le démarrage du générateur jusqu’à son premier token. Il inclut le calcul et le sampling du premier token ainsi que la soumission anticipée du suivant. |
| `prefix_ms` | Temps entre les callbacks 0 et L−1. Le moteur force déjà les états KV de chaque bloc avant d’appeler le callback. Le premier forward sur le dernier token du prompt reste hors de l’intervalle. Le débit correspondant compte L−1 tokens. |
| `isolated_prefill_ms` | Temps du callback 0 à l’évaluation forcée des logits du dernier token du prompt, avant sampling et lancement anticipé. Cette variante teste le coût de la synchronisation supplémentaire. |
| `tpot_ms` | Médiane des intervalles entre tokens après deux intervalles de transition et avant le dernier intervalle de finalisation |
| `peak_memory_gb` | Pic d’allocations actives MLX sur la requête, en Go décimaux, poids compris |
| `kv_allocated_bytes` | Capacité des buffers KV après le decode instrumenté, y compris les emplacements réservés par l’allocateur |

La variante pré-tokenisée repasse les mêmes IDs au moteur avec une mesure séparée de l’encodage. Pour l’ablation à 46 tokens, le même moteur produit un seul token dans les deux variantes. Les deux variantes reprennent le patch de *Pipelining Ablation* pour supprimer le lancement anticipé final. Le contrôle fait passer tout le prompt dans le premier appel modèle et conserve le sampling et la politique de pipelining.

## Reproduction

```bash
export HF_HUB_OFFLINE=1
.venv/bin/python -m customer_support_inference.benchmarks.input_length_scaling pilot
.venv/bin/python -m customer_support_inference.benchmarks.input_length_scaling main
.venv/bin/python -m customer_support_inference.benchmarks.input_length_scaling mechanism --alternate-step 1024
.venv/bin/python -m customer_support_inference.benchmarks.input_length_scaling mechanism --reps 5 --seed 19
.venv/bin/python -m customer_support_inference.benchmarks.input_length_scaling replicate --reps 5 --seed 19
.venv/bin/python analysis/figures_input_length_scaling.py RUN_MAIN RUN_REPLICATE --pilot RUN_PILOT --mechanism RUN_MECHANISM_1024 --mechanism RUN_MECHANISM_1536 --out experiments/level-1-characterization/input-length-scaling/figures
```

Chaque exécution crée un répertoire `runs/<timestamp>/` avec la configuration, l’environnement et les lignes par requête écrites au fil de l’eau. Les instruments de mesure sont propres à ce benchmark.

## Analyse de la capture GPU

Exporter les intervalles du template Metal System Trace à partir de la capture, puis aligner ces intervalles sur les horodatages du runner.

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun xctrace export --input prefill.trace --toc --output toc.xml
xcrun xctrace export --input prefill.trace \
  --xpath '/trace-toc/run/data/table[@schema="metal-gpu-intervals"]' \
  --output intervals.xml
.venv/bin/python experiments/level-1-characterization/input-length-scaling/profile/summarize.py \
  toc.xml intervals.xml PATH_TO_PROFILE_RUN/requests.jsonl PROFILE_OUTPUT
```

## Lectures

- Sarathi-Serve décompose le coût des couches linéaires et de l’attention sur Mistral-7B et A100. [§3.1, figure 4](https://arxiv.org/html/2403.02310v3#S3.S1)
- DistServe décrit les lectures du KV des blocs précédents et l’interférence prefill/decode entre requêtes. [§2.3](https://arxiv.org/html/2401.09670v3#S2.S3)
