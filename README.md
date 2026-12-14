# Learning English after prior exposure

[Download the interactive guide](https://raw.githubusercontent.com/EyalShechtman/Linguistics_exploration/main/guide.html) and open it in a browser. If you see HTML source, save the page as `guide.html` first. The charts and sentence simulator work offline.

[Full experiment package with 129 checkpoints (80 MiB)](https://raw.githubusercontent.com/EyalShechtman/Linguistics_exploration/main/transfer-lab-extended.zip) · [Original report](research.html) · [Earlier interactive guide](original-guide.html) · [SHA-256 checksums](SHA256SUMS)

## Research questions

| Study | Comparison | Records |
| --- | --- | --- |
| [1 · Hebrew transfer](study1.py) | Hebrew, shuffled Hebrew and no prior training | [Learning curves](results/study1/curves.csv) |
| [2 · Morphology](study2.py) | Hebrew, Turkish, French and synthetic agreement systems | [Learning curves](results/study2/curves.csv) |
| [5 · Degraded input](study5.py) | Sentence lengths, dictionary stress and word classes against shuffled controls | [Learning curves](results/study5/curves.csv) |

[Word-level trajectories](results/words/trajectories.csv) · [Longer training](results/extended/metrics.csv) · [Targeted practice](results/teaching/metrics.csv) · [Eight follow-up runs](results/teaching/confirmation)

In five English-only runs, quadrupling English practice improved local agreement accuracy from 54.9% to 63.8%. Accuracy fell from 44.1% to 36.7% when a nearby noun disagreed with the subject. In a separate supervised task, making the regular plural ending a shared token improved performance on withheld subjects in eight new runs. Results depended on sentence order. These experiments concern small transformers and cannot establish effects on human development.

## Reproduce the studies

Use CPython 3.12 and uv on Apple silicon. From this directory run

    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install -r requirements.txt
    ./reproduce.sh 1
    ./reproduce.sh 2
    ./reproduce.sh 5

Each number runs independently. Omit the number for all three. Downloads are pinned and checked against checksums.json. The code stores public data under .pane/scratch/data and never uploads it. Check the original treebank licenses before any reuse or redistribution. The corpus audit reads all four corpora. Study 1 uses only Hebrew and English, study 2 uses all four languages plus three synthetic conditions, and study 5 uses only English. No pretrained model is loaded.

## Results and reruns

The recorded results include configs, per-seed trajectories, paired differences, CSV data, held-out scores and supervised agreement curves. The script skips complete runs. Model weights are local .pt files excluded from Git. In a fresh checkout restore.py reconstructs missing weights and compares the new curves with the records. To preserve recorded results, run in a separate copy without results. Use the original toolchain for replay. verify.py re-scores all final checkpoints and independently checks paired differences for the recorded schedule.

Generate the recorded report after all three studies with `python report.py report.html`. The template contains narrative and counts specific to the original run. For new settings read the new curves and contrasts directly. The agreement task was added after inspecting initial outcomes. It repeats pretraining from scratch and does not fine-tune on BLiMP or reuse the final English models.

For a larger independent study, first run python fetch.py, then for example

    python study1.py --out extended/study1 --width 128 --depth 4 --context 128 --steps 5000 --interval 500 --pairs 250 --seeds 1 2 3 4 5 6 7 8 9 10 --save
    python agreement.py 1 --root extended
    python holdout.py extended/study1

Adjust the number in the command and directory together. Do not reuse an output directory across settings. Longer runs on the same material increasingly repeat examples. Use a larger corpus for claims about scaling. Training is CPU-only. The three default study scripts without flags use a shorter development schedule.

## Implementation map

- fetch.py pins UD release 2.15 and BLiMP. audit.py measures corpus properties.
- signals.py creates the disjoint sentence pools and pretraining streams.
- study1.py, study2.py and study5.py define independent arms and comparisons.
- train.py trains the causal decoder and evaluates minimal pairs and prediction cost.
- analyze.py computes normalized curve areas and paired seed differences. Grammar differences are percentage points. Bits saved are reference minus first.
- agreement.py measures supervised agreement acquisition. holdout.py evaluates unseen pairs and test text.
- test_studies.py checks controls, splits, causal masking, pairing and analysis. verify.py checks replay.
- template.html contains the design rationale, limitations and linked papers.

## Focused follow-up

Study 2 also runs replicate.py and replication_summary.py. These repeat the supervised task on the fresh, rich and scrambled conditions for seeds 101 through 110. The two-sided paired sign tests omit ties and are exploratory. No additional data or models are needed. The HTML generator uses these records.

## Interactive word-level follow-up

Open guide.html directly in the extracted archive. It contains all measurements used in the interactive views, with no external script or network requirement. research.html is the prior report. Word-level runs record metrics and worked-example logits at each checkpoint. Only the original byte-level models have bundled weights.

With the environment above active, run these commands from the project root.

    python fetch.py
    python -m unittest -q
    python wordstudy.py
    python replay_words.py
    python report.py research.html
    python compile_guide.py research.html guide.html

wordstudy.py checks and skips existing JSON records. Use a separate checkout without results/words for fresh training. For parallel runs use python wordstudy.py INDEX COUNT for each zero-based worker index. Training is CPU only. replay_words.py instead trains four selected runs from scratch and checks every recorded metric. Additional run names such as he_shuffle-45 may be passed as arguments.

Each of the 15 training histories is evaluated with five paired seeds. Studies share identical baseline records. results/words/trajectories.csv contains all 600 rows and comparisons.json gives all five paired differences and exact two-sided sign-flip reference probabilities under exchangeability. The time average integrates from step 100 through step 1200, divided by 1100. Accuracy differences are percentage points. Cost differences in bits per token use the reverse sign. All comparisons are exploratory. The narrative describes the recorded data and should be revised when running different experiments.

test_words.py checks synthetic scoring oracles, lexical coverage of paired prompts, shuffle invariants and the exact worked example used in the guide. The first release used raw UTF-8 byte streams. The follow-up uses UD tokens and a 1,024-entry vocabulary. The architecture, probe, training budget and sampling unit all changed. Compare conditions within a release.

## Longer training and number endings

Open guide.html in the archive to read the extended report. The previous guide is reproduced by compile_guide.py. To assemble the extended version without additional training, with the first two experiments' records present, run

    python report.py research.html
    python compile_guide.py research.html original-guide.html
    python assemble.py original-guide.html guide.html

To train the follow-ups locally, use the original Python environment with the additional dependency for reading WikiText.

    uv pip install -r wiki-requirements.txt
    ./extended.sh

The script expects the prior Git-tracked results, including results/words. For fresh runs make a separate copy omitting results/extended and results/teaching. The scripts can reuse existing records. Use fresh output locations after changing training settings. The code runs locally on CPU. Training time depends on hardware. The longer study and supervised follow-ups are branched experiments.

- extend.py replays and verifies the original 1,200 English updates and continues to 4,800. It saves the *branch point* at 1,200 updates. The archive includes those weights as well as the earlier byte checkpoints. The 4,800-update endpoints are metrics only. For parallel use run python extend.py INDEX COUNT for each zero-based index, then start downstream jobs only once all partitions finish.
- fresh.py uses the Web Treebank baseline for 1,200 steps and WikiText-2 raw training paragraphs for 3,600 more. It lowercases whitespace tokens, omits headings, checks exact whole-line overlap against English evaluation sentences and appends paragraph delimiters. The download is pinned by revision and SHA-256. See https://huggingface.co/datasets/Salesforce/wikitext for source and license. No source text is bundled.
- teach.py compares matched lessons across all branch points. The evaluation set includes 12 practiced and four unpracticed subjects. It separately scores a subject followed by a prepositional phrase and a prepositional phrase followed by a subject. Punctuation is omitted. No claim of humanlike syntactic generalization follows from this limited task.
- endings.py extends the English-only mixed lessons to 36,864 examples and compares intact word tokens against a new shared input symbol after a regular plural stem. markers.py gives every noun an explicit number symbol. prepositions.py replays all 15 encoding traces and varies only the preposition at the final evaluation.
- confirmation.py repeats the whole versus split comparison with eight additional seeds. The held-out noun sets rotate deterministically. Each noun is withheld twice. The primary endpoint is the final conflict score on reserved subjects with the subject first. This exploratory follow-up was defined after the initial five seeds.
- assemble.py verifies early checkpoints, score identities, record counts, schedule and noun assignments. It exports separate training and lesson CSV tables and builds the standalone guide. The prose describes these runs. Update it before publishing any changed results.
