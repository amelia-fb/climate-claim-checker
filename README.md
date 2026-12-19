# climate-claim-checker

Find Wikipedia evidence for a climate claim, then predict whether the evidence
**supports** it, **refutes** it, is **not enough info**, or is **disputed**. Built on the
Climate-FEVER dataset with CPU-friendly models (TF-IDF, all-MiniLM-L6-v2, logistic
regression). Everything runs on a laptop in a few minutes.

```console
$ python -m claimcheck "CO2 is not a pollutant" --k 3

Verdict: REFUTES
  REFUTES          0.56
  DISPUTED         0.26
  NOT_ENOUGH_INFO  0.09
  SUPPORTS         0.08

Top 3 evidence sentences (hybrid retrieval over 5,240 Wikipedia sentences):
  1. [Air pollution] Pollutants emitted into the atmosphere by human activity include:
     Carbon dioxide (CO 2) – Because of its role as a greenhouse gas it has been
     described as "the leading pollutant" ...
  ...
```

## Results

All numbers are on a held-out test set of 308 claims (20%, stratified by label, split
by claim so no claim is in both sets; seed 42).

### 1. Evidence retrieval

Each test claim is searched against the pool of all 5,240 unique evidence sentences
in the dataset. Its own 5 annotated sentences count as the correct ones.
*hit@k* = share of claims with at least one correct sentence in the top k;
*recall@k* = share of a claim's correct sentences found in the top k.

| retriever | recall@1 | hit@1 | recall@5 | hit@5 | recall@10 | hit@10 |
|:--|--:|--:|--:|--:|--:|--:|
| TF-IDF (word 1-2 grams) | 0.058 | 0.292 | 0.192 | 0.532 | 0.279 | 0.656 |
| all-MiniLM-L6-v2 | **0.077** | **0.386** | **0.234** | **0.646** | 0.318 | 0.747 |
| Hybrid (0.5 × each, min-max scaled) | 0.075 | 0.373 | 0.231 | 0.610 | **0.363** | **0.776** |

The dense model wins at the top of the list, and the hybrid finds the most correct
sentences by rank 10, because TF-IDF catches exact terms (names, numbers) that the
small embedding model misses. Querying all 308 claims takes under a second on CPU once
the pool is embedded.

### 2. Claim verdict

Input: the claim plus its top-5 hybrid-retrieved sentences. Model: TF-IDF + logistic
regression with balanced class weights. Claim and evidence get separate vectorisers,
and the evidence weight is picked by 5-fold cross-validation on the training claims.

| model | test macro-F1 |
|:--|--:|
| Majority class (always SUPPORTS) | 0.149 |
| Claim text only | 0.436 |
| Claim + evidence, one vectoriser on joined text | 0.280 |
| Claim + evidence, separate vectorisers (weight 1.0 by CV) | 0.345 |

![Confusion matrix](results/confusion_matrix.png)

Per-class F1 for the claim + evidence model: SUPPORTS 0.55, NOT_ENOUGH_INFO 0.39,
REFUTES 0.31, DISPUTED 0.12 (full report in `results/classifier_report.txt`).

**What this shows.** A bag-of-words model gets well above chance, but it does not
learn to *use* the evidence: adding it did not beat the claim-only model. TF-IDF
features cannot tell "X causes Y" from "X does not cause Y", so the model mostly
learns which words show up in each kind of claim. Cross-validation on the training set
gave all settings 0.34–0.36, so with only 308 test claims (31 DISPUTED), the claim-only
test score of 0.436 is probably partly luck. The natural next step is a model that
reads claim and evidence together (an NLI cross-encoder).

## Method

1. **Data** (`claimcheck/data.py`): load the 1,535 claims and pool every evidence
   sentence (de-duplicated by evidence id). Stratified train/test split by claim.
2. **Retrieval** (`claimcheck/retrieval.py`, `python -m claimcheck.benchmark`):
   TF-IDF cosine, MiniLM cosine on normalised embeddings, and a hybrid that min-max
   scales both per query and averages them.
3. **Classifier** (`claimcheck/classifier.py`, `python -m claimcheck.classifier`):
   trained on claim + top-5 retrieved evidence (retrieved, not the gold sentences, so
   training matches how the CLI is used). Baselines are computed in the same run.
4. **CLI** (`python -m claimcheck "..."`): retrieves evidence for any text, shows the
   class probabilities and the evidence with its source article.

## Limitations

- The evidence pool is only the 5,240 sentences annotators already chose for these
  claims, not all of Wikipedia, so retrieval here is easier than in the wild, and a
  claim about a topic outside the dataset will get loosely related evidence.
- Claim labels are aggregated from crowd annotations, and DISPUTED is both the
  rarest and the hardest class (F1 0.12).
- The classifier is a baseline and should not be used as a fact-checker.
- One fixed split; no confidence intervals.

## How to run

Python 3.10+. CPU only. The first run downloads the dataset (~3 MB) and the MiniLM
model (~90 MB) to `data/cache/` and the Hugging Face cache.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q                              # unit tests
python -m claimcheck.benchmark         # retrieval table -> results/retrieval.*
python -m claimcheck.classifier        # metrics + confusion matrix -> results/, model -> data/cache/
python -m claimcheck "Arctic sea ice is recovering"
```

## Data and licence

Climate-FEVER (Diggelmann et al., 2020), loaded from the Hugging Face Hub as
[`tdiggelm/climate_fever`](https://huggingface.co/datasets/tdiggelm/climate_fever):
1,535 real-world climate claims, each with 5 Wikipedia evidence sentences labelled by
annotators. Claim labels: SUPPORTS 654, NOT_ENOUGH_INFO 474, REFUTES 253, DISPUTED 154.
Pooling all evidence gives 5,240 unique sentences.

Licence: the Hugging Face dataset card lists the licence as **unknown**. The evidence
sentences come from Wikipedia (CC BY-SA). The data is downloaded at run time and is not
redistributed in this repo. Cite the paper if you use it:
Diggelmann et al., "CLIMATE-FEVER: A Dataset for Verification of Real-World Climate
Claims", 2020, arXiv:2012.00614.
