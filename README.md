# climate-claim-checker

Find Wikipedia evidence for a climate claim, then predict whether the evidence
**supports** it, **refutes** it, is **not enough info**, or is **disputed**. Built on the
Climate-FEVER dataset with laptop-sized models: TF-IDF + all-MiniLM-L6-v2 retrieval, an
MS MARCO cross-encoder reranker, and a DeBERTa-v3 NLI model that reads each claim together
with each evidence sentence. No fine-tuning and no GPU server needed.

```console
$ python -m claimcheck "CO2 is not a pollutant" --k 3

Verdict: REFUTES
  REFUTES          0.72
  DISPUTED         0.21
  NOT_ENOUGH_INFO  0.06
  SUPPORTS         0.02

Top 3 evidence sentences (hybrid retrieval + cross-encoder rerank over 5,240 Wikipedia sentences):
  1. [Air pollution] Pollutants emitted into the atmosphere by human activity include:
     Carbon dioxide (CO 2) – Because of its role as a greenhouse gas it has been
     described as "the leading pollutant" ...  (entail 0.00, contradict 1.00)
  2. [Carbon tax] CO 2 is a heat-trapping greenhouse gas which causes global warming ...
     (entail 0.00, contradict 1.00)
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
| Hybrid (0.5 × each, min-max scaled) | 0.075 | 0.373 | 0.231 | 0.610 | 0.363 | 0.776 |
| Hybrid top-50, reranked by ms-marco-MiniLM-L-6-v2 cross-encoder | **0.088** | **0.438** | **0.299** | **0.737** | **0.408** | **0.854** |

The dense model wins at the top of the list, and the hybrid finds the most correct
sentences by rank 10, because TF-IDF catches exact terms (names, numbers) that the
small embedding model misses. Querying all 308 claims takes under a second on CPU once
the pool is embedded. Reranking the hybrid top 50 with a cross-encoder, which reads the
claim and each sentence together, finds about 30% more of the annotated sentences in the
top 5 (recall@5 0.231 → 0.299).

### 2. Claim verdict

**Final model:** rerank the hybrid top 50, run a pretrained NLI model
([`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli))
on the claim and each of the top 10 sentences, aggregate the entail / neutral /
contradict probabilities (max, mean, counts above 0.5, min(max entail, max contradict) as
a "both sides" signal for DISPUTED, ...), add the claim-only TF-IDF model's class
probabilities, and fit a class-weighted logistic regression. Evidence source (hybrid or
reranked), k (3/5/10/20), classifier (LR or gradient boosting) and whether to add the
claim-text probabilities were all chosen by 3× repeated 5-fold cross-validation on the
training claims (32 settings, `results/verdict_metrics.json`). The test set was scored
once for the chosen model.

| model | CV macro-F1 (train) | test macro-F1 |
|:--|--:|--:|
| Majority class (always SUPPORTS) | | 0.149 |
| TF-IDF, claim text only | 0.349 | 0.436 |
| TF-IDF, claim + evidence, one vectoriser on joined text | | 0.280 |
| TF-IDF, claim + evidence, separate vectorisers (previous model) | 0.360 | 0.345 |
| NLI features only (reranked top-10) | 0.366 | 0.384 |
| **NLI features + claim-text probabilities (reranked top-10)** | **0.395** | **0.448** |
| same model, with the annotated (gold) evidence instead of retrieved | | 0.439 |

![Confusion matrix, NLI model](results/confusion_matrix_nli.png)

Per-class F1, previous model → NLI model: SUPPORTS 0.55 → 0.59, NOT_ENOUGH_INFO
0.39 → 0.46, REFUTES 0.31 → 0.46, DISPUTED 0.12 → 0.27 (`results/verdict_report.txt`).

**What this shows.**
- Reading claim and evidence together is what makes the evidence useful. The NLI model
  beats the previous claim + evidence model by 0.10 macro-F1 on test (paired bootstrap,
  2,000 resamples: 95% interval +0.04 to +0.17), and it also wins in cross-validation
  (0.395 vs 0.360). The biggest gains are on REFUTES and DISPUTED, the classes where
  negation and conflicting evidence matter.
- Against the claim-only model the test gain is small (0.448 vs 0.436; bootstrap interval
  −0.05 to +0.07). The claim-only test score looks lucky (its CV score is 0.349), so CV
  is the fairer comparison: 0.395 vs 0.349.
- The annotated evidence does not do better than the retrieved evidence (0.439 vs 0.448),
  so retrieval is no longer the bottleneck. The limit is the label itself: claim labels
  are aggregated from crowd votes on 5 sentences, and DISPUTED is still hard (F1 0.27).
- The 95% bootstrap interval for the final test score is 0.39 to 0.51: with 308 test
  claims, differences of a few points are noise.

## Method

1. **Data** (`claimcheck/data.py`): load the 1,535 claims and pool every evidence
   sentence (de-duplicated by evidence id). Stratified train/test split by claim.
2. **Retrieval** (`claimcheck/retrieval.py`, `python -m claimcheck.benchmark`):
   TF-IDF cosine, MiniLM cosine on normalised embeddings, and a hybrid that min-max
   scales both per query and averages them.
3. **Classifier** (`claimcheck/classifier.py`, `python -m claimcheck.classifier`):
   trained on claim + top-5 retrieved evidence (retrieved, not the gold sentences, so
   training matches how the CLI is used). Baselines are computed in the same run.
4. **Reranking + NLI verdict** (`claimcheck/nli.py`, `claimcheck/verdict.py`,
   `python -m claimcheck.verdict`): reranks the hybrid top 50 with an MS MARCO
   cross-encoder, scores (evidence, claim) pairs with a DeBERTa-v3 NLI model, aggregates the
   probabilities into 12 features and picks the setup by cross-validation on train. NLI
   scores are cached in `data/cache/verdict_scores.npz` (about 51k pairs; roughly 20
   minutes on an Apple M4 Pro GPU on the first run, seconds after that).
5. **CLI** (`python -m claimcheck "..."`): retrieves and reranks evidence for any text,
   shows the class probabilities and each sentence's entail / contradict scores.
   `--baseline` uses the TF-IDF classifier instead.

## Limitations

- The evidence pool is only the 5,240 sentences annotators already chose for these
  claims, not all of Wikipedia, so retrieval here is easier than in the wild, and a
  claim about a topic outside the dataset will get loosely related evidence.
- Claim labels are aggregated from crowd annotations, and DISPUTED is both the
  rarest and the hardest class (F1 0.12).
- The NLI model was trained on MNLI, FEVER and ANLI, not on climate text, and it is not
  fine-tuned here. Fine-tuning on 1,227 claims was skipped: it would be slow on a laptop
  and easy to overfit. It is the obvious next step with a GPU.
- The claim-text probabilities partly let the model learn how certain kinds of claims
  tend to be labelled, not only what the evidence says.
- One fixed split. Bootstrap intervals for the NLI model are given above; the other rows
  have none.
- A research prototype, not a fact-checker.

## How to run

Python 3.10+. CPU only. The first run downloads the dataset (~3 MB) and the MiniLM
model (~90 MB), reranker (~90 MB) and NLI model (~740 MB) to `data/cache/` and the
Hugging Face cache.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q                              # unit tests
python -m claimcheck.benchmark         # retrieval table -> results/retrieval.* (rerank row needs the verdict cache)
python -m claimcheck.classifier        # TF-IDF baselines -> results/classifier_*, confusion_matrix.png
python -m claimcheck.verdict           # NLI model (CV + test) -> results/verdict_*, confusion_matrix_nli.png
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

Models (downloaded at run time, not redistributed): all-MiniLM-L6-v2 and
ms-marco-MiniLM-L-6-v2 (Apache 2.0), MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (MIT).
