# Progress

## Done
- Step 1: scaffold (src/claimcheck package, pytest, requirements)
- Step 2: `claimcheck.data` (load_claims, build_evidence_pool, train_test_split_claims); 1,535 claims, 5,240 unique evidence sentences, 1,227 train / 308 test (stratified, seed 42); licence noted in README
- Step 3: `claimcheck.retrieval` + `python -m claimcheck.benchmark` -> results/retrieval.{csv,md}. Test set (308 claims), pool 5,240: hit@10 TF-IDF 0.656, MiniLM 0.747, hybrid (alpha 0.5) 0.776; recall@10 0.279 / 0.318 / 0.363
- Step 4: `python -m claimcheck.classifier` -> results/classifier_metrics.json, classifier_report.txt, confusion_matrix.png; model pickled to data/cache (gitignored). Test macro-F1: majority 0.149, claim-only 0.436, claim+evidence concatenated 0.280, claim+evidence separate vectorisers (weight 1.0 picked by 5-fold CV on train) 0.345. Retrieved evidence does not help a bag-of-words model; CV scores are all 0.34-0.36, so the claim-only test score looks partly lucky.
- Note: on this Mac a fresh scikit-learn .so import hung once (fixed by `pip install --force-reinstall --no-deps scikit-learn`). Run Python with `< /dev/null` from scripts, not heredocs.
- Step 5: CLI `python -m claimcheck "claim" [--k N]` (caches pool embeddings in data/cache/pool_minilm.npy, ~13 s per run); full README with results, method, limitations, how to run
- Step 6 (2026-12-20): `claimcheck.nli` + `python -m claimcheck.verdict`. Hybrid top-50 reranked with ms-marco-MiniLM-L-6-v2 (test recall@5 0.231 -> 0.299, hit@10 0.776 -> 0.854). DeBERTa-v3-base-mnli-fever-anli NLI on top-k, 12 aggregate features (+ claim-only TF-IDF OOF probs), LR/HGB; 32 settings by 3x5-fold CV on train. Chosen: rerank top-10, LR, NLI+claim (CV 0.395). Test macro-F1 0.448 (was 0.345; paired bootstrap diff +0.04..+0.17), NLI-only 0.384, gold evidence 0.439. Per-class F1 REFUTES 0.31->0.46, DISPUTED 0.12->0.27. CLI now uses this model (`--baseline` for the old one). NLI scores cached in data/cache/verdict_scores.npz.
- Note: MPS is ~20 ms/pair for DeBERTa-base on real text (batch 16), CPU ~40 ms; first verdict run ~20 min.

## Next
- Ideas: fine-tune the NLI model on Climate-FEVER evidence labels (needs a GPU), tune hybrid alpha by CV, bootstrap CIs for the baseline rows.

## GitHub
- On GitHub as a PUBLIC repo: amelia-fb/climate-claim-checker (pushed 2026-12-20, made public 2026-12-20).

## How to resume
```bash
cd ~/Documents/portfolio/climate-claim-checker
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```
