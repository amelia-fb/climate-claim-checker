# Progress

## Done
- Step 1: scaffold (src/claimcheck package, pytest, requirements)
- Step 2: `claimcheck.data` (load_claims, build_evidence_pool, train_test_split_claims); 1,535 claims, 5,240 unique evidence sentences, 1,227 train / 308 test (stratified, seed 42); licence noted in README
- Step 3: `claimcheck.retrieval` + `python -m claimcheck.benchmark` -> results/retrieval.{csv,md}. Test set (308 claims), pool 5,240: hit@10 TF-IDF 0.656, MiniLM 0.747, hybrid (alpha 0.5) 0.776; recall@10 0.279 / 0.318 / 0.363
- Step 4: `python -m claimcheck.classifier` -> results/classifier_metrics.json, classifier_report.txt, confusion_matrix.png; model pickled to data/cache (gitignored). Test macro-F1: majority 0.149, claim-only 0.436, claim+evidence concatenated 0.280, claim+evidence separate vectorisers (weight 1.0 picked by 5-fold CV on train) 0.345. Retrieved evidence does not help a bag-of-words model; CV scores are all 0.34-0.36, so the claim-only test score looks partly lucky.
- Note: on this Mac a fresh scikit-learn .so import hung once (fixed by `pip install --force-reinstall --no-deps scikit-learn`). Run Python with `< /dev/null` from scripts, not heredocs.
- Step 5: CLI `python -m claimcheck "claim" [--k N]` (caches pool embeddings in data/cache/pool_minilm.npy, ~13 s per run); full README with results, method, limitations, how to run

## Next
- All 5 planned steps done. Ideas: NLI cross-encoder for the verdict, bootstrap confidence intervals, tune hybrid alpha by CV.

## GitHub
- On GitHub as a PRIVATE repo: amelia-fb/climate-claim-checker (pushed 2026-12-20). Keep it private.

## How to resume
```bash
cd ~/Documents/portfolio/climate-claim-checker
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```
