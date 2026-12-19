# Progress

## Done
- Step 1: scaffold (src/claimcheck package, pytest, requirements)
- Step 2: `claimcheck.data` (load_claims, build_evidence_pool, train_test_split_claims); 1,535 claims, 5,240 unique evidence sentences, 1,227 train / 308 test (stratified, seed 42); licence noted in README

## Next
- Step 3: retrieval benchmark (TF-IDF vs all-MiniLM-L6-v2 vs hybrid), recall@1/5/10 -> results/
- Step 4: classifier (TF-IDF + class-weighted logistic regression), macro-F1 + confusion matrix
- Step 5: CLI demo (`python -m claimcheck "claim"`) and full README

## Not done
- GitHub repo not created / nothing pushed yet: waiting for Maya's OK.

## How to resume
```bash
cd ~/Documents/portfolio/climate-claim-checker
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```
