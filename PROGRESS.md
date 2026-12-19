# Progress

## Done
- Step 1: scaffold (src/claimcheck package, pytest, requirements)

## Next
- Step 2: data loader, evidence pool, train/test split by claim (+ tests)
- Step 3: retrieval benchmark (TF-IDF vs all-MiniLM-L6-v2 vs hybrid), recall@1/5/10 -> results/
- Step 4: classifier (TF-IDF + class-weighted logistic regression), macro-F1 + confusion matrix
- Step 5: CLI demo (`python -m claimcheck "claim"`) and full README

## How to resume
```bash
cd ~/Documents/portfolio/climate-claim-checker
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```
