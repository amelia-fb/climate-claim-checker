# climate-claim-checker

Evidence retrieval and claim verification for climate-related claims, built on the
[Climate-FEVER](https://huggingface.co/datasets/climate_fever) dataset.

Work in progress — see [PROGRESS.md](PROGRESS.md).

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
