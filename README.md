# Caco-2 permeability from simple functional-group counts

Code and curated dataset for:

> Javed MI, Waters L, Cooke D. *Predicting Caco-2 Permeability from Simple
> Functional-Group Counts: Validation and Comparison with Conventional Molecular
> Descriptors.* European Journal of Pharmaceutical Sciences (submitted, 2026).

The model is a ridge regression on twelve functional-group counts, fitted to 134 drugs
with measured Caco-2 apparent permeability (log P_app). Every descriptor is an integer
count of a substructure that can be read by eye from a drawn structure, so a prediction
needs only a structure and a calculator. The coefficients and intercept of the final
equation are given in the article and its Supporting Information.

## Repository layout

```
data/
  pham_the_2011_134cpds_clean.csv   134 compounds: Name, SMILES, logPapp
notebooks/
  HIA_Final.ipynb                   main pipeline: descriptors, selection, ridge fit,
                                    cross-validation, applicability domain, figures
  HIA_Final_checks.ipynb            verification and consistency checks
  HIA_142.ipynb                     earlier 142-compound exploration, kept for provenance
run/
  yrand.py                          selection-aware Y-randomisation (200 permutations)
results/
  yrand_selection_aware_q2.csv      per-permutation Q^2, both variants
  yrand_results.json                summary statistics of the Y-randomisation
requirements.txt
CITATION.cff
LICENSE
```

## Reproducing the results

```bash
pip install -r requirements.txt
cd run && python yrand.py
```

`yrand.py` is self-contained: it rebuilds the descriptors, the candidate pool, the
forward selection and the ridge fit from the CSV, using the SMARTS patterns and
pipeline code taken verbatim from `HIA_Final.ipynb`. It resolves the dataset relative to
this repository by default; set `CACO2_CSV` to point elsewhere.

The script runs in two parts. **Part 1** reproduces the published fixed-descriptor
anchors and acts as a gate — if those do not come back, nothing in Part 2 should be
quoted. **Part 2** is the selection-aware test, with forward selection repeated inside
every permutation so each permuted response gets the same access to the descriptor pool
that the real response had. Expect roughly 5–15 minutes on one CPU core at 200
permutations.

The notebooks were written for Google Colab and install their own dependencies in the
first cell. They can be run locally once `requirements.txt` is installed; the only change
needed is the path to the CSV.

## Software versions

Results were produced under **rdkit 2026.9.2**. The twelve descriptor counts are
identical under 2026.9.1, 2026.9.2 and 2026.9.3, so any of those reproduces the reported
figures. `HIA_142.ipynb` and parts of `HIA_Final_checks.ipynb` were run under earlier
2026.3.x releases; they are included for provenance and are not required to reproduce
any number in the article.

`RANDOM_STATE = 42` throughout. Cross-validation folds, permutations and the stratified
hold-out are all seeded, so repeated runs give identical output.

## Data provenance

**The permeability measurements are not original to this work.** The 134-compound
training set is derived from the dataset published by Pham-The et al. (2011); the
inter-laboratory comparison in the article draws on values compiled by Lee et al.
(2017, *Eur. J. Pharm. Biopharm.* 114, 38–42). Both are cited in full in the article.
What this repository adds is the curation (outlier removal, structure standardisation,
canonical SMILES) and the descriptor, model and validation code.

Anyone reusing the measurements should cite the original sources rather than this
repository.

## Licence

Code is released under the MIT licence (see `LICENSE`). The compiled measurements in
`data/` are reproduced from previously published work for the purpose of reproducing the
analysis and remain attributable to their original authors.

## Contact

Muhammad Iqbal Javed — muhammadiqbal.javed@hud.ac.uk
School of Applied Sciences, University of Huddersfield, Huddersfield HD1 3DH, UK
