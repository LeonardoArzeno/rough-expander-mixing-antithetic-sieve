# Rough Expander Mixing via Injective Sieve Absorption, Antithetic Precision Calculus, Perfect-Square Commutative Cycles, and F_3-Elimination for n(n+h)

**Author:** Leonardo Arzeno ([ORCID 0009-0006-0536-4673](https://orcid.org/0009-0006-0536-4673))  
**Date:** December 25, 2026 (`v1.0.0`)  
**MSC 2020:** `Primary 11N36, 11N37; Secondary 11K65, 11L05, 15B52`    
**Repository:** https://github.com/LeonardoArzeno/rough-expander-mixing-antithetic-sieve  
**Zenodo DOI:** [10.5281/zenodo.25643585](https://doi.org/10.5281/zenodo.25643585) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25643585.svg)](https://doi.org/10.5281/zenodo.25643585)

## Overview

Proves five unconditional theorems extending the two-arm Turán–Kubilius framework for n(n+h): (1) Injective sieve absorption (d_1, p) |-> d_1 p with zero l^2 divisor loss lifts Expander Mixing to y-rough columns for theta + delta_0 < 164/303 (207/389 via Pascadi). (2) Closed-form antithetic-well suppression mean V_well = (35/4 - 6 sqrt(2) - (log 2)^2/2)/(3 - 2 sqrt(2)) = 0.14275 (85.72% reduction) and second-order Neumann precision calculus. (3) Unconditional >> X/(log X)^4 exact 4-column F_2-cycles of X^delta-rough (6k-1, 6k+1) columns whose product is a perfect square. (4) Signed bilinear correlations up to theta < 4/7 and D_1 D_2 < X^{5/4}. (5) Exact Schatten-4 identity eliminating F_3 = v^T S^3 v completely and a two-scale dual Liouville variance bound.

## Scope and Dependencies

Phase 1 rough mixing inherits the 164/303 (resp. 207/389) operator bound from Artigo 2 / doi:10.5281/zenodo.25537215. The antithetic-well formula, perfect-square F_2-cycles (4D fundamental lemma), F_3-elimination identity, and dual Liouville reduction are self-contained.

## Repository Contents & MD5 Checksums

| File | Size (bytes) | MD5 |
|---|---:|---|
| `paper/Artigo3_Rough_Expander_Commutative_Cycles_Antithetic_Sieve.pdf` | 509,789 | `28A2F990A17CFD0DC534E63F48E67588` |
| `paper/Artigo3_Rough_Expander_Commutative_Cycles_Antithetic_Sieve.tex` | 28,277 | `041BF9FA8431290616B604CF2F9A9D67` |
| `scripts/verify_artigo3_phases12.py` | 13,624 | `B298BB78B7F582869A938D80A091E8F9` |

## Reproducing Verification & PDF

```bash
python scripts/verify_artigo3_phases12.py
pdflatex -interaction=nonstopmode paper/Artigo3_Rough_Expander_Commutative_Cycles_Antithetic_Sieve.tex
pdflatex -interaction=nonstopmode paper/Artigo3_Rough_Expander_Commutative_Cycles_Antithetic_Sieve.tex
```

## License

Preprint and accompanying documentation are released under **CC BY 4.0**; verification scripts are released under **MIT**.
