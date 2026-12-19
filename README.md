# Shadow

**Dimension bounds and distance tests for rotating orthogonal projections in cosmology**

[Himel Das](https://orcid.org/0009-0003-7698-1255) · 19 December 2026 · [Read the paper](paper/Projection_Bounds_arXiv.pdf) · [LaTeX](paper/main.tex)

Can a fixed projection of a rotating object produce apparent expansion from a point? This repository contains the geometric bounds, observational tests and numerical forecasts accompanying the manuscript.

The sharp onset bound is $D \ge r+3m$ for parent affine dimension $r$ and first visible order $m$. The 15-dimensional minimum applies to the specified two-frequency matrix trajectory. Distance observations alone do not establish the dimension of the universe.

## Reproduce the analysis

From the repository root, using Python 3.12 in a virtual environment, run

```sh
python -m pip install -r requirements.txt
python reproduce.py
python verification/run.py
```

The first analysis writes fresh CSVs, logs, both figures and a copy of the LaTeX source to `build/`. The second independently refits the reported models using differential equations in log redshift and covariance eigendecomposition. It shares the tabulated inputs, prints diagnostics and writes intermediate arrays under `verification/`. Compare its output with [the saved verification run](verification/results.txt). Small numerical differences across platforms are expected.

To compile the paper with the regenerated plots, run the following from the repository root after the analysis. Use a TeX distribution with pdfLaTeX and orcidlink installed. To use the supplied plots instead, substitute `paper` for `build`.

```sh
cd build
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

## Results

| DESI DR2 + compressed Pantheon+ | χ² | Nominal degrees of freedom |
|---|---:|---:|
| Flat ΛCDM | 31.50 | 22 |
| Shared weight | 31.81 | 21 |
| Separate weights | 31.77 | 20 |
| Five sines | 20.28 | 18 |

The spectra were explored using the data. These comparisons are exploratory. The radial test for pure sine powers assumes independent Gaussian bin errors. The maximum contrast falls from 4.038 to 0.435 when the highest-redshift Lyα measurement is omitted.

- [Fits](results/fits.csv) and [predictions](results/predictions.csv) cover five supernova summaries. The samples overlap.
- [Bin omission checks](results/omit.csv) concern the joint fits. The [radial test log](results/verify.log) reports the separate sine-power test.
- [Early calibration](results/early.log) and [uncertainties](results/uncertainty.log) use the illustrative clock in Section 5.
- [Script guide](anc/README.txt) lists individual analysis commands.

## Data and attribution

The [input reader](anc/inputs.py) and [supernova tables](anc/supernova.json) contain published summaries. The calculations require no survey downloads.

- [DESI DR2, Table IV, v3](https://arxiv.org/abs/2503.14738v3)
- [Riess et al., Table 6](https://arxiv.org/abs/1710.00844)
- [Wang and Wang, Appendix B, Tables 5–8](https://arxiv.org/abs/2605.19188v1)
- [Planck 2018 VI, reference acoustic parameters](https://arxiv.org/abs/1807.06209)

Please cite the manuscript and the relevant original data sources when referencing these results. OpenAI’s ChatGPT assisted with mathematical arguments, literature review, code, verification, figures and drafting, as disclosed in the paper.
