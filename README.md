<p align="center">
  <img src="assets/logo.svg" alt="SCMD Volume Routing" width="560">
</p>

<p align="center">
  <b>Volume-based routing for monthly national hospital medicine issue forecasts in England</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License Apache-2.0"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12-blue" alt="Python 3.12"></a>
  <a href="https://github.com/siriponsri/scmd-volume-routing/actions/workflows/tests.yml"><img src="https://github.com/siriponsri/scmd-volume-routing/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/status-manuscript%20in%20preparation-orange" alt="Status: manuscript in preparation">
</p>

This repository reproduces the one- and three-month forecasts reported in the accompanying manuscript, a study of national hospital medicine issues in England. A single rule, selected on development data and frozen before testing, routes the highest-volume 5% of product-unit series to a pretrained Chronos-2 forecast and blends Chronos-2 with LightGBM elsewhere. It is compared with matched LightGBM, calendar, statistical and forecast-combination controls on NHSBSA Secondary Care Medicines Data (SCMD), including the published reference scores of Khan et al. (2026). The repository contains code, frozen settings and aggregate results. Public inputs are downloaded and verified on demand.

**Highlights**

- Beats both published reference methods on their own metrics in the published test window, with paired 95% intervals below zero.
- Keeps the same direction after the pretrained weights were released, at one and three months ahead.
- Under-forecasts total volume by 0.6% to 2.5% across the four evaluations, compared with 24% to 26% for the tree reference.
- Reports its limits plainly: the short post-release window, data vintage and cost-weighted results.

## Key results

Differences subtract the named reference from the volume-routed forecast. The paired intervals use 95% moving-block bootstrap percentiles. WAPE differences and intervals are in percentage points (pp). The [aggregate tables](results/) use fractions for WAPE, SMAPE, signed bias and cost-weighted WAPE.

| Horizon | Target window | Matched rows | RMSLE vs trust LightGBM (95% interval) | WAPE vs shifted mean (95% interval) |
| --- | --- | ---: | ---: | ---: |
| 1 month | Feb 2024 to Mar 2025 | 98,873 | −0.006775 [−0.007237, −0.005973] | −1.2521 pp [−1.9774, −0.2267] |
| 1 month | Nov 2025 to Mar 2026 | 35,330 | −0.004830 [−0.005583, −0.003820] | −1.7440 pp [−2.9611, −1.3836] |
| 3 months | Feb 2024 to Mar 2025 | 98,043 | −0.007568 [−0.008640, −0.006881] | −0.8284 pp [−1.2264, −0.3671] |
| 3 months | Nov 2025 to Mar 2026 | 35,076 | −0.005746 [−0.006661, −0.004979] | −2.2492 pp [−2.3965, −1.6245] |

The one-month post-release RMSLE reduction was **0.98%**, below the prespecified **1%** minimum. The three-month reduction was 1.02%. The five post-release target months support a descriptive direction and magnitude check. Historical comparisons are retrospective because the model weights were released after the simulated decision dates. In the three-month mixed-vintage comparison, the WAPE advantage on 97,450 common scored pairs shrank from **0.83 to 0.04 pp** when the posted provisional origin files replaced their finalised counterparts. The exact publication vintages available at each simulated decision date remain unverified.

## Method

![Pipeline from verified monthly SCMD files through aggregation, forecasting, routing and paired evaluation](assets/pipeline.svg)

1. Aggregate positive issue records with positive indicative costs to national Virtual Medicinal Product (VMP) and recorded-unit series. Build features from information through the forecast origin. Fit each reference tree once per horizon and window, using labels available through the first origin.
2. Forecast with grouped and single-series Chronos-2. Group series by recorded unit and dominant trust from the previous 12 months through the origin. Use a maximum of 16 series per group and the latest 48 monthly observations for context.
3. Rank the complete origin-positive population by origin-month quantity. Send the top 5%, rounded up, to the grouped Chronos-2 median and apply a frozen log-space blend of grouped Chronos-2 and trust-feature LightGBM elsewhere. The bias-corrected version applies Duan smearing only to the blended forecasts.
4. Join positive issues at the exact target month after forecasting and routing. Score each arm on the same pairs using RMSLE, WAPE, SMAPE, signed bias and indicative-cost-weighted WAPE. Resample common blocks of three consecutive target months for 10,000 paired draws. The three-month mixed-vintage sensitivity swaps only the origin month and keeps finalised earlier history, finalised targets and frozen models.

## Data and licences

- NHSBSA publishes finalised and provisional SCMD on behalf of NHS England, under the Open Government Licence v3.0. The package pins resource URLs, sizes and the SHA-256 values recorded by the NHSBSA catalogue. Byte changes cause verification to fail. For byte-equivalent archived copies, use the filenames specified in [the file manifest](src/scmd_routing/configs/scmd_files.json). [Finalised SCMD](https://opendata.nhsbsa.net/dataset/finalised-secondary-care-medicines-data-scmd-with-indicative-price), [provisional SCMD](https://opendata.nhsbsa.net/dataset/secondary-care-medicines-data-indicative-price), [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- Chronos-2 is Apache-2.0 and LightGBM is MIT. The Chronos-2 CPU forecast uses the revision and file hashes in the [study settings](src/scmd_routing/configs/protocol.json). [Chronos-2](https://huggingface.co/amazon/chronos-2), [LightGBM licence](https://github.com/lightgbm-org/LightGBM/blob/main/LICENSE).
- The Chile study archive is fetched from the version 2 Zenodo record, which lists CC BY 4.0 and MIT. Its rolling reference checks the published demand MAE and MASE. The output also records discrepancies in adaptive inventory columns. [Zenodo dataset and code](https://doi.org/10.5281/zenodo.22286723).
- The Khan et al. benchmark notebook is fetched from the paper supplement and used as released. It and the Chile analysis execute locally in isolated Python mode after SHA-256 verification. The notebook, archive and model weights stay outside Git. [Khan et al. supplement](https://doi.org/10.1007/s44163-026-01956-z).

## Installation and quick start

From the repository root, create and activate a virtual environment using Python 3.12. The pinned PyTorch CPU wheels are for Linux and Windows. The lightweight reporting and fixture tests need only the main package and the test extra.

```sh
python -m pip install ".[test]"
scmd-routing report
python -m pytest
```

Install the additional dependencies for the full reproduction:

```sh
python -m pip install ".[benchmark,forecast]" --extra-index-url https://download.pytorch.org/whl/cpu
```

## Full reproduction

```sh
scmd-routing fetch
scmd-routing reproduce-benchmark
scmd-routing run --horizon 1 --window historical
scmd-routing run --horizon 1 --window post-release
scmd-routing run --horizon 3 --window historical --mixed-vintage
scmd-routing run --horizon 3 --window post-release
scmd-routing reproduce-chile
```

Run the commands from the repository root. Inputs go in `data/` and computed aggregate JSON goes in `outputs/`. Pass `--data` and `--outputs` before the subcommand to change these locations. For the SCMD reference alone, use `fetch --scope benchmark`. For the historical forecasts and the sensitivity, use `fetch --scope historical` and `fetch --scope mixed-vintage`. For the Chile check alone, use `fetch --scope chile`. If a publisher changes or withdraws a frozen resource, reusing the exact captured bytes requires a matching archive.

Allow about 4 GB for downloads over the network and several additional GB of free disk space for aggregation. On a six-thread laptop CPU, budget roughly 5 to 25 minutes for the SCMD benchmark after download, 30 to 75 minutes for both one-month windows, 60 to 100 minutes for both three-month windows with the sensitivity, and several minutes for Chile. These planning estimates depend on disk, CPU and network speed. The original full three-month CPU run took about 75 minutes. The offline test suite uses small fixtures and completes in seconds.

## Repository structure

- `src/scmd_routing/` contains input verification, panel construction, reference and routed forecasts, metrics, paired inference and the command-line interface.
- `src/scmd_routing/configs/` contains the frozen model revision, file digests, windows, coefficients, quota and inference settings.
- `results/` contains paper-level aggregate metrics, paired comparisons and the mixed-vintage summary.
- `tests/` and `.github/workflows/tests.yml` contain the offline fixtures and Ubuntu test workflow.

## Citation and acknowledgements

Cite Siripon Srihangpiboon et al., *Volume-based routing for monthly national hospital medicine issue forecasts in England*, manuscript in preparation. The software citation and ORCID are in [CITATION.cff](CITATION.cff).

We thank Khan, Tahsin and Mamun (2026) for publishing the SCMD benchmark and its reproducibility supplement. [Discover Artificial Intelligence](https://doi.org/10.1007/s44163-026-01956-z).

For questions and reproducibility reports, use [GitHub issues](https://github.com/siriponsri/scmd-volume-routing/issues).
