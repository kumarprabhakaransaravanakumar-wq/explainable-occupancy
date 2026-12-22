# Is anyone in the room?

## [Open the interactive dashboard ↗](https://kumarprabhakaransaravanakumar-wq.github.io/explainable-occupancy/replay.html)

Explore 533 readings in your browser. Select **Tree wrong only**, **Mixture wrong only** or **Both wrong** to compare the evidence behind each prediction. Use the slider to move through cases.

**At 6:08 pm, the lights read 0 lux and CO₂ measured 782 ppm.** The room was empty. A five-leaf decision tree said occupied. The original K-means model got it right. Where did the explanation go wrong?

[Download an offline copy](https://github.com/kumarprabhakaransaravanakumar-wq/explainable-occupancy/raw/refs/heads/main/replay.html) and open the saved HTML file in a browser. It runs offline. If you see source code, use **Download raw file** on [replay.html](replay.html).

## Three cases to inspect

Select each filter to see its first example. The slider moves through matching cases. The timeline always shows the full test split.

| Filter | What to look for |
| --- | --- |
| Tree wrong only · 28 | Feb 2, 18:08:59. The path checks CO₂ and humidity ratio. It never checks the light. Compare the original cluster assignment with the tree’s decision. |
| Mixture wrong only · 3 | Feb 3, 07:38:59. At 419 lux the mixture assigns most weight to a component that was occupied 73% of the time in training. The room is empty. |
| Both wrong · 46 | Feb 2, 17:34. Even the original K-means model agrees with the two estimates. All three miss an empty room. |

## Two research projects, one benchmark

These are new educational implementations inspired by two papers coauthored by Kumar Prabhakaran Saravanakumar. The experiments use **binary presence** in one office. They do not reproduce the papers’ original data, headcount results or source code.

### 1. Explainable K-means

[Explainable K-Means Clustering for Occupancy Estimation](https://doi.org/10.1016/j.procs.2022.07.041) · 2022

Fit two centres on standardized sensor readings. Starting with one leaf, choose the threshold across all leaves and features that most reduces total squared distance to the assigned fixed centres. Stop at five leaves or when no split helps. This simplified [ExKMC](https://github.com/navefr/ExKMC)-style implementation skips IMM initialization. Inspect `explain` and `route` in [demo.py](demo.py).

### 2. Explainable mixture modelling

[Refining Nonparametric Mixture Models with Explainability for Smart Building Applications](https://ieeexplore.ieee.org/search/searchresult.jsp?queryText=Refining%20Nonparametric%20Mixture%20Models%20with%20Explainability%20for%20Smart%20Building%20Applications) · IEEE SMC 2023

This companion experiment uses a Bayesian Gaussian mixture with a Dirichlet process prior truncated at eight components. Each component gets a training occupancy rate weighted by membership. Combine those rates using a new reading’s membership weights. The replay shows the top three contributors and the score across all eight. These modelling choices are specific to this demo.

## Held-out results

| Method | Balanced accuracy | False occupied | False empty |
| --- | ---: | ---: | ---: |
| K-means | 92.92% | 27 | 12 |
| Five-leaf tree | 87.10% | 56 | 18 |
| Bayesian mixture | 92.77% | 49 | 0 |

The tree matches K-means on 93.43% of test readings. That measures fidelity to the model. Balanced accuracy averages recall for the two recorded states. The mixture missed no occupied readings here, at the cost of 22 more false alarms than K-means. An operator could send disagreements for review, but the 46 shared errors show why agreement alone cannot confirm occupancy.

Training uses 1,629 rows. Scaling and clustering use sensor values only. Training labels map clusters to occupancy rates, so the full prediction pipeline needs labels. The cutoff is 50%. The 533 test readings include 194 occupied and 339 empty examples. The test period precedes training, so this measures performance on a separate period in the same room, not future forecasting.

## Rebuild the replay

With Python 3.12, run these commands in the repository folder.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0
python demo.py
```

Open the regenerated `replay.html`. The script prints confusion counts and disagreement examples. Random seed 42 is fixed. Numerical differences between platforms can affect clustering.

## Data and attribution

Luis Candanedo (2016), [Occupancy Detection](https://doi.org/10.24432/C5X01N), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data in [sensors.csv](sensors.csv) and the replay retain this license. Starting with the first row of datatraining.txt and datatest.txt, the demo keeps every fifth record, drops the source index, adds the split and rounds numeric values to eight significant digits. The second test file is unused. Measurements are temperature (°C), relative humidity (%), light (lux), CO₂ (ppm) and humidity ratio (kg/kg). Occupancy 1 means present.
