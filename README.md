# Explainable occupancy estimation

Two approaches to interpreting occupancy estimates from building sensors.

- [Explainable K-Means Clustering for Occupancy Estimation](https://doi.org/10.1016/j.procs.2022.07.041) · 2022
- Refining Nonparametric Mixture Models with Explainability for Smart Building Applications · IEEE SMC 2023

[occupancy.py](occupancy.py) compares an ExKMC-style tree and a Bayesian Gaussian mixture. These examples estimate binary presence on a public dataset. They are independent implementations inspired by the papers.

Run `python occupancy.py` with NumPy, pandas, scikit-learn and threadpoolctl installed.

[Sensor data](sensors.csv) · Luis Candanedo, [UCI Occupancy Detection](https://doi.org/10.24432/C5X01N) (2016), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Every fifth record from datatraining.txt and datatest.txt, with rounded values and a split column in place of the row index.
