# Explainable occupancy estimation

A laptop can keep drawing power after someone leaves. A motion sensor can go quiet while someone sits at a desk. How can we estimate how many people are in a room and explain which measurements led to that estimate?

## [Explainable K-Means Clustering for Occupancy Estimation](https://doi.org/10.1016/j.procs.2022.07.041)
*Procedia Computer Science · 2022*

[Algorithm](paper1_exkmc.md) · [Python](paper1_exkmc.py)

We used motion, power consumption and door activity to study occupancy. K-means groups similar readings by their distance from a cluster centre. That makes it hard to see which measurement tipped a particular reading into one group.

We applied ExKMC to approximate those assignments with a tree of simple threshold rules. Following a reading from the root to a leaf reveals the decisions behind its assignment. We compared the tree with both K-means and observed headcounts. Those comparisons answer different questions. How closely does the tree follow the model? How closely does the model follow reality?

## Refining Nonparametric Mixture Models with Explainability for Smart Building Applications
*IEEE International Conference on Systems, Man, and Cybernetics · 2023*

[Algorithm](paper2_iaggmm.md) · [Python](paper2_iaggmm.py)

The second study explored what happens when sensor patterns overlap or have uneven shapes. K-means requires a fixed number of groups up front. A nonparametric mixture model can adapt the number of groups to the data and express how strongly a reading belongs to each one.

We explored an asymmetric generalized Gaussian mixture to capture patterns that spread farther on one side of a typical value than the other. We then trained a decision tree on the resulting cluster assignments so we could inspect the sensor thresholds associated with each group.

## Code and data

Both scripts use the same public office data to estimate whether a room is occupied. They are independent teaching implementations. The linked notes describe how each differs from the original study.

Run from the repository root with Python 3.12.

```sh
python -m pip install numpy pandas scipy scikit-learn threadpoolctl
python paper1_exkmc.py
python paper2_iaggmm.py
```

[sensors.csv](sensors.csv) · Luis Candanedo, [UCI Occupancy Detection](https://doi.org/10.24432/C5X01N) (2016), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Every fifth record from datatraining.txt and datatest.txt, with rounded values and a split column in place of the row index.
