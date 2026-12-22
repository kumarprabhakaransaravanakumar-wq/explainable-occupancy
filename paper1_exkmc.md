# Paper 1 · Explainable K-means

[Explainable K-Means Clustering for Occupancy Estimation](https://doi.org/10.1016/j.procs.2022.07.041) · Procedia Computer Science 203 (2022), 326–333

[Python implementation](paper1_exkmc.py) · [Project overview](README.md)

## From sensor readings to an occupancy estimate

The study considered an office with zero to four occupants. Motion, electrical load and door activity provide different clues. A laptop can draw power in an empty office, while a seated person can go undetected by a motion sensor. The question was how to combine these readings into groups and make the resulting assignments understandable.

### 1. Find reference groups

K-means alternates between assigning each reading to its nearest centre and updating each centre to the mean of its assigned readings. For a reading $x$, the reference assignment is

$$
c(x) = \arg\min_j \lVert x - \mu_j \rVert_2^2.
$$

A cluster number is an arbitrary identifier. Interpreting it as a headcount requires a separate correspondence with observed occupancy.

### 2. Build a threshold tree

Iterative Mistake Minimization (IMM) tests rules of the form $x_f \le t$, where $f$ identifies a sensor. Each cut must put at least one remaining centre on each side. A mistake occurs when the cut sends a reading and its assigned centre to opposite sides.

For example, suppose a reading is 660 ppm and its assigned centre is at 630 ppm. A CO₂ threshold of 646 ppm separates the two. This counts as one mistake even if the room actually was occupied.

Select the cut with the fewest mistakes. For subsequent splits, set aside separated readings and recurse on the remaining readings and centres on each side. Stop when a branch contains a single centre. New readings follow the resulting rules from root to leaf.

### 3. Allow several paths to the same centre

ExKMC can expand a tree beyond one leaf per cluster. For readings in leaf $L$, define the cost of representing them by their best shared reference centre.

$$
C(L) = \min_j \sum_{x \in L} \lVert x - \mu_j \rVert_2^2
$$

A candidate split saves $C(L)-C(L_{left})-C(L_{right})$. Choose the largest saving across leaves, features and thresholds. Keep the original centres fixed. Different leaves can select the same centre. This lets several combinations of readings lead to the same estimate.

## Reading the Python output

Run `python paper1_exkmc.py` from the repository root. The bundled data records binary occupancy. The script fits two centres and compares two tree constructions side by side.

- **binary_imm** finds the minimum-mistake cut. Two centres need only one split. The printed threshold is converted back to the sensor's original units.
- **explain** starts with a single leaf and expands to at most five leaves while cost decreases. This separate starting point preserves the original repository example. The script does not expand the IMM tree.
- **occupancy_rates** maps each centre to the fraction of occupied training records assigned to it. A rate of at least 50% predicts occupied.

**Fidelity** measures agreement between tree and K-means assignments. **Balanced accuracy** averages recall for occupied and empty rooms against recorded labels. A tree can faithfully explain a mistaken model. Check both measures.
