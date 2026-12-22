# Paper 2 · Explaining nonparametric mixtures

*Refining Nonparametric Mixture Models with Explainability for Smart Building Applications* · IEEE SMC (2023), 5212–5217

[Python implementation](paper2_iaggmm.py) · [Project overview](README.md)

## Why change the clustering model?

Sensor readings can have long tails. For example, an office may have a stable low power draw and occasional large spikes. A single symmetric distribution gives high and low deviations the same treatment. The second study explored an explainable infinite asymmetric generalized Gaussian mixture model (Ex-IAGGMM) to capture such patterns and expose the reasoning behind cluster assignments.

### 1. Model the shape of each group

Each mixture component models each sensor with a location, separate scales to the left and right, and a shape parameter. One equivalent scale convention for a single measurement $x$ is

$$
p(x) = \frac{\beta}{(s_L+s_R)\,\Gamma(1/\beta)}
\exp\left[-\left(\frac{|x-\mu|}{s(x)}\right)^\beta\right].
$$

Here $s(x)$ is $s_L$ below $\mu$ and $s_R$ otherwise. Equal scales and $\beta=2$ give a Gaussian shape. Unequal scales let a reading above the location carry different evidence from one equally far below it.

### 2. Infer membership

Within each component, multiply the sensor densities. Combine them with the component weights $\pi_j$. The probability that reading $x$ belongs to component $j$, conditional on the current parameters, is

$$
r_j(x) = \frac{\pi_j \prod_f p_{jf}(x_f)}
{\sum_k \pi_k \prod_f p_{kf}(x_f)}.
$$

The nonparametric formulation allows the number of active groups to adapt to the observations. Bayesian sampling alternates between plausible assignments and model parameters. Two groups can both have appreciable probability for the same reading.

### 3. Explain the assignments

Assign each training reading to its most probable component. Train a decision tree on the original measurements with these component identifiers as targets. A path through the tree summarizes which sensor thresholds predict that assignment. The tree discards uncertainty when it learns a single component label.

## Reading the Python output

Run `python paper2_iaggmm.py`. This educational implementation uses the public binary dataset and makes the following choices.

1. Fit a Bayesian Gaussian mixture as a comparison and starting point. The **Gaussian baseline** line reproduces the repository's earlier example.
2. Approximate the infinite mixture with eight stick-breaking components. In **sample**, draw assignments and weights, then use Metropolis updates for location, log scales and log shape. The concentration of one, priors, proposals and 150 sweeps are example settings.
3. Use the last draw to calculate membership weights with **membership**. For each group, estimate its occupied fraction from training labels weighted by membership. Average those rates using each test reading's memberships and threshold at 50%.
4. Fit a tree with at most eight leaves to the most probable training components. The printed class numbers identify components, not headcounts. **Fidelity** measures how often the tree agrees with the mixture's most probable component on held-out readings.

The single short chain demonstrates the algorithm. It does not establish convergence or reproduce the paper's numerical results. Research estimates would require checking multiple chains and uncertainty across draws.
