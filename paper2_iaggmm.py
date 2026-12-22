"""Paper 2. Truncated asymmetric mixture with a decision-tree explanation."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln, softmax
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FEATURES = ['Temperature', 'Humidity', 'Light', 'CO2', 'HumidityRatio']



def report(name, actual, output):
    tn, fp, fn, tp = confusion_matrix(actual, output, labels=[0, 1]).ravel()
    print(f"{name} | balanced accuracy {balanced_accuracy_score(actual, output):.4f}"
          f" | TN {tn}  FP {fp}  FN {fn}  TP {tp}")


def log_density(x, params):
    """Independent two-piece generalized Gaussian features, in log space."""
    mu, log_left, log_right, log_shape = np.moveaxis(params, -1, 0)
    shape = np.exp(log_shape)
    delta = x - mu
    log_scale = np.where(delta < 0, log_left, log_right)
    normalizer = log_shape - np.logaddexp(log_left, log_right) - gammaln(1 / shape)
    return normalizer - (np.abs(delta) * np.exp(-log_scale)) ** shape


def membership(x, params, pi):
    log_pdf = log_density(x[:, None, :], params).sum(axis=2)
    return softmax(log_pdf + np.log(np.maximum(pi, 1e-300)), axis=1)


def sample(x, initial, steps=150, seed=42):
    """Short Metropolis-within-Gibbs illustration. Return one state, not a posterior mean."""
    rng = np.random.default_rng(seed)
    k = initial.n_components
    scale = np.sqrt(2 * initial.covariances_.diagonal(axis1=1, axis2=2))
    log_s = np.log(scale.clip(.05))
    params = np.stack([initial.means_, log_s, log_s, np.full_like(x[:k], np.log(2))], -1)
    pi = initial.weights_.copy()
    prior_mean = np.array([0., 0., 0., np.log(2)])
    prior_sd = np.array([2., 1.5, 1.5, .5])

    def target(rows, theta):
        prior = -.5 * ((theta - prior_mean) / prior_sd) ** 2
        return log_density(rows, theta).sum(axis=0) + prior.sum(axis=-1)

    for _ in range(steps):
        prob = membership(x, params, pi)
        u = rng.random((len(x), 1))
        ids = (prob.cumsum(axis=1)[:, :-1] < u).sum(axis=1)
        counts = np.bincount(ids, minlength=k)
        # Truncated stick breaking, concentration 1. Last component takes the remainder.
        later = counts.sum() - counts.cumsum()
        v = rng.beta(1 + counts[:-1], 1 + later[:-1])
        pi = np.r_[v, 1.] * np.r_[1., np.cumprod(1 - v)]
        for j in range(k):
            rows = x[ids == j]
            if not len(rows):
                params[j] = rng.normal(prior_mean, prior_sd, size=params[j].shape)
                continue
            current = params[j]
            proposal = current + rng.normal(size=current.shape) * [.015, .06, .06, .04]
            # Conditional independence permits a separate acceptance test per sensor.
            log_ratio = target(rows, proposal) - target(rows, current)
            accept = np.log(rng.random(x.shape[1])) < log_ratio
            current[accept] = proposal[accept]
    return params, pi


def run():
    data = pd.read_csv(ROOT / 'sensors.csv')
    train, test = [data[data.split == s] for s in ('train', 'test')]
    assert set(train.date).isdisjoint(test.date)
    scale = StandardScaler().fit(train[FEATURES])
    x, z = [scale.transform(d[FEATURES]) for d in (train, test)]
    y, actual = [d.Occupancy.to_numpy() for d in (train, test)]
    mix = BayesianGaussianMixture(n_components=8, random_state=42,
            weight_concentration_prior_type='dirichlet_process',
            max_iter=1000, reg_covar=1e-4).fit(x)
    if not mix.converged_:
        raise RuntimeError("Gaussian baseline did not converge")
    weights = mix.predict_proba(x)
    freq = (weights.T @ y) / np.maximum(weights.sum(axis=0), 1e-12)
    posterior = mix.predict_proba(z)
    scores = posterior @ freq
    pred = (scores >= .5).astype(int)
    report("Gaussian baseline", actual, pred)

    params, pi = sample(x, mix)
    train_prob = membership(x, params, pi)
    test_prob = membership(z, params, pi)
    rates = (train_prob.T @ y) / np.maximum(train_prob.sum(axis=0), 1e-12)
    report("Asymmetric mixture (last draw)", actual, (test_prob @ rates >= .5).astype(int))

    # Learn the mixture assignments, without giving the tree the occupancy labels.
    tree = DecisionTreeClassifier(max_leaf_nodes=8, random_state=42)
    tree.fit(train[FEATURES], train_prob.argmax(axis=1))
    assigned = tree.predict(test[FEATURES])
    print(f"Tree fidelity to mixture: {np.mean(assigned == test_prob.argmax(axis=1)):.4f}")
    print(export_text(tree, feature_names=FEATURES, decimals=6))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
