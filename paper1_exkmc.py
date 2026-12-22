"""Paper 1. Binary IMM split and fixed-centre ExKMC expansion."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FEATURES = ['Temperature', 'Humidity', 'Light', 'CO2', 'HumidityRatio']


def binary_imm(x, centers, labels):
    """Find a cut separating both centres with minimal point/centre disagreements."""
    if len(centers) != 2:
        raise ValueError("The office example uses exactly two centres")
    candidates = []
    for j in range(x.shape[1]):
        lo, hi = sorted(centers[:, j])
        # A cut at lo is feasible even if no training value equals lo.
        for t in np.unique(np.r_[lo, x[:, j]]):
            if lo <= t < hi:
                mistakes = np.count_nonzero((x[:, j] <= t) != (centers[labels, j] <= t))
                candidates.append((mistakes, j, t))
    if not candidates:
        raise ValueError("Identical centres cannot be separated")
    return min(candidates)


def explain(x, centers, leaves=5):
    """ExKMC-style expansion from one leaf using fixed-centre squared error."""
    distances = ((x[:, None] - centers)**2).sum(axis=2)

    def leaf(idx):
        cost = distances[idx].sum(axis=0)
        return dict(idx=idx, cost=cost.min(), cluster=int(cost.argmin()))

    root = leaf(np.arange(len(x)))
    frontier = [root]
    while len(frontier) < leaves:
        best = 1e-8
        for i, node in enumerate(frontier):
            for j in range(x.shape[1]):
                ids = node['idx']
                ids = ids[np.argsort(x[ids, j], kind='stable')]
                values = x[ids, j]
                cuts = np.flatnonzero(np.diff(values) > 0)
                if not cuts.size:
                    continue
                sums = distances[ids].cumsum(axis=0)
                left = sums[cuts]
                right = sums[-1] - left
                gain = node['cost'] - left.min(axis=1) - right.min(axis=1)
                k = gain.argmax()
                if gain[k] > best:
                    best = gain[k]
                    split = cuts[k] + 1
                    winner = i, j, values[split-1:split+1].mean(), ids, split
        if best <= 1e-8:
            break
        i, j, threshold, ids, split = winner
        parent = frontier.pop(i)
        children = [leaf(ids[:split]), leaf(ids[split:])]
        parent.update(feature=j, threshold=threshold, children=children)
        frontier.extend(children)
    return root


def route(row, node):
    while 'children' in node:
        j = node['feature']
        t = node['threshold']
        right = int(row[j] > t)
        node = node['children'][right]
    return node['cluster']


def occupancy_rates(ids, labels, n):
    counts = np.bincount(ids, minlength=n)
    return np.divide(np.bincount(ids, weights=labels, minlength=n), counts,
                     out=np.full(n, labels.mean()), where=counts > 0)



def report(name, actual, output):
    tn, fp, fn, tp = confusion_matrix(actual, output, labels=[0, 1]).ravel()
    print(f"{name} | balanced accuracy {balanced_accuracy_score(actual, output):.4f}"
          f" | TN {tn}  FP {fp}  FN {fn}  TP {tp}")


def run():
    data = pd.read_csv(ROOT / 'sensors.csv')
    train, test = [data[data.split == s] for s in ('train', 'test')]
    assert set(train.date).isdisjoint(test.date)
    scale = StandardScaler().fit(train[FEATURES])
    x, z = [scale.transform(d[FEATURES]) for d in (train, test)]
    y, actual = [d.Occupancy.to_numpy() for d in (train, test)]
    km = KMeans(2, random_state=42, n_init=20).fit(x)
    rates = occupancy_rates(km.labels_, y, 2)
    tree = explain(x, km.cluster_centers_)
    clusters = np.array([route(row, tree) for row in z])
    baseline = (rates[km.predict(z)] >= .5).astype(int)
    rules = (rates[clusters] >= .5).astype(int)
    print('Tree fidelity to K-means:', np.mean(clusters == km.predict(z)))

    report("K-means", actual, baseline)
    report("Expanded tree (single-leaf start)", actual, rules)

    errors, j, t = binary_imm(x, km.cluster_centers_, km.labels_)
    order = np.argsort(km.cluster_centers_[:, j])
    imm = order[(z[:, j] > t).astype(int)]
    print(f"IMM split: {FEATURES[j]} <= {t * scale.scale_[j] + scale.mean_[j]:.6g}"
          f" | {errors} training mistakes | test fidelity {np.mean(imm == km.predict(z)):.4f}")
    report("IMM", actual, (rates[imm] >= .5).astype(int))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
