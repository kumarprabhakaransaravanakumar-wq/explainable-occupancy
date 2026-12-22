"""Two independent occupancy experiments. Run with python demo.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FEATURES = ['Temperature', 'Humidity', 'Light', 'CO2', 'HumidityRatio']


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


def route(row, node, scale):
    path = []
    while 'children' in node:
        j = node['feature']
        t = node['threshold']
        right = int(row[j] > t)
        raw = t * scale.scale_[j] + scale.mean_[j]
        path.append(f"{FEATURES[j]} {'>' if right else '≤'} {raw:.6g}")
        node = node['children'][right]
    return node['cluster'], path


def occupancy_rates(ids, labels, n):
    counts = np.bincount(ids, minlength=n)
    return np.divide(np.bincount(ids, weights=labels, minlength=n), counts,
                     out=np.full(n, labels.mean()), where=counts > 0)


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
    clusters, paths = zip(*(route(row, tree, scale) for row in z))
    baseline = (rates[km.predict(z)] >= .5).astype(int)
    rules = (rates[list(clusters)] >= .5).astype(int)
    print('Tree fidelity to K-means:', np.mean(clusters == km.predict(z)))

    mix = BayesianGaussianMixture(n_components=8, random_state=42,
            weight_concentration_prior_type='dirichlet_process',
            max_iter=1000, reg_covar=1e-4).fit(x)
    assert mix.converged_
    weights = mix.predict_proba(x)
    freq = (weights.T @ y) / np.maximum(weights.sum(axis=0), 1e-12)
    posterior = mix.predict_proba(z)
    scores = posterior @ freq
    pred = (scores >= .5).astype(int)
    for name, output in [('K-means', baseline), ('Tree', rules), ('Mixture', pred)]:
        print(name, 'balanced accuracy', round(balanced_accuracy_score(actual, output), 4),
              'TN FP FN TP', *confusion_matrix(actual, output).ravel())
    cases = []
    for i, (_, r) in enumerate(test.iterrows()):
        top = posterior[i].argsort()[::-1][:3]
        cases.append([r.date, *[float(r[f]) for f in FEATURES], int(actual[i]),
                      int(baseline[i]), int(rules[i]), int(pred[i]), paths[i], round(scores[i], 6),
                      [[int(k), round(posterior[i,k], 5), round(freq[k], 5)] for k in top]])
    for a,b in [(True,False),(False,True),(False,False)]:
        examples = [r[:10] for r in cases if (r[8]==r[6])==a and (r[9]==r[6])==b]
        print(len(examples), examples[:1])
    return cases


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        rows = run()
    page = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inside the estimate</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:4vh 5vw;max-width:1250px;background:#f6f6f0;color:#172e32;font:16px/1.5 system-ui}
header,nav,.line{display:flex;gap:12px;align-items:center;flex-wrap:wrap;justify-content:space-between}
small,header{font:bold 12px monospace;letter-spacing:1px;text-transform:uppercase;color:#486364}
h1{font:normal clamp(32px,5vw,58px) Georgia;margin:18px 0}h2{font-size:23px;margin:5px 0}
button{font:inherit;border:1px solid #b3c4bd;border-radius:22px;padding:7px 16px;cursor:pointer;background:white;color:inherit}
button[aria-pressed=true],button:hover{background:#16383c;color:white}
section{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}
article{padding:22px;background:white;border:1px solid #dee3db;border-radius:12px}
.line{margin:13px 0}b{color:#007463}.miss{color:#b83b18}
input{width:100%;accent-color:#167166}svg{width:100%;display:block}
footer{font-size:14px;color:#456365}#facts{background:#15373c;color:white;border-radius:10px;padding:16px}
#facts small{display:block;color:#acd3c7}p{margin:8px 0} @media(max-width:720px){section{grid-template-columns:1fr}}
</style>
<header>Building sensors / UCI 2015 <span id="counter"></span></header>
<h1>Is anyone in the room?</h1>
<nav id="filters"></nav>
<div class="line"><strong id="stamp"></strong><span id="truth"></span></div>
<svg viewBox="0 0 1020 60" id="timeline" aria-label="Recorded occupancy, tree prediction and mixture prediction across the test split"></svg>
<input id="slider" type="range" min="0" aria-label="Observation">
<div class="line" id="facts"></div>
<section><article><small>01 / Fixed-centre tree</small><h2 id="tree"></h2>
<div id="rules"></div><p id="base"></p></article>
<article><small>02 / Bayesian mixture</small><h2 id="mix"></h2>
<div id="components"></div><p id="score"></p></article></section>
<footer>Green bands indicate occupied periods. Orange marks errors. The slider steps through the selected cases. Component weights describe model membership. The score is an estimate, not calibrated confidence.</footer>
<script>
const rows=DATA_HERE, el=id=>document.getElementById(id), slider=el('slider');
const filters=['All readings','Tree wrong only','Mixture wrong only','Both wrong'];
const label=v=>v?'Occupied':'Empty', pct=v=>(100*v).toFixed(1)+'%';
let indices=[];
function draw(){
 const i=indices[+slider.value], r=rows[i], y=r[6];
 el('counter').textContent=(+slider.value+1)+' / '+indices.length;
 el('stamp').textContent=r[0];
 el('truth').textContent='Recorded state · '+label(y);
 el('facts').innerHTML=['Temperature','Humidity','Light','CO₂','Humidity ratio'].map((f,j)=>
 '<div><small>'+f+'</small>'+r[j+1].toFixed([2,1,1,1,6][j])+[' °C',' %',' lx',' ppm',' kg/kg'][j]+'</div>').join('');
 for(const [id,k] of [['tree',8],['mix',9]]){
 el(id).innerHTML=label(r[k])+(r[k]==y?' <b>✓</b>':' <b class="miss">×</b>')}
 el('rules').innerHTML=r[10].map((x,j)=>'<p>'+(j+1)+' · '+x+'</p>').join('');
 el('base').textContent='Original K-means estimate · '+label(r[7]);
 el('components').innerHTML='<small>Component / Weight / Training occupancy</small>'+r[12].map(([k,w,f])=>
 '<div class="line"><span>Group '+(k+1)+'</span><strong>'+pct(w)+'</strong><span>'+pct(f)+'</span></div>').join('');
 el('score').textContent='All groups combined · '+pct(r[11])+' occupied (50% cutoff)';
 el('marker').setAttribute('x',90+925*i/rows.length);
}
el('timeline').innerHTML=[6,8,9].map((k,j)=>'<text y="'+(14+20*j)+'" font-size="13">'+['Recorded','Tree','Mixture'][j]+'</text>'+rows.map((r,i)=>
 '<rect x="'+(90+i*925/rows.length)+'" y="'+(20*j+2)+'" width="'+(925/rows.length+.15)+'" height="14" fill="'+(r[k]!=r[6]?'#d96335':r[k]?'#298978':'#dee4da')+'"/>').join('')).join('')+'<rect id="marker" width="3" height="60" fill="#102732"/>';
function selectMode(m){
 indices=rows.map((r,i)=>i).filter(i=>!m||(+ (rows[i][8]!=rows[i][6])+2*(rows[i][9]!=rows[i][6]))===m);
 slider.max=indices.length-1;slider.value=0;
 Array.from(el('filters').children).forEach((b,j)=>b.setAttribute('aria-pressed',j===m));
 draw();
}
filters.forEach((f,j)=>{const b=document.createElement('button');b.textContent=f;b.onclick=()=>selectMode(j);el('filters').append(b)});
slider.oninput=draw;selectMode(1);
</script></html>"""
    (ROOT / 'replay.html').write_text(page.replace('DATA_HERE', json.dumps(rows)), encoding='utf8')
