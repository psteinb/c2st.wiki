```python
import sys
from pathlib import Path

reporoot = Path(".").absolute().parent

```


```python
sys.path.append(str(reporoot))
```


```python
from __future__ import annotations
```


```python
import time
from functools import partial
```


```python
import numpy as np
from c2st.check import c2st_
from numpy.random import default_rng
from sklearn import __version__ as sklversion
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neural_network import MLPClassifier
```


```python
FIXEDSEED = 1328
```

-


```python
NDIM = 10
max_nsamples = 2048
sample_sizes = [2**it for it in range(7, 9)]
sample_sizes.append(max_nsamples)
RNG = default_rng(FIXEDSEED)
print(sample_sizes)
```

    [128, 256, 2048]



```python
center_normal = partial(RNG.multivariate_normal, mean=np.zeros(NDIM), cov=np.eye(NDIM))
distributions = {0.0: center_normal}

for alpha in np.linspace(0, 2, 9):
    distributions[alpha] = partial(
        RNG.multivariate_normal, mean=np.zeros(NDIM) + alpha, cov=np.eye(NDIM)
    )
```


```python
center_samples = center_normal(size=max_nsamples)
samples = {}
for k, v in distributions.items():
    samples[k] = v(size=max_nsamples)

assert samples[0.0].shape == (max_nsamples, 10)
```


```python
rf_results = {}
rf_timings = {}
total = len(samples.values()) * len(sample_sizes)
cnt = 0


for k, v in samples.items():
    for size in sample_sizes:

        try:
            start = time.time()
            scores = c2st_(X=center_samples[:size, ...], Y=v[:size, ...], n_folds=10)
            end = time.time()
        except Exception as ex:
            print(ex)
            continue

        if not k in rf_results.keys():
            rf_results[k] = []
            rf_timings[k] = []

        mean = np.mean(scores)
        std = np.std(scores)
        rf_results[k].append(list(scores))
        rf_timings[k].append(len(scores) * [end - start])
        cnt += 1

        print(f"{cnt}/{total}: {k}[{size},...] = {mean,std} ({end-start} seconds)")
```

    1/27: 0.0[128,...] = (0.4520690094219506, 0.10942448688537318) (1.402817726135254 seconds)
    2/27: 0.0[256,...] = (0.5324301629593392, 0.05642736921618468) (1.8717389106750488 seconds)
    3/27: 0.0[2048,...] = (0.5056608950845003, 0.017306861249506048) (12.947298765182495 seconds)
    4/27: 0.25[128,...] = (0.6478518907563025, 0.10560613749705822) (1.3507122993469238 seconds)
    5/27: 0.25[256,...] = (0.6336678488051486, 0.041967736049707806) (1.7610325813293457 seconds)
    6/27: 0.25[2048,...] = (0.6194230844599031, 0.02675075679001253) (9.618749380111694 seconds)
    7/27: 0.5[128,...] = (0.7542768016297428, 0.05712003548306801) (1.3314952850341797 seconds)
    8/27: 0.5[256,...] = (0.7361766201846294, 0.05309136397229359) (1.704540729522705 seconds)
    9/27: 0.5[2048,...] = (0.7756750721350623, 0.02096716465862845) (8.660706520080566 seconds)
    10/27: 0.75[128,...] = (0.860422343179696, 0.04095860081493385) (1.3096864223480225 seconds)
    11/27: 0.75[256,...] = (0.8512211331976778, 0.04766245506307565) (1.6599204540252686 seconds)
    12/27: 0.75[2048,...] = (0.8785810776308633, 0.015909298839976237) (8.181190729141235 seconds)
    13/27: 1.0[128,...] = (0.9275985697309226, 0.0395229271210737) (1.333214282989502 seconds)
    14/27: 1.0[256,...] = (0.9495039304707497, 0.02507401197810223) (1.6224894523620605 seconds)
    15/27: 1.0[2048,...] = (0.9407158521210471, 0.013483599429386935) (7.969425916671753 seconds)
    16/27: 1.25[128,...] = (0.971875, 0.03288361268207449) (1.2781026363372803 seconds)
    17/27: 1.25[256,...] = (0.9644093724311116, 0.011608562448726038) (1.5876109600067139 seconds)
    18/27: 1.25[2048,...] = (0.9697137970109582, 0.009199665561881992) (8.017534017562866 seconds)
    19/27: 1.5[128,...] = (0.9866176470588235, 0.01669267002617752) (1.2555291652679443 seconds)
    20/27: 1.5[256,...] = (0.9918196767001115, 0.010036250107178362) (1.5577945709228516 seconds)
    21/27: 1.5[2048,...] = (0.9872417945402203, 0.004912647598221997) (7.859673023223877 seconds)
    22/27: 1.75[128,...] = (1.0, 0.0) (1.244483232498169 seconds)
    23/27: 1.75[256,...] = (1.0, 0.0) (1.5179314613342285 seconds)
    24/27: 1.75[2048,...] = (0.9950539924900429, 0.004464819890552712) (7.701796770095825 seconds)
    25/27: 2.0[128,...] = (0.9924999999999999, 0.015115297622680894) (1.226219892501831 seconds)
    26/27: 2.0[256,...] = (1.0, 0.0) (1.4839777946472168 seconds)
    27/27: 2.0[2048,...] = (0.9990377034690022, 0.0011816848540581173) (7.288785696029663 seconds)



```python
header = "ndims,mode,dist_sigma,nsamples,c2st_score,crossvalid,total_cvtime_sec,nfolds,sklearn_version"
with open("rf_results.csv", "w") as ocsv:
    ocsv.write(header + "\n")
    for k in samples.keys():
        for idx in range(len(sample_sizes)):
            scores = rf_results[k][idx]
            timings = rf_timings[k][idx]
            for cvid in range(len(timings)):
                score = scores[cvid]
                timing = timings[cvid]
                row = f"{NDIM},rf,{k},{sample_sizes[idx]},{score},{cvid},{timing},10,{sklversion}\n"
                ocsv.write(row)
```


```python
!head -n25 rf_results.csv|column -t -s","
```

    ndims  mode  dist_sigma  nsamples  c2st_score           crossvalid  total_cvtime_sec    nfolds  sklearn_version
    10     rf    0.0         128       0.4215686274509804   0           1.402817726135254   10      1.0.2
    10     rf    0.0         128       0.6130952380952381   1           1.402817726135254   10      1.0.2
    10     rf    0.0         128       0.5416666666666667   2           1.402817726135254   10      1.0.2
    10     rf    0.0         128       0.542483660130719    3           1.402817726135254   10      1.0.2
    10     rf    0.0         128       0.48809523809523814  4           1.402817726135254   10      1.0.2
    10     rf    0.0         128       0.5                  5           1.402817726135254   10      1.0.2
    10     rf    0.0         128       0.2694805194805195   6           1.402817726135254   10      1.0.2
    10     rf    0.0         128       0.2792207792207792   7           1.402817726135254   10      1.0.2
    10     rf    0.0         128       0.5                  8           1.402817726135254   10      1.0.2
    10     rf    0.0         128       0.36507936507936506  9           1.402817726135254   10      1.0.2
    10     rf    0.0         256       0.4732142857142857   0           1.8717389106750488  10      1.0.2
    10     rf    0.0         256       0.5845295055821371   1           1.8717389106750488  10      1.0.2
    10     rf    0.0         256       0.43555900621118016  2           1.8717389106750488  10      1.0.2
    10     rf    0.0         256       0.5108695652173914   3           1.8717389106750488  10      1.0.2
    10     rf    0.0         256       0.5676923076923077   4           1.8717389106750488  10      1.0.2
    10     rf    0.0         256       0.5869230769230769   5           1.8717389106750488  10      1.0.2
    10     rf    0.0         256       0.5186335403726708   6           1.8717389106750488  10      1.0.2
    10     rf    0.0         256       0.48611111111111116  7           1.8717389106750488  10      1.0.2
    10     rf    0.0         256       0.5323076923076924   8           1.8717389106750488  10      1.0.2
    10     rf    0.0         256       0.6284615384615384   9           1.8717389106750488  10      1.0.2
    10     rf    0.0         2048      0.5096463790262888   0           12.947298765182495  10      1.0.2
    10     rf    0.0         2048      0.5185764427783481   1           12.947298765182495  10      1.0.2
    10     rf    0.0         2048      0.5151370906321402   2           12.947298765182495  10      1.0.2
    10     rf    0.0         2048      0.5250857632933105   3           12.947298765182495  10      1.0.2



```python
!tail -n25 rf_results.csv|column -t -s","
```

    10  rf  2.0  128   1.0                 5  1.226219892501831   10  1.0.2
    10  rf  2.0  128   1.0                 6  1.226219892501831   10  1.0.2
    10  rf  2.0  128   1.0                 7  1.226219892501831   10  1.0.2
    10  rf  2.0  128   0.9666666666666667  8  1.226219892501831   10  1.0.2
    10  rf  2.0  128   1.0                 9  1.226219892501831   10  1.0.2
    10  rf  2.0  256   1.0                 0  1.4839777946472168  10  1.0.2
    10  rf  2.0  256   1.0                 1  1.4839777946472168  10  1.0.2
    10  rf  2.0  256   1.0                 2  1.4839777946472168  10  1.0.2
    10  rf  2.0  256   1.0                 3  1.4839777946472168  10  1.0.2
    10  rf  2.0  256   1.0                 4  1.4839777946472168  10  1.0.2
    10  rf  2.0  256   1.0                 5  1.4839777946472168  10  1.0.2
    10  rf  2.0  256   1.0                 6  1.4839777946472168  10  1.0.2
    10  rf  2.0  256   1.0                 7  1.4839777946472168  10  1.0.2
    10  rf  2.0  256   1.0                 8  1.4839777946472168  10  1.0.2
    10  rf  2.0  256   1.0                 9  1.4839777946472168  10  1.0.2
    10  rf  2.0  2048  0.9976958525345623  0  7.288785696029663   10  1.0.2
    10  rf  2.0  2048  1.0                 1  7.288785696029663   10  1.0.2
    10  rf  2.0  2048  1.0                 2  7.288785696029663   10  1.0.2
    10  rf  2.0  2048  1.0                 3  7.288785696029663   10  1.0.2
    10  rf  2.0  2048  0.9974874371859297  4  7.288785696029663   10  1.0.2
    10  rf  2.0  2048  1.0                 5  7.288785696029663   10  1.0.2
    10  rf  2.0  2048  0.9974358974358974  6  7.288785696029663   10  1.0.2
    10  rf  2.0  2048  0.9977578475336323  7  7.288785696029663   10  1.0.2
    10  rf  2.0  2048  1.0                 8  7.288785696029663   10  1.0.2
    10  rf  2.0  2048  1.0                 9  7.288785696029663   10  1.0.2



```python
import pandas as pd

df = pd.read_csv("rf_results.csv")
df.c2st_score.plot()
```




    <AxesSubplot:>




    
![png](small_study_files/small_study_14_1.png)
    

