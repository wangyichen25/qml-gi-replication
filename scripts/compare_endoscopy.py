"""Paired image-level inference, conditional on the fitted models."""
import json
import numpy as np
from pathlib import Path
from stats_utils import paired_bootstrap_delta,mcnemar_test
R=Path(__file__).resolve().parent.parent/'results'/'deduplicated'
def read(tag):return json.loads((R/(tag+'.json')).read_text())
summ={}
for tag in ('original','bounded','scaled','depth2','matched','unbounded','tanh','fixed','standard'):
 r=read(tag)
 assert len(r['runs'])==5 and len(r['y_test'])==800
 assert r['y_test']==read('scaled')['y_test']
 ok=np.array([v['pred'] for v in r['runs']])==r['y_test']
 a=ok.mean(1)
 assert np.allclose(a,[v['test_acc'] for v in r['runs']])
 summ[tag]=dict(mean=a.mean(),sd=a.std(),parameters=r['runs'][0]['n_trainable'])
 if tag=='scaled':qa=ok
 if tag=='matched':qb=ok
paired=[]
for i,(x,y) in enumerate(zip(qa,qb)):
 row=paired_bootstrap_delta(x,y,seed=i)
 row['mcnemar']=mcnemar_test(x,y)
 paired.append(row)
avg=paired_bootstrap_delta(qa.mean(0),qb.mean(0),seed=20261226)
summ.update(paired=paired,average=avg)
print(json.dumps(summ,indent=1))
(R/'comparisons.json').write_text(json.dumps(summ,indent=1))
