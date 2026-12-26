"""Retain distributed test images, then validation, then training. No released images or paths in output metadata."""
import sys,json,hashlib,collections
from pathlib import Path
import numpy as np
from PIL import Image
def h(b):return hashlib.sha256(b).hexdigest()
d=np.load(sys.argv[1],allow_pickle=False);s=d['splits'];y=d['labels']; paths=d['paths']
assert all(Path(p).parent.parent.name==g and Path(p).parent.name==d['class_names'][l] for p,g,l in zip(paths,s,y))
order=['test','val','train']
groups={}; reps={};counts={}
for field in ['bytes','pixels','features']: groups[field]={}
features=np.hstack([d['mobilenetv2'],d['efficientnetb0']])
parent=list(range(len(y)))
def root(i):
 while parent[i]!=i:i=parent[i]
 return i
for i,p in enumerate(paths):
 with Image.open(p) as im:
  rgb=h(str(im.size).encode()+im.convert('RGB').tobytes())
 for key,val in zip(groups,[h(Path(p).read_bytes()),rgb,h(features[i].tobytes())]):
  j=groups[key].setdefault(val,i)
  assert y[i]==y[j]
  parent[root(i)]=root(j)
for k,group in groups.items():
 counts[k]=len(group)
def overlap(keys):
 t,v,r=[set(keys[s==g]) for g in order]
 return dict(test_train=len(t&r),test_validation=len(t&v),test_both=len(t&v&r),test_any=len(t&(v|r)))
for g in order:
 for i in np.flatnonzero(s==g):reps.setdefault(root(i),i)
idx=np.array(sorted(reps.values()))
assert len(idx)==len(set(root(i) for i in idx))
def totals(ix):return {g:np.bincount(y[ix][s[ix]==g],minlength=4).tolist() for g in order}
report=dict(classes=d['class_names'].tolist(),raw=totals(np.arange(len(s))),unique=totals(idx),distinct=counts,
 byte_overlap=overlap(np.array([h(Path(p).read_bytes()) for p in paths])),combined_overlap=overlap(np.array([root(i) for i in range(len(s))])),retained_indices=idx.tolist())
out=Path(__file__).resolve().parent.parent/'results'/'deduplicated';out.mkdir(exist_ok=True,parents=True)
(out/'dedup.json').write_text(json.dumps(report,indent=1))
print({k:v for k,v in report.items() if k!='retained_indices'})
np.savez(sys.argv[2],class_names=d['class_names'],**{k:d[k][idx] for k in ('mobilenetv2','efficientnetb0','labels','splits')})
