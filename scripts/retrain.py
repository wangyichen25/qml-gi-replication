"""Train separate arms. Run from replication root after deduplication."""
import sys,json,numpy as np,torch
from pathlib import Path
import wce_experiment as w
from stats_utils import paired_bootstrap_delta,mcnemar_test
torch.set_num_threads(1)
w.RESULTS=w.RESULTS/"deduplicated"; w.RESULTS.mkdir(exist_ok=True)
tasks={'scaled':('fqdn_bounded',1,np.pi),'bounded':('fqdn_bounded',1,2*np.pi),'original':('fqdn',1,2*np.pi),'depth2':('fqdn_bounded',2,np.pi),'matched':('identity_bounded',1,np.pi),'unbounded':('identity',1,2*np.pi),'standard':('fusion2560',1,2*np.pi),'tanh':('tanh',1,2*np.pi),'fixed':('cos',1,2*np.pi)}
f1,f2,y,s,cl=w.load_features(sys.argv[1]);tr,va,te=w.make_splits(y,s)
for tag in sys.argv[2:]:
 kind,w.N_VQC_LAYERS,w.ENC_SCALE=tasks[tag]
 rows=[]
 for seed in range(5):
  model,row=w.train_eval(kind.replace('fqdn','vqc'),f1,f2,y,tr,va,te,seed)
  rows.append(row)
  if tag=='scaled':torch.save(model.state_dict(),w.RESULTS/f'wce_fqdn_bounded_L1_seed{seed}.pt')
  print(tag,seed,row['stopped_epoch'],row['test_acc'],flush=True)
 (w.RESULTS/f'{tag}.json').write_text(json.dumps(dict(arm=kind,layers=w.N_VQC_LAYERS,scale=w.ENC_SCALE,runs=rows,y_test=y[te].tolist()),indent=1))
