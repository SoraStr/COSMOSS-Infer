import json,csv,sys
from pathlib import Path
import numpy as np
p=json.load(open(sys.argv[1]))
out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
rows=[]
for arm,items in p['results'].items():
 for field in ('raw','refiner'):
  z=np.array([x[field] for x in items])
  for name,sel in [('edge',slice(0,4)),('mixed',4)]:
   y=z[:,sel]
   rows.append(dict(arm=arm,field=field,part=name,skill=1-y[...,1].sum()/y[...,0].sum(),teacher=y[...,0].sum(),error=y[...,1].sum()))
with (out/'h9-diag-summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(*rows,sep='\n')
