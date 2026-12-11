import json,sys,numpy as np
d=json.load(open(sys.argv[1]))
print(d['N'],d['V'],d['E'],d['homophene_words'],d['n_eval'])
for r in d['rows']:
    a=np.array(r['per']); 
    if r['kind']=='seg': print(r['scale'],r['regime'],r['lm'],'acc %.3f'%(a[:,0].sum()/ (a[:,0]+a[:,1]+a[:,2]).sum()),'exact %.3f'%a[:,4].mean())
    else: print(r['scale'],r['regime'],r['lm'],'acc %.3f'%(a[:,0].sum()/a[:,1].sum()))
