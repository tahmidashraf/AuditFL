import numpy as np, json
from src import fl2
c=np.load('data/toniot_bin_cache.npy',allow_pickle=True).item()
rounds=[10,20,30,45,60]; out={}
for m in ['fedavg','multikrum','fltrust']:
    out[m]=[]
    for R in rounds:
        fs=[fl2.run(c['Xtr'],c['ytr'],c['Xte'],c['yte'],agg=m,attack='none',f=0,K=20,rounds=R,seed=s,subsample=12000)['f1'] for s in range(10)]
        out[m].append([float(np.mean(fs)),float(np.std(fs))])
        print(f"{m} R={R}: {np.mean(fs):.3f}+/-{np.std(fs):.3f}",flush=True)
json.dump({"rounds":rounds,"seeds":10,"curves":out},open("results/toniot_convergence.json","w"),indent=2)
print("ALL DONE")
