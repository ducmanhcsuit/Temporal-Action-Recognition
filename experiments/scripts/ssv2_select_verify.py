"""E032 check, independent of ssv2_select_analyze.py: python ssv2_select_verify.py <results_E031_E032> <class_names.json>
Recomputes GTIM / unif / fixed from table.npz + saved scores; content control = GTIM selections shuffled across videos;
video bootstrap and class-cluster bootstrap; per-class differences."""
import sys,json,numpy as np
R=sys.argv[1]; z=dict(np.load(R+'/E031/table.npz')); te=z['is_test']; y=z['label'][te]; rng=np.random.default_rng(7)
names=json.load(open(sys.argv[2],encoding='utf-8')); 
def boot(d,g=None,q=2.5):
    if g is None: b=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
    else:
        u=np.unique(g); m=np.array([d[g==c].mean() for c in u]); b=[m[rng.integers(0,len(u),len(u))].mean() for _ in range(4000)]
    return '%+.2f [%+.2f,%+.2f]'%(100*d.mean(),*(100*np.percentile(b,[q,100-q])))
for k,fx,un in((2,(3,5),(2,6)),(4,(0,2,4,6),(1,3,5,7))):
    sets=[tuple(s) for s in z[f'sets_k{k}'].tolist()]; ok=(z[f'pred_k{k}'][te]==y[:,None]).astype(float); n=len(y)
    U,F=ok[:,sets.index(un)],ok[:,sets.index(fx)]; pu=z[f'pred_k{k}'][te][:,sets.index(un)]; pi=z['input_unif_pred'][te][:,k-1]
    print(f'K{k}: internal-unif vs input-unif pred agreement {100*(pu==pi).mean():.1f}%  top1 {100*(pu==y).mean():.2f} {100*(pi==y).mean():.2f} correct-only-internal {int(((pu==y)&(pi!=y)).sum())} only-input {int(((pu!=y)&(pi==y)).sum())}')
    G=[];Pm=[]
    for s in range(3):
        sc=np.load(f'{R}/E032/gtim_tch_k{k}_s{s}_scores.npy')[te]
        ix=np.array([sets.index(tuple(sorted(np.argsort(-r,kind="stable")[:k].tolist()))) for r in sc]); G.append(ok[np.arange(n),ix])
        Pm.append(np.mean([ok[np.arange(n),ix[rng.permutation(n)]] for _ in range(200)],0))
    G=np.mean(G,0);Pm=np.mean(Pm,0)
    pool=~te; best=(z[f'pred_k{k}'][pool]==z['label'][pool][:,None]).mean(0); print('  top fixed on pool',[(sets[i],round(float(100*best[i]),2),'test %.2f'%(100*ok[:,i].mean())) for i in np.argsort(-best)[:3]],'| best fixed ON TEST %.2f'%(100*ok.mean(0).max()))
    print('  gtim %.2f | same sets shuffled across videos %.2f'%(100*G.mean(),100*Pm.mean()),'| gtim-shuffled',boot(G-Pm),'| -fixed video CI97.5',boot(G-F,q=1.25),'class-cluster CI95',boot(G-F,y),'| -unif class-cluster',boot(G-U,y))
    d=sorted((100*(G-F)[y==c].mean(),c) for c in np.unique(y)); print('  per class gtim-fixed: wins',sum(v>0 for v,_ in d),'/24; worst',[(round(float(v),1),names[str(c)]) for v,c in d[:3]],'best',[(round(float(v),1),names[str(c)]) for v,c in d[-4:]])
