import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open("analysis/sham_results.json")); C=R["configs"]
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans"})
fig,ax=plt.subplots(1,3,figsize=(13.5,4.4))
RED,GREY="#c0392b","#95a5a6"; labs=["Before swap\nplant on unit A","After swap\nplant on unit B","Pooled"]; keys=["before_swap","after_swap","all"]
def bars(a,pk,sk,title,ylim):
    x=np.arange(3); w=0.36
    pv=[C[k][pk]["r"] for k in keys]; sv=[C[k][sk]["r"] for k in keys]; pp=[C[k][pk]["p"] for k in keys]
    a.bar(x-w/2,pv,w,color=RED,label="Kalanchoe"); a.bar(x+w/2,sv,w,color=GREY,label="Sham (wet sponge)")
    for i,(v,p) in enumerate(zip(pv,pp)): a.text(i-w/2,v+0.004,("p<0.003" if p<0.003 else f"p={p:.3f}"),ha="center",fontsize=8)
    a.axhline(0,color="k",lw=0.8); a.set_xticks(x); a.set_xticklabels(labs); a.set_ylim(*ylim); a.set_ylabel("pooled r"); a.set_title(title,fontsize=11)
bars(ax[0],"hr_plantB2@0","hr_shamB2@0","(a) Heart rate → B2 envelope (lag 0)",(-0.06,0.12)); ax[0].legend(loc="lower left",fontsize=8)
bars(ax[1],"val_plantB2@42","val_shamB2@42","(b) FER valence → B2 envelope (lag 42 s)",(-0.06,0.12))
L=R["lags"]; a=ax[2]
a.plot(L,R["lag_curves"]["hr"]["PB2"],"o-",color=RED,ms=3,label="Kalanchoe"); a.plot(L,R["lag_curves"]["hr"]["SB2"],"o-",color=GREY,ms=3,label="Sham")
a.axhline(0,color="k",lw=0.8); a.axvline(0,color="k",lw=0.5,ls=":"); a.set_xlabel("lag of B2 vs. heart rate (s); negative = plant leads"); a.set_ylabel("pooled r")
a.set_title("(c) Heart rate → B2, lag structure (pooled)",fontsize=11); a.legend(fontsize=8)
fig.suptitle(f"Sham-controlled replication, 7–26 Nov 2026: {R['n_segments']} segments, {R['face_h']} h with face present (pulse-artefact-free series)",fontsize=10)
fig.tight_layout(); fig.savefig("analysis/sham_figure.png",dpi=300); print("ok")
