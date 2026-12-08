"""Figures 9 and 10 of the revised thesis (black and white): ROC curves and confusion matrix of the final
Pipeline B depression model on the test split, and the depression F1 comparison of Pipeline A, the re-run
base paper and Pipeline B. Pipeline A values come from its run logs."""
import json,glob,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,roc_auc_score,confusion_matrix,f1_score
import os
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline_B_plus") + "/"  # run after the Pipeline B scripts
R=json.load(open(P+"results/ridge_preds.json"))["test"]; r=dict(zip(R["ids"],R["pred_total"]))
H=[json.load(open(f))["test"] for f in sorted(glob.glob(P+"results/participant_only_frozen_preds/preds_seed*.json"))]
ids=H[0]["ids"]; t=np.array(H[0]["true_total"]); rt=np.array([r[i] for i in ids]); yb=(t>=10).astype(int)
B=[(rt+np.array(h["pred_total"]))/2 for h in H]
plt.rcParams.update({"font.size":11})
fig,ax=plt.subplots(1,2,figsize=(12.2,4.9))
styles=["-","--","-.",":",(0,(5,1))]
for s,b in enumerate(B):
    f,tp,_=roc_curve(yb,b); ax[0].plot(f,tp,lw=1.4,color="black",linestyle=styles[s],label=f"seed {s} (AUC = {roc_auc_score(yb,b):.3f})")
ax[0].plot([0,1],[0,1],":",color="black",lw=0.8); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ax[0].set_title(f"Pipeline B held-out test ROC (mean AUC = {np.mean([roc_auc_score(yb,b) for b in B]):.3f})"); ax[0].legend(loc="lower right",fontsize=9)
cm=np.mean([confusion_matrix(yb,(b>=10).astype(int)) for b in B],axis=0)
im=ax[1].imshow(np.zeros_like(cm),cmap="Greys",vmin=0,vmax=1)
for k in (0.5,): ax[1].axhline(k,color="black",lw=1.2); ax[1].axvline(k,color="black",lw=1.2)
for sp in ax[1].spines.values(): sp.set_color("black"); sp.set_linewidth(1.2); 
for i in range(2):
    for j in range(2): ax[1].text(j,i,f"{cm[i,j]:.1f}",ha="center",va="center",fontsize=14,color="black")
ax[1].set_xticks([0,1],["Not dep.","Depressed"]); ax[1].set_yticks([0,1],["Not dep.","Depressed"])
ax[1].set_xlabel("Predicted label (estimate ≥ 10)"); ax[1].set_ylabel("True label")
ax[1].set_title(f"Pipeline B test confusion, mean of 5 seeds (F1 = {np.mean([f1_score(yb,(b>=10).astype(int)) for b in B]):.3f})")
plt.tight_layout(); plt.savefig("figure9_pipelineB_roc_confusion.png", dpi=100)

fig,ax=plt.subplots(figsize=(14.4,6.9))
lab=["A: reported\n(SMOTE before CV)","A: same pipeline,\nSMOTE inside folds","Base paper re-run\n(Milintsevich 2023), test","Pipeline B held-out\ntest (47)"]
val=[0.821,0.475,0.585,0.631]; err=[[0.0579,0.1297,0.026,0.631-0.381],[0.0579,0.1297,0.026,0.828-0.631]]
col=["white","white","white","black"]; hat=["///","...","",""]
ax.bar(range(4),val,color=col,edgecolor="black",hatch=hat,width=0.8,lw=1.5); ax.errorbar(range(4),val,yerr=err,fmt="none",ecolor="black",capsize=8,lw=2)
for i,v in enumerate(val): ax.text(i,v+0.02 if i!=3 else v/2,f"{v:.3f}",color="white" if i==3 else "black",fontsize=17,fontweight="bold",ha="center",bbox=None if i==3 else dict(facecolor="white",edgecolor="none",pad=1))
ax.text(0,0.06,"invalid\n(leakage)",color="black",fontsize=13,ha="center",bbox=dict(facecolor="white",edgecolor="none",pad=1))
ax.set_xticks(range(4),lab,fontsize=13); ax.set_ylim(0,1); ax.set_ylabel("Binary F1 (depressed class)",fontsize=13)
ax.set_title("Depression detection on DAIC-WOZ: Pipeline A vs base paper vs Pipeline B\n(error bars: A = CV SD; base paper = SD over 5 seeds; Pipeline B = bootstrap 95% CI)",fontsize=13)
for s in ["top","right"]: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig("figure10_depression_comparison.png", dpi=100)
