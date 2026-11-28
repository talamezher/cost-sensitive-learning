"""
=============================================================================
COST-SENSITIVE LEARNING FOR MEDICAL DIAGNOSIS  — COMPLETE STUDY
Breast Cancer Wisconsin Diagnostic Dataset (UCI)
=============================================================================
Paper   : "Cost-Sensitive Learning for Medical Diagnosis: Asymmetric
          Misclassification Costs in Breast Cancer Detection", ICMLDE 2026
Authors : Tala Mezher, Fida Karam, Moustapha Zeineddine, Seifedine Kadry
          Lebanese American University
Dataset : UCI Breast Cancer Wisconsin Diagnostic — sklearn built-in
Task    : Binary classification  Malignant(1) vs Benign(0)
          FN (missed cancer) cost >> FP (unnecessary follow-up) cost

Usage
-----
    pip install -r requirements.txt
    python code/cost_sensitive_learning.py

Runtime is about 1-2 minutes on a laptop CPU. Results are written to data/
and figures/. With the pinned versions in requirements.txt the CSV files
reproduce the numbers reported in the paper exactly.

What the script covers
----------------------
✓ >= 6 algorithms  : LR, DT, GBM, RF, SVM, kNN
✓ Hyperparameter tuning : GridSearchCV (5-fold inner CV)
✓ Cross-validation      : 10-fold stratified outer CV
✓ Statistical tests     : Paired t-tests + 95% confidence intervals
✓ Sensitivity analysis  : Cost ratio sweep C_FN in {2,5,10,15,20}
✓ Overfitting check     : Learning curves (train vs CV recall)
✓ Synthetic dataset     : Controlled 80:20 imbalance experiment
✓ Multiple metrics      : Recall, Precision, F1, AUC, Total Cost
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
import warnings, os
warnings.filterwarnings('ignore')

from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (StratifiedKFold, GridSearchCV,
                                     learning_curve, train_test_split)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                             f1_score, recall_score, precision_score,
                             accuracy_score, average_precision_score)

SEED     = 42
np.random.seed(SEED)

COST_FN  = 10
COST_FP  = 1
TAU_STAR = COST_FP / (COST_FP + COST_FN)   # 0.0909

# Output folders are resolved relative to the repository root, so the script
# works no matter which directory it is launched from.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR  = os.path.join(ROOT_DIR, "figures")
DAT_DIR  = os.path.join(ROOT_DIR, "data")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DAT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor":"white","axes.facecolor":"white",
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.alpha":0.25,
    "font.family":"DejaVu Sans","font.size":11,
})

C_BASE="#4A7AAF"; C_CS="#8B2252"; C_SAGE="#3A6B4A"; C_AMB="#C98B3C"

# =============================================================================
# 1. DATA
# =============================================================================
def load_data():
    bc=load_breast_cancer(); X,y=bc.data,bc.target
    y=1-y  # flip: 1=malignant (positive)
    scaler=StandardScaler(); X_sc=scaler.fit_transform(X)
    df=pd.DataFrame(X,columns=bc.feature_names); df['label']=y
    print("="*65)
    print("  BREAST CANCER WISCONSIN DIAGNOSTIC DATASET")
    print("="*65)
    print(f"  Samples  : {X.shape[0]}")
    print(f"  Features : {X.shape[1]}")
    print(f"  Malign.  : {y.sum()} ({y.mean()*100:.1f}%)")
    print(f"  Benign   : {(1-y).sum()} ({(1-y).mean()*100:.1f}%)")
    print(f"  tau*     : {TAU_STAR:.4f}\n")
    return X_sc,y,bc.feature_names,df

def total_cost(yt,yp,cfn=COST_FN,cfp=COST_FP):
    tn,fp,fn,tp=confusion_matrix(yt,yp).ravel()
    return fn*cfn+fp*cfp

# =============================================================================
# 2. HYPERPARAMETER TUNING
# =============================================================================
def tune_models(X,y,cw):
    print("  [GridSearchCV 5-fold, scoring=recall] ...")
    sw=np.where(y==1,COST_FN,COST_FP)
    icv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    tuned={}

    for tag,kw in [("LR_Base",{}),("LR_CS",{"class_weight":cw})]:
        gs=GridSearchCV(LogisticRegression(max_iter=2000,random_state=SEED,**kw),
                        {"C":[0.01,0.1,1,10]},cv=icv,scoring="recall",n_jobs=-1)
        gs.fit(X,y); tuned[tag]=gs.best_estimator_
        print(f"    {tag:<12} C={gs.best_params_['C']}")

    for tag,kw in [("DT_Base",{}),("DT_CS",{"class_weight":cw})]:
        gs=GridSearchCV(DecisionTreeClassifier(random_state=SEED,**kw),
                        {"max_depth":[3,4,5,6,7],"min_samples_leaf":[1,3,5]},
                        cv=icv,scoring="recall",n_jobs=-1)
        gs.fit(X,y); tuned[tag]=gs.best_estimator_
        p=gs.best_params_
        print(f"    {tag:<12} depth={p['max_depth']}, leaf={p['min_samples_leaf']}")

    # GBM: manual grid search with sample_weight (fit_params removed sklearn>=1.4)
    best_gbm_score=-1; best_gbm_p={"n_estimators":200,"learning_rate":0.1,"max_depth":3}
    for ne in [100,200]:
        for lr in [0.05,0.1]:
            for d in [3,4]:
                fold_sc=[]
                for tri,tei in icv.split(X,y):
                    mg=GradientBoostingClassifier(n_estimators=ne,learning_rate=lr,max_depth=d,random_state=SEED)
                    mg.fit(X[tri],y[tri],sample_weight=sw[tri])
                    pg=(mg.predict_proba(X[tei])[:,1]>=TAU_STAR).astype(int)
                    fold_sc.append(recall_score(y[tei],pg,zero_division=0))
                if np.mean(fold_sc)>best_gbm_score:
                    best_gbm_score=np.mean(fold_sc); best_gbm_p={"n_estimators":ne,"learning_rate":lr,"max_depth":d}
    p=best_gbm_p
    print(f"    GBM          ne={p['n_estimators']}, lr={p['learning_rate']}, d={p['max_depth']}")
    for tag,use_sw in [("GBM_Base",False),("GBM_CS",True)]:
        mg=GradientBoostingClassifier(**best_gbm_p,random_state=SEED)
        if use_sw: mg.fit(X,y,sample_weight=sw)
        else: mg.fit(X,y)
        tuned[tag]=mg

    for tag,kw in [("RF_Base",{}),("RF_CS",{"class_weight":cw})]:
        gs=GridSearchCV(RandomForestClassifier(random_state=SEED,**kw),
                        {"n_estimators":[100,200],"max_depth":[4,5,6],"min_samples_leaf":[1,3]},
                        cv=icv,scoring="recall",n_jobs=-1)
        gs.fit(X,y); tuned[tag]=gs.best_estimator_
        p=gs.best_params_
        print(f"    {tag:<12} ne={p['n_estimators']}, d={p['max_depth']}")

    for tag,kw in [("SVM_Base",{}),("SVM_CS",{"class_weight":cw})]:
        gs=GridSearchCV(SVC(probability=True,random_state=SEED,**kw),
                        {"C":[0.1,1,10],"kernel":["rbf","linear"]},
                        cv=icv,scoring="recall",n_jobs=-1)
        gs.fit(X,y); tuned[tag]=gs.best_estimator_
        p=gs.best_params_
        print(f"    {tag:<12} C={p['C']}, kernel={p['kernel']}")

    for tag in ["kNN_Base","kNN_CS"]:
        gs=GridSearchCV(KNeighborsClassifier(),
                        {"n_neighbors":[3,5,7,11,15],"weights":["uniform","distance"]},
                        cv=icv,scoring="recall",n_jobs=-1)
        gs.fit(X,y); tuned[tag]=gs.best_estimator_
        p=gs.best_params_
        print(f"    {tag:<12} k={p['n_neighbors']}, w={p['weights']}")

    rows=[]
    for name,m in tuned.items():
        p=m.get_params()
        if "LR" in name:
            r={"Model":name,"P1":f"C={p['C']}","P2":f"max_iter={p['max_iter']}","P3":"—"}
        elif "DT" in name:
            r={"Model":name,"P1":f"max_depth={p['max_depth']}","P2":f"min_leaf={p['min_samples_leaf']}","P3":"—"}
        elif "GBM" in name:
            r={"Model":name,"P1":f"ne={p['n_estimators']}","P2":f"lr={p['learning_rate']}","P3":f"d={p['max_depth']}"}
        elif "RF" in name:
            r={"Model":name,"P1":f"ne={p['n_estimators']}","P2":f"d={p['max_depth']}","P3":f"leaf={p.get('min_samples_leaf','—')}"}
        elif "SVM" in name:
            r={"Model":name,"P1":f"C={p['C']}","P2":f"kernel={p['kernel']}","P3":"—"}
        else:
            r={"Model":name,"P1":f"k={p['n_neighbors']}","P2":f"w={p['weights']}","P3":"—"}
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{DAT_DIR}/hyperparameters.csv",index=False)
    return tuned

# =============================================================================
# 3. 10-FOLD CV
# =============================================================================
def run_cv(X,y,tuned,n_splits=10):
    skf=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=SEED)
    results={n:{"recall":[],"precision":[],"f1":[],"accuracy":[],
                "total_cost":[],"auc":[],"train_recall":[]} for n in tuned}
    for tr,te in skf.split(X,y):
        X_tr,X_te=X[tr],X[te]; y_tr,y_te=y[tr],y[te]
        sw=np.where(y_tr==1,COST_FN,COST_FP)
        for name,model in tuned.items():
            m=type(model)(**model.get_params())
            if name=="GBM_CS": m.fit(X_tr,y_tr,sample_weight=sw)
            else: m.fit(X_tr,y_tr)
            thresh=TAU_STAR if "_CS" in name else 0.5
            prob=m.predict_proba(X_te)[:,1]
            pred=(prob>=thresh).astype(int)
            tr_prob=m.predict_proba(X_tr)[:,1]
            tr_pred=(tr_prob>=thresh).astype(int)
            fpr_,tpr_,_=roc_curve(y_te,prob)
            results[name]["train_recall"].append(recall_score(y_tr,tr_pred,zero_division=0))
            results[name]["recall"].append(recall_score(y_te,pred,zero_division=0))
            results[name]["precision"].append(precision_score(y_te,pred,zero_division=0))
            results[name]["f1"].append(f1_score(y_te,pred,zero_division=0))
            results[name]["accuracy"].append(accuracy_score(y_te,pred))
            results[name]["total_cost"].append(total_cost(y_te,pred))
            results[name]["auc"].append(auc(fpr_,tpr_))
    return results

# =============================================================================
# 4. SENSITIVITY ANALYSIS
# =============================================================================
def sensitivity_analysis(X,y,tuned):
    ratios=[2,5,10,15,20]
    res={r:{"LR_CS":{},"GBM_CS":{}} for r in ratios}
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    print("  Sweeping C_FN in",ratios,"...")
    for cfn in ratios:
        cfp=1; tau=cfp/(cfp+cfn); cw={0:1,1:cfn}
        for tr,te in skf.split(X,y):
            X_tr,X_te=X[tr],X[te]; y_tr,y_te=y[tr],y[te]
            sw=np.where(y_tr==1,cfn,cfp)
            lr=LogisticRegression(max_iter=2000,random_state=SEED,class_weight=cw,
                                  C=tuned["LR_CS"].get_params()["C"])
            lr.fit(X_tr,y_tr)
            prob=lr.predict_proba(X_te)[:,1]; pred=(prob>=tau).astype(int)
            for k,v in [("recall",recall_score(y_te,pred,zero_division=0)),
                        ("cost",total_cost(y_te,pred,cfn,cfp)),
                        ("precision",precision_score(y_te,pred,zero_division=0))]:
                res[cfn]["LR_CS"].setdefault(k,[]).append(v)
            gbm=GradientBoostingClassifier(
                n_estimators=tuned["GBM_CS"].get_params()["n_estimators"],
                learning_rate=tuned["GBM_CS"].get_params()["learning_rate"],
                max_depth=tuned["GBM_CS"].get_params()["max_depth"],random_state=SEED)
            gbm.fit(X_tr,y_tr,sample_weight=sw)
            prob=gbm.predict_proba(X_te)[:,1]; pred=(prob>=tau).astype(int)
            for k,v in [("recall",recall_score(y_te,pred,zero_division=0)),
                        ("cost",total_cost(y_te,pred,cfn,cfp)),
                        ("precision",precision_score(y_te,pred,zero_division=0))]:
                res[cfn]["GBM_CS"].setdefault(k,[]).append(v)
    rows=[]
    for cfn,ad in res.items():
        for alg,md in ad.items():
            rows.append({"C_FN":cfn,"Model":alg,
                         "Recall":round(np.mean(md["recall"]),4),
                         "Precision":round(np.mean(md["precision"]),4),
                         "Cost":round(np.mean(md["cost"]),2)})
    pd.DataFrame(rows).to_csv(f"{DAT_DIR}/sensitivity_analysis.csv",index=False)
    return res

# =============================================================================
# 5. SIGNIFICANCE
# =============================================================================
def significance_tests(results):
    pairs=[("LR_Base","LR_CS","Logistic Reg."),
           ("DT_Base","DT_CS","Decision Tree"),
           ("GBM_Base","GBM_CS","Gradient Boost"),
           ("RF_Base","RF_CS","Random Forest"),
           ("SVM_Base","SVM_CS","SVM"),
           ("kNN_Base","kNN_CS","kNN")]
    rows=[]
    print("\n"+"="*65)
    print("  PAIRED t-TEST RESULTS")
    print("="*65)
    for base,cs,label in pairs:
        for metric in ["recall","total_cost","f1"]:
            b=results[base][metric]; c=results[cs][metric]
            t,p=stats.ttest_rel(b,c)
            sig="***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else "ns"
            arrow=("↑" if np.mean(c)>np.mean(b) else "↓") if metric!="total_cost" \
                  else ("↓" if np.mean(c)<np.mean(b) else "↑")
            print(f"  {label:<18} | {metric:<12} | t={t:+.3f} p={p:.4f} {sig} {arrow}")
            rows.append({"model":label,"metric":metric,
                         "t_stat":round(t,4),"p_value":round(p,4),
                         "base_mean":round(np.mean(b),4),"cs_mean":round(np.mean(c),4),
                         "significant":p<0.05})
    df=pd.DataFrame(rows)
    df.to_csv(f"{DAT_DIR}/significance_tests.csv",index=False)
    return df

# =============================================================================
# 6. SUMMARY
# =============================================================================
def build_summary(results):
    rows=[]
    for name,vals in results.items():
        row={"Model":name}
        for metric,data in vals.items():
            row[f"{metric}_mean"]=round(np.mean(data),4)
            row[f"{metric}_std"]=round(np.std(data),4)
            row[f"{metric}_ci"]=round(1.96*np.std(data)/np.sqrt(len(data)),4)
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(f"{DAT_DIR}/results_summary.csv",index=False)
    return df

# =============================================================================
# 7. SYNTHETIC EXPERIMENT
# =============================================================================
def synthetic_experiment():
    X_syn,y_syn=make_classification(n_samples=2000,n_features=20,n_informative=10,
        n_redundant=5,weights=[0.80,0.20],flip_y=0.02,random_state=SEED,class_sep=0.8)
    cw_syn={0:1,1:4}; tau_syn=1/5
    models_syn={
        "LR_Base":LogisticRegression(max_iter=500,random_state=SEED),
        "LR_CS":LogisticRegression(max_iter=500,random_state=SEED,class_weight=cw_syn),
        "GBM_Base":GradientBoostingClassifier(n_estimators=100,random_state=SEED),
        "GBM_CS":GradientBoostingClassifier(n_estimators=100,random_state=SEED),
        "SVM_Base":SVC(probability=True,random_state=SEED),
        "SVM_CS":SVC(probability=True,random_state=SEED,class_weight=cw_syn),
    }
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    res={n:{"recall":[],"f1":[],"total_cost":[]} for n in models_syn}
    for tr,te in skf.split(X_syn,y_syn):
        X_tr,X_te=X_syn[tr],X_syn[te]; y_tr,y_te=y_syn[tr],y_syn[te]
        sw=np.where(y_tr==1,4.0,1.0)
        for name,model in models_syn.items():
            m=type(model)(**model.get_params())
            if name=="GBM_CS": m.fit(X_tr,y_tr,sample_weight=sw)
            else: m.fit(X_tr,y_tr)
            thresh=tau_syn if "_CS" in name else 0.5
            prob=m.predict_proba(X_te)[:,1]; pred=(prob>=thresh).astype(int)
            res[name]["recall"].append(recall_score(y_te,pred,zero_division=0))
            res[name]["f1"].append(f1_score(y_te,pred,zero_division=0))
            res[name]["total_cost"].append(total_cost(y_te,pred,cfn=4,cfp=1))
    for n,d in res.items():
        print(f"    {n:<14} recall={np.mean(d['recall']):.3f} f1={np.mean(d['f1']):.3f} cost={np.mean(d['total_cost']):.1f}")
    return res

# =============================================================================
# 8. ALL FIGURES
# =============================================================================
def make_all_figures(X,y,df,tuned,results,summary,sig_df,results_sens,results_syn):

    # FIG 1 - Dataset
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    fig.suptitle("Fig 1 — Dataset Overview: Breast Cancer Wisconsin Diagnostic",fontsize=13,fontweight="bold")
    cnt=[y.sum(),(1-y).sum()]
    bars=axes[0].bar(["Malignant","Benign"],cnt,color=[C_CS,C_BASE],width=0.5,edgecolor="white")
    axes[0].set_title("Class Distribution"); axes[0].set_ylabel("Count")
    for bar,c in zip(bars,cnt): axes[0].text(bar.get_x()+bar.get_width()/2,bar.get_height()+4,str(c),ha="center",fontweight="bold")
    corrs=df.iloc[:,:10].corrwith(df["label"]).abs().sort_values(ascending=False)
    corrs.plot(kind="barh",ax=axes[1],color=C_BASE,edgecolor="white")
    axes[1].set_title("Top Feature Correlations"); axes[1].set_xlabel("|r|")
    for cls,col,lbl in [(1,C_CS,"Malignant"),(0,C_BASE,"Benign")]:
        axes[2].hist(df[df["label"]==cls]["mean radius"],bins=30,alpha=0.65,color=col,label=lbl,edgecolor="white")
    axes[2].set_title("Distribution: Mean Radius"); axes[2].legend()
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig1_dataset_overview.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig1"); 

    # FIG 2 - Threshold
    X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.2,random_state=SEED,stratify=y)
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    fig.suptitle("Fig 2 — Cost-Aware Decision Threshold Analysis",fontsize=13,fontweight="bold")
    for ax,(tag,label) in zip(axes,[("LR_Base","Standard LR (τ=0.50)"),("LR_CS","Cost-Sensitive LR (τ*=0.091)")]):
        m=type(tuned[tag])(**tuned[tag].get_params()); m.fit(X_tr,y_tr)
        probs=m.predict_proba(X_te)[:,1]; T=np.linspace(0.01,0.99,200)
        rec=[recall_score(y_te,(probs>=t).astype(int),zero_division=0) for t in T]
        pre=[precision_score(y_te,(probs>=t).astype(int),zero_division=0) for t in T]
        f1s=[f1_score(y_te,(probs>=t).astype(int),zero_division=0) for t in T]
        costs=[total_cost(y_te,(probs>=t).astype(int)) for t in T]
        nc=np.array(costs)/max(costs)
        ax.plot(T,rec,color=C_SAGE,lw=2,label="Recall")
        ax.plot(T,pre,color=C_BASE,lw=2,ls="--",label="Precision")
        ax.plot(T,f1s,color="#9b59b6",lw=1.5,ls=":",label="F1")
        ax.plot(T,nc,color=C_CS,lw=2,ls="-.",label="Cost(norm)")
        ax.axvline(TAU_STAR,color=C_AMB,lw=2,label=f"τ*={TAU_STAR:.3f}")
        ax.axvline(0.5,color="gray",lw=1,ls=":",label="τ=0.50")
        ax.set_xlabel("Threshold"); ax.set_ylabel("Score/Cost"); ax.set_title(label); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig2_threshold_analysis.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig2")

    # FIG 3 - Metric comparison
    metrics=[("recall_mean","recall_ci","Recall",True),("precision_mean","precision_ci","Precision",True),
             ("f1_mean","f1_ci","F1",True),("total_cost_mean","total_cost_ci","Total Cost",False)]
    pairs=[("LR_Base","LR_CS","LR"),("DT_Base","DT_CS","DT"),("GBM_Base","GBM_CS","GBM"),
           ("RF_Base","RF_CS","RF"),("SVM_Base","SVM_CS","SVM"),("kNN_Base","kNN_CS","kNN")]
    fig,axes=plt.subplots(2,2,figsize=(15,10))
    fig.suptitle("Fig 3 — Baseline vs Cost-Sensitive (10-Fold CV)",fontsize=13,fontweight="bold")
    x=np.arange(len(pairs)); w=0.32
    for ax,(mc,cc,ylabel,hi) in zip(axes.flat,metrics):
        for i,(base,cs,lbl) in enumerate(pairs):
            br=summary[summary["Model"]==base].iloc[0]; cr=summary[summary["Model"]==cs].iloc[0]
            ax.bar(i-w/2,br[mc],w,yerr=br[cc],color=C_BASE,capsize=4,alpha=0.85,label="Baseline" if i==0 else "")
            ax.bar(i+w/2,cr[mc],w,yerr=cr[cc],color=C_CS,capsize=4,alpha=0.85,label="CS" if i==0 else "")
        ax.set_xticks(x); ax.set_xticklabels([p[2] for p in pairs])
        ax.set_title(f"{ylabel} ({'↑ Better' if hi else '↓ Better'})"); ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig3_metric_comparison.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig3")

    # FIG 4 - ROC
    X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.25,random_state=SEED,stratify=y)
    sw=np.where(y_tr==1,COST_FN,COST_FP)
    groups=[[("LR_Base","LR(B)","#aec6cf","-"),("LR_CS","LR(CS)","#1f77b4","-"),
              ("DT_Base","DT(B)","#ffb347","--"),("DT_CS","DT(CS)","#e67e22","--"),
              ("SVM_Base","SVM(B)","#d4b8e0","-."),("SVM_CS","SVM(CS)",C_CS,"-.")],
             [("GBM_Base","GBM(B)","#98d8c8","-"),("GBM_CS","GBM(CS)",C_SAGE,"-"),
              ("RF_Base","RF(B)","#f1948a","--"),("RF_CS","RF(CS)","#C0392B","--"),
              ("kNN_Base","kNN(B)","#e8d5b7","-."),("kNN_CS","kNN(CS)",C_AMB,"-.")]]
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    fig.suptitle("Fig 4 — ROC Curves: All 6 Algorithms",fontsize=13,fontweight="bold")
    for ax,group,title in zip(axes,groups,["Linear/Tree/SVM","Ensemble/kNN"]):
        for name,label,color,ls in group:
            m=type(tuned[name])(**tuned[name].get_params())
            if name=="GBM_CS": m.fit(X_tr,y_tr,sample_weight=sw)
            else: m.fit(X_tr,y_tr)
            prob=m.predict_proba(X_te)[:,1]; fpr,tpr,_=roc_curve(y_te,prob)
            ax.plot(fpr,tpr,color=color,ls=ls,lw=2.5 if "_CS" in name else 1.5,
                    label=f"{label} AUC={auc(fpr,tpr):.3f}")
        ax.plot([0,1],[0,1],"k--",lw=1,alpha=0.4); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.set_title(title); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig4_roc_curves.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig4")

    # FIG 5 - Confusion matrices
    selected=[("LR_Base","LR Base"),("LR_CS","LR CS"),("GBM_Base","GBM Base"),
              ("GBM_CS","GBM CS"),("SVM_Base","SVM Base"),("SVM_CS","SVM CS")]
    fig,axes=plt.subplots(2,3,figsize=(16,8))
    fig.suptitle("Fig 5 — Confusion Matrices (Test Set)",fontsize=13,fontweight="bold")
    for ax,(name,label) in zip(axes.flat,selected):
        m=type(tuned[name])(**tuned[name].get_params())
        if name=="GBM_CS": m.fit(X_tr,y_tr,sample_weight=sw)
        else: m.fit(X_tr,y_tr)
        pred=(m.predict_proba(X_te)[:,1]>=(TAU_STAR if "_CS" in name else 0.5)).astype(int)
        cm=confusion_matrix(y_te,pred); cost=total_cost(y_te,pred)
        sns.heatmap(cm,annot=True,fmt="d",cmap="RdPu",ax=ax,
                    xticklabels=["Pred Ben","Pred Mal"],yticklabels=["True Ben","True Mal"],
                    cbar=False,linewidths=0.5)
        ax.set_title(f"{label}  Cost={cost}",fontsize=10,fontweight="bold")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig5_confusion_matrices.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig5")

    # FIG 6 - Cost distribution
    pairs=[("LR_Base","LR_CS","LR"),("DT_Base","DT_CS","DT"),("GBM_Base","GBM_CS","GBM"),
           ("RF_Base","RF_CS","RF"),("SVM_Base","SVM_CS","SVM"),("kNN_Base","kNN_CS","kNN")]
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    fig.suptitle("Fig 6 — Cost Distribution Across CV Folds",fontsize=13,fontweight="bold")
    x=np.arange(len(pairs)); w=0.35
    b1=axes[0].boxplot([results[b]["total_cost"] for b,_,_ in pairs],positions=x-w/2,widths=0.3,
                       patch_artist=True,boxprops=dict(facecolor=C_BASE,alpha=0.7),
                       medianprops=dict(color="black",lw=2))
    b2=axes[0].boxplot([results[c]["total_cost"] for _,c,_ in pairs],positions=x+w/2,widths=0.3,
                       patch_artist=True,boxprops=dict(facecolor=C_CS,alpha=0.7),
                       medianprops=dict(color="black",lw=2))
    axes[0].set_xticks(x); axes[0].set_xticklabels([p[2] for p in pairs])
    axes[0].set_ylabel("Total Cost per Fold"); axes[0].set_title("Cost Distribution")
    axes[0].legend([b1["boxes"][0],b2["boxes"][0]],["Baseline","CS"])
    reds=[(np.mean(results[b]["total_cost"])-np.mean(results[c]["total_cost"]))/np.mean(results[b]["total_cost"])*100
          for b,c,_ in pairs]
    cols=[C_SAGE if r>0 else C_CS for r in reds]
    bars=axes[1].bar([p[2] for p in pairs],reds,color=cols,edgecolor="white",alpha=0.85)
    axes[1].axhline(0,color="black",lw=1); axes[1].set_ylabel("Cost Reduction (%)"); axes[1].set_title("Cost Reduction vs Baseline")
    for bar,r in zip(bars,reds): axes[1].text(bar.get_x()+bar.get_width()/2,bar.get_height()+(0.5 if r>=0 else -2),f"{r:.1f}%",ha="center",fontweight="bold",fontsize=10)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig6_cost_distribution.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig6")

    # FIG 7 - Significance
    fig,ax=plt.subplots(figsize=(12,5))
    fig.suptitle("Fig 7 — Statistical Significance: −log10(p) by Algorithm and Metric",fontsize=13,fontweight="bold")
    models_u=sig_df["model"].unique(); metrics_u=["recall","total_cost","f1"]
    x=np.arange(len(models_u)); w=0.25; colors={"recall":C_CS,"total_cost":C_SAGE,"f1":C_BASE}
    for i,metric in enumerate(metrics_u):
        sub=sig_df[sig_df["metric"]==metric]; vals=-np.log10(sub["p_value"].values+1e-10)
        ax.bar(x+(i-1)*w,vals,w,color=colors[metric],alpha=0.8,label=metric,edgecolor="white")
    ax.axhline(-np.log10(0.05),color="black",lw=1.5,ls="--",label="p=0.05")
    ax.set_xticks(x); ax.set_xticklabels(models_u,rotation=10,ha="right"); ax.set_ylabel("−log10(p)"); ax.legend()
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig7_significance.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig7")

    # FIG 8 - Recall vs Precision scatter
    fig,ax=plt.subplots(figsize=(9,7))
    ax.set_title("Fig 8 — Recall vs Precision (10-Fold CV, mean ± 95% CI)",fontsize=12,fontweight="bold")
    markers_map={"LR":"o","DT":"s","GBM":"D","RF":"^","SVM":"P","kNN":"X"}
    for name in results:
        alg=name.split("_")[0]; cs="_CS" in name
        rm=np.mean(results[name]["recall"]); pm=np.mean(results[name]["precision"])
        rci=1.96*np.std(results[name]["recall"])/np.sqrt(10); pci=1.96*np.std(results[name]["precision"])/np.sqrt(10)
        col=C_CS if cs else C_BASE
        ax.scatter(rm,pm,c=col,marker=markers_map[alg],s=130 if cs else 70,
                   alpha=1.0 if cs else 0.6,zorder=5,edgecolors="black",lw=1.2)
        ax.errorbar(rm,pm,xerr=rci,yerr=pci,color=col,alpha=0.5,lw=1.2,capsize=3)
        ax.annotate(name,(rm,pm),textcoords="offset points",xytext=(6,4),fontsize=8,color=col,
                    fontweight="bold" if cs else "normal")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0.6,1.04); ax.set_ylim(0.55,1.04)
    ax.legend(handles=[mpatches.Patch(color=C_BASE,label="Baseline"),mpatches.Patch(color=C_CS,label="CS")])
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig8_recall_precision_tradeoff.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig8")

    # FIG 9 - Synthetic
    base_names=[n for n in results_syn if "_Base" in n]; cs_names=[n for n in results_syn if "_CS" in n]
    xlabels=[n.replace("_Base","") for n in base_names]
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    fig.suptitle("Fig 9 — Synthetic Dataset (80:20, 5-Fold CV)",fontsize=13,fontweight="bold")
    for ax,metric,title in zip(axes,["recall","f1","total_cost"],["Recall","F1","Total Cost"]):
        mb=[np.mean(results_syn[n][metric]) for n in base_names]
        mc=[np.mean(results_syn[n][metric]) for n in cs_names]
        cib=[1.96*np.std(results_syn[n][metric])/np.sqrt(5) for n in base_names]
        cic=[1.96*np.std(results_syn[n][metric])/np.sqrt(5) for n in cs_names]
        x=np.arange(len(xlabels)); w=0.32
        ax.bar(x-w/2,mb,w,yerr=cib,color=C_BASE,capsize=4,alpha=0.85,label="Baseline")
        ax.bar(x+w/2,mc,w,yerr=cic,color=C_CS,capsize=4,alpha=0.85,label="CS")
        ax.set_xticks(x); ax.set_xticklabels(xlabels); ax.set_title(title); ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig9_synthetic_experiment.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig9")

    # FIG 10 - Sensitivity analysis
    ratios=sorted(results_sens.keys())
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    fig.suptitle("Fig 10 — Sensitivity Analysis: Effect of C_FN/C_FP Ratio",fontsize=13,fontweight="bold")
    for ax,metric,ylabel in zip(axes,["recall","precision","cost"],["Recall","Precision","Total Cost"]):
        for m,col in [("LR_CS",C_BASE),("GBM_CS",C_CS)]:
            vals=[np.mean(results_sens[r][m][metric]) for r in ratios]
            cis=[1.96*np.std(results_sens[r][m][metric])/np.sqrt(5) for r in ratios]
            ax.plot(ratios,vals,marker="o",color=col,lw=2,label=m)
            ax.fill_between(ratios,[v-e for v,e in zip(vals,cis)],[v+e for v,e in zip(vals,cis)],color=col,alpha=0.15)
        ax.axvline(10,color=C_AMB,lw=1.5,ls="--",label="Study value (10)")
        ax.set_xlabel("C_FN (with C_FP=1)"); ax.set_ylabel(ylabel); ax.set_title(ylabel); ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig10_sensitivity_analysis.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig10")

    # FIG 11 - Learning curves
    selected_lc=[("LR_Base","LR Baseline"),("LR_CS","LR Cost-Sens"),
                 ("GBM_Base","GBM Baseline"),("GBM_CS","GBM Cost-Sens")]
    fig,axes=plt.subplots(2,2,figsize=(14,10))
    fig.suptitle("Fig 11 — Learning Curves: Train vs CV Recall (Overfitting Check)",fontsize=13,fontweight="bold")
    skf5=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    for ax,(name,label) in zip(axes.flat,selected_lc):
        m=tuned[name]
        ts,tr_sc,cv_sc=learning_curve(m,X,y,train_sizes=np.linspace(0.2,1.0,7),
                                       cv=skf5,scoring="recall",n_jobs=-1)
        trm=tr_sc.mean(1); trs=tr_sc.std(1); cvm=cv_sc.mean(1); cvs=cv_sc.std(1)
        ax.plot(ts,trm,color=C_BASE,lw=2,marker="o",label="Train recall")
        ax.fill_between(ts,trm-trs,trm+trs,color=C_BASE,alpha=0.15)
        ax.plot(ts,cvm,color=C_CS,lw=2,marker="s",ls="--",label="CV recall")
        ax.fill_between(ts,cvm-cvs,cvm+cvs,color=C_CS,alpha=0.15)
        ax.set_xlabel("Training Set Size"); ax.set_ylabel("Recall")
        ax.set_title(label); ax.set_ylim(0.7,1.05); ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig11_learning_curves.png",dpi=150,bbox_inches="tight"); plt.close()
    print("  ✓ fig11")

# =============================================================================
# MAIN
# =============================================================================
def main():
    print("\n"+"="*65)
    print("  COST-SENSITIVE LEARNING — COMPLETE STUDY")
    print("="*65)

    X,y,feat_names,df = load_data()
    cw = {0:1, 1:COST_FN}

    print("\n[1] Hyperparameter Tuning")
    tuned = tune_models(X, y, cw)

    print("\n[2] 10-Fold Stratified CV")
    results = run_cv(X, y, tuned, n_splits=10)
    summary = build_summary(results)

    print("\n[3] Statistical Significance Tests")
    sig_df = significance_tests(results)

    print("\n[4] Sensitivity Analysis")
    results_sens = sensitivity_analysis(X, y, tuned)

    print("\n[5] Synthetic Experiment")
    results_syn = synthetic_experiment()

    print("\n[6] Generating 11 figures ...")
    make_all_figures(X,y,df,tuned,results,summary,sig_df,results_sens,results_syn)

    # Overfitting summary
    print("\n  OVERFITTING CHECK")
    for name in results:
        tr=np.mean(results[name]["train_recall"]); cv=np.mean(results[name]["recall"])
        flag="⚠ overfit" if tr-cv>0.05 else "✓ ok"
        print(f"    {name:<12} train={tr:.3f} CV={cv:.3f} gap={tr-cv:.3f} {flag}")

    print(f"\n  ✓ All figures → {FIG_DIR}")
    print(f"  ✓ All CSVs   → {DAT_DIR}")
    print("="*65)
    return results, summary, sig_df, results_sens, results_syn

if __name__=="__main__":
    results,summary,sig_df,results_sens,results_syn=main()
