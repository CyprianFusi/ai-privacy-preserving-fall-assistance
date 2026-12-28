"""Run deterministic synthetic experiments, no network or actual emergency calls."""
import os
# Restrict threads before imports to keep the default workload laptop-friendly.
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import argparse,json,time,platform,sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (confusion_matrix,f1_score,roc_auc_score,average_precision_score,brier_score_loss)
from .sim import generate,MODS
from .model import Fusion
from .dialogue import decide

def split(quick=False):
    # Subject IDs and RNG streams are disjoint across all partitions.
    return (generate(10,12 if quick else 45,12 if quick else 24,prefix="TR"),
            generate(20,8 if quick else 18,12 if quick else 24,prefix="CA"),
            generate(30,10 if quick else 20,12 if quick else 24,prefix="TE"),
            generate(40,10 if quick else 20,12 if quick else 24,True,"SH"))

def ece(y,p,bins=10):
    y=np.asarray(y);p=np.asarray(p)
    idx=np.minimum((p*bins).astype(int),bins-1)
    return float(sum(np.mean(idx==b)*abs(y[idx==b].mean()-p[idx==b].mean()) for b in range(bins) if (idx==b).any()))

def metrics(y,p,threshold=.5):
    y=np.asarray(y);p=np.asarray(p);hat=p>=threshold
    tn,fp,fn,tp=confusion_matrix(y,hat,labels=[0,1]).ravel()
    return dict(n=len(y),positives=int(y.sum()),tp=int(tp),fp=int(fp),tn=int(tn),fn=int(fn),
                sensitivity=float(tp/max(tp+fn,1)),specificity=float(tn/max(tn+fp,1)),
                false_positive_rate=float(fp/max(fp+tn,1)),f1=float(f1_score(y,hat,zero_division=0)),
                auroc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)),
                brier=float(brier_score_loss(y,p)),ece=ece(y,p))

def cluster_ci(events,p,seed=91):
    rng=np.random.default_rng(seed)
    y=np.array([e.fall for e in events]);groups=np.array([e.subject for e in events]);keys=np.unique(groups)
    ix=[np.where(groups==k)[0] for k in keys]
    vals=[]
    for _ in range(300):
        k=np.concatenate([ix[i] for i in rng.integers(0,len(keys),len(keys))])
        vals.append(f1_score(y[k],p[k]>=.5,zero_division=0))
    return [float(x) for x in np.quantile(vals,[.025,.975])]

def run(out,quick=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tr,ca,te,sh=split(quick)
    groups=[{e.subject for e in es} for es in (tr,ca,te,sh)]
    assert all(not a&b for i,a in enumerate(groups) for b in groups[i+1:])
    tick=time.perf_counter()
    f=Fusion().fit(tr,ca)
    train_seconds=time.perf_counter()-tick
    raw=lambda es:np.array([np.max(np.linalg.norm(e.sensors["imu"][:,:3],axis=1)) for e in es])
    ca_y=np.array([e.fall for e in ca])
    # Tune rule threshold on calibration only, not test.
    thresholds=np.quantile(raw(ca),np.linspace(.1,.9,41))
    peak_threshold=float(max(thresholds,key=lambda t:f1_score(ca_y,raw(ca)>=t,zero_division=0)))
    rows=[];cases=[];policy=[];calrows=[]
    for scenario,es in [("held_out",te),("shifted",sh)]:
        y=np.array([e.fall for e in es])
        ps={"peak_rule":(raw(es)>=peak_threshold).astype(float)}
        for m in MODS:ps[m+"_rf"]=f.singles[m].predict(es)
        ps.update(early_rf=f.early.predict(es),temporal_mlp=f.temporal.predict(es),
                  late_all=f.predict(es),late_no_audio=f.predict(es,("imu","radar")),
                  late_no_imu=f.predict(es,("audio","radar")),late_no_radar=f.predict(es,("imu","audio")))
        for name,p in ps.items():
            row=metrics(y,p);ci=cluster_ci(es,p)
            rows.append(dict(scenario=scenario,model=name,**row,f1_ci_low=ci[0],f1_ci_high=ci[1]))
        for name,model in [("early_rf",f.early),("temporal_mlp",f.temporal)]:
            for mode in (False,True):
                p=model.predict(es,mode)
                calrows.append(dict(scenario=scenario,model=name,calibrated=mode,brier=brier_score_loss(y,p),ece=ece(y,p)))
        p=ps["late_all"];e_y=np.array([e.emergency for e in es])
        alerts=np.array([decide(float(v),e.response,3).action=="SIMULATED_ALERT" for e,v in zip(es,p)])
        for name,alert in [("sensor_only",p>=.5),("sensor_plus_dialogue",alerts)]:
            tn,fp,fn,tp=confusion_matrix(e_y,alert,labels=[0,1]).ravel()
            policy.append(dict(scenario=scenario,policy=name,n=len(es),emergency_count=int(e_y.sum()),
                               alerts=int(alert.sum()),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),
                               emergency_alert_recall=float(tp/max(tp+fn,1)),nonemergency_alert_rate=float(fp/max(fp+tn,1)),
                               unresolved_review=int((~alert).sum())))
        for i,e in enumerate(es):
            cases.append(dict(scenario=scenario,subject=e.subject,activity=e.activity,fall=e.fall,emergency=e.emergency,
                              response=e.response,**{m:float(v[i]) for m,v in ps.items()},
                              action=decide(float(p[i]),e.response,3).action))
    df=pd.DataFrame(rows);df.to_csv(out/"detection_metrics.csv",index=False)
    pd.DataFrame(policy).to_csv(out/"dialogue_policy_metrics.csv",index=False)
    pd.DataFrame(cases).to_csv(out/"event_predictions.csv",index=False)
    pd.DataFrame(calrows).to_csv(out/"calibration.csv",index=False)
    latency=[]
    for e in te[:min(60,len(te))]:
        t=time.perf_counter();f.predict([e]); latency.append((time.perf_counter()-t)*1000)
    summary={"synthetic_only":True,"train_events":len(tr),"calibration_events":len(ca),"held_out_events":len(te),
             "shifted_events":len(sh),"subjects":[len(x) for x in groups],"seed_streams":[10,20,30,40],
             "peak_rule_threshold":peak_threshold,"decision_threshold":.5,"training_seconds":train_seconds,
             "inference_median_ms":float(np.median(latency)),"inference_p95_ms":float(np.quantile(latency,.95)),
             "python":sys.version,"platform":platform.platform(),"sklearn":sklearn.__version__,"numpy":np.__version__,
             "note":"Window-level synthetic event results, no clinical interpretation, no continuous-hours rate."}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot=df.pivot(index="model",columns="scenario",values="f1")
    ax=plot.plot.barh(figsize=(9,6),color=["#19778e","#dc8c35"],xlim=(0,1),title="Synthetic event-level F1 by condition")
    ax.set_xlabel("F1 at fixed 0.5 score threshold");ax.set_ylabel("")
    fig=ax.get_figure();fig.tight_layout();fig.savefig(out/"f1_comparison.png",dpi=150);plt.close(fig)
    print(df[["scenario","model","f1","sensitivity","false_positive_rate"]].round(3).to_string(index=False))
    print(pd.DataFrame(policy).round(3).to_string(index=False))
    print(json.dumps(summary,indent=2))
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="results");p.add_argument("--quick",action="store_true")
    args=p.parse_args();run(args.out,args.quick)
