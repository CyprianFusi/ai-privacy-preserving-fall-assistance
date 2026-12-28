"""Optional manually obtained SisFall trial-level baseline. No download or cross-modal claims.
Expected original Fxx/ Dxx _ subject _ trial TXT format, nine numeric columns.
Uses scale-invariant raw-count summaries, not units or synthetic model transfer.
"""
import argparse,re
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from .benchmark import metrics
import json

def read_trial(path):
    name=re.fullmatch(r"([DF]\d+)_([A-Za-z]+\d+)_(\d+)\.txt",Path(path).name,re.I)
    if not name:raise ValueError("Unrecognised trial filename")
    raw=Path(path).read_text().replace(";","")
    x=np.array([[float(v) for v in line.strip().split(",") if v.strip()] for line in raw.splitlines() if line.strip()])
    if x.ndim!=2 or x.shape[1]!=9 or len(x)<200 or not np.isfinite(x).all():raise ValueError("Invalid trial")
    # Whole-trial features of accelerometer and gyro, no timing labels.
    x=x[:,[0,1,2,6,7,8]]
    d=np.diff(x,axis=0)
    f=np.r_[x.mean(0),x.std(0),np.quantile(x,.02,axis=0),np.quantile(x,.98,axis=0),np.max(abs(d),axis=0)]
    return f,int(name[1].upper().startswith("F")),name[2].upper()

def run(root):
    trials=[read_trial(p) for p in sorted(Path(root).rglob("*.txt")) if re.fullmatch(r"[DF]\d+_[A-Za-z]+\d+_\d+\.txt",p.name,re.I)]
    if len(trials)<20:raise ValueError("Supply the original extracted dataset")
    x,y,g=map(np.array,zip(*trials));y=y.astype(int)
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(x,y,g))
    assert not set(g[train])&set(g[test])
    if len(np.unique(y[train]))<2 or len(np.unique(y[test]))<2:raise ValueError("Both partitions must contain both classes")
    model=RandomForestClassifier(n_estimators=100,min_samples_leaf=3,random_state=42,n_jobs=1).fit(x[train],y[train])
    result={"scope":"whole trial; not continuous detection","train_subjects":len(set(g[train])),"test_subjects":len(set(g[test])),**metrics(y[test],model.predict_proba(x[test])[:,1])}
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory");run(p.parse_args().directory)
