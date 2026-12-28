"""CPU baselines, temporal MLP and validation-only probability calibration."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .sim import MODS,N

def feature(x,temporal=False):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or len(x)!=N or not np.isfinite(x).all():
        raise ValueError("Invalid sensor window")
    if temporal:
        bins=x.reshape(10,20,-1)
        return np.r_[bins.mean(1).ravel(),bins.std(1).ravel(),bins.max(1).ravel()]
    d=np.diff(x,axis=0)
    return np.r_[x.mean(0),x.std(0),np.min(x,0),np.max(x,0),np.quantile(x,.9,axis=0),np.mean(abs(d),0),x[-25:].mean(0)-x[:25].mean(0)]
def vector(e,mods,temporal=False):
    return np.concatenate([feature(e.sensors[m],temporal) for m in mods])
def raw_predict(model,x):
    return model.predict_proba(x)[:,1]
def logit(p):
    p=np.clip(p,1e-5,1-1e-5)
    return np.log(p/(1-p)).reshape(-1,1)

class Calibrated:
    def __init__(self, kind, mods):
        self.kind=kind
        self.mods=tuple(mods)
        self.temporal=kind=="temporal"
        self.model=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),max_iter=180,random_state=42,early_stopping=True)) if self.temporal else RandomForestClassifier(n_estimators=90,min_samples_leaf=5,max_depth=9,random_state=42,n_jobs=1)
        self.cal=LogisticRegression(C=1.)
    def matrix(self,events):
        return np.stack([vector(e,self.mods,self.temporal) for e in events])
    def fit(self,train,calibration):
        assert not ({e.subject for e in train}&{e.subject for e in calibration})
        self.model.fit(self.matrix(train),[e.fall for e in train])
        self.cal.fit(logit(raw_predict(self.model,self.matrix(calibration))),[e.fall for e in calibration])
        return self
    def predict(self,events,calibrated=True):
        p=raw_predict(self.model,self.matrix(events))
        return self.cal.predict_proba(logit(p))[:,1] if calibrated else p

class Fusion:
    def fit(self,train,calibration):
        self.singles={m:Calibrated("rf",[m]).fit(train,calibration) for m in MODS}
        self.early=Calibrated("rf",MODS).fit(train,calibration)
        self.temporal=Calibrated("temporal",MODS).fit(train,calibration)
        self.late={}
        for bits in range(1,8):
            mods=tuple(m for i,m in enumerate(MODS) if bits&(1<<i))
            # fit late fusion on raw single-model outputs only, separate subjects
            x=np.column_stack([logit(self.singles[m].predict(calibration,False))[:,0] for m in mods])
            self.late[mods]=LogisticRegression(C=1.).fit(x,[e.fall for e in calibration])
        return self
    def predict(self,events,available=MODS):
        mods=tuple(m for m in MODS if m in available)
        if not mods: return np.full(len(events),np.nan)
        x=np.column_stack([logit(self.singles[m].predict(events,False))[:,0] for m in mods])
        return self.late[mods].predict_proba(x)[:,1]
