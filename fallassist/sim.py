"""Synthetic event windows; no recordings of people or actual radar measurements."""
from dataclasses import dataclass
import numpy as np
FS=50
N=200
MODS=("imu","audio","radar")
ACTIVITIES=("walk","sit","lie_down","object_drop","stumble","fall_fast","fall_slow")
@dataclass
class Event:
    subject:str
    activity:str
    fall:int
    emergency:int
    sensors:dict
    response:str
    shifted:bool=False

def acoustic_envelope(wave, fs=1000):
    """Aggregate absolute RMS in 20ms blocks. Discard waveform immediately.
    Not an anonymity guarantee: even envelope timing can leak information.
    """
    a=np.asarray(wave,dtype=float)
    if a.ndim!=1 or not np.all(np.isfinite(a)) or fs!=1000 or len(a)!=4000:
        raise ValueError("Expected 4 seconds of synthetic 1 kHz mono samples")
    return np.sqrt(np.mean(a.reshape(N,20)**2,axis=1))[:,None]

def generate(seed=42, subjects=80, per_subject=22, shifted=False, prefix="S"):
    rng=np.random.default_rng(seed)
    t=np.arange(N)/FS
    ta=np.arange(4000)/1000
    events=[]
    for i in range(subjects):
        scale=rng.uniform(.72,1.30)
        gait=rng.uniform(.8,1.6)
        bias=rng.normal(0,.04,3)
        for j in range(per_subject):
            a=rng.choice(ACTIVITIES,p=[.19,.17,.13,.12,.12,.16,.11])
            y=int(a.startswith("fall"))
            # A care need is not synonymous with a fall.
            emergency=int(rng.random()<(.72 if y else .045))
            c=rng.uniform(1.15,2.55)
            soft=a=="fall_slow"
            amp={"walk":.38,"sit":.60,"lie_down":.46,"object_drop":.18,"stumble":1.35,"fall_fast":1.8,"fall_slow":.85}[a]*scale*rng.uniform(.60,1.45)
            if shifted: amp*=rng.uniform(.6,1.05)
            g=lambda x,mu,w:np.exp(-.5*((x-mu)/w)**2)
            pulse=amp*g(t,c,.11 if not soft else .31)
            tilt={"walk":.15,"sit":.58,"lie_down":1.35,"object_drop":.10,"stumble":.65,"fall_fast":1.35,"fall_slow":1.25}[a]*rng.uniform(.65,1.3)
            step=1/(1+np.exp(-(t-c)/(.12 if not soft else .35)))
            if a=="stumble": step*=np.exp(-np.maximum(t-c,0)/.5)
            angle=tilt*step+.10*np.sin(2*np.pi*gait*t)
            move=.15*np.sin(2*np.pi*gait*t)*(1-.75*step if a in ("fall_fast","fall_slow","lie_down","sit") else 1)
            noise=.075 if not shifted else .15
            acc=np.stack([np.sin(angle)+move+pulse*.55,np.cos(angle)+pulse,np.full(N,.15)+pulse*.25],axis=1)+rng.normal(0,noise,(N,3))+bias
            gyro=np.stack([np.gradient(angle)*FS,move*2,pulse*.6],axis=1)+rng.normal(0,noise*2,(N,3))
            drop={"walk":.04,"sit":.48,"lie_down":.85,"object_drop":.04,"stumble":.28,"fall_fast":.90,"fall_slow":.82}[a]*rng.uniform(.65,1.25)
            height=1.1-drop*step+rng.normal(0,.035 if not shifted else .10,N)
            vel=-drop*np.gradient(step)*FS+rng.normal(0,.13 if not shifted else .28,N)
            loud={"walk":.15,"sit":.24,"lie_down":.18,"object_drop":.84,"stumble":.50,"fall_fast":.73,"fall_slow":.25}[a]*rng.uniform(.4,1.6)
            envelope=.04+loud*g(ta,c+rng.normal(0,.08),rng.uniform(.035,.15))
            wave=rng.normal(0,1,len(ta))*envelope+rng.normal(0,.04 if not shifted else .12,len(ta))
            audio=acoustic_envelope(wave)
            del wave
            # Text response is hypothetical, deliberately imperfect.
            if emergency: response=rng.choice(["help","uncertain","silence","okay"],p=[.55,.19,.22,.04])
            else: response=rng.choice(["okay","uncertain","silence","help"],p=[.78,.12,.08,.02])
            events.append(Event(f"{prefix}{i:03d}",str(a),y,emergency,{"imu":np.c_[acc,gyro],"audio":audio,"radar":np.c_[height,vel]},str(response),shifted))
    return events
