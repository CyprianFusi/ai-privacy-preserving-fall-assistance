import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from fallassist.benchmark import split
from fallassist.model import Fusion
from fallassist.sim import MODS,FS
from fallassist.dialogue import prompt,intent,decide,local_ollama_prompt
st.set_page_config(page_title="Fall assistance research lab",layout="wide")
st.title("Multisensor fall detection & edge dialogue")
st.warning("Synthetic research simulation only — not a medical device, continuous monitor or emergency service. No real alert is sent.")
@st.cache_resource
def load():
    tr,ca,te,sh=split(True)
    return Fusion().fit(tr,ca),te,sh
f,te,sh=load()
tab1,tab2,tab3=st.tabs(["Event explorer","Dialogue simulation","Experiments"])
with tab1:
    scenario=st.radio("Sensor condition",["Held-out synthetic","Shifted synthetic"],horizontal=True)
    es=te if scenario.startswith("Held") else sh
    kind=st.selectbox("Event type",sorted({e.activity for e in es}))
    samples=[e for e in es if e.activity==kind]
    e=samples[st.slider("Example",0,len(samples)-1,0) if len(samples)>1 else 0]
    available=st.multiselect("Available sensors",MODS,default=list(MODS))
    p=float(f.predict([e],available)[0])
    cols=st.columns(3)
    cols[0].metric("Fall score",f"{p:.1%}" if np.isfinite(p) else "Abstain")
    cols[1].metric("Synthetic ground truth", "Fall" if e.fall else "Non-fall")
    cols[2].metric("Hypothetical care need","Yes" if e.emergency else "No")
    for m in available:
        names={"imu":["acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z"],"audio":["RMS envelope"],"radar":["height","radial velocity"]}[m]
        st.subheader(m.upper())
        st.line_chart(pd.DataFrame(e.sensors[m],columns=names,index=np.arange(len(e.sensors[m]))/FS))
    st.caption("The dashboard fits a quick synthetic model; published full benchmark results use larger disjoint groups.")
with tab2:
    lang=st.radio("Question language",["de","en"],horizontal=True)
    simple=st.checkbox("Short question")
    q=prompt(lang,simple)
    if st.button("Optional local Ollama question"):
        q=local_ollama_prompt(lang,simple)
    st.info(q)
    st.caption("Optional Ollama call sends only approved question options to localhost. No user or sensor content.")
    typed=st.text_input("Simulated reply",value="",max_chars=200)
    submit=st.button("Evaluate simulated reply")
    timeout=st.button("Simulate response timeout")
    if submit or timeout:
        response="silence" if timeout else intent(typed)
        d=decide(p,response,len(available))
        st.metric("Decision (simulation)",d.action)
        st.write(d.reason)
        if response=="uncertain":st.info(prompt(lang,simple,state="clarify"))
    st.caption("All non-alert outcomes remain human-review items. No medical clearance or automatic call.")
with tab3:
    base=Path(__file__).parent/"results"
    for file in ["detection_metrics.csv","dialogue_policy_metrics.csv","calibration.csv"]:
        if (base/file).exists():
            st.subheader(file.replace("_"," ").replace(".csv","").title())
            st.dataframe(pd.read_csv(base/file))
    if (base/"f1_comparison.png").exists():st.image(str(base/"f1_comparison.png"))
    if (base/"summary.json").exists():st.json((base/"summary.json").read_text())
