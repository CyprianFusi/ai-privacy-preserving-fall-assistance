"""Local, constrained dialogue and SIMULATED escalation; no clinical or emergency service."""
from dataclasses import dataclass
import math
import json
import urllib.request
PROMPTS={
 "de":{"standard":"Ich habe eine Bewegung bemerkt. Brauchen Sie Hilfe?","simple":"Brauchen Sie Hilfe? Ja oder nein?"},
 "en":{"standard":"I detected a movement. Do you need help?","simple":"Do you need help? Yes or no?"}}
# Exact, curated responses. All other replies remain ambiguous, never interpreted as safe.
INTENTS={"help":{"help","yes","ja","hilfe","ja bitte","i need help","ich brauche hilfe"},
         "okay":{"no","nein","okay","i am okay","mir geht es gut","nein danke"},
         "uncertain":{"not sure","unsure","weiß nicht","weiss nicht","uncertain"}}
def intent(text):
    if text is None or not text.strip(): return "silence"
    s=text.lower().strip().rstrip(".!?").strip()
    for k,words in INTENTS.items():
        if s in words:return k
    return "uncertain"

def prompt(language="de",simple=False,state="initial"):
    if state=="clarify":
        return {"de":"Soll jemand zu Ihnen kommen? Ja oder nein?","en":"Should someone come to you? Yes or no?"}[language]
    return PROMPTS[language]["simple" if simple else "standard"]

@dataclass(frozen=True)
class Decision:
    action:str
    reason:str

def decide(p,response,available,threshold=.5):
    """No actual call/notification. No inference of medical safety from a denial.
    This event-review policy is not continuous monitoring.
    """
    if response=="help": return Decision("SIMULATED_ALERT","explicit help request")
    if response=="silence": return Decision("SIMULATED_ALERT","no response in simulated event")
    if available==0 or not math.isfinite(p):return Decision("HUMAN_REVIEW","no usable sensing")
    if p>=threshold:return Decision("SIMULATED_ALERT","sensor evidence; denial cannot cancel")
    if response!="okay":return Decision("HUMAN_REVIEW","ambiguous response")
    return Decision("HUMAN_REVIEW","low sensor score and reply; no medical clearance")

def local_ollama_prompt(language="de",simple=False,model="qwen2.5:0.5b"):
    """Optional explicit local call; output must exactly match one allowed question.
    Never transmits sensor scores or user responses. Falls back safely.
    """
    fallback=prompt(language,simple)
    allowed=[fallback]
    if not simple:
        allowed.append({"de":"Benötigen Sie Unterstützung?","en":"Do you need assistance?"}[language])
    body=json.dumps({"model":model,"prompt":"Select one of these approved questions, returning it verbatim with no additions: "+json.dumps(allowed,ensure_ascii=False),"stream":False,"options":{"temperature":0}}).encode()
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs): return None
    try:
        req=urllib.request.Request("http://127.0.0.1:11434/api/generate",data=body,headers={"Content-Type":"application/json"})
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
        with opener.open(req,timeout=4) as r:
            answer=json.loads(r.read(16384))["response"].strip()
        return answer if answer in allowed else fallback
    except (OSError,ValueError,KeyError,TypeError,AttributeError):return fallback
