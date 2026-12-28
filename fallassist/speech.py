"""Opt-in offline file-based ASR/TTS. No microphone recorder or audio persistence."""
import json,wave
def transcribe_wav(path, model_dir):
    from vosk import Model,KaldiRecognizer
    with wave.open(str(path),"rb") as w:
        if (w.getnchannels(),w.getsampwidth(),w.getframerate())!=(1,2,16000) or w.getnframes()>16000*15:
            raise ValueError("Use a <=15s mono 16-bit 16kHz WAV")
        r=KaldiRecognizer(Model(str(model_dir)),16000)
        parts=[]
        while chunk:=w.readframes(4000):
            if r.AcceptWaveform(chunk):parts.append(json.loads(r.Result()).get("text",""))
        parts.append(json.loads(r.FinalResult()).get("text",""))
    return " ".join(parts).strip()
def speak(question):
    import pyttsx3
    engine=pyttsx3.init()
    engine.say(question)
    engine.runAndWait()
