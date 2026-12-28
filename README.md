<div align="center">
  <img src="https://raw.githubusercontent.com/CyprianFusi/genai-business-advisor/main/assets/binati_logo.png" alt="BINATI AI Logo" width="75"/>

  # AI-Powered Privacy-Preserving Multisensor Fall Detection and Edge Dialogue Assistance

  _By **Cyprian Fusi @ BINATI AInalytics**_
</div>

**v1.0.0 — independent research demonstrator aligned with Hochschule Hannover cAIre-lab (PM 1133-2026)**

A reproducible CPU-oriented prototype exploring event-window fall classification, multimodal evidence fusion and locally constrained dialogue. It is not affiliated with Hochschule Hannover and is **not a medical device, clinical decision support product, continuous monitor or emergency response system**. No real people, real emergency contacts, microphones, cameras or radar hardware are involved. Do not use the software to assess the safety of a person or to delay real-world assistance.

# Screenshots
<details>
<summary>Click to view application screenshots</summary>

<p align="center">
  <img src="assets/ui_1.png" alt="Event explorer with sensor selection and fall score" width="100%"/>
  <br/><sub><b>1. Event explorer.</b> Choose the sensor condition, event type, example and available sensors. This synthetic fast fall scores 99.5%, shown beside its ground truth and hypothetical care need.</sub>
</p>

<p align="center">
  <img src="assets/ui_2.png" alt="Simulated accelerometer and gyroscope traces" width="100%"/>
  <br/><sub><b>2. Simulated IMU signal.</b> Three-axis accelerometer and gyroscope traces for the same 4-second window.</sub>
</p>

<p align="center">
  <img src="assets/ui_3.png" alt="Synthetic acoustic envelope with a single sharp peak" width="100%"/>
  <br/><sub><b>3. Synthetic acoustic envelope.</b> A non-verbal loudness envelope with a short impact-like peak at about 1.4 s. No speech is represented.</sub>
</p>

<p align="center">
  <img src="assets/ui_4.png" alt="Simulated radar height and radial velocity" width="100%"/>
  <br/><sub><b>4. Simulated radar signal.</b> Height drops while radial velocity dips negative during the fall.</sub>
</p>

<p align="center">
  <img src="assets/ui_5.png" alt="Dialogue simulation with a German question and reply" width="100%"/>
  <br/><sub><b>5. Dialogue simulation.</b> An approved German question ("I noticed a movement. Do you need help?") and a typed reply, with an optional localhost-only Ollama wording selector.</sub>
</p>

<p align="center">
  <img src="assets/ui_6.png" alt="Simulated alert decision after an explicit help request" width="100%"/>
  <br/><sub><b>6. Policy decision.</b> An explicit request for help produces a simulated alert. Nothing is sent or called.</sub>
</p>

<p align="center">
  <img src="assets/ui_7.png" alt="Table of detection metrics by model" width="100%"/>
  <br/><sub><b>7. Detection metrics.</b> Models and missing-sensor variants on held-out synthetic data. The near-perfect scores reflect the simulator and do not indicate real-world performance.</sub>
</p>

<p align="center">
  <img src="assets/ui_8.png" alt="Tables of dialogue policy metrics and calibration" width="100%"/>
  <br/><sub><b>8. Dialogue policy and calibration.</b> Adding dialogue raises emergency alert recall but also the non-emergency alert rate. Calibration helps on held-out data, but not consistently under shift.</sub>
</p>

<p align="center">
  <img src="assets/ui_9.png" alt="JSON run summary with data splits, latency and environment" width="100%"/>
  <br/><sub><b>9. Run summary.</b> Data split sizes, thresholds, inference latency and software versions of the shipped Linux benchmark run.</sub>
</p>

</details>

## Features

- Synthetic accelerometer/gyroscope waveforms, non-verbal synthetic acoustic envelopes and simulated radar height/velocity signals; realistic *motivations*, not validated physical sensor models.
- Everyday activities, slow/fast falls, stumbles and dropped objects, with independent hypothetical care-need labels.
- Peak rule, single-modality random forests, early fusion, two-hidden-layer temporal MLP on binned features and learned late fusion.
- Validation-only sigmoid probability calibration; explicit sensor availability, missing-modality models and abstention.
- Held-out synthetic subject groups, shifted/noise stress set, cluster-bootstrap F1 intervals and latency measurements.
- Offline German/English constrained dialogue, simplified questions, ambiguity handling, simulated timeout and escalation. Optional localhost-only Ollama wording selector and opt-in file-based local Vosk ASR/pyttsx3 TTS adapters (not required nor validated with live models).
- Streamlit event explorer, dialogue simulation and scientific results. No default network calls; no recording or user transcript storage, no automatic calls or messages.
- Optional SisFall original-format trial-level **IMU-only** baseline; manual dataset acquisition required; parser tested on synthetic fixture only.
- Reproducible automated tests and Windows/Linux CI configuration.

## Architecture

```mermaid
flowchart TD
 A[Synthetic IMU windows] --> F[Feature extraction]
 B[Synthetic acoustic envelope] --> F
 C[Simulated radar height and velocity] --> F
 F --> E[Single models and early fusion / temporal MLP]
 E --> L[Late fusion by available modalities]
 L --> P[Calibrated fall score or abstain]
 Q[Fixed local dialogue / optional approved wording] --> I[Constrained intent mapping]
 I --> D[Conservative event-review policy]
 P --> D
 D --> R[Simulated alert or unresolved human review]
 R --> U[Streamlit demonstration]
```

Detection predicts the synthetic fall label, not injury or medical urgency. The separate dialogue experiment uses hypothetical care-need labels. A low score plus reassuring response is **not** clearance; every non-alert case remains unresolved human review. No real timeouts or calls are implemented. The UI explicitly simulates timeout.

## Install and run (Windows laptop)

Python 3.11 64-bit recommended; default experiments verified on Linux Python 3.12 CPU. No GPU, CUDA, keys or model downloads required. From the extracted repository folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m fallassist.benchmark
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Browse to the local address printed by Streamlit. Keep the app local; no remote sharing/authentication is implemented. For faster checks: `python -m fallassist.benchmark --quick --out results/quick`. Full results shipped in results/. Dashboard trains a smaller model on startup (cached), not the full benchmark model. Experiment reruns write results, so use --out for fresh runs. Hardware/versions affect timings and possibly numerical outcomes.

## Optional voice and local LLM integration

The default route is deterministic, text-based and offline. With an independently installed and locally provisioned Ollama instance, explicitly click **Optional local Ollama question** in the dashboard. Only a list of approved question variants is sent to 127.0.0.1:11434, with no sensor values or transcripts; redirects and proxy use are disabled. Exact approved output only, otherwise fallback. Default model tag qwen2.5:0.5b; local runtime/model not bundled or run in verification.

For optional file-based speech adapters: install requirements-voice.txt, obtain a compatible local Vosk language model independently, and use a short 16 kHz mono PCM WAV that you are authorised to process. Example:

```python
from fallassist.speech import transcribe_wav, speak
from fallassist.dialogue import prompt, intent
text = transcribe_wav("local_test.wav", "models/vosk-model")
print(intent(text))
speak(prompt("de", simple=True))
```

The example is opt-in; it requires local system speech voices configured for offline operation. Voice files and models are not shipped. Do not process personal speech without appropriate approval and consent. The speech adapter is separate from the acoustic event detector: real speech is not made anonymous by an RMS envelope, and real-world intelligibility suppression has not been established.

## Optional public dataset

See [dataset notes](docs/datasets.md) for SisFall citation and acquisition instructions. No raw public corpus is redistributed or downloaded by default. Evaluate real recorded IMU trials separately with `python -m fallassist.sisfall path/to/extracted/SisFall`. This is a distinct whole-trial classification baseline, not a validated cross-domain fall detector.

## Results

![Synthetic F1 comparison](results/f1_comparison.png)

Full scientific results: [report](docs/scientific_report.md), [metrics](results/detection_metrics.csv), [policy](results/dialogue_policy_metrics.csv), [calibration](results/calibration.csv), [per-event output](results/event_predictions.csv), [environment and latency](results/summary.json). All events in the shipped evaluation are synthetic; IDs refer to simulated subject groups not individuals.

## Limitations and future research

See [limitations and study protocol](docs/ethics_and_privacy.md). Simulated data cannot establish real-world sensitivity, privacy, robustness, clinical effectiveness, accessibility or real rates per person-day. No live radar/IMU/microphone, actual care study, deployment to a physical Edge device, ASR model, local LLM model or emergency API was tested. Human review is a simulated label, not a staffed response. Do not use this code in a safety-critical or clinical setting.

## Repository structure

- fallassist/sim.py: deterministic simulated events and acoustic aggregation
- fallassist/model.py: models, feature extraction, calibration, fusion
- fallassist/dialogue.py: approved prompts, conservative simulation policy
- fallassist/speech.py: optional local voice adapters
- fallassist/benchmark.py: evaluation and plots
- fallassist/sisfall.py: optional real-trial input baseline
- app.py: local Streamlit interface
- tests/: automated checks including dashboard
- docs/: methodology, dataset notes, study and privacy protocol
- results/: verified synthetic experimental outputs
