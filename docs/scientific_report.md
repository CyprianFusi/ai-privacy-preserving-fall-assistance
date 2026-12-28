# Scientific evaluation (v1.0)

## Research questions
1. Can late fusion outperform a simple threshold, calibrated unimodal baselines and early fusion in a synthetic controlled setting?
2. What happens with a missing sensor or synthetic distribution shift?
3. Does combining dialogue with sensor evidence improve alert recall on hypothetical care needs, and what is the trade-off?
4. How does validation-only calibration change Brier score and expected calibration error?

## Protocol
1,080 training windows (45 synthetic subjects), 432 calibration windows (18), 480 held-out test (20), 480 shifted test (20). RNG streams and group identifiers are disjoint. Calibration subjects are used for Platt-style sigmoid mapping, peak-rule threshold selection and learned late fusion. No test fitting. MLP internal early stopping uses an event-level training-only validation fraction (not a group-aware split); separate calibration/test groups remain disjoint. Models learn event labels, not emergency labels. Fixed 0.5 score threshold for learned classifiers; rule threshold selected by calibration F1. Shift adds noise and changes impact amplitude, and uses independent synthetic subject draws. This is not an independent external benchmark. No continuous stream or actual onset localisation; four-second windows contain known candidate events.

Metrics include event-level sensitivity, specificity, false-positive rate among non-fall windows, F1, AUROC, average precision, Brier and 10-bin ECE. Cluster bootstrap resamples synthetic subjects 300 times for percentile F1 intervals. Rule AUROC/Brier are for binary scores not calibrated probabilities. All measurements include test-event class prevalence in CSV. Timing is cached model inference with feature extraction on one window, not acquisition, ASR or full clinical decision latency.

## Observed outcomes
| Model | Held-out F1 | Shifted F1 |
|---|---:|---:|
| Peak rule | 0.721 | 0.701 |
| IMU RF | 0.988 | 0.822 |
| Audio envelope RF | 0.209 | 0.000 |
| Simulated radar RF | 0.813 | 0.755 |
| Early RF | 0.996 | 0.830 |
| Temporal MLP | 0.983 | 0.585 |
| Late fusion all | 1.000 | 0.849 |
| Late fusion without audio | 0.992 | 0.839 |
| Late fusion without IMU | 0.930 | 0.801 |
| Late fusion without radar | 0.992 | 0.823 |

Late fusion achieved 100% sensitivity and specificity on 480 in-distribution simulated windows, but shifted recall 98.54% and non-fall FPR 13.41%. This is a deliberately synthetic test with strong class-conditional signal structure. The audio-only classifier failed to identify any shifted falls at threshold 0.5; do not hide this negative result. Even the late model is not operationally validated. No modality available returns NaN/abstain, rather than inventing a score.

Calibration improved in-domain Brier scores (early RF 0.00490 to 0.00224, temporal MLP 0.01266 to 0.00949); shifted Brier scores worsened (early RF 0.07071 to 0.09113, MLP 0.11071 to 0.13523). Calibration does not imply out-of-domain reliability. Results/summary.json contains measured training and inference latency, environment details; timing varies.

## Dialogue policy
Every candidate event is hypothetically offered a response, including non-fall events; this is not event-trigger coverage in a continuous monitor. Response categories are generated statistically conditioned on hypothetical care need; they are not ASR or LLM accuracy results. We compare the sensor-only alert threshold against a conservative sensor-plus-dialogue simulated policy; explicit help or simulated timeout causes an alert, higher sensor score cannot be cancelled by denial, other cases remain unresolved human review. There is no negative "safe" decision, no calling contacts, no actual response time.

| Condition | Sensor-only care-need alert recall | Sensor + dialogue | Non-care-need alerts before / after |
|---|---:|---:|---:|
| Held out | 87.38% (90/103) | 96.12% (99/103) | 32/377 (8.49%) / 67/377 (17.77%) |
| Shifted | 90.76% (108/119) | 98.32% (117/119) | 73/361 (20.22%) / 104/361 (28.81%) |

Higher recall came with greater alert burden. Four and two hypothetical care needs respectively did not receive simulated automatic alerts under the combined policy; they remain review cases, not verified resolution. This is not evidence of clinical safety, real emergency detection or improved real-world outcomes.

## Further research
Use public IMU corpus with participant-disjoint splits, then approved multisensor recordings with real synchronisation, room acoustics and user variability. Test continuous monitoring, subject-held-out calibration, false alerts per time, latency and energy on physical hardware. Evaluate speech privacy via adversarial intelligibility/reconstruction tests; no guarantee now. Compare local LLM/ASR models on consented, accessible dialogue tasks, with no free-form model authority over escalation. Establish study protocol and ethical approval before participants or care setting deployments.
