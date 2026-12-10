# Kanvis Segmentation — Offline Hand-Coupled Tracking and Evidence-Based Final State

**Document type:** Technical solution and implementation plan (self-contained)
**Audience:** Development agent / engineers of the `kanvis-segmentation` service (repo `ROI_Segmentation-`)
**Date:** 26 Nov 2026
**Inputs analysed:** `KANVIS_SEGMENTATION_SERVICE_SPEC_EXPORT.md` (the problem specification) and three independent proposals (ChatGPT, Gemini, Grok)
**Status:** Proposed design. Nothing here has been implemented or validated. Every numeric value marked *initial* is a starting point to be tuned by replay on labelled data, not a fact.

---

## 0. Read this first

### 0.1 Purpose

Reduce false hand–object tracks (ghosts, background leakage, phone false positives), eliminate identity splits on hand-over, and make the `final_state` decision depend on evidence rather than on tracker failure, **without changing the C3 contract**.

### 0.2 Basis and limits

- This plan is derived from the specification and the three proposals. **The source code was not inspected.** Function and file names (`fusionar_pistas`, `unir_tramos`, `fusionar_objetos`, `quedarse_con_agarrados`, `_estabilizar_lado_mano`, `estado_final`, `contenedor_final`, `detector_palma/*`, …) are taken from the spec. Verify real signatures before coding and adapt interfaces accordingly.
- The spec's benchmark has **no ground truth**. "Coverage" (frames with an object / frames) is a proxy that also rewards ghosts. No improvement claim in any of the four documents is verified. Phase 0 exists to fix this and **blocks** all acceptance gates.

### 0.3 Hard invariants (never break)

1. gRPC API (`ApplySegmentation`, `HealthCheck`), request fields and status meanings (`ok` / `skipped` / `error`) unchanged.
2. `roi_fp_review` (schema `c2_roi_fp_review_v1`) keeps its whitelist and semantics. Any new field goes into `tracking.json` only.
3. `final_state` enum values unchanged: `no_hands`, `no_data`, `in_hand`, `released`, `inside_container`, `disappeared`.
4. `objects[].confidence` keeps meaning "detection confidence of the held object (max class score)". New confidences are **new fields**.
5. Pose rows are resolved through `frames_meta.source_index`, never from JPEG filenames.
6. Session anchor: never reassign to a bystander when the subject is lost.
7. Partial or failed outputs are never persisted as success.
8. The legacy tracker stays selectable and is the default until the Phase 8 gate passes.
9. `left`/`right` are the **person's** left/right, not the camera's.

### 0.4 Working rules

- Every behavioural change sits behind a config flag. Default = legacy behaviour.
- Each phase ends with an acceptance gate and a short report `reports/phase_N.md` (what changed, metrics before/after with paired CIs, failures inspected).
- Do not invent thresholds. Values labelled *initial* are tuned in replay on the **dev split**; the **test split** is touched only at gates.
- Prefer small, testable modules with explicit dataclasses over extending existing monolithic functions.

### 0.5 Roadmap overview

| Phase | Name | Depends on | Size | Gate |
|---|---|---|---|---|
| 0 | Ground truth, evaluation harness, observation cache | — | L | G0 |
| 1 | Person-mask validation and ablation | 0 | S–M | G1 |
| 2 | Observation hygiene: pose prep, candidate fusion, gates, ghost features | 0 | M | G2 |
| 3 | Offline hand-coupled tracker (core) | 0, 2 | L | G3 |
| 4 | Hand-ownership decoding and hand-over | 3 | M | G4 |
| 5 | Confidence, class arbitration, calibration | 3, 4, labels | M | G5 |
| 6 | Evidence-based final state (non-breaking) | 3, 5 | M–L | G6 |
| 7 | Backend decision and gap recovery | 3–6 | M | G7 |
| 8 | Service integration, shadow mode, rollout | all | M | G8 |
| 9 | *Optional* learned candidate verifier | label volume | M | G9 |

Phases 1 and 2 can run in parallel. Phase 3 can start on synthetic trajectories before ground truth is ready, but cannot be accepted without it.

---

## 1. System recap (condensed from the spec)

**Business question.** For each ~2 s clip (24 frames @ 12 fps; or 12+12 for `overlap_half` spans), decide: is the subject holding an object, in which hand, what is it, and what happens to it at the end — deposit in a legitimate container (`inside_container`), concealment on the body (`disappeared`), still held (`in_hand`), or put back (`released`). Also report phone presence. C3 merges the result as `roi_fp_review` to reduce false alarms.

**Current pipeline (after the 25 Nov 2026 change):**

```text
frames + frames_meta.source_index + C1 poses (service) | local video/folder
 1. YOLO26n-pose → persons + keypoints; session anchor keeps ONE subject
 2. YOLO26n-seg (class person) in subject ROI → person mask
    search mask S = dilate(M_p, 6 % person height) ∪ disc(palm, 1.35·palm_radius); background → black
 3. Wrist ROI on masked frame → YOLO26n-seg + MobileSAM candidates
 4. Filters: empty hand, forearm, clothing/thigh, shelf, hip blob, too large; overlap with S ≥ 0.28
 5. Grip scoring per palm → hand = left | right | both | none (max 1 object per hand per frame)
 6. Rule-based tracks: gap ≤ 45 f, dist ≤ 180 px (280 SAM3), area ≤ 2.4×, vertical jump ≤ 140/220 px,
    no L↔R in ≤ 2 f unless both palms ≥ 0.32; then fusionar_pistas → unir_tramos → fusionar_objetos → quedarse_con_agarrados
 7. Backend follows/redetects the mask (YOLO26-seg, Cutie, XMem, SAM 3, HOIST)
 8. Scene identifiers on the full frame (cart, basket, bag, handbag, backpack, pocket from hip keypoints)
 9. Deposit/disappearance reasoning (estado_final, contenedor_final) → final_state
10. tracking.json, summary.txt, anotado.mp4, frames/, metrics.json; roi_fp_review for C3
```

**Key facts used later.**

- Production service uses the **SAM 3** backend (≈1.17 fps end-to-end, ≈12 GB VRAM, 6 split-identity clips in the benchmark). YOLO26-seg: ≈2.89 fps, ≈193 MB, 3 split clips. Cutie: 0 split clips, ≈1.6 GB. All numbers are proxy-benchmark values without ground truth.
- `grip_score = 0.30·proximity + 0.35·palm_contact + 0.25·finger_contact + 0.10·framing`; in hand if `≥ 0.35` and contact ≥ `0.10` (`0.12` SAM 3).
- `estado_final` order: final container → (pocket ⇒ `disappeared`; cart/basket/bag ⇒ `inside_container`); else last view in hand → hidden-behind-trunk / palms empty ≥ 3 f / back-into-body with free hands ⇒ `disappeared`, else `in_hand`; never in hand ⇒ `released`; last view far from body ⇒ `released`; **else ⇒ `disappeared`**.
- Clip-level priority: `inside_container > disappeared > in_hand > released > no_data > no_hands`.
- Tracking-only confidences: `objects[].confidence`, `cell_phone_confidence`, `inside_container_confidence`. `timeline[].grip_score` is **not** a detection confidence.

---

## 2. Problem analysis

### 2.1 What is actually being decided

Two error directions matter and must be reported separately, never merged into one accuracy number:

- **False `disappeared`** → keeps or creates an alarm on an innocent customer.
- **False `inside_container` / `released` / `in_hand`** → clears a real concealment.

### 2.2 Structural observations (what none of the four documents states explicitly)

| # | Observation | Consequence |
|---|---|---|
| O1 | **Processing is offline and bounded.** Each request is a complete 24-frame chunk. Nothing requires causal decisions. | Use bidirectional tools: RTS smoothing, retroactive track confirmation, Viterbi decoding of hand ownership, global tracklet linking. All three proposals build online filters and forgo this. |
| O2 | **The association problem is tiny.** ≤ 1 object per hand, ≤ 2 held objects, a handful of candidates per frame. | Combinatorial assignment is not the bottleneck. The hard parts are *observation validity* (is this candidate a held object at all?), *hand ownership*, and *lifecycle*. Do not over-engineer assignment; invest in candidate verification and temporal decoding. |
| O3 | **A held object moves with the palm, and the palm is given by pose.** | Image-space constant velocity is the wrong prior. A palm-coupled motion model (Gemini's best idea) predicts through fast reaches and stops. |
| O4 | **Greedy per-frame arbitration happens before temporal reasoning** ("at most one object per hand per frame" is applied on the frame). | If a ghost out-scores the true object in one frame, the true candidate is discarded forever. The tracker must receive top-K candidates per hand and arbitrate with temporal context. |
| O5 | **No ground truth; coverage rewards ghosts.** | Every claimed improvement (including "−70 % FPs", "100 % ID retention") is unverified. Build labels and a harness first. |
| O6 | **Absence is converted into concealment.** The final `else ⇒ disappeared`, "palms empty after tracking ⇒ disappeared" and "back into body ROI, hands free ⇒ disappeared" all fire when the *tracker* merely lost the object (occlusion, person-mask failure, low pose confidence). | A better tracker does not help unless the decision layer distinguishes *positive* concealment evidence from *tracker loss*. |
| O7 | **Clip-level priority lets one ghost dominate.** A spurious object ending in `disappeared` outranks a true `released` or `in_hand`. | Ghost suppression directly changes business outcomes; clip aggregation must weight objects by reliability. |
| O8 | **Small data (43 clips + scenario sets).** | High variance and overfitting risk. Use paired per-clip comparisons, bootstrap CIs, session-grouped splits, and a frozen test split. A 3-point aggregate change is within noise unless paired. |
| O9 | **The production backend (SAM 3) is the worst of the usable backends on the proxy benchmark.** The reason it was chosen is not in the spec. | Backend choice is a *result* of Phase 7, not an assumption. Ask the owner why SAM 3 was selected (mask quality? prompting? open vocabulary?). |
| O10 | **Detection and tracking are coupled in iteration cost.** Re-running GPU detectors for every tracker tweak is slow. | Cache per-frame observations (Phase 0) so that the tracker, ghost logic and final-state layer can be tuned in seconds on CPU. |

### 2.3 Failure mode → layer → remedy

| Failure mode (spec §13) | Responsible layer | Primary remedy | Phase |
|---|---|---|---|
| Shelf/background segmented as held object | Observation | Person mask (validate), mask-overlap gate, forearm capsule | 1, 2 |
| Empty-hand / hip-blob / thigh ghosts | Observation + lifecycle | Co-motion with palm, torso-relative motion, clothing-colour similarity, tentative lifecycle with retroactive confirmation | 2, 3 |
| Identity split on hand-over | Hand ownership | Joint association with graded hand compatibility; Viterbi over {L, B, R, F} | 3, 4 |
| Flicker / premature death | Motion + lifecycle | Palm-coupled prediction, coasting, tier-2 association, offline linking | 3 |
| Phone false positives | Classification + lifecycle | Track-level class voting, temporal consistency, wrist-crop-only (already present) | 5 |
| Unsupported `disappeared` | Decision | Reason codes, evidence features, review flags, reliability-weighted clip aggregation | 6 |
| Per-frame greedy arbitration loses true object | Observation → tracker interface | Top-K candidates per hand deferred to the tracker | 2, 3 |

### 2.4 Defects in the spec's own proposed tracker (§15.3) — fix, do not copy

1. **IoU term is degenerate for small objects.** Example object area ≈ 512 px² (≈ 23×23 px, as in the spec's JSON sample): a 12 px shift gives IoU ≈ 0.31; a ≥ 23 px shift gives IoU = 0. With weight 0.40 the dominant cost term carries no gradient exactly when association is hard. Use a Mahalanobis/centre term as the main cue and GIoU only as a minor term.
2. **Coasting rule is self-contradictory.** "Decay `C ← 0.85·C`, delete at `C < 0.20` or after `hueco_max = 45`". Starting from `C ≈ 0.7–0.9` the threshold is crossed after ≈ 8–9 frames, so the 45-frame limit is never reached. (Gemini's `0.88` gives ≈ 10–12 frames.) Separate the **coasting limit** (frames) from **track confidence** (information); make the limit an explicit, tuned parameter.
3. **`side_penalty` is binary and the Hungarian is "per hand side".** A per-side assignment cannot associate across a hand-over. Use a joint assignment with graded hand compatibility.
4. **`c_motion = exp(−‖innovation‖²/σ²)` has undefined σ.** Use the normalized (Mahalanobis) innovation from the filter's own covariance.
5. **`c_det` for SAM-only candidates is undefined** (spec says ignore the synthetic 1.0). Treat as *missing* and renormalize the remaining terms; do not substitute grip score.
6. **Linear confidence weights are uncalibrated**, and `c_mask` is truncated by the 0.28 gate, so its range is `[0.28, 1]`.
7. **Appearance from the mask interior is contaminated by skin** (fingers over the object) and boundary pixels.

---

## 3. Review of the three proposals

| | Strongest ideas | Weaknesses / risks | Verdict |
|---|---|---|---|
| **Grok** | Concise, faithful to the spec; additive schema; staged roadmap with feature flag | Re-states spec §15.3 as if new; image-space CV Kalman; binary side penalty; coasting arithmetic bug (§2.4); no baseline/ground-truth stage; no change to final-state logic; impact claims ("within 2–3 points", "eliminates the majority of identity-split cases") are unsupported | Use as **ablation rung A2** (image-space CV tracker). Not the final design. |
| **ChatGPT** | Process rigor: frozen baseline, mask ablation, shadow/A-B/pilot/rollback, release criteria; separate evidence dimensions; predicted ≠ visual observation; "absence is not concealment"; lifecycle states; open question on representing uncertainty | No new technical mechanism: keeps the spec's cost verbatim; no palm-coupled motion; leaves final-state evidence model unspecified; ignores the offline nature of the task; no labelling protocol detail | **Adopt its process, safeguards and evidence separation almost wholesale.** |
| **Gemini** | Palm-coupled Kalman with control input; soft-mask hypothesis; forearm capsule gate; graded kinematic compatibility Ψ for hand-over; L/B/R/F ownership FSM; ByteTrack-style second tier; tentative confirmation; extrapolated trajectory as container evidence; asks whether SAM 3 belongs in production | Numeric claims with no basis ("100 % single-ID retention", "70 % FP reduction", "8–14 fps", "< 250 ms per 24-frame chunk" — that is ≈ 96 fps, versus a measured 1.2–2.9 fps pipeline); asserts hard-black masking "causes hallucinated contours" (untested); terminal-state "log-likelihoods" with hand-set weights and no labelled data; evidence threshold 1.35 arbitrary; replaces legacy logic in one step (big-bang); tier-2 may extend ghosts; wrist-offset state is noisy when pose jitters | **Adopt the mechanisms as hypotheses to be tested in an ablation ladder; reject all numeric claims and the big-bang replacement.** |

**What none of them provide, and this plan adds:** offline smoothing and retroactive confirmation (O1); top-K deferral of per-hand arbitration (O4); ghost discrimination by co-motion with the palm and clothing-colour similarity; reliability-weighted clip aggregation (O7); a cached-observation replay loop (O10); a concrete labelling protocol and paired statistics (O5, O8); candidate-recall upper bound; skin-aware appearance; a decoupled coasting limit.

---

## 4. Target design

### 4.1 Principles

1. Track physical objects, not detections.
2. Keep evidence dimensions separate (`detection`, `grip`, `mask`, `motion`, `track`, `final_state`).
3. Missing evidence is never positive evidence. A predicted frame is not a visual observation.
4. Offline first: use the whole clip.
5. Every new mechanism must beat the previous rung of an ablation ladder on ground truth, or it is dropped.
6. Additive outputs only; legacy path always available.

### 4.2 Architecture

```text
Frames + frame_meta(t, source_index) + C1/YOLO poses
        │
 [P2] Pose prep: smooth wrists (RTS), palm centre, forearm capsule, torso frame, swap flag
        │
 [P1] Person mask (instance chosen by keypoints) → search mask S(t) → masked-frame variant (ablated)
        │
      Candidate generation (backend adapter): YOLO-seg + MobileSAM | SAM 3 | propagators
        │
 [P2] Candidate fusion (NMS across sources) → filters/gates → top-K per hand → per-candidate features
        │                                   (grip, overlap, appearance, ghost features, tier 1/2)
        │   ───── observation cache boundary (dump / replay) ─────
        ▼
 [P3] Forward pass: palm-coupled Kalman + joint Hungarian (tier 1, tier 2) + lifecycle (tentative/confirmed/coasting/ended)
        │
 [P3] Offline pass: RTS smoothing → tracklet linking → ghost filtering → renumbering
        │
 [P4] Hand ownership: Viterbi over {L, B, R, F} → hand_change / releases / regrasps events
        │
 [P5] Confidence fusion, class arbitration, calibration
        │
      Scene identifiers (unchanged) + container evidence
        │
 [P6] Final state: legacy rules + reason codes + evidence features + review flags; reliability-weighted clip aggregation
        │
      tracking.json (+ additive fields) + summary + roi_fp_review (unchanged)
```

### 4.3 Key design decisions

| ID | Decision | Rationale |
|---|---|---|
| D1 | One shared tracker in the common pipeline; backends only produce `Candidate`s | Removes backend-specific identity semantics (spec §13.4) |
| D2 | Offline bidirectional processing per chunk | O1 |
| D3 | Palm-coupled motion model with CV fallback | O3 |
| D4 | Top-K candidates per hand reach the tracker; the "one object per hand" constraint is enforced **after** association | O4 |
| D5 | Joint association with Mahalanobis gate and graded hand compatibility | §2.4 items 1, 3, 4 |
| D6 | Tentative → confirmed lifecycle with retroactive confirmation and tracklet-level ghost tests | O2, O7 |
| D7 | Hand ownership decoded by Viterbi over `{L, B, R, F}` | Replaces `_estabilizar_lado_mano` stabilisation heuristics |
| D8 | Keep legacy final-state rules; add reason codes, evidence and flags first; change policy only with data | O6; avoids Gemini's unvalidated big-bang HMM |
| D9 | Observation cache + replay harness | O10 |
| D10 | Backend choice decided by Phase 7 evidence | O9 |

---

## 5. Phases

### Phase 0 — Ground truth, evaluation harness, observation cache  *(blocking)*

**Objective.** Make every later claim measurable and iteration cheap.

**0.1 Freeze datasets and splits.** Create `eval/manifest.yaml`: for every clip → `path`, `session_id`/clip family, scenario tags (S1–S28), `split ∈ {dev, test}`. Split **by session/clip family**, never by frame or by adjacent chunks of the same session. Freeze `test` (≈ 30 %). Sets: 43-clip benchmark, `a_clip_r*` (concealment), `fp_*` (false positives), `multi_pers_clip_*`, hand-over and both-hand clips, basket/cart/bag/pocket/shelf-release/still-in-hand cases, overlap windows, low-fps cases.

**0.2 Label.** Schema in Appendix B.
- *Clip level, all clips:* `final_state` (6-state enum), `final_container`, `holds_object` per hand, `object_category` (optional), `phone_present`, `ambiguous` flag, free-text note.
- *Frame level, ≥ 30 clips stratified over scenarios* (≈ 700+ frames): per hand per frame `holding ∈ {0,1}`, object box (mask optional), object identity id, hand-over frames, ghost flag for every pipeline-proposed object that is not real.
- *Efficiency:* run the legacy pipeline, export overlays, and have annotators **correct** rather than draw from scratch (CVAT / Label Studio / small custom viewer). Prioritise clips where the six backends disagree most (cheap active-learning proxy), plus every scenario class.
- *Quality:* second annotator on ≥ 20 % of clips; report Cohen's κ, especially for `disappeared` vs `in_hand`. Disagreements are resolved and the guideline updated ("held" = contact with palm/fingers **and** moves with the hand; "ghost" = any proposed object that fails this).

**0.3 Observation cache.** Add `--dump-candidates DIR` and `--from-candidates DIR` to the common pipeline. The cache stores, per frame: time `t` and `source_index`; hand observations (raw pose, confidences); person mask / search mask (RLE); all candidates before top-K selection (RLE mask, box, source, label, det score, per-palm grip and contact, overlap with S, hand decision); scene-identifier detections; person-mask fallback flag. Key by `(clip, backend, mask_variant, code_rev, config_hash)`. Everything downstream of candidate generation must run from the cache without a GPU.

**0.4 Harness.** `eval/run_eval.py` produces `metrics.json` + per-clip CSV and paired comparisons between two runs (clip-level bootstrap, 10 000 resamples, 95 % CI).

Metrics:

| Group | Metric |
|---|---|
| Grasp detection | per-frame, per-hand precision/recall/F1 of "holding" (match by box IoU ≥ 0.3 — configurable, objects are small); **false-object frames per empty-hand clip**; false phone detections per clip |
| Candidate ceiling | **Candidate recall@K**: fraction of GT-holding frames where a GT-matching candidate exists among the top-K candidates. This is the upper bound for any tracker. |
| Identity | ID switches, fragmentations, split-identity clips, merges, identity retention through hand-over (S12), recovery after ≤ 3-frame occlusion |
| Hand | per-frame hand accuracy; `hand_change` event precision/recall (±3 frames) |
| Class | top-1 accuracy where labelled; phone FP/FN |
| Final state | confusion matrix (6×6); **false concealment rate** `P(pred=disappeared ∣ GT≠disappeared)`; **missed concealment rate** `P(pred≠disappeared ∣ GT=disappeared)`; deposit accuracy; rate of review-flagged outputs |
| Calibration | ECE (10 bins), Brier score, reliability diagram for `track_confidence` and `final_state_confidence` |
| Ops | p50/p95 ms per chunk and per stage; peak VRAM/RAM; error/skipped rates |

**0.5 Baselines and reproducibility.** Run the legacy pipeline for all backends. Every run writes a manifest: git SHA, weights hashes, config hash, backend, fps/sampling, seed, library versions. Two identical runs must produce identical `tracking.json` (determinism test).

**Deliverables.** `eval/` package, labelled dataset + guideline, cache I/O, baseline report `reports/phase_0.md` including the relationship between proxy "coverage" and GT recall/precision.

**G0 (acceptance).** Harness reproduces baseline numbers bit-exactly twice; labels exist for all clips (clip level) and the stratified subset (frame level); κ reported; candidate recall@K measured for legacy candidates (K = 1 and K = 3) on the dev split.

---

### Phase 1 — Person-mask validation and ablation

**Objective.** Decide, with evidence, whether and how the 25 Nov person-mask change stays.

**1.1 Variants** (identical clips, identical settings, all backends):

| ID | Variant |
|---|---|
| V0 | No mask (raw wrist crop; overlap gate disabled) — legacy before 25 Nov |
| V1 | Current: hard black outside `S` + overlap gate 0.28 |
| V2 | Fill outside `S` with dataset-mean/ImageNet-mean colour |
| V3 | Feathered blend to a heavily blurred frame (Gemini's soft mask; feather ≈ 3 px, blur σ ≈ 25 — *initial*) |
| V4 | Detect on the **raw** crop; use `S` only as a post-hoc overlap gate (no domain shift for the detector) |
| V5 | Union of candidates from V4 and V1, de-duplicated |

Sweep overlap gate ∈ {0.20, 0.28, 0.35, 0.50} and dilation ∈ {4 %, 6 %, 8 %} of person height.

**1.2 Mask quality fixes (cheap, do regardless).**
- Choose the YOLO-seg *person instance* by keypoint containment (number of subject keypoints inside the mask, tie-break by IoU with the pose box), not by box overlap alone, to avoid selecting a bystander in crossings.
- Record `person_mask_fallback` (bounding box used) per frame; it feeds Phase 6 flags.
- Optional temporal stabilisation: `S(t) ∪ (S(t−1) ∩ S(t+1))` to bridge single-frame mask flicker (test it; keep only if it helps).

**1.3 Analysis to include in the report.** Recall by object position (inside silhouette / protruding / outside palm disc); detector score shift under masking per backend; extra latency of the person-seg pass; list of true-grasp clips lost or degraded.

**G1.** Choose the variant that reduces false-object frames per empty-hand clip while grasp-frame recall drops ≤ 3 points (spec criterion) with **no clip** whose recall falls from ≥ 0.5 to < 0.2 unless manually justified. Report paired CIs. If no variant passes, fall back to the best one and record the trade-off.

---

### Phase 2 — Observation hygiene

**Objective.** Give the tracker clean, rich observations; raise candidate recall@K; keep legacy parity when the new path is off.

**2.1 Pose preparation** — new `detector_palma/pose_prep.py`.
- Build `HandObs` per frame and side: wrist, elbow, **palm centre and radius using the existing palm function** (do not re-derive), confidence, visibility (`conf ≥ hands.min_confidence`).
- Use real timestamps `t` from `frames_meta`; never assume 1/12 s.
- Offline wrist smoothing: RTS (or One-Euro) with measurement noise ∝ 1/confidence; interpolate gaps ≤ 2 frames (flag them `interpolated`); keep raw values alongside.
- `pose_swap_flag[t]`: wrists left/right appear exchanged between `t−1` and `t` (distance-sum test on wrists + elbow consistency). Controlled by `allow_pose_swap_bridge`.
- Torso frame: origin at hip midpoint, scale = shoulder–hip distance; hip/thigh zone polygons; forearm capsule (elbow → wrist, width ∝ length).

**2.2 Candidate fusion** (replaces the *effect* of `fusionar_pistas` at candidate level). Merge YOLO and SAM candidates of the same frame when mask IoU ≥ 0.5 or containment ≥ 0.8: keep the YOLO label/score, choose the cleaner mask, store both in `sources`. SAM-only candidates inherit the YOLO label they overlap (existing behaviour); `det_score = None` if no real score exists.

**2.3 Geometric gates.**
- Formalise forearm rejection: reject if `|m ∩ capsule| / |m| ≥ 0.40` (*initial*; capsule excludes the palm side beyond the wrist). Reuse the existing forearm logic if present — unify, do not duplicate.
- Keep existing rules (empty hand, clothing, shelf blob, too large, mask-overlap gate chosen in Phase 1).

**2.4 Top-K deferral.** For each hand keep the top-K candidates (K = 3, *initial*) ranked by grip. In tracker mode these are all passed forward; the "≤ 1 object per hand per frame" rule is applied **after** association (Phase 3). Legacy mode keeps current single-pick behaviour.

**2.5 Per-candidate features** (stored in the cache):
- *Appearance:* 2-D hue–saturation histogram (e.g. 16×4) plus achromatic bins, computed on the mask **eroded by ≈ 2 px**, excluding skin-tone pixels inside the palm disc; L1-normalised; similarity = Bhattacharyya coefficient; neutral value 0.5 when fewer than 30 valid pixels.
- *Shape:* area, aspect ratio, fill ratio.
- *Ghost features (frame level):* torso-relative position; hip/thigh zone membership; **clothing similarity** = Bhattacharyya between the candidate histogram and the histogram of the person mask excluding arms (capsules), head and skin-tone pixels; fraction of the mask inside the palm disc.
- *Tier:* 1 if grip ≥ `umbral_agarre` and contact ≥ `contacto_min` (+ all filters); 2 if grip ∈ [`tier2_grip_min`, `umbral_agarre`) or `hand = none` (e.g. object visible after release). Tier-2 candidates can **extend** existing tracks but never **birth** one.

**Deliverables.** `pose_prep.py`, candidate fusion, feature extraction, top-K output, unit tests, cache includes the new fields.

**G2.** Legacy-mode golden outputs unchanged; candidate recall@3 ≥ candidate recall@1 and reported; no new GPU inference introduced; tests green.

---

### Phase 3 — Offline hand-coupled tracker (core)

New package `detector_palma/mot/`: `types.py`, `kalman.py`, `cost.py`, `tracker.py`, `linking.py`, `appearance.py`, `ghost.py`, `config.py` (loads `tracker.yaml`). Backend-agnostic: it consumes `Candidate` and `HandObs` and returns tracklets/objects.

**3.1 Data types** (sketch; adapt to codebase conventions)

```python
@dataclass
class HandObs:
    side: str                 # "left" | "right"
    t: float; frame: int
    wrist: np.ndarray; elbow: np.ndarray | None
    palm: np.ndarray; palm_radius: float
    conf: float; visible: bool; interpolated: bool

@dataclass
class Candidate:
    frame: int; t: float
    mask: Any; box: tuple; center: np.ndarray; area: float
    det_score: float | None; label: str | None
    sources: list[str]                 # e.g. ["yolo","sam"]
    grip: dict; contact: dict          # per palm
    hand: str                          # left|right|both|none (existing decision)
    mask_overlap: float; forearm_overlap: float
    tier: int                          # 1 or 2
    appearance: np.ndarray | None
    ghost_feats: dict

class TrackState(Enum): TENTATIVE; CONFIRMED; COASTING; ENDED
```

**3.2 Motion model — palm-coupled Kalman filter**

State `x = [cx, cy, w, h, vx, vy]ᵀ`; measurement `z = [cx, cy, w, h]ᵀ` (box of the mask).

Prediction with a **control input**:

```text
x⁻ = F(dt)·x + γ · [Δp_x, Δp_y, 0, 0, 0, 0]ᵀ        F: cx += vx·dt ; cy += vy·dt
P⁻ = F·P·Fᵀ + Q(dt, γ)
Q(dt, γ) = per axis σ_a²(γ)·[[dt⁴/4, dt³/2],[dt³/2, dt²]]  (position/velocity pair)
           + γ²·2σ_p²·I on position (wrist jitter enters twice through Δp)
           + (σ_s·size)²·dt on w, h
Δp = reference_palm(t) − reference_palm(t−1)          (from smoothed pose)
γ  = 1 when the track is coupled to a visible reference palm, else 0 (pure constant velocity)
```

- Reference palm: the owning hand's palm; for `both`, the grip-weighted mean of the two palms; if the palm is not visible/interpolated for > 2 frames, `γ = 0` and covariance is inflated for that step.
- When `γ = 1`, `v` is the object's velocity **relative to the palm** (≈ 0 while gripped). On coupled → free transition: `v ← v + v_palm`; on free → coupled: `v ← v − v_palm` (`v_palm` from smoothed finite differences).
- `R = diag(σ_c², σ_c², σ_w², σ_w²)`, `σ_c = σ_w = max(2 px, 0.10·√area)` (*initial*).
- Initial parameters (*initial*, tune in replay): `σ_a(held) = 150 px/s²`, `σ_a(free) = 1500 px/s²`, `σ_p = 3 px`, `σ_s = 0.06`.
- Rotation-aware offsets (expressing the object offset in a forearm-aligned frame) are an **optional later rung**; start translation-only.

The coupling `γ` depends on hand ownership, which is decoded in Phase 4. Resolve the circularity with at most two iterations: forward pass with causal ownership from grip scores → Viterbi decoding → optional second forward pass using decoded ownership. Report whether the second iteration helps; drop it if not.

**3.3 Association (per frame)**

1. Predict all non-ended tracks to frame `t`.
2. Candidate set = top-K per hand, split into tier 1 and tier 2.
3. Hard gates → `INF`:
   - centre Mahalanobis `d² > χ²₂(0.99) = 9.21`, **unless** pixel distance ≤ `gate_px_floor` (= 1.0 × palm radius) so very young tracks are not over-gated;
   - area ratio vs prediction `> 2.4` (existing);
   - vertical jump: the legacy 140 px / 220 px (two hands) limits are re-expressed as **residual to the prediction**, not to the last position;
   - hand compatibility `INF` (below).
4. Cost (all terms in [0, 1]; weights *initial*):

```python
def assoc_cost(trk, cand, cfg):
    y   = cand.z - H @ trk.x_pred
    S   = H @ trk.P_pred @ H.T + R_of(cand)
    d2  = y[:2] @ inv(S[:2, :2]) @ y[:2]
    ar  = max(cand.area, 1) / max(trk.area_pred, 1)
    hc  = hand_compat(trk, cand, hands)           # 0 | 0.5 | 1.0 | INF
    if gate_fails(d2, ar, y, hc, cfg): return INF
    return ( cfg.w_pos  * min(1, d2 / cfg.gate_chi2)                  # 0.35
           + cfg.w_iou  * (1 - giou(trk.box_pred, cand.box)) / 2      # 0.15
           + cfg.w_area * min(1, abs(log(ar)) / log(cfg.area_ratio_max))  # 0.15
           + cfg.w_app  * (1 - appearance_sim(trk, cand))             # 0.15
           + cfg.w_hand * hc )                                        # 0.20
```

   `hand_compat`: same hand → 0; track `both` vs single hand (either direction) → 0.5; opposite single hands **and** inter-palm distance `< 1.8·palm_radius` (plausible hand-over) → 1.0; opposite hands far apart → `INF`; a `pose_swap_flag` frame treats opposite hands as the same hand. Candidates with `hand = none` get 0.5 against tracks whose owner was released within the last 3 frames, otherwise `INF`.
5. **Tier 1:** Hungarian (`scipy.optimize.linear_sum_assignment`) over tier-1 candidates × all non-ended tracks; accept matches with `cost ≤ c_max` (*initial* 0.70).
6. **Tier 2:** remaining tier-2 candidates × remaining `CONFIRMED`/`COASTING` tracks only, with stricter `c_max2` (*initial* 0.55) and a palm-reach requirement (candidate within `2.5·palm_radius` of a hand or of the track's last palm-relative position). Tier-2 matches are marked `weak` and **do not** extend `last_reliable_frame` (Phase 6).
7. **Update** matched tracks: Kalman update; appearance EMA (tier-1 only, quality masks only); class votes; evidence.
8. **Birth:** unmatched tier-1 candidates → `TENTATIVE` track, if not a duplicate of an existing track (mask IoU ≥ 0.5) and all upstream filters passed.
9. **Miss:** unmatched `CONFIRMED` → `COASTING`; `TENTATIVE` unmatched ≥ 2 frames → dropped (keep in a debug log with reason).
10. **Per-hand uniqueness:** after association, ≤ 1 visible tracked object per hand (a `both` object occupies both). Violations should be impossible by construction — assert and log.

**3.4 Lifecycle**

| State | Meaning | Transition |
|---|---|---|
| `TENTATIVE` | born, not trusted | → `CONFIRMED` when `hits ≥ n_confirm` (2; 3 for SAM 3 — the existing `min_detecciones`) **and** cumulative evidence `Σ c_frame ≥ E_confirm` (*initial* 1.0) |
| `CONFIRMED` | emitted | → `COASTING` on miss |
| `COASTING` | prediction only; not counted as visible evidence | → `CONFIRMED` on re-match; → `ENDED` when `time_since_update > coast_max` (*initial* 12 f; tune ≤ `hueco_max`) or when the Mahalanobis gate has grown beyond `coast_gate_max_px` |
| `ENDED` | closed | — |

The spec's exception for short grasps that end hidden is kept as flag `short_grasp_exception` (lower-evidence track), not as a silent rule.

**3.5 Offline passes (after the forward pass)**

1. **RTS smoothing** per tracklet. Interior gap frames get smoothed boxes with `predicted: true` and no mask (overlay draws a dashed box). `frames_visible` / `frames_in_hand` / coverage exclude predicted frames.
2. **Retroactive confirmation:** any `TENTATIVE` tracklet with `hits ≥ n_confirm` and evidence ≥ `E_confirm` is confirmed.
3. **Tracklet linking** (replaces `unir_tramos`): Hungarian over (tail of tracklet *i* → head of tracklet *j*) with non-overlapping time spans and gap ≤ `hueco_max`; cost from smoothed-extrapolation consistency, appearance, hand compatibility, area ratio; accept below `c_link_max`. Replaces `fusionar_objetos` (same object held in two hands → one object with `both` frames) via the same compatibility logic plus mask-overlap in common frames.
4. **Ghost filtering at tracklet level** (replaces `quedarse_con_agarrados`). Per tracklet compute:
   - `co_motion` — median projection slope of object displacement on palm displacement over consecutive visible frame pairs where palm speed exceeds `palm_speed_min` (≈ 4 px/frame, *initial*); requires ≥ 3 such pairs, else `None`. A held object ≈ 1; a static background/hip blob ≈ 0.
   - `torso_rel_motion` — normalised spread of the object's torso-frame positions.
   - `hip_zone_fraction`, `clothing_sim` (mean over frames), `grip_mean`.
   - Initial rule: ghost if `co_motion < 0.3` (when defined), **or** (`hip_zone_fraction > 0.8` **and** `torso_rel_motion < ε` **and** `clothing_sim > τ_c`), **unless** the tracklet later shows departure from the torso with high grip and overlap (a real grasp). Thresholds are *initial*; replace by a learned score if Phase 9 happens. Ghosts are dropped from output but logged with reasons.
5. Renumber ids by first frame; compute events (Phase 4).

**3.6 Ablation ladder** (each rung evaluated on the dev split; keep a rung only if it improves target metrics without violating protected ones)

| Rung | Configuration |
|---|---|
| A0 | Legacy rule-based tracks |
| A1 | Hungarian, distance + area + side gates only (no motion model) |
| A2 | + image-space CV Kalman (Grok / spec §15.3) |
| A3 | + palm-coupled prediction (this plan) |
| A4 | + appearance term |
| A5 | + tier-2 association |
| A6 | + top-K deferral |
| A7 | + offline smoothing, retroactive confirmation, linking |
| A8 | + tracklet-level ghost filter |

Also include a synthetic test for A3 vs A2 (fast arm reach with abrupt stop): prediction error must be lower for A3.

**3.7 Legacy ↔ new mapping**

| Legacy (spec) | Motion mode | Legacy mode |
|---|---|---|
| per-frame accepted pairs + greedy association | forward pass (3.3) | unchanged |
| `fusionar_pistas` | candidate fusion (2.2) | unchanged |
| `unir_tramos` | tracklet linking (3.5.3) | unchanged |
| `fusionar_objetos` | linking + `both` handling (3.5.3, Phase 4) | unchanged |
| `quedarse_con_agarrados` | ghost filter (3.5.4) | unchanged |
| `_estabilizar_lado_mano` | Viterbi decoding (Phase 4) | unchanged |
| `hueco_max`, `distancia_max`, vertical jump | gates/limits in `tracker.yaml` | unchanged |

**G3.** On the dev split, versus A0: false-object frames per empty-hand clip decrease; split-identity clips and ID switches do not increase; grasp-frame recall within −3 points (no catastrophic clips); latency overhead of the tracker < 5 % of chunk time (it is CPU-only and tiny); full unit-test suite green. Report every ladder rung.

---

### Phase 4 — Hand-ownership decoding and hand-over

**Objective.** One physical object keeps one id through hand-over; `hand_change` events are clean.

**4.1 Model.** Per track, hidden state `s_t ∈ {L, B, R, F}` (left, both, right, free). Decode by Viterbi over the whole tracklet.

- Emission from the two palm grip scores via a soft threshold around `umbral_agarre` (0.35):

```python
def emission_cost(state, gL, gR, cfg):
    a = lambda g: 1 / (1 + exp(-(g - cfg.grip_thr) / cfg.grip_scale))   # thr 0.35, scale 0.08 (initial)
    aL, aR = a(gL), a(gR)
    s = {"L": aL*(1-aR), "R": aR*(1-aL), "B": min(aL, aR), "F": (1-aL)*(1-aR)}[state]
    return -log(cfg.eps + s)
```

- Missing/coasting frames: emission cost 0 for all states (state persists through gaps).
- Transitions: stay = 0; `L↔B`, `R↔B` = `λ_both`; `*↔F` = `λ_free`; **`L↔R` = `INF`**, except at frames with `pose_swap_flag` (`λ_swap`). Initial `λ_both = 1.0`, `λ_free = 1.5`, `λ_swap = 2.0`.

```python
def decode_hand_state(visible, gL, gR, swap, cfg):
    T, S = len(visible), ("L", "B", "R", "F")
    cost = {s: [0.0]*T for s in S}; back = {s: [None]*T for s in S}
    for s in S: cost[s][0] = emission_cost(s, gL[0], gR[0], cfg) if visible[0] else 0.0
    for t in range(1, T):
        for s in S:
            best_p, best_c = None, float("inf")
            for p in S:
                c = cost[p][t-1] + trans(p, s, swap[t], cfg)
                if c < best_c: best_p, best_c = p, c
            e = emission_cost(s, gL[t], gR[t], cfg) if visible[t] else 0.0
            cost[s][t], back[s][t] = best_c + e, best_p
    s = min(S, key=lambda x: cost[x][T-1]); path = [s]
    for t in range(T-1, 0, -1): s = back[s][t]; path.append(s)
    return path[::-1]
```

**4.2 Events** derived from the decoded path: `hand_change(from,to)` when the dominant single side changes and the new side persists ≥ `frames_traspaso` (3) frames (passing through `B` is expected for hand-overs); `releases` when `F` persists ≥ 3 frames; `regrasps` on return from `F`; `appears` / `disappears` / `reappears` as in the spec (`hueco_parpadeo = 3`). The legacy event names and semantics are unchanged.

**4.3 Both-hand objects.** The `both` condition keeps the spec's size requirement (`FRACCION_AMBAS` = 1.2 % of the frame) as an additional emission constraint.

**G4.** On hand-over clips (S12) and both-hand clips (S13): identity retention ≥ legacy with 0 spurious `hand_change` where GT has none; `hand_change` event P/R reported; no L↔R flips within ≤ 2 frames except flagged swaps; phone-jump-between-hands cases (S17) fixed or explained.

---

### Phase 5 — Confidence, class arbitration, calibration

**5.1 Separate fields (no repurposing).**

| Field | Meaning |
|---|---|
| `objects[].confidence` | unchanged: max class score; unclassified: real SAM/YOLO score, else max grip (existing behaviour) |
| `objects[].track_confidence` | **new**: mean `C(t)` over *visible* (non-predicted) frames |
| `objects[].track_confidence_min`, `visible_fraction`, `n_visible` | **new**: guard against short or fragile tracks hiding behind a mean |
| `timeline[].track_confidence`, `.velocity`, `.predicted` | **new**, per frame |
| `final_state_confidence` | **new**, Phase 6 |

**5.2 Per-frame evidence with missing-term renormalisation.**

```text
c_frame = Σ_{k ∈ available} w_k·s_k / Σ_{k ∈ available} w_k
  w_det  = 0.35, s_det  = detector score (omit if None)
  w_grip = 0.30, s_grip = max grip of the owning palm(s)
  w_mask = 0.20, s_mask = clip((overlap − gate)/(1 − gate), 0, 1) − forearm_overlap penalty
  w_mot  = 0.15, s_mot  = exp(−½·d²_Mahalanobis)   # from the filter, no free σ
C(t) = α·c_frame(t) + (1−α)·C(t−1),   α = 0.3 (initial)
predicted frames: C(t) = ρ·C(t−1), ρ = 0.85 (initial) — information only; does NOT trigger deletion (that is `coast_max`)
```

Weights are *initial* and replaced by a fitted model in 5.4.

**5.3 Class arbitration** (also addresses phone false positives, S17–S18).
- Per-track votes: Σ `det_score` per class over visible frames.
- `category` = winner only if it has ≥ 2 supporting frames with score ≥ `conf_objeto_crop` and ≥ 50 % of the vote mass; otherwise `objeto`.
- `celular` additionally requires: anchored to a hand (existing `_anclar_celular_a_mano`), co-motion with the palm (Phase 3), and the existing `_filtrar_celular_fantasma` threshold (max score ≥ 0.32). `cell_phone_confidence` formula unchanged.
- `botella` and `celular` remain **wrist-crop only** (`MERCANCIA_MANO`).

**5.4 Calibration.**
- Training unit: GT-labelled frames/tracklets ("real held object" vs not) on the **dev** split only, grouped by session in cross-validation.
- Fit a logistic regression (L2) on `[det_score or missing-indicator, grip, mask_score, forearm_overlap, d²_M, coupling, tier, wrist_conf]`; optionally isotonic on top. Calibrate **per backend** if scores are not comparable.
- Version coefficients in `calibration.json` with a hash recorded in `parameters.tracker`.
- Report ECE, Brier, AUROC (real-vs-ghost tracklets), reliability diagram; compare against the fixed-weight version.

**G5.** Calibrated `track_confidence` has lower ECE than the fixed-weight score on held-out sessions; AUROC for ghost-vs-real is reported and above the ghost-filter baseline of Phase 3; phone FPs on S17–S18 and `fp_*` sets do not increase and preferably decrease; legacy fields unchanged.

---

### Phase 6 — Evidence-based final state (non-breaking)

**Objective.** Stop converting tracker loss into concealment, without changing the enum or C3 contract. First *observe*, then (only with data) change policy.

**6.1 Reason codes.** Every object and the clip get `final_state_reason`:

| State | Reason codes |
|---|---|
| `inside_container` | `container_overlap_observed`, `container_hand_entry`, `container_extrapolated` |
| `disappeared` — positive evidence | `pocket_gesture`, `behind_back`, `body_roi_free_hands`, `hands_empty_after_visible_object` |
| `disappeared` — **non-positive** | `fallback_else`, `track_lost_low_quality` |
| `in_hand` | `still_in_hand_at_end`, `person_leaving_holding` |
| `released` | `visible_far_from_body`, `never_held` |
| others | `no_data_wrists_visible`, `no_hands_gate` |

**6.2 Evidence features** (computed from the smoothed track and logged): `last_reliable_frame` (last non-predicted, non-weak frame with `C ≥ θ_rel`); `tail_gap` (frames between it and the end of the window); `tail_hand_visible_frames`; `tail_palm_empty_frames`; container overlap fraction and its **provenance** (observed vs extrapolated); pocket-gesture and behind-back scores; torso pitch; `person_mask_fallback_frames` in the tail; wrist confidence in the tail.

**6.3 Rule layer.** Keep `estado_final` / `contenedor_final` / `completar_deposito` logic and precedence. Changes:
- They read the **smoothed** track and `last_reliable_frame` (recovered/weak/predicted frames do not extend it).
- Optional (flag): extrapolate the last position ≤ 2 frames along the smoothed velocity to test container overlap; the result is `container_extrapolated` and requires hand-entry corroboration. A container detected elsewhere in the frame never counts without the same-object destination evidence (already in the spec).

**6.4 Review flags** (tracking-only): `weak_evidence` (decision rests on non-positive reasons or on a tail with low confidence), `person_mask_unreliable`, `pose_unreliable_tail`, `low_track_confidence`, `ghost_suspect`.

**6.5 Clip aggregation.** Only objects with `track_confidence ≥ θ_clip` and not `ghost_suspect` take part in the priority order; others are listed in `summary.aggregation.excluded_object_ids` with reasons.

**6.6 Policy flag** `final_state.unsupported_disappearance_policy ∈ {legacy (default), flag_only, neutral}`. `legacy` = identical output to today (flags still emitted). `neutral` maps non-positive `disappeared` to a neutral compatible state. **Do not enable `neutral` without the owner's decision** (open question Q3, §11) and the numbers from this phase.

**6.7 `final_state_confidence`** (initial, rule-based): minimum of the key evidence scores of the winning branch, scaled by `track_confidence`; later replace with a fitted model only if clip-level labels are sufficient.

**G6.** With policy `legacy`: `final_state` output identical to the baseline on clips where tracking did not change (regression test), and every `disappeared` carries a reason. Report, per reason code, GT-precision of `disappeared`; quantify what `neutral` *would* change (false concealment ↓, missed concealment ↑) so the owner can decide.

---

### Phase 7 — Backend decision and gap recovery

**7.1 Experiment matrix** on dev, then test at the gate: {SAM 3, YOLO26-seg (+MobileSAM), Cutie} × {legacy tracker, new tracker}. Metrics: all of Phase 0 plus latency/VRAM on the production GPU.

**7.2 Hypothesis H (from Gemini):** YOLO26n-seg + MobileSAM with the new tracker is non-inferior to SAM 3 on G1–G6 at a fraction of latency/VRAM. Treat as a hypothesis, not a decision. Deprecate SAM 3 only if the matrix supports it **and** the owner confirms no SAM-3-specific requirement (Q4).

**7.3 Gap recovery experiment.** During `COASTING`, prompt MobileSAM with the Kalman-predicted box to recover the mask. Guards, because a prompted segmenter will happily segment an empty hand:
- the recovered mask must pass grip, mask-overlap, area-ratio and appearance-similarity checks;
- at most 3 consecutive recoveries;
- `origin: "recovered"`, evidence weight 0.5, and recovered frames **never extend `last_reliable_frame`**.
Alternative: Cutie/XMem as gap filler (propagated masks are not independent evidence of presence; mark `origin: "propagated"` and weight accordingly).

**G7.** Backend recommendation with a Pareto table (quality vs latency vs VRAM), written decision log, and tests proving that the tracker consumes each backend through the same `Candidate` adapter.

---

### Phase 8 — Service integration, shadow mode, rollout

**8.1 Flags and CLI.** `--tracker legacy|motion|shadow`, `--tracker-config tracker.yaml`, `--dump-candidates`, `--from-candidates`. Service env: `SEGMENTATION_TRACKER_MODE` (default `legacy`), `SEGMENTATION_TRACKER_YAML`.

**8.2 Shadow mode.** Run legacy for the response and motion mode in parallel; persist the shadow result as `roi_tracking_shadow.json` next to the normal output only when `persist_to_minio=true` and `dry_run=false`; log per-chunk diffs (final-state change, track count change, reasons). Never affects `status`, `tracking_json`, `roi_fp_review_json`.

**8.3 Failure handling.** If the motion tracker throws, fall back to legacy for that request, set `parameters.tracker.fallback_used=true`, increment a metric. Do not persist partial output.

**8.4 Parameters/metadata.** `parameters.tracker = {version, mode, config_hash, calibration_hash, backend, fallback_used}`.

**8.5 Prometheus** (port 9109): `kanvis_seg_tracker_fallback_total`, `kanvis_seg_tracks_total{outcome=confirmed|ghost|dropped}`, `kanvis_seg_final_state_total{state,reason}`, `kanvis_seg_review_flags_total{flag}`, `kanvis_seg_stage_seconds{stage}` (histogram), alert on jumps in `disappeared`, `weak_evidence`, `no_hands`, phone flags, fallback rate, p95 latency.

**8.6 Rollout.**
1. Offline shadow on recorded sessions.
2. A/B on identical clips; manual review of every disagreement.
3. Controlled pilot with manual review (volume and rollback trigger: Q6).
4. Gradual ramp, only while false-concealment and missed-concealment metrics stay within agreed limits.
5. Rollback = flip `SEGMENTATION_TRACKER_MODE=legacy` (no rebuild).

**8.7 Docker/MinIO smoke tests** (`smoke_grpc.sh`, `smoke_minio.sh`, overlap span case) pass with both modes; image rebuild documented (code change ⇒ rebuild).

**G8.** All gates G1–G7 met on the **test** split; service contract tests green; shadow run over real sessions shows no unexplained regression; owner sign-off.

---

### Phase 9 — *Optional* learned candidate verifier

Start only when labelled candidates reach the low thousands (including several hundred ghosts) across multiple sessions.

- Task: binary classifier "real held object vs ghost" on candidates/tracklets.
- Step 1: gradient-boosted trees on existing hand-crafted features (grip, overlaps, co-motion, torso/clothing features, appearance statistics, kinematics). CPU-only.
- Step 2: add a frozen small-backbone embedding of the palm-aligned crop (e.g. a MobileNet/DINOv2-small class model) + logistic regression head.
- Compare against the rule-based ghost filter **at fixed recall**; evaluate with session-grouped CV; export small and CPU-friendly.
- Also test whether the same embedding improves appearance association over the HSV histogram.

**G9.** Adopt only if it beats the rule-based filter on the test split at equal recall, without raising latency materially.

---

## 6. Output schema additions (all additive; `roi_fp_review` untouched)

```json
{
  "parameters": {
    "tracker": {
      "version": "mot-0.1.0", "mode": "motion", "config_hash": "…",
      "calibration_hash": "…", "backend": "sam3", "fallback_used": false
    }
  },
  "objects": [{
    "id": 1,
    "confidence": 0.62,
    "track_confidence": 0.71,
    "track_confidence_min": 0.44,
    "visible_fraction": 0.92,
    "n_visible": 12,
    "flags": ["short_grasp_exception"],
    "final_state": "disappeared",
    "final_state_reason": "pocket_gesture",
    "final_state_confidence": 0.66,
    "review_flags": [],
    "last_reliable_frame": 12,
    "timeline": [{
      "frame": 5, "t": 0.4167, "hand": "left", "roi": [0,0,0,0],
      "origin": "detection",
      "predicted": false, "tier": 1,
      "velocity": [1.8, -0.4], "track_confidence": 0.74
    }]
  }],
  "summary": {
    "aggregation": { "used_object_ids": [1], "excluded_object_ids": [2], "excluded_reasons": {"2": "ghost_suspect"} }
  }
}
```

Rules: `origin ∈ {detection, predicted, recovered, propagated}` (extends the existing value set); predicted/recovered frames never count in `frames_visible`, `frames_in_hand`, coverage or `last_visible_frame` (keep legacy semantics for those scalars); `--summary` drops `timeline[]` as today. Add a JSON-Schema test proving that every pre-existing key keeps its type and meaning.

---

## 7. Configuration (`tracker.yaml`; all values *initial*)

```yaml
tracker:
  mode: legacy                  # legacy | motion | shadow
  topk_per_hand: 3
  motion:
    coupling: true              # palm-coupled prediction (A3)
    sigma_a_held: 150           # px/s^2
    sigma_a_free: 1500
    sigma_palm: 3               # px
    sigma_size: 0.06
    meas_sigma_min_px: 2
    meas_sigma_area_frac: 0.10
  association:
    gate_chi2: 9.21             # chi2(2 dof, 0.99)
    gate_px_floor_palm_radii: 1.0
    area_ratio_max: 2.4
    vjump_px: 140
    vjump_px_two_hands: 220
    handover_palm_dist_radii: 1.8
    weights: {pos: 0.35, iou: 0.15, area: 0.15, app: 0.15, hand: 0.20}
    c_max: 0.70
    tier2: {enabled: true, grip_min: 0.20, c_max: 0.55, reach_palm_radii: 2.5}
  lifecycle:
    n_confirm: 2                # 3 for SAM3
    evidence_confirm: 1.0
    coast_max: 12               # frames; <= hueco_max (45)
    tentative_drop_after: 2
    short_grasp_exception: true
  ghost:
    palm_speed_min_px: 4
    co_motion_min: 0.30
    hip_zone_fraction: 0.80
    torso_rel_motion_eps: 0.05
    clothing_sim_max: 0.80
  hand_state:
    grip_thr: 0.35
    grip_scale: 0.08
    lambda_both: 1.0
    lambda_free: 1.5
    lambda_swap: 2.0
    allow_pose_swap_bridge: true
    frames_traspaso: 3
  confidence:
    alpha: 0.3
    rho_predicted: 0.85
    weights: {det: 0.35, grip: 0.30, mask: 0.20, motion: 0.15}
    calibration_file: null
  final_state:
    unsupported_disappearance_policy: legacy   # legacy | flag_only | neutral
    reliability_theta: 0.35
    clip_theta: 0.30
    extrapolate_container_frames: 0            # 0 = off
```

---

## 8. Testing strategy

**Unit tests** (`tests/`):
- `test_mot_kalman.py`: object with constant palm offset under fast palm motion → coupled prediction error ≪ image-space CV; free-flight after release; covariance growth during coasting; irregular `dt`.
- `test_mot_association.py`: two objects crossing; hand-over L→B→R keeps one id; opposite-hand match blocked when hands are far apart; tier-2 cannot birth; duplicate mask does not spawn a second track.
- `test_mot_lifecycle.py`: static hip blob never confirmed; short true grasp confirmed retroactively; coast limit independent of confidence.
- `test_hand_viterbi.py`: L→B→R path; 1-frame pose-swap blip suppressed; swap flag permits direct L↔R; gaps preserve state.
- `test_ghost_features.py`: `co_motion` ≈ 1 for held, ≈ 0 for static; undefined with < 3 moving pairs; clothing similarity.
- `test_final_state_reasons.py`: each reason code reachable; `fallback_else` is flagged; clip aggregation excludes ghosts; `legacy` policy reproduces golden `final_state`.
- `test_pose_prep.py`: RTS smoothing, interpolation flags, swap detection, `source_index` mapping.
- `test_schema_compat.py`: `roi_fp_review` whitelist unchanged; all legacy `tracking.json` keys preserved; additive keys validate.
- `test_determinism.py`: same inputs ⇒ same output.

**Integration:** golden regression on a handful of clips in legacy mode (bit-exact); replay from cache equals live run; Docker/MinIO smoke tests in both modes; overlap-span case; `no_hands` gate and `skipped` status.

**Synthetic generator** for trajectories (reach, grasp, hand-over, release, occlusion, ghost blob) so tracker logic can be tested without video.

---

## 9. Release gates and statistics

- **Comparison method:** paired per-clip differences, 10 000-resample bootstrap, 95 % CI; report counts as well as rates; sessions never shared between dev and test.
- **A gate passes when** (a) target metrics improve in point estimate, (b) protected metrics do not regress beyond tolerance, (c) no catastrophic clip (baseline recall ≥ 0.5 → new < 0.2) is unexplained, (d) the report lists every failure case reviewed.
- **Protected metrics and tolerances:** grasp-frame recall −3 points max (spec criterion); no increase in false concealment rate or missed concealment rate; deposit accuracy non-inferior; no bystander reassignment in multi-person clips; identity retention on hand-over non-inferior.
- **Numeric thresholds beyond the spec's 3-point rule are fixed after Phase 0 baseline is measured**, not before.
- **Ops budget** (latency and VRAM on the production GPU): provided by the owner (Q2); tracker CPU cost must stay negligible relative to detection.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Person mask removes a protruding object or shifts detector scores | Phase 1 variants V2–V5; palm-disc expansion; recall by position |
| Wrist jitter or L/R swap corrupts palm-coupled prediction | RTS smoothing; `σ_p` in Q; CV fallback when palm unreliable; swap flag; ablation A2 vs A3 |
| Co-motion misjudges grasps made with the palm static (reach-and-grab) | Co-motion is *undefined* with < 3 moving pairs; other ghost cues only fire together; retroactive exception for departure from torso |
| Tier-2 extends ghost tracks | Tier-2 cannot birth, requires palm reach, marked `weak`, never extends `last_reliable_frame` |
| Recovered masks on empty hands | Guards in 7.3; evidence weight 0.5; no extension of reliability |
| Overfitting hyper-parameters to ~43 clips | Dev/test split by session; coarse grids; paired CIs; frozen test |
| Calibration not transferable across backends | Per-backend calibration; version-hash recorded |
| Final-state change harms C3 | Policy `legacy` by default; reason codes first; owner decision for `neutral` |
| Backends diverge | Single `Candidate` adapter and shared tracker/decision code |
| Big-bang risk | Ablation ladder; flags; shadow; rollback by env var |
| Cache drift (stale cached observations) | Cache keyed by code rev + config hash; CI check that replay equals live on sample clips |

---

## 11. Open decisions for the owner (defaults let development proceed)

| # | Question | Default assumption until answered |
|---|---|---|
| Q1 | Who labels, and how many frame-level clips can be produced? | ≥ 30 stratified clips frame-level; all clips clip-level; 20 % double-labelled |
| Q2 | Latency and VRAM budget on the production GPU? | Do not exceed the current SAM 3 service numbers; tracker adds < 5 % |
| Q3 | Represent uncertainty by a schema change (`c2_roi_fp_review_v2`) or by flags only? | Flags in `tracking.json` only; `roi_fp_review` unchanged; policy `legacy` |
| Q4 | Why was SAM 3 chosen for the service? Is any backend mandatory? | No hard requirement; backend decided by Phase 7 |
| Q5 | Will C3 or other consumers read `track_confidence` / `final_state_confidence`? | Internal/diagnostic only; semantics documented; no downstream gating |
| Q6 | Pilot volume and rollback trigger? | Shadow first; pilot on a small manually reviewed set; rollback if false-concealment or missed-concealment rate exceeds baseline by an agreed margin |
| Q7 | Should object identity persist across chunks (beyond `overlap_half`)? | Out of scope; ids are per request |
| Q8 | Is the pose from C1 always available in the service? | Use C1 when present; YOLO-pose otherwise (as today) |

---

## Appendix A — Core pseudo-code

**A.1 Tracker main loop (forward pass)**

```python
def run_tracker(frames, hands, cfg):
    tracks, finished = [], []
    for t in frames:
        dp = palm_displacement(hands, t)                       # smoothed pose
        for trk in tracks: trk.predict(t, dp, coupled=trk.coupled_to_visible_palm(hands, t))
        cands = candidates_topk(t, cfg.topk_per_hand)
        t1 = [c for c in cands if c.tier == 1]; t2 = [c for c in cands if c.tier == 2]

        M1 = assign(tracks, t1, cfg, tier=1)                    # Hungarian + c_max
        free_tracks = [k for k in tracks if k not in M1.matched and k.state in (CONFIRMED, COASTING)]
        M2 = assign(free_tracks, [c for c in t2 if reachable(c, hands, cfg)], cfg, tier=2)

        for trk, cand, w in M1.pairs + [(a, b, "weak") for a, b in M2.pairs]:
            trk.update(cand, weak=(w == "weak"))
        for cand in t1:
            if cand not in M1.matched_cands and not duplicate(cand, tracks):
                tracks.append(Track.birth(cand))
        for trk in tracks:
            if not trk.updated_this_frame: trk.miss(cfg)       # COASTING / drop tentative
            trk.promote_or_end(cfg)
        enforce_one_object_per_hand(tracks)
        finished += [k for k in tracks if k.state == ENDED]; tracks = [k for k in tracks if k.state != ENDED]
    return finished + tracks
```

**A.2 Offline post-processing**

```python
def finalize(tracklets, hands, cfg):
    for k in tracklets: k.smooth_rts()
    for k in tracklets: k.retro_confirm(cfg)
    objects = link_tracklets(tracklets, hands, cfg)             # Hungarian tail→head
    objects = [o for o in objects if not is_ghost(o, hands, cfg)]   # logged with reason
    for o in objects: o.hand_path = decode_hand_state(...)      # Phase 4
    return renumber(objects)
```

**A.3 Co-motion**

```python
def co_motion(center, palm, palm_speed_min=4.0):
    dc, dp = np.diff(center, axis=0), np.diff(palm, axis=0)     # consecutive VISIBLE frames only
    m = np.linalg.norm(dp, axis=1) > palm_speed_min
    if m.sum() < 3: return None
    slope = (dc[m] * dp[m]).sum(1) / (dp[m] ** 2).sum(1)
    return float(np.median(slope))                              # ≈1 held, ≈0 static blob
```

---

## Appendix B — Ground-truth label schema

```json
{
  "clip": "a_clip_r35_frames_chunk_002",
  "session_id": "…", "split": "dev",
  "scenarios": ["S4"],
  "clip_labels": {
    "final_state": "disappeared",
    "final_container": "pocket",
    "holds_object": {"left": true, "right": false},
    "object_category": "botella",
    "phone_present": false,
    "ambiguous": false,
    "note": ""
  },
  "frame_labels": [
    {
      "frame": 7,
      "hands": {
        "left":  {"holding": true,  "object_id": 1, "box": [x1,y1,x2,y2], "mask_rle": null},
        "right": {"holding": false, "object_id": null, "box": null, "mask_rle": null}
      },
      "handover": false
    }
  ],
  "pipeline_objects_review": [
    {"pipeline_object_id": 2, "ghost": true, "ghost_type": "hip_blob"}
  ]
}
```

---

## Appendix C — Glossary (Spanish code names → English)

| Code | English |
|---|---|
| `mano`, `muñeca`, `palma` | hand, wrist, palm |
| `izquierda` / `derecha` / `ambas` | left / right / both (of the person) |
| `pista`, `tramo` | track, tracklet segment |
| `agarre` | grip |
| `contenedor` / `identificador` | container / scene identifier |
| `carrito`, `cesto`, `bolsa`, `bolso`, `mochila`, `bolsillo`, `celular`, `botella` | cart, basket, shopping bag, handbag, backpack, pocket, mobile phone, bottle |
| `ancla` | session anchor |
| `traspaso` | hand-over |
| `suelta`, `reagarre`, `cambio_de_mano` | releases, regrasps, hand_change |
| `mascara_persona`, `mascara_busqueda` | person mask, search mask |
| `hueco_max`, `hueco_parpadeo` | max gap, blink gap |
| `MERCANCIA_MANO` | merchandise searched only in the wrist crop (`botella`, `celular`) |

---

*End of document.*
