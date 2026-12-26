# Indian Sign Language Interpreter — Product, Research and Agent Build Specification

**Document type:** Product definition, technical research brief, architecture proposal and reusable AI-agent handoff  
**Research cut-off:** 26 December 2026  
**Primary product:** Browser-based web application  
**Desktop product:** Windows `.exe` packaged from the shared application  
**Mobile native application:** Separate future deliverable; not part of current implementation scope  
**Primary source language:** Indian Sign Language (ISL)  
**Primary direction:** ISL video → spoken-language text → generated speech  
**Status:** Research-backed proposal. Architecture and implementation choices remain open until reviewed and accepted by the user.

---

> **Revision 2026-12-26.** An independent review has been merged into this document. Original text is preserved. Blocks marked **Review 2026-12-26** override the text they annotate. Verdicts are **reviewer recommendations**: they become binding only when the user approves them in `DECISIONS.md`. Source tags `[R#]` resolve in section 18. Where sources are secondary or preprints, section 18 says so.

---

# 0. Instructions to every AI agent reading this document

This document is the authoritative starting context for the project. Read it completely before proposing code, changing architecture, selecting datasets, or implementing a feature. Do not interpret a proposal in this document as an accepted implementation decision. The product definition and feature requirements describe what the system is expected to do. The technical sections describe candidate ways to achieve those requirements. Keep these two layers separate.

Your first responsibility is to understand the product, independently verify important technical claims against current research and official documentation, and identify weaknesses, missing requirements, licensing risks, unsupported assumptions, and better alternatives. Do not blindly follow a named library or architecture because it appears here. Research whether a newer, more accurate, faster, safer, more maintainable, or more suitable approach exists when you work.

Do not begin substantial implementation merely because you have read this file. First return a research/design review containing: (1) your understanding of the product, (2) proposals you recommend accepting, (3) proposals you recommend modifying, (4) proposals you reject, (5) newly discovered alternatives, (6) unresolved questions that materially affect design, and (7) evidence and sources. Wait for the user to approve the resulting decisions before making irreversible architectural choices. The user may separately instruct you to implement an already approved feature.

## 0.1 Proposal-status protocol

Every architecture, library, dataset, model, method, or design decision discussed by an agent must carry one of these explicit labels:

- **`[PROPOSED]`** — a candidate that has not been approved.

- **`[REVISED]`** — reviewer keeps the intent but changes the approach; the change and reason are recorded next to it.
- **`[ACCEPTED]`** — explicitly approved by the user or recorded in the decision log. Do not assign this merely because you prefer the option.
- **`[REJECTED]`** — deliberately ruled out. Include the exact reason, supporting evidence, requirement it failed, and the selected or candidate alternative.
- **`[NEEDS-VALIDATION]`** — promising but lacking adequate experimental, licensing, compatibility, or user validation.
- **`[BLOCKED]`** — cannot safely proceed until a named dependency, permission, dataset, or decision is obtained.

When rejecting a proposal, use this format:

```text
[REJECTED] Proposal name
Reason: The precise technical, legal, product, performance, or usability reason.
Evidence: Sources, measurements, test results, or missing evidence.
Requirement affected: The product requirement that this proposal fails.
Alternative: The replacement proposal, or the experiment required before choosing one.
Consequences: What changes in scope, cost, performance, or dependencies.
```

Never silently delete a proposal or rewrite another agent's decision. Preserve earlier decisions and add a dated entry to the decision log. If agents disagree, record both positions, their evidence, and the experiment that would resolve the disagreement.

## 0.2 Feasibility and ambition rule

Do not dismiss a desired capability by saying it is “impossible” without defining the exact operating conditions, reviewing research, and testing feasible alternatives. Investigate difficult requirements through experiments, staged approximations, alternative representations, and combinations of methods. At the same time, do not promise perfect recognition, 100% precision, perfectly grammatical translation, or zero latency. These are aspirations, not responsible engineering guarantees. Define the conditions under which performance is measured, report failures as well as successes, and never disguise an untested claim as a result.

## 0.3 Source and research rules

Use current primary research, peer-reviewed work, official dataset pages, model cards, licences, and official framework documentation wherever possible. For commercial decisions, inspect the actual licence and obtain written permission when terms are unclear. Publicly viewable, downloadable, or free resources are not automatically authorised for copying, model training, redistribution, or commercial use.

For every major recommendation, state what is known, what is inferred, and what still needs verification. Record publication dates and distinguish a paper's publication date from the date of its experiments or dataset release. Do not compare benchmark numbers from different datasets or evaluation protocols as if they were directly comparable.

## 0.4 Coding rules after approval

Build features as separate, testable modules with explicit inputs, outputs, ownership, and acceptance criteria. Avoid coupling camera capture, visual tracking, sign recognition, sentence translation, text-to-speech, and speech-to-text into one untestable component. Keep model interfaces versioned. Preserve reproducibility for data processing, training, evaluation, and export. Do not upload raw camera footage by default. Do not collect or retain signing video without clear, informed, opt-in consent.

---

## 0.6 Review verdict (2026-12-26)

**The product goal stands. The path to it must change.** Open-domain, continuous ISL-to-sentence translation cannot be delivered from today's public data. Published ISL pose-to-text results on iSign are BLEU-4 0.55 to 3.43 [R3], and a September 2026 study reports 0.19 to 0.30 [R4] (different setups; do not compare them with each other). Output at that level misrepresents the signer. Isolated-sign recognition is far stronger: about 90% top-1 with unseen signers over 489 classes [R2].

| # | Change | Verdict |
|---|---|---|
| 1 | Release by capability levels (L1 sign, L2 phrase, L3 constrained sentence, L4 open translation) instead of one translation model | REVISED |
| 2 | Landmark-first temporal model leads; RGB multi-stream becomes an ablation; gloss-free translation is a research track | REVISED |
| 3 | Online sliding-window recognition over a sign dictionary [R9] is the first live method; CTC follows when continuous annotation exists | REVISED |
| 4 | Own weights, random initialisation, plus our own self-supervised pretraining; external sign checkpoints only as comparisons | REVISED (needs approval) |
| 5 | Same landmark extractor, version and normalisation for training and runtime | NEW |
| 6 | Splits disjoint by signer **and source video**; row-level splits have leaked badly [R7] | REVISED |
| 7 | No backend, database or cloud inference in Release 1 | REVISED |
| 8 | Piper is not a bundled default: its maintained line is GPL-3.0 [R17] | REJECTED |
| 9 | Build consent and data handling to DPDP obligations that start 13 May 2027 [R18] | NEW |
| 10 | New sign-level ISL resources (December 2026 preprints) change the data plan [R1][R2] | NEW |

**Capability levels and exit gates** (thresholds are `[PROPOSED]`):

| Level | User can | Data | Exit gate (unseen signers) |
|---|---|---|---|
| L1 | Sign one word at a time, with pauses; hear it | INCLUDE-50, then INCLUDE-263 [R8] | top-1 ≥ 85%, false acceptance ≤ 5% at the chosen abstention threshold |
| L2 | Sign several words naturally; fingerspell and use numbers | L1 + own consented recordings | sign error rate ≤ 25% on phrase test set |
| L3 | Get grammatical English for an in-domain sign sequence | L2 + reviewed gloss-to-English pairs | Deaf reviewer rates meaning preserved in ≥ 80% of test phrases; no polarity errors accepted silently |
| L4 | Open-domain continuous translation | iSign-class corpora + L2/L3 | research track; no release claim until human evaluation passes |

A level ships only when its gate passes. The interface states the current level and vocabulary.

---

# 1. Project synopsis — what we are building

We are building a privacy-conscious, real-time **Indian Sign Language Interpreter** delivered primarily as a responsive website and packaged from the same application as a Windows desktop `.exe`, whose central purpose is to let an ISL signer communicate with a person who may not understand sign language by signing naturally in front of an ordinary computer or phone camera and having the system recognise the continuous signing, interpret its linguistic meaning rather than merely label isolated hand gestures, display a readable translation in the selected spoken language, and speak that translation aloud through the device; the complete product will include guided onboarding and camera-permission handling, live camera preview and framing-quality assistance, continuous capture, recognition of both hands and fine hand configurations together with relevant arm, upper-body, head, face, gaze and non-manual grammatical information, detection of when signing begins and when a phrase or conversational turn is complete, temporal segmentation and recognition of connected sign sequences, support for fingerspelling, numbers, names, regional variants and signs not yet known to the model, a linguistic representation and context-aware sentence translation layer that respects ISL grammar and does not mechanically substitute English words, incremental transcript updates, confidence estimation and an honest uncertainty or clarification flow when visual evidence is insufficient, configurable text-to-speech with voice and language controls, a conversation workspace with turn history and optional correction, privacy controls and local-first inference wherever supported, a separate voice-to-text companion mode for a speaking conversation partner, and a separately scoped future text-to-ISL capability; the system will be designed as independent but interoperable modules so that the browser can capture and process video locally, the sign-language model can be trained and evaluated independently in Python, the web interface can communicate with a backend for accounts, configuration, consented feedback and model management, and a Windows desktop application can later package the same user experience through a desktop shell, while all model architectures, libraries, datasets, deployment strategies and optimisation methods remain research proposals until they are independently checked and experimentally selected. The core model is to be our own ISL recognition and translation model trained from approved data and annotations rather than an off-the-shelf sign-language translator; general-purpose visual landmark tools may be evaluated as preprocessing components, but they must not be misrepresented as our trained ISL model. The project aims for increasingly natural, continuous and low-latency communication under clearly stated camera, language, signer and environment conditions, and it must be evaluated with Deaf/native ISL signers rather than judged only by a visually impressive demo or conventional machine-learning accuracy score.

---

# 2. Product definition and boundaries

## 2.1 The problem

A person who communicates through ISL may need to interact with someone who does not understand ISL. Dictionary-style demonstrations and isolated gesture classifiers can show or identify individual signs, but they do not by themselves provide dependable, continuous, context-aware interpretation of natural signing. Real signing uses handshape, movement, location, orientation, both hands, facial expression, head movement, body posture, spatial reference, fingerspelling, and linguistic context. A useful interpreter must connect these cues across time, understand the signed utterance, generate a spoken-language sentence, and make the result available as text and speech.

## 2.2 Intended user experience

A user opens the website, chooses the source-language profile and output language, grants camera access, positions themselves so the camera can see the required signing region, and starts an interpreter session. The application provides live visual feedback and a clear indication of whether the camera can see the hands and other relevant cues. When the user signs, the system detects signing activity, interprets the continuous sequence, updates the transcript, and speaks a completed or sufficiently stable translation. The user can stop speech, repeat it, edit or correct an inaccurate output, clear the session, and choose whether any correction may be shared for research. The other person can optionally respond by speaking, with their speech transcribed in a **separate speech-to-text mode**. Sign-to-speech is the primary product pipeline; speech-to-text is an independent companion pipeline; text-to-sign is a further independent research and product direction.

## 2.3 Current scope

**In scope:** A web-first ISL-to-text-and-speech application, real-time or near-real-time camera processing, a custom-trained ISL recognition/translation model, model evaluation, accessible responsive UI, privacy controls, a Python training/backend environment, and a path to a Windows desktop package using the same application code.

**Separate but planned module:** Speech-to-text for a conversation partner. It has its own audio capture, recognition, transcript and settings. It may exchange text with the conversation workspace, but it must not be embedded into the sign-recognition model.

**Separate future direction:** Text or speech transcript to ISL representation and visual sign output. This requires its own language-to-ISL translation and sign-production system, including a validated sign representation and potentially an animated signer. It is not a substitute for, or a component required by, the primary ISL-to-speech capability.

**Not in current scope:** New gloves, wristbands, EMG, IMU, smart glasses, wearable camera products, or other custom hardware. Do not spend current development effort on wearable hardware. The current capture source is the ordinary camera already available on the user's device.

## 2.4 What “build our own model from scratch” means

The core ISL sequence-recognition and translation model must be designed and trained by us, with randomly initialised task-model weights unless the user approves a different research experiment. Do not take a pretrained ISL/ASL sign-translation model and present fine-tuning as a model built from scratch. General-purpose libraries, training frameworks, tokenizers, video decoders, and optional general-purpose hand/face/body landmark detectors may be used as engineering components, subject to explicit proposal and licence review. They do not count as our ISL translation model. If the requirement is interpreted to mean that every neural network, including the visual landmark detector, must also be trained from random initialisation, treat that as a separate and substantially larger research requirement requiring annotated visual data for hand, face and body localisation.

> **Review 2026-12-26 — [REVISED]** Keep "our weights, our training". Add self-supervised pretraining **of our own encoder** on unlabelled pose sequences; this keeps the originality claim while addressing data scarcity, which pretraining work shows is decisive [R10][R11]. Importing sign checkpoints is allowed only as a labelled comparison experiment: Uni-Sign weights are reported as CC BY-NC 4.0 [R11], and BSL corpus BOBSL is non-commercial [R23]. Generic landmark detectors (MediaPipe) remain acceptable preprocessing, disclosed as such.

## 2.5 Language scope

The initial source language is Indian Sign Language. The initial spoken-language output must be explicitly selected before model/data work is finalised. English is a practical baseline for available sentence-pair resources; Hindi and Marathi may be added as target-language outputs when suitable parallel text, native-speaker evaluation and translation quality are available. Do not imply that English, Hindi and Marathi outputs are supported merely because a UI selector exists. A language is “supported” only when the complete recognition, translation, text rendering and speech output path has been tested.

---

> **Review 2026-12-26 — [ACCEPTED]** English is the only Release 1 output. Hindi and Marathi are later, separately tested translation steps from reviewed English or gloss output, never UI-only options. INCLUDE was recorded at one school in Chennai [R8], so L1 must say its vocabulary is not all regional ISL; users in Maharashtra and elsewhere may sign words differently.

---

# 3. Core principles and non-negotiable requirements

1. **Language, not gesture toy:** Treat ISL as a natural language with its own grammar and regional variation. Do not equate an isolated hand-pose label with successful translation.
2. **Continuous signing:** Design for connected signing and sentences without requiring users to pause after every sign. Phrase-boundary detection is a real product requirement.
3. **Multi-cue understanding:** Hand configuration and movement are essential, but face, head and body information may change grammatical meaning. A hand-only baseline may be useful for comparison, not the assumed final solution.
4. **Signer-independent evaluation:** Test on signers excluded from training. A random clip split that places the same signer or recording session in both train and test sets is insufficient evidence of generalisation.
5. **Honest uncertainty:** When evidence is missing, occluded, ambiguous, out of vocabulary, or outside the supported domain, ask for repetition, show uncertainty, or abstain rather than invent a fluent sentence.
6. **Low latency with linguistic completeness:** Stream useful partial information when possible, but do not speak unstable guesses. Measure recognition delay, phrase-finalisation delay and audio-start delay separately.
7. **Local-first privacy:** Camera streams should stay on the device by default. Uploads for debugging, model improvement or annotation require a separate, informed, revocable choice.
8. **Human-led language validation:** Deaf/native ISL signers and qualified ISL linguists must help define vocabulary, annotate data, validate translations and assess user experience.
9. **Separation of concerns:** Capture, perception, activity detection, sequence recognition, linguistic translation, uncertainty, transcript, TTS, STT and text-to-sign remain independently testable modules.
10. **Evidence over claims:** Report WER, BLEU or other metrics only with their dataset, split, language, evaluation code and limitations. A single “accuracy” number cannot represent full sign-language translation quality.
11. **No absolute guarantees:** 100% accuracy, 100% translation precision and zero latency are not accepted as guaranteed requirements. Define ambitious targets and improve through measurable experiments.
12. **Accessible and respectful design:** Do not assume all Deaf people use the same language, dialect, device, communication preference or literacy profile. Involve intended users in product decisions.

---

# 4. End-to-end product flow

The primary sign-to-speech flow is:

```mermaid
flowchart TD
    A[Open interpreter] --> B[Choose ISL and spoken output language]
    B --> C[Grant camera permission]
    C --> D[Camera and framing check]
    D --> E[Start signing session]
    E --> F[Live visual capture]
    F --> G[Hand, face and body perception]
    G --> H[Signing activity detection]
    H --> I[Continuous temporal sequence buffer]
    I --> J[Sign recognition and alignment]
    J --> K[ISL linguistic/context representation]
    K --> L[Spoken-language sentence translation]
    L --> M{Confidence and completeness acceptable?}
    M -- No --> N[Show uncertainty or request repetition]
    M -- Yes --> O[Update transcript]
    O --> P[Text-to-speech]
    P --> Q[Conversation turn and optional correction]
    Q --> E
```

The separate speech-to-text companion flow is:

```mermaid
flowchart TD
    A[Conversation partner selects speech-to-text mode] --> B[Microphone permission and audio check]
    B --> C[Audio capture]
    C --> D[Voice activity and speech segmentation]
    D --> E[Automatic speech recognition]
    E --> F[Transcript and optional cleanup]
    F --> G[Display text in conversation workspace]
    G --> H[Optional later connection to text-to-ISL]
```

The future text-to-ISL direction is a separate flow:

```mermaid
flowchart TD
    A[Typed text or approved speech transcript] --> B[Meaning and context analysis]
    B --> C[ISL linguistic planning]
    C --> D[ISL gloss or validated intermediate representation]
    D --> E[Movement, timing and non-manual expression generation]
    E --> F[ISL signer/avatar rendering]
    F --> G[Native signer validation]
```

---

# 5. Feature catalogue — ordered from first user interaction to the complete system

## Important note about technical proposals

The feature description defines the user-facing requirement in plain language. The technical research beneath it is a separate set of **proposals only**. These methods, architectures, libraries and techniques are not approved implementation choices. The agent must first understand the feature's purpose, then independently research and compare the proposed methods, identify better candidates, test compatibility and select the best-supported approach with the user's approval. Do not let a technical proposal change or narrow the plain-language product requirement without documenting the trade-off.

Each feature is written to be independently copied into a separate agent session. An agent receiving only one feature must still read this product synopsis and relevant shared principles, and must preserve the feature ID, input/output contract, dependencies and acceptance criteria.

## F01 — First-time setup and language preferences

> **Review 2026-12-26 — [ACCEPTED]** Guest-first, local storage only, no account. Capability registry is generated from the model manifest, so the UI cannot advertise an unsupported language or word.

**Feature definition**

The application must guide a new user through the minimum setup required to use the interpreter. The user must be able to identify that the source language is Indian Sign Language, choose the spoken language into which their signing should be translated, choose a preferred voice where available, and select basic preferences such as text size, interface language, speech speed and whether translations are spoken automatically or only after confirmation. Setup must explain why camera access is needed, what information is processed, whether video is stored, and how the user can stop or clear a session. The goal is to make the product understandable without technical knowledge, while ensuring the application never claims support for a language or feature that has not passed validation. The output is a saved preference profile that can be changed at any time; non-essential setup must be skippable.

**Technical research proposals — not decisions**

1. **Progressive onboarding:** Introduce only settings required for the next action, while exposing advanced settings separately. Use it to reduce setup friction without hiding privacy or language choices.
2. **Typed preference schema:** Represent language, voice, caption, auto-speech, privacy and accessibility settings as validated structured preferences. Use it to keep web and desktop settings consistent.
3. **Capability-aware configuration:** Show a setting as available only when the selected browser, operating system, voice engine or model actually supports it. Use it to avoid non-functional language/voice promises.

**Other candidates:** Guest-first use; optional account synchronisation; local-only preference storage; account-backed settings; device capability discovery; guided accessibility setup; first-run privacy receipt.

**Inputs:** User choices, browser/device capabilities and available language/voice configuration.  
**Outputs:** Validated preference profile and accurate list of enabled capabilities.  
**Dependencies:** Product language policy, supported-language registry and privacy policy.  
**Acceptance criteria:** A user can complete or skip setup, change preferences later, and cannot select a falsely advertised language or voice.

## F02 — Camera permission and signing-area check

> **Review 2026-12-26 — [REVISED]** Add signer selection when several people are visible, and a left/right self-test (raise your right hand). Preview is mirrored by CSS only; the model always receives unmirrored frames. Readiness is computed from landmark presence, hand pixel size and frame timing.

**Feature definition**

Before a signing session begins, the application must help the user make sure the camera can see the information needed to understand their signing. It must show a live preview and provide clear feedback when one or both hands are outside the image, when hands are too small or blurred, when the face or upper body is missing where those cues are required, or when lighting and framing are unsuitable. The user must be able to choose an available camera, mirror the preview for comfortable self-view without accidentally reversing the model's coordinate meaning, and retry permission if access was denied. The goal is to prevent avoidable recognition errors caused by poor capture conditions and explain what the user should adjust. The output is a readiness state and simple guidance such as moving farther back, improving light or repositioning the camera.

**Technical research proposals — not decisions**

1. **Camera capability and permission handling:** Use browser camera APIs with explicit permission states, device enumeration and secure-context checks. Use them to request, release and switch cameras safely.
2. **Landmark-based framing score:** Evaluate whether required hand, face and body landmarks are visible and sufficiently stable. Use it to provide useful readiness feedback.
3. **Image-quality assessment:** Evaluate blur, exposure, occlusion and effective hand resolution. Compare rule-based scores with a small learned quality model.

**Other candidates:** Hand bounding-box coverage; face visibility scores; silhouette/segmentation checks; auto-exposure hints; multi-camera selection; camera-specific calibration profiles; low-light warnings; mirrored/non-mirrored test cases.

**Inputs:** Live camera frames, camera metadata and active language/model profile.  
**Outputs:** Preview, permission state, camera selection and capture-readiness feedback.  
**Dependencies:** F01 and F04.  
**Acceptance criteria:** Permission errors are clear, missing hands are identified in the supported framing, camera is released when stopped, and an unready camera is not reported as ready.

## F03 — Live signing session

> **Review 2026-12-26 — [ACCEPTED]** Single-slot "latest frame" queue into a worker; drop, never queue. `requestVideoFrameCallback` with a `requestAnimationFrame` fallback. Carry capture timestamps through every stage.

**Feature definition**

The user must be able to start, pause, resume and end an interpreter session through a clear interface. While active, the application must capture the live camera feed, show the signer what the camera sees, indicate whether the system is observing or processing a likely sign sequence, and provide a reliable stop control. The user should not have to record and upload a video after every sentence. The goal is direct conversation: the signer signs, the system interprets, and the other person hears or reads the result. A session must end cleanly, release camera resources, stop pending speech when requested, and give the user control over transcript retention.

**Technical research proposals — not decisions**

1. **Browser live-media capture:** Use browser media capture APIs after a user gesture and explicit permission, without creating a permanent recording by default.
2. **Frame scheduling and back-pressure:** Process frames at a controlled rate and discard obsolete frames when inference falls behind instead of building an ever-growing queue.
3. **Worker-based processing:** Move expensive frame and model work away from the UI thread to keep controls, preview and accessibility interactions responsive.

**Other candidates:** `requestVideoFrameCallback`; WebCodecs `VideoFrame`; `OffscreenCanvas`; Web Workers; transferable typed arrays; worker pools; adaptive frame sampling; camera lifecycle state machine; explicit cancellation tokens.

**Inputs:** User session command, camera stream and preferences.  
**Outputs:** Active session state, live preview and controlled stream of frames/features.  
**Dependencies:** F01, F02 and F04.  
**Acceptance criteria:** Start/pause/resume/stop work reliably; no stale processing continues after stop; camera indicator is accurate; UI remains responsive under model load.

## F04 — Hand, face and body understanding

> **Review 2026-12-26 — [REVISED]** Baseline is MediaPipe Holistic Landmarker [R14] in a Web Worker. Web vision tasks need a WebGL context even with the CPU delegate [R15], so detect and report that failure. Add temporal resampling to a fixed 25 fps (webcam rates vary) and the train/runtime parity contract in 7.7. Face points are subsampled (brows, eyes, mouth) but never dropped entirely: they carry negation and question marking.

**Feature definition**

The system must observe more than a rough hand gesture. It must gather visual information needed to distinguish hand configurations, finger positions, hand orientation, movement, relative positions of both hands, arm and upper-body movement, head movement and relevant facial expressions. It must preserve relationships between these signals over time so the recognition system can use the complete visible signing behaviour. The goal is to provide the interpreter model with a structured description of the signing area while recognising that a camera may fail to see a hand or facial cue. The output is a time-ordered visual feature stream with visibility and confidence information, not a spoken sentence.

**Technical research proposals — not decisions**

1. **Holistic landmark extraction:** Evaluate a whole-person landmark pipeline providing face, hand and body points in a common frame. MediaPipe Holistic is a candidate; its current documented output includes 33 pose points, 478 face points and 21 points per hand. Use it only if licence, browser support, small-finger performance and framing are acceptable.
2. **Multi-stream visual encoding:** Compare separate hand-region, full-frame/body and face-region encoders. Preserve fine finger detail while retaining spatial and non-manual context that a single hand crop would lose.
3. **Graph-based pose representation:** Represent joints and their relationships as a spatial-temporal graph. Model hand topology, body relationships and movement over time, and compare with raw visual streams rather than assuming landmarks alone are sufficient.

**Other candidates:** MMPose/RTMPose; OpenPose; hand-region super-resolution; 2D/3D hand pose; optical flow; RGB crops; depth estimation; face blendshapes; gaze/head-pose estimation; hand identity association; confidence-aware missing-landmark masks; RGB-plus-skeleton fusion; adaptive frame resolution.

**Inputs:** Camera frames and timestamps.  
**Outputs:** Structured per-frame features, visibility/confidence values and timestamps.  
**Dependencies:** F03.  
**Acceptance criteria:** Both hands are tracked separately where visible; missing/occluded landmarks are marked missing rather than fabricated; facial and body cues are retained when required; performance is measured across the approved camera test matrix.

## F05 — Signing activity and phrase-boundary detection

> **Review 2026-12-26 — [REVISED]** L1 uses rest-position and motion hysteresis plus the classifier's "no-sign" class. A learned boundary head comes at L2. A manual "done" control always exists.

**Feature definition**

The interpreter must distinguish active signing from ordinary movement, a pause, camera noise or unrelated gesture as reliably as supported conditions allow. It must identify when signing likely begins, when movement belongs to the same continuous expression, when a natural pause may separate phrases, and when the signer has probably completed a thought. It must not treat every hand movement as a new sign or speak every intermediate guess. The goal is natural signing without pressing a button after each word, while retaining manual controls when automatic boundary detection is uncertain. The output is a stream of activity states and candidate phrase boundaries with confidence values.

**Technical research proposals — not decisions**

1. **Temporal activity classifier:** Train a model to classify idle, signing, transition and uncertain intervals from short visual-feature sequences.
2. **Change-point and boundary detection:** Detect meaningful changes in motion and sequence state to propose phrase starts and ends without relying only on a fixed pause timer.
3. **Streaming endpointing:** Maintain a rolling window and decide when a partial hypothesis is stable enough to display or speak, balancing responsiveness against cutting a sign sequence too early.

**Other candidates:** HMM state models; temporal convolutional networks; CTC blank behaviour; motion-energy thresholds; pause-duration heuristics; transformer boundary heads; hysteresis; user-confirmed sentence ending; dialogue-turn state machine.

**Inputs:** Time-ordered visual features and tracking confidence.  
**Outputs:** Activity state, sequence-buffer boundaries and phrase-finalisation signal.  
**Dependencies:** F04 and F06.  
**Acceptance criteria:** Measure false starts, missed signing, premature segmentation and late segmentation on natural continuous signing; provide manual correction/confirmation when confidence is insufficient.

## F06 — Continuous sign-sequence recognition

> **Review 2026-12-26 — [REVISED]** First method: fixed-length sliding window over an isolated-sign model, with post-processing to merge repeats [R9]. Training includes co-articulation-style augmentation and a background class. CTC is added at L2/L3 when continuous annotations exist. L1 accuracy must never be presented as continuous accuracy.

**Feature definition**

The core recognition system must interpret a connected sequence of signs rather than classify one isolated image or require the signer to pause between every sign. It must recognise the meaningful order and movement of signs across time, support both hands, and preserve information that distinguishes signs with similar handshapes but different movement, location or orientation. It must process a sentence-length sequence and provide a structured recognition result for the language-translation feature. The goal is genuine continuous-sign recognition, not an alphabet detector or a fixed list of hard-coded gesture demonstrations. The output may include a sign/gloss sequence, timestamps, confidence and alternative hypotheses, depending on the architecture selected.

**Technical research proposals — not decisions**

1. **CTC-based continuous recognition:** Use Connectionist Temporal Classification to learn frame/feature-sequence-to-token alignment without requiring every training video to have exact sign boundaries. Benchmark as a continuous recognition method and auxiliary alignment objective.
2. **Streaming Transformer or Conformer encoder:** Model long-range relationships across visual features while supporting chunked or causal inference, enabling incremental output without waiting for an entire recording.
3. **Multi-stream spatial-temporal graph and video model:** Combine detailed visual features with graph-based hand/body movement features to compare visual texture and finger detail against lower-compute pose representations.

**Other candidates:** BiLSTM; temporal convolutional network; 3D CNN; Video Swin Transformer; multi-scale temporal perception; RNN-T; monotonic attention; CTC/attention joint training; hierarchical sequence models; self-supervised video pretraining; contrastive learning; knowledge distillation; signer-adversarial training.

**Inputs:** Phrase or rolling sequence of structured visual features, optional RGB crops and boundary information.  
**Outputs:** Recognised sequence, confidence, alternatives and temporal alignment.  
**Dependencies:** F04, F05, labelled ISL data and approved model architecture.  
**Acceptance criteria:** Evaluate on signer-independent and session-independent splits; report recognition error, out-of-vocabulary behaviour, latency and failure cases; never report isolated-sign accuracy as continuous sentence accuracy.

## F07. ISL linguistic sequence representation and temporal alignment

> **Review 2026-12-26 — [REVISED]** Intermediate representation is a typed token list: `{sign_id, start_ms, end_ms, confidence, alternatives[], nonmanual{negation, question}}`. It is a pragmatic debugging layer, not a claim that glosses capture ISL.

**Feature definition**

The system must preserve the structure of the signer’s message instead of treating each detected hand movement as an isolated vocabulary item. It must identify how signs relate to one another, where one meaningful sign or phrase begins and ends, how signs are modified by movement and location, and how facial and body information changes the meaning. The result of this feature is an ordered representation of what the signer communicated, with timing and uncertainty retained so that the translation stage can produce a sentence without losing important meaning. Where a gloss-like representation is useful, it must be treated as an intermediate description of the signing rather than as a claim that ISL is English expressed with the hands. The feature must allow the system to represent uncertainty, regional variants, fingerspelling, non-manual grammatical information, and meaningful sequences that do not map neatly to one English word.

**Technical research proposals — not decisions**

1. **Gloss sequence prediction with CTC alignment:** Predict an ordered gloss or sign-label sequence from continuous visual features using Connectionist Temporal Classification. CTC can learn alignment when frame-level boundaries are not manually labelled for every training example. In this project it may provide an inspectable intermediate representation and a useful training objective, but it requires an annotation vocabulary and may impose limitations when a gloss inventory cannot represent the full linguistic message.
2. **Gloss-free semantic representation:** Learn a latent or structured representation of the signed utterance that can be translated into spoken language without requiring a complete gloss transcript. In this project it may reduce dependence on imperfect gloss conventions and support natural translation, but its internal decisions are harder to inspect and its training-data requirements may be higher.
3. **Joint multi-task recognition and alignment:** Train shared visual encoders with separate prediction objectives for sign units, temporal boundaries, non-manual markers, and sentence translation. In this project, auxiliary tasks may improve sequence structure and make errors easier to diagnose, provided annotations are consistent and the tasks do not compete destructively.

**Other candidates:** CTC/attention joint models; RNN-Transducer; monotonic chunkwise attention; temporal boundary classification; hierarchical temporal models; sign language phonological feature prediction; spatial-reference tracking; discourse state; uncertainty-aware sequence decoding; weakly supervised alignment; semi-supervised sequence learning.

**Inputs:** F04 and F05 feature sequences; optional labelled glosses, sentence annotations, temporal boundaries, regional labels and non-manual annotations.  
**Outputs:** Ordered linguistic representation, timestamps or alignment intervals, non-manual information, confidence and alternatives.  
**Dependencies:** F04, F05, F06 and the dataset/annotation policy.  
**Acceptance criteria:** The representation must retain temporal order, distinguish known signs from uncertain or unseen material, and be inspectable during debugging. Evaluate sequence recognition separately from sentence translation. Document what the representation cannot express.

## F08. Context-aware ISL-to-spoken-language translation

> **Review 2026-12-26 — [REVISED]** L1/L2 show recognised words; they do not invent a sentence. L3 uses a small model or deterministic templates over reviewed gloss-to-English pairs, with a hard rule: output content words must trace to recognised tokens. A general LLM is not placed in the path by default; any later use needs the same trace check and consent if remote.

**Feature definition**

The system must convert the recognised signed message into a clear, natural sentence in the user-selected spoken language, initially prioritising English and adding Hindi and Marathi only when the quality and validation data support them. The translation must preserve the signer’s intended meaning rather than mechanically replacing each sign with a dictionary word. It must account for ISL sentence structure, omitted or spatially represented information, context carried across a short conversation, emphasis, negation, questions, numbers, named entities and uncertainty in the recognition result. The output must not silently invent people, objects, actions, locations or intent that the visual evidence does not support. When the system cannot determine the meaning confidently, it must ask the signer to repeat or clarify, or show a tentative transcript that requires confirmation. The output of this feature is a candidate spoken-language sentence with its confidence, supporting recognised sequence and any unresolved ambiguity.

**Technical research proposals — not decisions**

1. **Transformer encoder-decoder translation:** Encode a sequence of recognised linguistic or visual features and generate a spoken-language sentence with an autoregressive decoder. In this project it is a strong general candidate for learning sentence-level reordering and longer dependencies. It must be tested for low-resource overfitting, latency, and unsupported language generation.
2. **Gloss-assisted translation:** Translate a recognised gloss/sign sequence into spoken text using a second model. In this project the two-stage design separates recognition errors from translation errors and improves traceability. Its weakness is that a flawed or incomplete gloss can constrain the translation and propagate errors.
3. **Gloss-free end-to-end translation with auxiliary constraints:** Translate visual/latent sequence representations directly into spoken text, optionally using auxiliary sign, alignment, or semantic objectives. In this project it may avoid a brittle gloss bottleneck, but must be tested for data hunger, hallucination, and signer generalisation.

**Other candidates:** Hierarchical attention; multi-stream cross-attention; latent semantic bottlenecks; retrieval-augmented terminology constrained to approved glossaries; multilingual text decoders; constrained decoding; shallow fusion with language models; minimum-risk training; sequence-level optimisation; terminology constraints; sentence-level reranking. Any language model used for fluency must not be allowed to manufacture missing facts.

**Inputs:** F07 representation, optional conversation context, selected output language, user-approved terminology and confidence metadata.  
**Outputs:** Candidate sentence, sentence-level confidence, word/phrase alignment where available, unresolved ambiguity and provenance to the recognised sequence.  
**Dependencies:** F07, data with aligned ISL and target-language sentences, native ISL review and language-specific evaluation.  
**Acceptance criteria:** Evaluate semantic adequacy with Deaf/native ISL reviewers and spoken-language reviewers. Report automatic metrics alongside human assessment. Include negation, questions, numbers, names, regional variants and context-dependent examples. A fluent sentence that changes the signer's meaning is a failure.

## F09. Confidence, ambiguity and clarification

> **Review 2026-12-26 — [ACCEPTED]** Temperature scaling plus an explicit unknown/no-sign class, thresholds chosen from risk-coverage curves on unseen signers. Show up to three candidates for tap-to-confirm.

**Feature definition**

The system must know when it does not have enough reliable evidence to speak as though a translation were certain. It must identify uncertain hand tracking, missing visual information, unfamiliar signs, ambiguous sequences, incomplete phrases and multiple plausible sentence meanings. It must communicate uncertainty in a way that is understandable and does not interrupt every ordinary expression. Depending on the situation, it may ask the signer to repeat a section, show two candidate interpretations, request confirmation, or refrain from speaking. The user must be able to correct the result before it is spoken, and must be able to cancel a sentence that is being prepared. This feature protects the signer from being misrepresented by a confident but incorrect translation.

**Technical research proposals — not decisions**

1. **Calibrated confidence estimation:** Calibrate model probabilities so reported confidence better reflects observed correctness on representative validation data. In this project it can support different actions for high-, medium- and low-confidence translations. Calibration must be rechecked when the signer, camera, vocabulary or domain changes.
2. **Selective prediction and abstention:** Allow the recogniser or translator to decline to produce a definitive result when estimated error risk is too high. In this project abstention is a first-class output, not an exception or a crash. Evaluate the trade-off between coverage and error rate.
3. **N-best hypotheses and targeted clarification:** Retain a small set of plausible recognition/translation hypotheses and identify the uncertainty that separates them. In this project the application can ask a concise question or show alternatives instead of guessing. The clarification prompt itself must not bias the signer toward a false answer.

**Other candidates:** Temperature scaling; deep ensembles; Monte Carlo dropout; conformal prediction; risk-coverage curves; out-of-distribution detection; entropy thresholds; evidential uncertainty; error-detection classifiers; human-in-the-loop confirmation; confidence-aware TTS gating.

**Inputs:** Visual tracking confidence, F07 alternatives, F08 sentence candidates, camera-quality indicators and user interaction.  
**Outputs:** Confidence state, abstain/continue/clarify decision, candidate alternatives and a reason code.  
**Dependencies:** F04-F08.  
**Acceptance criteria:** Measure calibration error, selective risk, false acceptance, false abstention and clarification frequency. Test under occlusion, poor lighting, unseen signers and out-of-vocabulary signs. The interface must never display a low-confidence guess as verified fact.

## F10. Live transcription and incremental translation

> **Review 2026-12-26 — [ACCEPTED]** Explicit state machine; a result is "final" only after stable top-1 across consecutive windows and a boundary. Proposed targets: perception ≥ 20 fps, sign end to provisional text p95 ≤ 700 ms, phrase end to audio p95 ≤ 1.5 s.

**Feature definition**

The system must support a natural conversation in which the signer does not have to record a complete video and press a translate button after every sentence. It must observe a live signing session, maintain a temporary understanding of the current expression, update the interpretation as new signs arrive, and identify when a complete thought is ready for translation and speech. It must distinguish a provisional interpretation from a final sentence, avoid repeatedly speaking partial fragments, and allow a correction or cancellation when the meaning changes before the signer finishes. It must support pauses, different signing speeds, and short gaps between phrases without cutting off a sentence prematurely. The goal is a responsive conversation, not merely batch translation with a live camera preview.

**Technical research proposals — not decisions**

1. **Chunked causal inference:** Process short consecutive windows while preserving a compact state from previous windows. In this project it can provide bounded processing work and incremental updates without rerunning the entire conversation for every frame. Window size and overlap must be benchmarked against sign boundaries and latency.
2. **Hypothesis stabilisation and endpointing:** Maintain provisional predictions and finalise them only when the system has sufficient evidence that a phrase is complete. In this project it helps prevent unstable text and premature speech. Endpointing must use signing behaviour and context rather than relying solely on silence.
3. **Streaming state machine:** Model the interaction as explicit states such as idle, observing, signing, provisional, clarification-needed, finalising, speaking and cancelled. In this project it makes user-visible behaviour predictable and prevents duplicate TTS output. The state transitions must be observable and testable.

**Other candidates:** Monotonic chunkwise attention; streaming CTC; RNN-T; sliding-window transformer; adaptive frame sampling; voice activity endpointing only for the separate STT path; temporal boundary detection; hysteresis thresholds; asynchronous inference queues; backpressure and frame dropping policies.

**Inputs:** Live visual features, temporal predictions, confidence states, user controls and optional context.  
**Outputs:** Provisional live transcript, final phrase, endpoint event and speech-ready message.  
**Dependencies:** F04-F09 and F11.  
**Acceptance criteria:** Measure capture-to-stable-text and capture-to-speech latency at p50/p95; count duplicate, premature and missed utterances; test pauses and variable signing speeds. The application must visibly distinguish provisional from final text.

## F11. Spoken translation output

> **Review 2026-12-26 — [REVISED]** Release 1 uses browser `SpeechSynthesis` with local voices preferred. Piper is REJECTED as a bundled default (GPL-3.0 maintained line [R17]). Kokoro (Apache-2.0) is a later candidate; audit its phonemiser dependency and Indian-language quality first.

**Feature definition**

The system must speak the final translated sentence aloud so that a person who does not understand sign language can hear and respond to the signer. Speech must begin only after the phrase is sufficiently stable and its confidence policy permits output. The user must be able to select a supported voice and spoken language, adjust speech rate and volume, repeat the last sentence, stop speech immediately, and choose whether the spoken sentence is also displayed as text. The system must handle consecutive sentences without overlapping voices, and it must not read provisional translations or hidden diagnostic information. When the output is uncertain, the system should request clarification rather than speak a potentially misleading sentence.

**Technical research proposals — not decisions**

1. **Browser SpeechSynthesis API:** Use the browser's native speech synthesis where available. In this project it offers a low-friction first implementation and uses installed system voices, but voice availability, quality, pronunciation and behaviour vary by browser and operating system.
2. **Local neural text-to-speech:** Run a locally packaged speech model for more predictable voice output and offline operation. In this project it can improve consistency across deployments, but increases model size, memory use, startup time and packaging complexity. Evaluate model licences and supported languages.
3. **Operating-system speech service:** Use the installed OS speech engine through the desktop or browser environment. In this project it may provide better native integration and accessibility support, but depends on installed voices and platform-specific APIs.

**Other candidates:** Piper or comparable local TTS engines, ONNX-compatible TTS, cloud TTS with explicit opt-in, SSML, pronunciation lexicons, phoneme normalisation, sentence queueing, audio ducking and voice accessibility preferences. A cloud voice provider must not receive private session text without explicit consent.

**Inputs:** Final approved sentence, target language, voice settings and confidence decision.  
**Outputs:** Audio speech, visible transcript, speech status and repeat/cancel controls.  
**Dependencies:** F08-F10 and F18.  
**Acceptance criteria:** Test intelligibility, language/voice availability, pronunciation of names and numbers, queue behaviour, interruption and offline handling. Report time-to-first-audio and sentence completion latency. Never guarantee identical voices across devices.

## F12. Conversation workspace and session history

> **Review 2026-12-26 — [ACCEPTED]** IndexedDB, off by default, clear-all control. No video or landmark sequences in history.

**Feature definition**

The application must provide a clear workspace in which a signer can start, pause, resume and end a conversation. During a session it must display the current camera state, signing status, translated text, confidence or clarification state, and speech controls. It may offer a history of completed translated sentences so the signer can review what was said, correct a transcript, repeat a message or clear the conversation. The user must understand what is being stored, where it is stored, and how to delete it. Raw camera footage must not be retained by default. Session history must be optional, easy to disable, and separate from the model's training data. The application must not silently use private conversations to retrain or personalise a model.

**Technical research proposals — not decisions**

1. **Event-based conversation model:** Represent session actions as ordered events such as session started, phrase provisional, phrase confirmed, correction applied and speech completed. In this project it provides auditability and allows the UI, transcript and speech queue to remain consistent. Avoid storing sensitive raw data in event payloads unnecessarily.
2. **Local-first session storage:** Keep session records on the user's device unless synchronisation is expressly enabled. In this project it supports privacy and offline operation. Define encryption, retention and deletion semantics before implementation.
3. **Explicit retention and consent policy:** Separate ephemeral processing buffers, optional local transcript history, user-exported reports and any explicitly donated training samples. In this project each data category has its own consent and deletion rules.

**Other candidates:** IndexedDB; SQLite in the desktop build; PostgreSQL only for account or opt-in sync data; end-to-end encryption; export/import; device-level retention settings; session naming; ephemeral mode; redaction tools.

**Inputs:** Session state, completed transcripts, user settings and consent settings.  
**Outputs:** Conversation interface, optional transcript history, session controls and deletion/export actions.  
**Dependencies:** F09-F11, F17 and F18.  
**Acceptance criteria:** A user can complete and clear a session; camera permissions are visible; transcript retention follows selected settings; raw video is not stored by default; deleting data removes the applicable local records and documented synced copies.

## F13. Separate speech-to-text input

> **Review 2026-12-26 — [REVISED]** Do not call the default Web Speech recogniser "private": it may use a server. Use `processLocally` where the browser supports it [R20], otherwise say audio leaves the device and ask first. Local alternatives to benchmark: AI4Bharat IndicConformer (upstream reported MIT [R19]) and Whisper variants. Ship after sign-to-speech L1.

**Feature definition**

The product may provide a separate mode in which a hearing person speaks into the microphone and the application converts that speech into readable text for the signer. This feature supports the reverse direction of a conversation without being mixed into the sign-language recognition model. It must have an explicit microphone activation control, a clear recording indicator, a live or near-live transcript, punctuation and sentence correction where supported, a way to edit or clear the transcript, and a visible indication when recognition is uncertain. The user must be able to stop microphone access immediately. The application must explain whether audio is processed locally or sent to an external service. It must not automatically listen in the background or treat every nearby voice as a command. This is a distinct speech-recognition capability, not sign-to-text or text-to-sign.

**Technical research proposals — not decisions**

1. **Encoder-decoder ASR inspired by Whisper:** Study the public Whisper approach, which uses log-Mel audio features and a Transformer encoder-decoder for speech recognition and related tasks. In this project it is a candidate for batch or short-window multilingual transcription; test model size, language support, streaming suitability and licence rather than assuming the largest model is practical.
2. **Streaming ASR with voice activity detection:** Use an incremental recognition engine with a voice activity detector to identify speech regions and update text as the speaker continues. In this project it can reduce perceived latency and avoid transcribing long stretches of silence. VAD is a speech-boundary aid, not a substitute for language recognition.
3. **Context-aware transcript correction:** Study how products such as Wispr Flow present speech cleanup, context-sensitive formatting and correction of disfluencies. In this project the raw recognised transcript must remain distinguishable from any cleaned version; edits must never change the speaker's intended meaning silently. Wispr Flow's proprietary internal architecture is not publicly established by marketing descriptions and must not be represented as known.

**Other candidates:** faster-whisper; CTranslate2; Whisper variants; Vosk; wav2vec 2.0; Conformer; RNN-T; transducer ASR; Silero VAD; WebRTC VAD; punctuation restoration; diarisation only if a justified multi-speaker feature is added; custom vocabulary; offline ASR; cloud ASR with explicit consent. The user's term “WhisperFlow” may refer to **Wispr Flow**; search results found Wispr Flow. If a different product is intended, the agent must request its exact URL instead of guessing.

**Inputs:** Microphone audio captured only after explicit user activation, language preference and optional vocabulary.  
**Outputs:** Timestamped transcript, interim/final status, confidence where available, and optional cleaned transcript clearly labelled as edited.  
**Dependencies:** F17 and F18; independent from F04-F10.  
**Acceptance criteria:** Test transcription quality by language, noise condition and accent; measure latency; verify microphone-stop behaviour and data handling. No background listening without explicit, persistent and revocable consent.

## F14. Future text-to-ISL output

> **Review 2026-12-26 — [ACCEPTED]** Stays future scope.

**Feature definition**

The product may later support the opposite direction: converting written text into an ISL presentation that a Deaf signer can view. This is a separate language-generation problem and must not be treated as simply displaying English words as hand gestures. The feature would need to generate an understandable signed expression that respects ISL grammar, movement, facial expression, body position and transitions between signs. The result may be presented through a validated signing avatar or carefully produced human-recorded signing clips, depending on what produces the most accurate and natural communication. The feature is outside the first sign-to-speech release and must remain independently testable. It must not claim to be a replacement for a human interpreter until native ISL users validate its linguistic accuracy and naturalness.

**Technical research proposals — not decisions**

1. **Text-to-gloss-to-avatar pipeline:** Translate text into an ISL-oriented intermediate representation and then map it to a rigged avatar. In this project it may provide an inspectable first research path, but gloss-to-motion mapping and ISL grammar coverage are substantial problems.
2. **Sign motion generation with coarticulation:** Generate temporally continuous movement sequences with natural transitions, spatial placement and non-manual components. In this project this is necessary to avoid an avatar that performs isolated signs with unnatural pauses. Investigate motion capture and sequence generation; do not assume a generic text-to-video model is linguistically reliable.
3. **Linguistically controlled avatar animation:** Use a validated sign lexicon and structured control of handshape, location, orientation, movement, face and body. In this project a controlled avatar may be more reliable than unconstrained video generation, provided Deaf signers validate it.

**Other candidates:** Human-recorded clip retrieval; motion-capture retargeting; inverse kinematics; diffusion-based motion generation; 3D rigging; blend shapes; facial animation; sign-language corpora; avatar evaluation; text-to-gloss language models. Human-recorded clips may be preferable for limited phrases if they are properly licensed and contextually correct.

**Inputs:** Spoken-language text, target locale/register, approved ISL translation and animation vocabulary.  
**Outputs:** A signed video or avatar animation with validated timing and non-manual information.  
**Dependencies:** Independent dataset, linguistic and avatar research; not a dependency of F01-F13.  
**Acceptance criteria:** Native ISL users assess meaning, grammaticality, clarity, signer likeness and naturalness. No release claim based only on animation smoothness or automatic similarity scores.

## F15. Vocabulary, fingerspelling, numbers and regional variants

> **Review 2026-12-26 — [REVISED]** Add dominant-hand handling (left-handed signers) and a dedicated fingerspelling model. ISL fingerspelling is largely two-handed, so hand overlap and tracking loss must be in its test set.

**Feature definition**

The system must handle the parts of everyday communication that a general sign classifier may miss or confuse, including fingerspelled names, place names, numbers, dates, quantities, abbreviations, uncommon vocabulary and regional sign variants. Users must be able to select or configure the language and regional vocabulary supported by the current release. When a sign or name is not recognised, the application must preserve that uncertainty and offer a spelling or clarification path instead of substituting an unrelated familiar word. Where appropriate, the signer should be able to add a private vocabulary item or preferred translation, and the system should make clear whether that addition affects only the user's device or is being contributed to a shared model.

**Technical research proposals — not decisions**

1. **Dedicated fingerspelling recogniser:** Train a sequence model specifically for letter-by-letter hand configurations and transitions. In this project it can handle names or words that are not in a fixed sign vocabulary. Evaluate continuous fingerspelling rather than only static alphabet images.
2. **Variant-aware vocabulary model:** Represent accepted regional variants as related forms with metadata about region, signer community and usage. In this project it avoids treating one regional sign as the only correct form and supports user-selected vocabulary. Variant equivalence must be validated with native signers.
3. **Open-vocabulary and unknown-sign handling:** Detect when a sequence does not match the supported vocabulary and route it to clarification, spelling, or a future learning process. In this project it prevents forced classification into the nearest known class.

**Other candidates:** User glossaries; custom entity vocabularies; number grammar; date/time normalisation; spelling correction with user confirmation; transliteration; few-shot adaptation; retrieval-based vocabulary lookup; language/region profiles; unknown-token prediction; confidence-aware fallback.

**Inputs:** Visual sequence, selected locale, entity context only when explicitly supplied, vocabulary profile and user corrections.  
**Outputs:** Recognised vocabulary or fingerspelling, variant metadata, unknown-token state and suggested clarification.  
**Dependencies:** F04-F09 and a reviewed ISL vocabulary.  
**Acceptance criteria:** Test fingerspelling, names, numeric expressions and regional variants with signers not used in training. Unknown signs must not be silently replaced by an unrelated known sign.

## F16. User correction and consent-based learning

> **Review 2026-12-26 — [ACCEPTED]** Corrections stay local. Donation is a separate consent flow and is not built until a backend and data agreement exist.

**Feature definition**

The application must let a signer correct a mistaken recognition or translation without requiring technical knowledge. The signer should be able to edit the displayed sentence, select a different candidate, mark a sign as unknown, repeat a phrase, or indicate that the system misunderstood. Corrections must improve the current conversation immediately where possible, but must not automatically become shared training data. If a future learning programme is offered, the application must explain exactly what is being shared, allow the user to review the sample, obtain separate informed consent, and allow withdrawal where legally and technically possible. A correction must never be represented as verified linguistic truth until an appropriate native signer or expert has reviewed it.

**Technical research proposals — not decisions**

1. **Human-in-the-loop correction workflow:** Capture explicit corrections as labelled events linked to the relevant prediction and its provenance. In this project it creates a traceable way to identify recurring error classes and lets the user repair a message.
2. **Active learning prioritisation:** Identify samples that are uncertain, novel or likely to improve the model, then invite qualified reviewers to label them. In this project it can make annotation effort more efficient, but model uncertainty alone does not determine linguistic importance.
3. **Consent-gated data contribution:** Keep private corrections local unless the user separately chooses to donate a sample under a clear data agreement. In this project any donated sample must include purpose, retention, access, licensing and withdrawal information.

**Other candidates:** Correction heatmaps; error taxonomy; reviewer queues; annotation disagreement workflows; personal adaptation kept on-device; adapter-based personalisation; opt-in federated learning research; differential privacy research; dataset provenance tracking. Do not implement federated learning or differential privacy as a marketing claim without a threat model and measured guarantees.

**Inputs:** Original prediction, user's correction, consent state and optional reviewer feedback.  
**Outputs:** Corrected current transcript, local preference where enabled, and an optional reviewable contribution package.  
**Dependencies:** F07-F09, F12, F17 and F19.  
**Acceptance criteria:** Corrections are reversible and traceable; no training contribution occurs without separate consent; user data can be deleted according to the stated retention policy; reviewer validation is distinguished from user preference.

## F17. Local processing, privacy and offline operation

> **Review 2026-12-26 — [ACCEPTED]** Add an automated test that fails if any request leaves the app origin during a session. Self-host WASM and model files; no third-party CDN at runtime.

**Feature definition**

The system must protect the signer’s privacy because the camera may capture their face, hands, body, surroundings and private conversations. The default experience should process camera frames on the user's device wherever the chosen model and device permit, and should not upload or save raw video by default. The application must clearly indicate when the camera or microphone is active, request permission only when needed, and offer immediate controls to stop capture. If a cloud service is later offered for a capability that cannot run locally, it must be optional, clearly disclosed and separately consented to. The user must understand which features work offline, which require a connection, what data leaves the device, and how stored transcripts or account data can be deleted.

**Technical research proposals — not decisions**

1. **On-device inference:** Run the approved visual and translation models locally when browser or desktop resources allow. In this project it reduces data transmission and can improve privacy and responsiveness, but must be benchmarked on real devices for memory and speed.
2. **Browser/desktop inference runtime:** Investigate ONNX Runtime Web with WebGPU and a WASM fallback for browsers, and native or sidecar inference for desktop. In this project the runtime choice must be made per target device based on compatibility and benchmark evidence, not assumed WebGPU availability.
3. **Explicit opt-in cloud fallback:** Offer server processing only for clearly identified cases where local inference is unavailable or insufficient, with a visible explanation and consent. In this project raw video transfer must be minimised, encrypted and time-bounded, and the user must be able to decline without losing local features.

**Other candidates:** Web Workers; OffscreenCanvas; WebGPU; WebAssembly; encrypted local storage; ephemeral buffers; local database encryption; content security policy; signed model manifests; dependency auditing; permission-state indicators; offline PWA cache; data retention controls; threat modelling; secure deletion caveats.

**Inputs:** Camera/microphone state, user permissions, device capability, connectivity, privacy preferences and model runtime support.  
**Outputs:** Local processing status, network-transfer status, offline capability state and user-controlled storage.  
**Dependencies:** All capture and storage features.  
**Acceptance criteria:** Confirm by network inspection that raw video is not transmitted in local mode; verify no raw-video persistence by default; test camera/microphone stop controls; document offline capabilities and runtime fallback; test permission denial and revocation.

## F18. Accessible responsive interface and interaction design

> **Review 2026-12-26 — [ACCEPTED]** See `docs/design/design-spec.md`: calm, light-first, high contrast, no decorative motion.

**Feature definition**

The application must be understandable and usable by Deaf signers, hearing conversation partners, people with different levels of technical familiarity, and users on both mobile and desktop screens. The interface must make the central actions immediately clear: start a session, position the camera, see whether signing is detected, review the translation, confirm or correct an uncertain sentence, hear the spoken output, stop speech and end the session. Camera framing guidance must help the signer keep both hands and relevant body areas visible without making them repeatedly adjust settings. Status must be communicated through text, icons and visual state rather than colour alone. The design should be calm, fast and visually polished, but animation must never interfere with signing, captions, camera preview or accessibility controls.

**Technical research proposals — not decisions**

1. **Responsive application shell:** Design a mobile-first and desktop-responsive interface with distinct layouts for camera preview, transcript, controls and session status. In this project it ensures that the website is genuinely usable on a phone as well as a PC rather than simply shrinking a desktop screen.
2. **WCAG 2.2 accessibility practices:** Apply keyboard access, visible focus, sufficient contrast, accessible names, appropriate target sizes, captions/transcripts, reduced-motion support and screen-reader semantics. In this project these practices reduce interaction barriers and must be tested, not merely claimed.
3. **State-aware motion design:** Use animation only to explain transitions such as camera readiness, signing detection, provisional text and completed speech. In this project reduced-motion settings and low-power devices must receive a usable equivalent experience.

**Other candidates:** Tailwind CSS; Radix primitives; shadcn/ui as an adaptable component foundation; Motion for React; GSAP only for carefully justified marketing/landing-page sequences; Lucide icons; design tokens; responsive breakpoints; keyboard shortcuts; high-contrast mode; localisation; plain-language prompts; onboarding; guided camera framing.

**Inputs:** Application state, device viewport, user settings, accessibility preferences and supported language.  
**Outputs:** Responsive screens, accessible controls, camera framing instructions and readable status.  
**Dependencies:** All user-facing features.  
**Acceptance criteria:** Test on mobile and desktop browsers, keyboard-only use, screen-reader semantics, zoom, reduced motion, contrast, touch targets and camera permission flows. Accessibility testing must include Deaf users.

## F19. Dataset annotation and review workspace

> **Review 2026-12-26 — [REVISED]** Use ELAN for linguistic tiers. Do not build an annotation UI yet; build schema validation and import from ELAN exports.

**Feature definition**

The project must have a controlled way to organise, label, inspect and review the sign-language examples used to train and evaluate the models. This workspace is for authorised researchers, annotators and ISL reviewers, not a public upload area. It must make it possible to inspect a recording, mark phrase and sign intervals, record the meaning and translation, note facial/body information, identify fingerspelling and regional variants, flag unclear or disputed examples, and track who reviewed a label. It must preserve source and consent information for every sample so that a dataset cannot quietly lose its ownership, licensing or permitted-use conditions. Disagreements must remain visible until resolved rather than being overwritten without explanation.

**Technical research proposals — not decisions**

1. **ELAN-based linguistic annotation:** Study ELAN for time-aligned tiers and linguistic annotation. In this project it may be appropriate for sign, gloss, translation and non-manual annotation, especially where expert annotators need detailed timelines.
2. **Video annotation platform comparison:** Compare CVAT and Label Studio for visual bounding/landmark review, clip tagging and team workflows. In this project select tools by annotation accuracy, export format, access control and licensing rather than familiarity alone.
3. **Versioned dataset and annotation pipeline:** Store immutable source identifiers, consent metadata, annotation versions and train/validation/test manifests. In this project every trained model must be traceable to the exact data and annotation versions used.

**Other candidates:** SignStream; custom annotation UI; inter-annotator agreement; adjudication queues; media redaction; time-aligned gloss tiers; signer/session metadata; controlled vocabulary; annotation schema validation; DVC; Git-LFS or approved object storage; data cards.

**Inputs:** Legally usable recordings, source metadata, consent records and annotation guidelines.  
**Outputs:** Reviewed annotations, aligned clips, dataset versions, disagreement reports and provenance manifests.  
**Dependencies:** F02, F03, F15, F16 and data-governance approval.  
**Acceptance criteria:** Each sample has traceable source and permitted use; annotation schema validates; train/test splits are reproducible; reviewer disagreements are retained; export can be independently inspected.

## F20. Model training, evaluation and release management

> **Review 2026-12-26 — [REVISED]** MLflow run locally (no data leaves the machine); DVC for manifests. Every model ships a manifest: hash, label map, feature-schema version, data lane (research or commercial), metrics, limits.

**Feature definition**

The project must have a reproducible process for developing its own ISL recognition and translation models, comparing alternative architectures, measuring performance and deciding whether a model is ready to be used by the application. The system must keep training data, code revision, model configuration, random seed, evaluation results and model files connected so that an agent or developer can reproduce a result and understand why a particular model was selected. It must compare models under the same signer-independent test conditions and must not select a model solely because it achieves a high score on an easy or contaminated test set. Every released model must have a clear version, supported vocabulary/languages, known limitations and a rollback path.

**Technical research proposals — not decisions**

1. **PyTorch training pipeline:** Use PyTorch as the main research framework for custom neural model training. In this project it supports flexible multi-stream models, custom losses and ablation experiments. The actual architecture and training configuration remain open until comparative experiments are completed.
2. **Experiment tracking and model registry:** Compare MLflow and Weights & Biases for recording configurations, metrics, model artefacts and experiment lineage. In this project the team must choose one primary tracking system and avoid fragmented records.
3. **Portable inference export and validation:** Evaluate ONNX export and target-runtime validation for web and desktop. In this project exported models must be tested against the original framework for numerical and behavioural parity before release; export success alone is not sufficient.

**Other candidates:** TorchMetrics; Hugging Face Evaluate; TensorBoard; PyTorch Lightning; DVC; Optuna; Ray Tune; reproducible data loaders; unit tests for preprocessing; quantisation; pruning; distillation; model cards; signed model manifests; canary release; rollback; continuous integration for model evaluation.

**Inputs:** Approved datasets, annotations, model configurations, training code and target runtime requirements.  
**Outputs:** Versioned model artefacts, evaluation reports, model cards and reproducible experiment records.  
**Dependencies:** F19 and all training/evaluation specifications.  
**Acceptance criteria:** Every reported result is reproducible from a recorded configuration; tests use a held-out signer split; model export parity is measured; unsupported use cases are listed; a release can be rolled back.

## F21. Windows desktop application package

> **Review 2026-12-26 — [NEEDS-VALIDATION]** Tauri 2 stays preferred. Prove camera permission, worker + WASM threads (cross-origin isolation headers) and WebGPU/WASM inside WebView2 before building on it. No Python sidecar unless a benchmark demands it.

**Feature definition**

The web application must be designed so that the same product can later be distributed as a Windows executable that users can install and launch like an ordinary desktop application. The desktop version must preserve the essential camera, translation, speech and privacy experience instead of becoming a separate product with different behaviour. It must handle camera and microphone permissions clearly, package the approved local models or download them through a verified process, expose device status, and support application updates and removal. The executable must not require a user to manually install Python, Node.js or development tools. The website remains the primary product and source of user-facing functionality; desktop packaging is a deployment target, not a reason to duplicate the application.

**Technical research proposals — not decisions**

1. **Tauri 2 desktop shell:** Package the React/Next.js interface inside a desktop WebView and use the Rust core for native integration. In this project it is the preferred candidate for a comparatively small desktop shell, but camera APIs, Next.js rendering mode, filesystem access and model execution must be proven in a minimal Windows build.
2. **Python inference sidecar:** Run a separately packaged Python inference service or executable beside the Tauri shell when native/browser inference is insufficient. In this project it can reuse the Python model code and dependencies, but packaging, process lifecycle, port security, crash handling and update size require careful design.
3. **Electron alternative:** Compare Electron where browser/runtime consistency or packaging support is more important than smaller bundle size. In this project Electron is a fallback candidate and must be benchmarked for memory, startup time, camera reliability and model inference.

**Other candidates:** WebView2; PyInstaller; Nuitka; Rust-native inference; ONNX Runtime native; Tauri plugins; signed installers; MSIX; auto-update channels; installer/uninstaller; app data directory; Windows code signing; crash reporting with consent.

**Inputs:** Production frontend build, model artefacts, backend/sidecar binaries, permissions and installer configuration.  
**Outputs:** Windows installer and executable, integrated local runtime, update and uninstall paths.  
**Dependencies:** F01-F13, F17, F18 and a proven deployment architecture.  
**Acceptance criteria:** Clean Windows installation on a machine without development tools; camera and speech work; model files are verified; the app starts and stops cleanly; no unauthorised network listener is exposed; uninstallation and data removal behave as documented.

## F22. Diagnostics, performance and reliability

> **Review 2026-12-26 — [ACCEPTED]** Local-only timing traces per stage and an exportable redacted report. No third-party telemetry in Release 1; check runtime libraries for their own telemetry settings.

**Feature definition**

The application must provide enough diagnostics for developers and authorised testers to identify why a session failed, why translation was slow, or why a model produced an incorrect result, without exposing private video or conversation content unnecessarily. It must report camera availability, dropped frames, inference delays, memory pressure, model-load failures, network state and application errors. Users must have a simple way to see whether the application is ready and recover from common failures. Developers must be able to produce a privacy-safe diagnostic report that records technical conditions but excludes raw video, audio and transcript content unless the user explicitly includes selected data for a support case. Reliability must be measured across supported browsers and devices.

**Technical research proposals — not decisions**

1. **Structured application telemetry:** Record well-defined events, error codes and runtime state transitions. In this project it enables reproducible debugging without logging sensitive content. Redact identifiers and set a clear retention policy.
2. **Performance tracing:** Measure camera-frame arrival, feature extraction, model inference, translation, endpointing and TTS separately. In this project it reveals which stage causes latency instead of reporting only one vague end-to-end number.
3. **Privacy-safe diagnostic export:** Generate a user-controlled report with versions, configuration, timing summaries and errors. In this project it helps support without automatically exporting a conversation.

**Other candidates:** OpenTelemetry; browser Performance API; Web Vitals for the landing/application UI; Sentry or self-hosted error monitoring; crash dumps with explicit consent; device capability detection; health checks; watchdogs; retry/backoff; circuit breakers; model warm-up; frame-drop metrics; synthetic test sequences.

**Inputs:** Application events, runtime timings, device/browser data and user-approved diagnostic options.  
**Outputs:** Technical health indicators, traces, error summaries and optional diagnostic bundle.  
**Dependencies:** All modules and F17 privacy policy.  
**Acceptance criteria:** Performance is measured stage by stage; common failures have recoverable messages; raw camera/audio/transcript content is absent from default telemetry; diagnostic export requires user action and can be inspected before sharing.

## F23. Phrase board and typed fallback

> **Review 2026-12-26 — [NEW / PROPOSED]** Recognition will sometimes fail; the signer must never be stuck.

**Feature definition:** A one-tap board of user-editable phrases (including "please repeat", "I need help") and a type-to-speak field, both usable without a camera or model.
**Inputs:** taps, typed text. **Outputs:** speech and transcript entry marked as typed/tapped, never as recognised. **Dependencies:** F11, F12.
**Acceptance criteria:** Works offline and with camera denied; reachable in one tap from the session screen.

## F24. On-device personal sign enrolment

> **Review 2026-12-26 — [NEW / NEEDS-VALIDATION]** Few-shot prototypes on frozen encoder embeddings may handle names and regional variants without retraining.

**Feature definition:** A user records 3 to 5 examples of their own sign, names it, and it is recognised for them only.
**Inputs:** landmark sequences and a label. **Outputs:** local prototype entry, deletable. **Dependencies:** F04, F06, F09.
**Acceptance criteria:** Stored embeddings stay on device; enrolment does not reduce accuracy on the built-in vocabulary by more than an agreed margin; duplicates and confusable signs are warned about.

## F25. Recorded-sequence replay harness

> **Review 2026-12-26 — [NEW / PROPOSED]** Live camera tests are not reproducible.

**Feature definition:** Feed consented or synthetic landmark sequences with original timestamps through the runtime pipeline and compare outputs with expected events.
**Inputs:** versioned fixtures. **Outputs:** pass/fail report and latency per stage. **Dependencies:** F04 to F10.
**Acceptance criteria:** Runs in CI without a camera; detects Python/TypeScript preprocessing drift.

## F26. Consented recording tool

> **Review 2026-12-26 — [NEW / BLOCKED until a consent form and reviewer exist]** Public data does not cover conversational ISL in this project's domain.

**Feature definition:** A local tool that records prompted and free signing with per-purpose consent, pseudonymous signer ID and withdrawal support.
**Inputs:** consent choices, camera, prompt list. **Outputs:** clips, landmarks, rights-register rows. **Dependencies:** F19, F17.
**Acceptance criteria:** No recording without stored consent; each purpose is a separate choice; withdrawal removes the signer's samples from future dataset versions.

---

# 6. Proposed end-to-end software architectures

> **Architecture proposals only.** None of the following is an accepted final architecture. Agents must study the options, test the assumptions, and either accept, improve or reject each proposal. If rejected, use the required `[REJECTED]` status and give the exact technical, product, cost, privacy or deployment reason. An agent may propose an architecture better than all three.

## 6.1 Proposal A — Local-first browser inference with a thin application backend

> **Review 2026-12-26 — [ACCEPTED (recommended)]** For Release 1, drop the "thin backend": a static site plus local inference is enough. Capture and perception in a worker; ONNX Runtime Web 1.31 [R12] with the native WebGPU provider and WASM fallback (older JSEP/WebGL paths are being retired [R13]). WebGPU availability still varies by browser [R16], so WASM must meet the latency target on its own for the landmark model. Set COOP/COEP headers in hosting and Tauri for multi-threaded WASM.

**Status:** `[PROPOSED — RECOMMENDED BASELINE FOR VALIDATION]`

**Concept:** The browser captures camera frames and performs as much perception and inference locally as the target device can reliably support. The backend handles user accounts where needed, configuration, optional session synchronisation, model distribution metadata, and non-sensitive application services. Raw video is not sent to the backend in the default mode. The same frontend is later wrapped by a desktop shell, with an optional native inference sidecar if browser inference proves inadequate.

**Flow:** Camera permission → in-browser capture → worker-based frame handling → visual feature extraction → local sequence model → translation model → confidence gate → local transcript → local TTS → optional user-approved session storage. Backend access is not required for the core local session if the released models and assets are already available on the device.

**Advantages:** Strong privacy default; reduced server inference cost; potentially usable offline after model download; one frontend for web and desktop; no continuous upload requirement; device-specific optimisation possible.

**Risks:** Browser memory and performance vary; WebGPU is not universal; large models increase download size; mobile browser background restrictions may interrupt capture; browser TTS voice availability differs; model updates and offline storage require careful handling.

**Validation required:** Measure inference on representative Windows laptops and Android/iOS browsers; test camera frame rates and thermal throttling; verify ONNX Runtime Web GPU and WASM fallback; assess model-size and memory budgets; test offline startup and permission recovery. Do not assume that a 553-landmark feature extractor alone is enough for accurate translation.

## 6.2 Proposal B — Thin browser client with server-side inference

> **Review 2026-12-26 — [REJECTED for Release 1]** Sends face and hand video off-device, adds network latency and GPU cost, and fails the local-first requirement. Reconsider only if a validated L4 model cannot run locally.

**Status:** `[PROPOSED — COMPARISON OPTION]`

**Concept:** The browser captures and compresses or transforms video, then streams frames or features to an inference service. The server hosts the model and returns incremental recognition and translation results. The web application manages capture, user controls, transcript display and speech playback.

**Flow:** Camera permission → local frame sampling → encrypted WebSocket or WebRTC transfer → server-side visual/sequence inference → translation and confidence gate → streaming result → browser display and TTS.

**Advantages:** Centralised model upgrades; larger GPU models; consistent execution environment; simpler client model packaging; easier large-scale experiment logging when data use is properly governed.

**Risks:** Network delay and interruptions; bandwidth requirements; cloud GPU cost; sensitive video transmission; jurisdiction and retention concerns; service availability; operational complexity. Compression and frame sampling may remove important finger or facial detail. A server may receive bystanders and other private surroundings.

**Validation required:** Compare raw-frame streaming against local feature streaming; measure bandwidth, end-to-end p50/p95 latency and packet loss; conduct privacy and security threat modelling; establish data deletion and retention controls; verify that the service does not store video by default. Cloud processing must be an explicit user-selected mode, not an invisible default.

## 6.3 Proposal C — Hybrid local perception with optional remote translation

> **Review 2026-12-26 — [REVISED to deferred]** Revisit at L4. Landmarks are still identifying personal data.

**Status:** `[PROPOSED — POTENTIAL SECOND ITERATION]`

**Concept:** The device performs capture, tracking, quality checks and some recognition locally. It sends only a minimised representation or selected encrypted features to an optional remote model when local processing cannot resolve a phrase or when the user requests an advanced mode. The system can fall back to local limited vocabulary when offline.

**Flow:** Local camera capture → local visual tracking and quality assessment → local sequence representation → confidence decision → local translation if sufficient, otherwise optional consented remote refinement → local confidence gate → local display and speech.

**Advantages:** Can balance privacy, local responsiveness and access to larger models; supports offline fallback; can avoid streaming full video if the transmitted representation is sufficient.

**Risks:** Landmark or latent representations may still expose sensitive information; split inference adds orchestration complexity; local and remote models may disagree; remote requests add unpredictable latency; the system must explain what is transmitted. A feature representation must not be called anonymous without a demonstrated privacy analysis.

**Validation required:** Determine whether the representation preserves all information needed for translation; perform a privacy leakage assessment; compare local and remote predictions; evaluate network failure and disagreement resolution; quantify performance benefit against added cost and risk.

## 6.4 Architecture decision criteria

Compare all candidate architectures with the same test scenarios and record the decision. The chosen design must be evaluated on:

- Translation quality and signer-independent generalisation.
- Capture-to-transcript and capture-to-speech latency at p50 and p95.
- CPU, GPU, RAM, storage and thermal behaviour.
- Browser and operating-system compatibility.
- Camera permission reliability and frame-drop behaviour.
- Offline capabilities and network-failure handling.
- Privacy, data minimisation, consent, retention and security.
- Deployment cost and maintenance complexity.
- Model update and rollback process.
- User experience for a Deaf signer and a hearing conversation partner.

An agent must not choose server-side inference merely because the first local prototype is slow. First profile the system and identify the actual bottleneck. An agent must not choose local inference merely because it sounds more private if the device cannot deliver an acceptable conversation experience. State the trade-off with measured evidence.

# 7. Proposed custom sign-to-language model architectures

> **Model proposals only.** The user wants an original model developed for this project rather than simply connecting a ready-made sign-language translator. The model architecture is therefore an open research decision. The following are candidates ranked by expected suitability for a serious ISL research programme, not proven winners. Train the sign-specific model from random initial weights unless a documented experiment justifies a permitted form of transfer learning. Generic image/pose feature extractors may be evaluated separately and must never be misrepresented as a custom sign-language model. All three candidates must be compared on identical signer-independent splits, training budgets and evaluation protocols where feasible.

## Rank 1 — Multi-stream spatiotemporal encoder with CTC alignment and Transformer translation

> **Review 2026-12-26 — [REVISED: second in line]** RGB streams cost far more data, training memory and browser runtime. Add a hand-crop RGB branch only if the error analysis shows handshape confusions that landmarks cannot resolve.

**Status:** `[PROPOSED — FIRST TO BENCHMARK]`

**Concept:** Build a multi-stream visual encoder that learns from complementary information: detailed hand appearance and articulation, upper-body movement, face and non-manual cues, and optional pose/landmark trajectories. Fuse these streams over time, predict a structured sign sequence or aligned representation, then translate it into a spoken-language sentence with a separate sequence decoder. This candidate preserves the ability to inspect recognition and translation stages while still allowing end-to-end or joint training.

**Possible model components:**

- **Hand visual branch:** Learns finger configuration, handshape, palm orientation, local motion and interactions between hands from cropped or full-frame visual input.
- **Body/pose branch:** Learns arm, shoulder, torso, head and spatial relationships over time.
- **Face/non-manual branch:** Learns facial expression, mouth configuration where linguistically relevant, eyebrow movement, gaze and head movement. Face processing requires careful consent and data governance.
- **Temporal encoder:** Combines information across frames using a Transformer, Conformer, temporal convolution or a hybrid temporal block.
- **Fusion mechanism:** Uses gated or cross-attention fusion with modality availability masks so missing or occluded evidence is handled explicitly.
- **Recognition/alignment head:** Predicts sign/gloss units or another defined linguistic intermediate representation, with CTC or an alternative alignment objective.
- **Translation decoder:** Generates the target spoken sentence with context-aware sequence modelling and constraints against unsupported additions.
- **Auxiliary heads:** May predict phrase boundaries, hand visibility, signer-independent representations, non-manual markers or quality indicators where reliable labels exist.

**Why rank it first:** It allows research into each information source and makes it easier to determine whether failures arise from visual perception, sequence recognition or language generation. It creates a clear evaluation path for hand-only versus hand-plus-body versus full multimodal input. A gloss/structured intermediate representation can support inspection, while the translation decoder can handle sentence structure.

**Risks and open questions:** Gloss conventions may not fully describe ISL; labels are expensive; streams may be inconsistently annotated; fusion may overfit; face information may be unavailable due to camera angle; model size may be too high for browser inference; a separate decoder may produce fluent but inaccurate text. CTC output is not a complete linguistic theory and must not be treated as such.

**Experiments required:** Ablate each visual stream; compare CTC with joint CTC/attention and other alignment methods; compare gloss-assisted and gloss-free decoders; measure signer generalisation; evaluate viewpoint and occlusion; test confidence calibration; compare model size/latency; obtain native signer assessment of output meaning.

## Rank 2 — Gloss-free end-to-end multi-stream video-to-text Transformer

> **Review 2026-12-26 — [REJECTED for Release 1; research track (L4)]** Current ISL gloss-free results are too weak for user-facing output [R3][R4], and English text in the largest corpora is derived from the source audio rather than verified against the signing: on a checked sample, ISLTranslate transcripts scored BLEU-4 0.49 against an ISL signer's own translation [R6].

**Status:** `[PROPOSED — SECOND BENCHMARK CANDIDATE]`

**Concept:** Build a visual sequence model that translates continuous signing directly into spoken-language text without requiring a complete gloss sequence as a mandatory intermediate representation. The model can still use auxiliary sign-recognition, temporal alignment or non-manual prediction objectives during training, but the principal output is the target sentence.

**Possible model components:**

- Multi-scale video feature extraction for hands, face and body.
- Temporal position and motion encoding.
- Cross-modal attention across visual streams.
- Hierarchical temporal aggregation for signs, phrases and sentences.
- Transformer text decoder for target-language generation.
- Optional auxiliary heads for sign units, phrase boundaries, fingerspelling and uncertainty.
- Streaming decoder or incremental hypothesis mechanism for live use.

**Why rank it second:** It avoids forcing ISL into a potentially incomplete gloss inventory and may learn relationships between visual signing and spoken-language meaning directly. It offers a strong research direction where aligned sentence-level data is available.

**Risks and open questions:** It is likely to be data-hungry; low-resource ISL corpora may be insufficient; internal predictions may be difficult to inspect; the model may learn spurious correlations or produce fluent hallucinations; streaming translation may require substantial additional work. A strong score on a small fixed corpus is not proof of general conversational competence.

**Experiments required:** Compare with the Rank 1 multi-task model; test performance at different data scales; perform semantic human evaluation; evaluate unsupported phrase generation; analyse errors by sign type and linguistic phenomenon; measure out-of-domain and unseen-signer performance.

## Rank 3 — Landmark-first dynamic graph network with temporal Conformer/TCN and sentence decoder

> **Review 2026-12-26 — [REVISED: promoted to first]** Trains on a laptop GPU, runs in the browser, preserves privacy, and matches the strongest practical ISL baselines. Its weakness (lost finger detail) is the main thing to measure.

**Status:** `[PROPOSED — LIGHTWEIGHT/EDGE CANDIDATE]`

**Concept:** Convert tracked body, hand and face landmarks into structured spatial-temporal graphs. A graph model learns relationships among joints and landmarks, a temporal network learns their motion over time, and a sentence decoder maps the recognised representation into spoken language. The model can be smaller and easier to execute locally than a large RGB video model, but it may lose fine visual information that is not captured by landmarks.

**Possible model components:**

- Hand, body and face landmark graphs with explicit node and edge definitions.
- Relative coordinates, joint angles, orientation, velocity and acceleration features.
- Dynamic graph convolution or graph attention over spatial relationships.
- Temporal Conformer, TCN or Transformer to learn movement sequences.
- Optional separate fingerspelling model.
- Recognition/sequence alignment head and target-language decoder.
- Missing-landmark masks and uncertainty features for occlusion or tracking failures.

**Why rank it third:** It is a plausible lower-compute route for real-time browser/desktop inference and provides interpretable spatial relationships. It can be built and benchmarked quickly against more expensive video models.

**Risks and open questions:** 2D landmarks may be ambiguous for depth and hand orientation; fast motion and occlusion cause tracking errors; tiny finger details may be lost; facial mesh landmarks do not automatically encode linguistic facial meaning; viewpoint changes can distort coordinate systems. A keypoint model that tracks a hand is not itself a sign-language model.

**Experiments required:** Compare 2D and 3D pose estimation where available; evaluate normalized and camera-relative coordinates; test different landmark sets; compare graph convolution, graph attention, TCN and Conformer; measure error under hand overlap, motion blur and partial frame visibility; compare recognition and translation quality with RGB systems.

## 7.4 Other model families and techniques to investigate

The agent must investigate and compare these as relevant components or baselines, not automatically combine all of them:

- **3D CNNs:** Learn local spatial-temporal patterns directly from video volumes; compare compute and motion-detail retention.
- **Video Transformers / Video Swin:** Model long-range visual relationships; assess token cost and inference latency.
- **ST-GCN and adaptive GCN:** Learn spatial relationships and temporal movement from pose graphs.
- **Temporal Convolutional Networks:** Offer efficient temporal modelling with explicit receptive fields.
- **BiLSTM/LSTM:** Useful baseline for smaller feature sequences; evaluate limits on long-range dependencies and streaming.
- **Conformer:** Combines convolution and attention for temporal sequences; compare with pure Transformer and TCN.
- **CTC, RNN-T and monotonic attention:** Investigate alignment and streaming recognition choices.
- **Gloss-based, gloss-free and joint training:** Treat them as distinct research strategies with different annotation and interpretability costs.
- **Multi-task learning:** Use only tasks with defensible labels and evidence of improvement.
- **Self-supervised video learning:** Investigate masked video modelling, temporal contrastive learning and representation learning where labelled ISL data is scarce.
- **Domain generalisation:** Test camera, background, lighting, clothing, signer and regional variation.
- **Personal adaptation:** Investigate opt-in on-device adaptation without contaminating shared test sets.
- **Distillation and quantisation:** Apply only after establishing a strong reference model; verify quality loss and runtime benefit.
- **Open-set recognition:** Detect unknown signs and abstain instead of forcing a known label.
- **Uncertainty calibration:** Evaluate probability calibration and risk-coverage behaviour.

## 7.5 Meaning of “build from scratch”

For this project, “build our own model from scratch” means that the project team owns the sign-specific model design, training pipeline, data treatment, loss functions, experiments, trained weights, evaluation and release process. Unless a documented and accepted experiment says otherwise, randomly initialise the sign-recognition and translation parameters and train them on legally usable data. It does not require reimplementing every generic computer-vision primitive, tokenizer, numerical library or operating-system service. A generic hand/pose detector may be used as a separately identified pre-processing component for a baseline, but it must not be described as our own ISL translation model. Compare a generic pre-trained perception component against a custom-trained visual front end so the team can determine whether transfer learning is necessary for available data and compute. Document any imported weights, licence, source, training lineage and effect on the claim of originality.

## 7.6 No impossible performance promises

The desired engineering direction is high accuracy, faithful meaning preservation, reliable generalisation and low latency. However, 100% precision, 100% translation quality and zero latency cannot be guaranteed for an open-world human language task. Agents must not declare the goal impossible and stop research, but they must also not claim perfection. They must define measurable targets, collect evidence, identify failure modes, reduce them iteratively and clearly state residual uncertainty. A system that confidently mistranslates a signer is worse than a slower system that asks for clarification.

## 7.7 Revised model specification (2026-12-26) — [PROPOSED]

**Feature schema v1** (identical in Python and TypeScript, versioned):

- Per frame: left hand 21×3, right hand 21×3, upper-body pose (indices 0–24) with visibility, face subset (brows, eyes, mouth), presence mask per group, capture timestamp.
- Normalisation: origin at shoulder midpoint, scale by shoulder width; each hand additionally wrist-relative and palm-size scaled. Missing groups are zeroed **and** masked.
- Time: resample to 25 fps from timestamps. Window 64 frames (about 2.6 s), stride 4 to 8 frames.
- Derived: velocity and bone vectors.

**Encoder:** small spatial GCN (or grouped linear projection as the simpler baseline) per group, then a temporal Conformer or TCN. Target ≤ 5 M parameters and ≤ 25 MB exported.

**Heads:** sign class including no-sign; later boundary, CTC, and non-manual heads.

**Pretraining:** masked-pose reconstruction on unlabelled sequences from data whose lane permits it.

**Experiment order:** (1) BiLSTM floor, (2) TCN, (3) Conformer, (4) GCN front end, (5) pretraining, (6) RGB hand branch. Change one thing at a time; report three seeds.

**Augmentation:** small scale/shift/rotation, speed 0.8–1.2×, keypoint and frame dropout. No horizontal flip unless a reviewer approves mirrored-signer augmentation per sign.

**Existing implementations to study, not copy blindly:** AI4Bharat OpenHands (pose-based ISLR toolkit) and an open browser recogniser using MediaPipe, a Transformer and ONNX Runtime Web on INCLUDE [R21].

---

# 8. Research findings and existing work

## 8.1 Sign language is a linguistic system, not a sequence of hand poses

ISL has its own vocabulary, spatial grammar, sentence structure, non-manual markers and regional variation. Meaning can be conveyed through handshape, movement, orientation, location, two-hand relationships, facial expression, head movement, body posture and signing space. The system must therefore model the signer as a whole and retain temporal context. A hand-only recogniser may be a useful baseline for a narrow task, but it cannot be assumed to provide complete ISL understanding. The 2024 continuous sign-recognition review surveyed 126 studies and describes the broader recognition and translation research landscape. The ISL research literature also distinguishes isolated sign classification from continuous recognition and sentence translation.

**Research references:**

- [Continuous Sign Language Recognition: A review of recent advances and challenges](https://www.sciencedirect.com/science/article/pii/S0306457324001341) — use as a map of recognition methods and known challenges.
- [ISL educational resources and official dictionary information](https://islrtc.nic.in/faq/) — official reference for Indian Sign Language resources and questions about ISL.
- [ISLRTC video resources](https://islrtc.nic.in/video-gallery/) — reference material to investigate; availability does not establish permission to download or train on the material.
- [Sign Language Translation: A Survey](https://www.mdpi.com/2078-2489/14/2/79) — background on recognition, gloss and translation approaches.
- [Sign Language Processing: A Survey](https://www.sciencedirect.com/science/article/pii/S0925231224017867) — broader sign-language processing approaches.

## 8.2 Dataset landscape and licensing risks

Available datasets are useful starting points, but they are not interchangeable. A dataset of static alphabets or isolated signs cannot by itself validate continuous conversational translation. The team must inspect actual sample structure, signer identities, camera angles, sentence coverage, annotation quality, consent, licence, permitted use and whether model weights trained on the data may be distributed commercially.

| Resource | Reported scope / relevance | Important limitation or rights question |
|---|---|---|
| [ISLTranslate](https://aclanthology.org/2023.findings-acl.665/) | Research on ISL-to-English translation; the accompanying project reports roughly 31,000 sentence/phrase pairs. | The repository reports a non-commercial Creative Commons licence. Do not use it for commercial training or distribution without rights-holder permission or a licence that clearly permits the intended use. Verify the exact version and terms. |
| [iSign](https://huggingface.co/datasets/Exploration-Lab/iSign) | Large ISL resource supporting video-to-text and pose-to-text research tasks; described as containing more than 118,000 videos in the published work. | Repository licence is CC-BY-NC-SA 4.0. It is not automatically suitable for commercial use. Review dataset cards, source-video rights and share-alike obligations. |
| [FDMSE-ISL](https://cs.rkmvu.ac.in/~isl/dataset.html) | Reports 2,002 signs and 40,033 isolated videos from 20 Deaf native ISL signers with multiple camera views. | Isolated-sign resource, not continuous conversational translation. Additional video feeds/access are described as available upon research request. Confirm access and permitted uses in writing. |
| [ISH-NEWS](https://www.nature.com/articles/s41598-026-60893-0) | 2026 research resource reporting 4,222 sentence videos and more than 6,500 words, aimed at sentence-level ISL work. | The paper describes source-video intellectual property as belonging to source owners and distinguishes derived annotations. Verify the precise terms for video access, annotation reuse, model training and redistribution. Do not infer open commercial rights from article publication. |
| [ISLRTC dictionary / FAQ](https://islrtc.nic.in/faq/) | Official reference for a dictionary with approximately 10,000 terms and regional variation information. | Publicly viewable material is not necessarily licensed for bulk download, model training, redistribution or commercial use. Obtain explicit permission where required. |
| [ISLRTC video gallery](https://islrtc.nic.in/video-gallery/) | Potential source for language and domain familiarisation. | Do not scrape or train on it without confirming copyright, access and consent permissions. |

**Dataset decision rule:** No agent may treat public availability, a GitHub URL, a Hugging Face card, a paper's supplementary link or a public video page as proof of permission for commercial model training. Maintain a data-rights register with the exact dataset version, creator/rights holder, licence text, source-video rights, consent status, allowed research/commercial uses, redistribution rights, model-weight implications, attribution and restrictions. If rights are unclear, mark `[BLOCKED — RIGHTS REVIEW]` and use only data for which the permitted use has been established. This project may initially remain a non-commercial research prototype if that is what the available data licences permit.

**Review 2026-12-26 — verified additions and corrections**

| Resource | Use here | Licence / rights | Verdict |
|---|---|---|---|
| INCLUDE, 263 signs [R8] | L1 training | CC BY 4.0 (Zenodo) | ACCEPTED. Signer-disjoint split is **not** established by the published lists; verify or derive signer IDs before claiming generalisation |
| ISL-Connect, 15 Deaf signers, 500 concepts, leave-one-signer-out [R2] | L1 evaluation and training | Preprint states CC BY 4.0; confirm it covers the videos and get access | NEEDS-VALIDATION |
| ISL-5K, 33.5K verified exemplars, 5,560 signs; ISL-Spot benchmark [R1] | L2 sign-in-context data | Mined from ISH News broadcasts; preprint two days old at review | BLOCKED until licence and source rights are read |
| iSign [R22] | pretraining, L4 research | CC BY-NC-SA 4.0 | research lane only |
| ISLTranslate [R6] | L4 research | CC BY-NC 4.0 | research lane only; noisy text targets |
| ISH-NEWS [R5] | L4 research | source video belongs to owners; evaluation is not signer-independent | NEEDS-VALIDATION |

**Split rule (new):** group by source video and by signer before splitting. A redistributed ISL corpus found 98% of test clips shared a video with training under the earlier row-level split [R7].

**Two data lanes:** `research` (may include non-commercial data; model never ships commercially) and `commercial` (only data whose terms permit it). Lanes never mix in one training run; the model manifest records the lane.

**Privacy law:** face and hand video is personal data. The core DPDP Rules obligations (notice, consent, security, breach reporting, rights, children's data) commence 13 May 2027 [R18]. Build consent records now. Do not collect from minors in this project.

## 8.3 Dataset suitability questions

For every candidate dataset, answer the following before training:

1. Does it contain isolated signs, continuous phrases, full sentences, natural conversation, or some combination?
2. Are videos and text aligned at sentence level, sign level, frame level or not aligned?
3. Are gloss labels present, and who created or validated the gloss convention?
4. Are facial expressions, body posture, spatial references and fingerspelling annotated?
5. How many distinct signers and recording sessions exist, and can identity be tracked reliably for clean splits?
6. Which regions, age groups, signing styles, camera views, backgrounds and levels of signing fluency are represented?
7. Does the dataset reflect spontaneous communication or scripted/broadcast content?
8. Are source videos legally available for the proposed use, or only derived labels/features?
9. Can the team use the dataset commercially, share trained weights, publish examples and redistribute derived annotations?
10. What dataset biases could cause misleading performance claims?

A model trained on the same signer identities that appear in its test set may memorise signer-specific movement, clothing, camera background or recording setup. Keep signer identities and, where possible, recording sessions disjoint across training, validation and test. When a dataset is too small for a completely independent split, document that limitation and do not present the result as broad generalisation.

## 8.4 Important architecture and model research

- [Sign Language Transformers (CVPR 2020)](https://openaccess.thecvf.com/content_CVPR_2020/html/Camgoz_Sign_Language_Transformers_Joint_End-to-End_Sign_Language_Recognition_and_Translation_CVPR_2020_paper.html) — joint recognition and translation approach, including CTC-related sequence alignment.
- [Gloss-Free End-to-End Sign Language Translation](https://aclanthology.org/2023.acl-long.722/) — a key reference for translation without a mandatory gloss intermediate.
- [Sign Language Translation overview](https://aclanthology.org/2023.findings-acl.665/) — review the ISLTranslate research problem, data and task definitions.
- [Spatio-temporal graph convolutional networks](https://arxiv.org/abs/1801.07455) — a general skeleton-action modelling foundation to evaluate for sign movement, not a ready-made ISL translator.
- [Hand-aware graph convolution network for skeleton-based sign language recognition](https://www.sciencedirect.com/science/article/pii/S294971592400074X) — a January 2025 paper highlighting hand-topology relationships, adaptive hand graphs and graph/frame filtering.
- [Gloss-free sign language translation based on fusion attention](https://www.sciencedirect.com/science/article/pii/S1568494625011615) — a December 2025 paper describing intra-gloss/inter-gloss attention and contrastive alignment; examine its exact experimental setting and whether its methods transfer to ISL.
- [SignBind-LLM: Multi-Stage Modality Fusion for Sign Language Translation](https://arxiv.org/abs/2509.00030) — a September 2026 version describes modality-specific encoders, temporal multimodal fusion and language-model decoding. Study it as a recent research proposal; it is not evidence of an ISL-ready production system.

When reading each paper, extract: task definition, dataset, signer split, vocabulary, annotation scheme, model diagram, parameter count, training compute, inference runtime, baselines, metrics, ablations, failure analysis, reproducibility, licence and whether the work has been independently validated. A technique that works on German Sign Language or Chinese Sign Language may not transfer directly to ISL.

## 8.5 Visual tracking tools are not the translation model

The following are perception or deployment tools to evaluate. None independently solves continuous ISL translation.

- [MediaPipe Holistic Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker) — a candidate for face, pose and hand landmark extraction. Its documented output can include 33 pose landmarks, 478 face landmarks and 21 landmarks per hand. These point estimates do not themselves encode ISL grammar, and a landmark may be wrong or unavailable under occlusion or camera limitations.
- [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) — candidate for hand tracking and hand landmarks in a live camera feed. Evaluate tracking stability, handedness, occlusion, rapid movement and mobile/browser runtime.
- [MMPose](https://github.com/open-mmlab/mmpose) — research option for pose estimation and alternative keypoint models.
- [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) — candidate for browser model deployment. Evaluate WebGPU support and WASM fallback on actual target browsers; do not assume identical support across platforms.
- [OpenCV](https://opencv.org/) — image/video operations and dataset tooling, not a semantic translation engine.

## 8.6 Browser, PWA and desktop references

- [Next.js App Router](https://nextjs.org/docs/app) — primary web application framework documentation.
- [Next.js Progressive Web App guide](https://nextjs.org/docs/app/guides/progressive-web-apps) — service worker, installability and PWA implementation reference. PWA offline behaviour must be tested; it does not guarantee that large models or all server-dependent functions work offline.
- [Browser camera API: getUserMedia](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia) — camera/microphone permissions and secure-context behaviour.
- [ONNX Runtime WebGPU execution provider](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html) — browser inference research reference. Provide WASM/other fallback and capability detection.
- [Tauri 2 architecture](https://v2.tauri.app/concept/architecture/) and [Tauri + Next.js](https://v2.tauri.app/start/frontend/nextjs/) — possible Windows desktop shell. Prove compatibility with the chosen Next.js output/deployment mode before adopting it.

## 8.7 Speech-to-text research: Whisper and Wispr Flow

Speech-to-text is a separate product direction from sign-language recognition. The project may use speech input to help a signer read what a hearing person says, but this does not solve sign-to-speech.

[OpenAI Whisper](https://openai.com/index/whisper/) is a public speech-recognition research reference. Its public description explains a large-scale multilingual speech model; the technical paper describes a Transformer encoder-decoder operating on log-Mel audio features and using special task tokens for transcription and translation. The agent should compare it with smaller and streaming-oriented ASR approaches rather than assume the largest model is the best fit for a responsive website.

The user mentioned “WhisperFlow”. The current search identified a product named [Wispr Flow](https://wisprflow.ai/), including a public product page for [Canto-2](https://wisprflow.ai/canto-2) and a [speech-to-text explanation](https://wisprflow.ai/dictation-blogs/speech-to-text-how-it-works). Study the visible user experience, cleanup behaviour, context-aware formatting and interaction model. Its internal proprietary architecture should not be invented or described as known from marketing pages. If the user intended a different product called WhisperFlow, request its exact URL and study that product separately.

## 8.8 Accessibility and quality standards

Use [WCAG 2.2](https://www.w3.org/TR/WCAG22/) as a baseline for web accessibility. It does not replace Deaf-user research or ISL linguistic validation. Include Deaf signers in usability tests from the earliest prototype and pay them or compensate them appropriately for their expertise. Never treat an automated benchmark as a substitute for user validation.

# 9. Proposed technical stack and library responsibilities

> **Stack proposals only.** The following is a disciplined starting point based on the requested product direction. Agents must verify current support, compatibility, licences, security posture and benchmark results before locking dependencies. Do not add a library merely because it is popular. Every dependency must have an identified module, a reason to exist, a maintained release and an exit strategy.

## 9.1 Frontend and website

| Technology / library | Proposed responsibility | Selection notes |
|---|---|---|
| **React** | Component model and interactive application UI. | Use client components for camera, live state, transcript and controls. Keep rendering predictable and avoid unnecessary re-renders during frame processing. |
| **Next.js App Router** | Main website framework, routing, layouts, server-rendered informational pages and client application shell. | Preferred over a plain React-only SPA because the product also needs a polished website, documentation, landing pages and an application experience. Keep camera/model execution in client-side modules. Verify deployment mode and Tauri compatibility before relying on server-only Next.js features. |
| **TypeScript** | Types for application state, model interfaces, API contracts, session events and settings. | Enable strict mode. Do not use broad `any` types to avoid defining model/runtime contracts. |
| **Tailwind CSS** | Responsive styling, spacing, typography and design tokens. | Use a coherent design system; avoid uncontrolled utility duplication. |
| **Radix UI primitives** | Accessible interaction foundations such as dialogs, menus, tooltips and popovers. | Prefer accessible primitives over implementing keyboard and focus management from scratch. |
| **shadcn/ui** | Adaptable component patterns built on accessible primitives. | Treat as source code to own and refine, not as a rigid design system. |
| **Motion for React** | UI transitions and state-aware interface animation. | Use for purposeful transitions only. Respect reduced-motion preferences and do not animate the live camera feed unnecessarily. |
| **GSAP (optional)** | Carefully controlled high-fidelity landing-page or marketing sequences. | Do not put GSAP in the live inference path. Add only if Motion for React is insufficient and bundle/performance are measured. |
| **Lucide React** | Consistent interface icons. | Icons require accessible labels or accompanying text where meaning is not obvious. |
| **TanStack Query** | Server-state fetching, cache invalidation and request lifecycle. | Not required for high-frequency camera frames or local model inference. Keep live inference state in dedicated stores/workers. |
| **Zod** | Runtime validation of settings, API responses and imported/exported session objects. | Do not trust network payloads or persisted local data merely because TypeScript types exist. |
| **React Hook Form (optional)** | Accessible settings and onboarding forms. | Use only where form complexity justifies it. |
| **Vitest + React Testing Library** | Unit and component tests. | Test behaviour and accessible interactions rather than implementation details. |
| **Playwright** | Browser end-to-end tests and camera/microphone permission scenarios. | Use synthetic or consented test media in CI; avoid collecting private participant recordings in build pipelines. |

## 9.2 Browser camera, perception and inference

| Technology / library | Proposed responsibility | Selection notes |
|---|---|---|
| **MediaDevices.getUserMedia** | Request camera/microphone access after explicit user action. | Requires secure context in normal browser use. Build permission denial, device selection, camera stop and track cleanup paths. |
| **MediaPipe Tasks Vision** | Candidate generic hand, face and pose landmark extraction. | Treat as a perception baseline only. Evaluate whether the chosen task outputs sufficient information for ISL and whether face/hand/pose models can run together within target latency. |
| **OpenCV** | Offline image/video preprocessing, dataset inspection, augmentation and research utilities. | Use in Python training/data tools where appropriate; browser inclusion only when required. |
| **ONNX Runtime Web** | Candidate runtime for executing exported custom models in browsers. | Compare WebGPU and WASM execution providers on actual supported platforms. Do not make WebGPU a mandatory condition for the app to start. |
| **Web Workers** | Move frame processing and inference away from the main UI thread. | Define message protocols and cancellation; avoid repeatedly copying large image buffers. |
| **OffscreenCanvas / ImageBitmap** | Efficient frame preprocessing in workers where supported. | Provide compatibility fallback and measure memory copies. |
| **requestVideoFrameCallback** | Process frames in sync with video frame presentation where supported. | Use capability detection and a fallback scheduler; do not assume browser support is uniform. |
| **WebAssembly** | CPU-compatible execution path for models or preprocessing where suitable. | Benchmark performance and memory use against WebGPU. |
| **WebGPU** | Accelerated browser inference where available. | Optional accelerator, not guaranteed platform support. Verify browser/device matrix and runtime fallbacks. |
| **TensorFlow.js (optional alternative)** | Candidate browser model runtime if its model ecosystem or operator coverage proves superior. | Do not maintain TensorFlow.js and ONNX Runtime Web in production without a clear use case. Benchmark one against the other. |

## 9.3 Backend and service layer

| Technology / library | Proposed responsibility | Selection notes |
|---|---|---|
| **Python** | Main backend, data processing, training and model-serving language. | Natural fit for ML ecosystem. Keep the production API separate from research notebooks and experiments. |
| **FastAPI** | HTTP API, settings endpoints, health checks, optional session synchronisation and optional inference endpoints. | Preferred backend framework. Use async only where it benefits I/O; do not assume Python async makes GPU inference faster. |
| **Pydantic** | Request/response schemas and configuration validation. | Define versioned API contracts and reject malformed inputs. |
| **PostgreSQL** | Optional account, consent, settings metadata, model-release metadata and opt-in synced transcript metadata. | Do not store raw video or audio by default. Core local mode should not require a database connection. |
| **SQLAlchemy** | Database access and persistence abstraction. | Use migrations and avoid uncontrolled raw SQL across modules. |
| **Alembic** | Database schema migrations. | Migrations must be tested forward and, where feasible, rollback behaviour documented. |
| **Redis (optional)** | Task coordination, caching, rate limiting or job queue support if needed. | Do not add for a small local-first application without a measured requirement. |
| **Celery/RQ (optional)** | Background jobs such as model preparation or asynchronous opt-in exports. | Not for frame-by-frame inference unless a concrete architecture justifies the latency and orchestration. |
| **WebSocket (optional)** | Streaming results in server-inference or sync modes. | Use typed/versioned messages, authentication, backpressure, reconnect and cancellation policies. |
| **Object storage (optional)** | Encrypted storage for user-exported or consented research assets. | Use only with explicit consent, retention rules, access controls and verified rights. Never silently upload session footage. |
| **Auth.js / OIDC provider (optional)** | Account login if cloud synchronisation or shared workspaces are needed. | Do not require an account merely to use the local sign-to-speech core. |

## 9.4 Model research and training

| Technology / library | Proposed responsibility | Selection notes |
|---|---|---|
| **PyTorch** | Primary custom model training and experimentation. | Preferred ML framework for flexible multi-stream and sequence architectures. Record exact package, CUDA and driver compatibility. |
| **TorchVision** | Video/image transforms and model utilities where needed. | Do not assume pretrained weights are permitted or suitable; document weight provenance. |
| **PyTorch Geometric** | Graph-based hand/body/face model experiments. | Only needed if the selected architecture uses graph neural networks. |
| **torchaudio** | Separate speech/audio preprocessing and ASR experiments. | Speech-to-text remains a separate model pipeline and evaluation track. |
| **Hugging Face Transformers (optional)** | Compare transformer components, tokenizers and training utilities. | Using the library does not mean using a pretrained sign translator. Track all checkpoints and licences. |
| **Hugging Face Datasets / Arrow** | Dataset loading and efficient data representation. | Verify dataset terms and store local manifests. Do not push restricted recordings to public hubs. |
| **OpenCV** | Video decoding, sampling, transforms and quality analysis. | Maintain deterministic preprocessing versions. |
| **Albumentations (optional)** | Spatial/image augmentation. | Ensure augmentations preserve sign meaning; arbitrary flips or rotations can reverse hand dominance, spatial relationships or directional signs. Validate each augmentation linguistically. |
| **SentencePiece / Hugging Face Tokenizers** | Target-language tokenisation and vocabulary management. | Evaluate for multilingual text and names; retain numbers and spelling accurately. |
| **TorchMetrics** | Reusable model metrics. | Implement task-specific metrics carefully and cross-check against independent references. |
| **ELAN** | Expert linguistic annotation and time-aligned tiers. | Evaluate for annotator workflow and export compatibility. |
| **CVAT / Label Studio** | Visual annotation and review candidate. | Select after a pilot annotation exercise with ISL reviewers. |
| **DVC** | Dataset and experiment artifact versioning. | Avoid committing restricted videos to ordinary source control. Track pointers/manifests and approved storage. |
| **MLflow or Weights & Biases** | Training runs, metrics, artefacts and model registry. | Choose one primary tool. Review data transmission and privacy terms before using a hosted tracker. |
| **Optuna (optional)** | Hyperparameter optimisation. | Use controlled search budgets and keep the held-out test set untouched. |

## 9.5 Model export and performance optimisation

- **ONNX:** Candidate portable model interchange/export format. Compare output parity with original PyTorch.
- **ONNX Runtime Web:** Candidate browser inference runtime, with WebGPU and WASM evaluation.
- **ONNX Runtime native:** Candidate Windows desktop execution runtime if browser runtime is inadequate.
- **Quantisation:** Test dynamic, static or other appropriate quantisation only after a reference model is established; report quality degradation and latency/memory changes.
- **Knowledge distillation:** Train a smaller student from a larger reference model only if the evaluation demonstrates acceptable accuracy retention.
- **TensorRT (optional):** Investigate where NVIDIA GPU deployment and supported hardware justify it; not a general browser requirement.
- **OpenVINO (optional):** Investigate CPU/iGPU optimisation for supported Windows devices if it improves real target performance.
- **Rust (selective):** Use Rust for the Tauri shell, native integration, resource lifecycle or measured performance-critical preprocessing. Do not rewrite the ML pipeline in Rust merely for perceived speed. Python/PyTorch should remain the main research environment until profiling identifies a genuine bottleneck.

## 9.6 Windows packaging and desktop runtime

**Preferred candidate:** Tauri 2 with a React-based frontend and native Rust shell. Evaluate whether the Next.js app should be exported as a static frontend or whether the desktop build should use a dedicated Vite/React entry sharing the same component packages. Do not force a server-rendered Next.js deployment model into Tauri if a static client build or separate web deployment is more reliable.

**Python sidecar candidate:** If inference cannot run efficiently in the WebView, package a local Python model service or executable. Define a secure IPC mechanism, process lifecycle, model verification, update policy, port binding restrictions and crash recovery. Bind local services only to loopback where possible; do not expose a local inference API to the LAN by default.

**Rust decision:** Rust is justified for the Tauri shell, system permissions, secure local IPC, packaging, and a benchmark-proven native component. It is not automatically required for model training, all backend APIs or every performance-sensitive operation. Use profiling to determine which boundaries need native code.

## 9.7 Recommended stack baseline (still subject to validation)

- **Web product:** Next.js App Router + React + strict TypeScript.
- **UI:** Tailwind CSS + Radix UI/shadcn/ui + Motion for React; GSAP optional for non-core presentation only.
- **Backend:** Python + FastAPI + Pydantic.
- **Data:** PostgreSQL for optional cloud metadata; local storage for local session data; no raw-video retention by default.
- **ML training:** PyTorch, with TorchVision and PyTorch Geometric only where relevant.
- **Browser perception:** MediaPipe Tasks Vision as a measurable baseline, not a presumed final front end.
- **Browser inference:** ONNX Runtime Web with capability-based WebGPU/WASM selection.
- **Testing:** Vitest, React Testing Library, Playwright, pytest and model evaluation scripts.
- **Desktop:** Tauri 2 + Rust shell; Python sidecar only if benchmark and deployment proof justify it.
- **Speech-to-text:** Separate ASR evaluation path; do not merge into sign recognition model.

This baseline is a proposal. Any agent may replace a component with a better-maintained, more accurate, safer or more efficient alternative, but must give evidence and migration implications.

## 9.8 Verified stack (2026-12-26) — versions read from npm and PyPI on this date

| Layer | Choice | Verdict |
|---|---|---|
| Runtime | Node 24 LTS, pnpm 12, Python 3.12, uv | REVISED (tooling made explicit) |
| Web | Next.js 16.5.3+ with static export, React 19, TypeScript 6.0 strict | REVISED. 16.5.2 fixed several high-severity issues [R24]; TypeScript 7 is out, move after confirming framework and lint support |
| UI | Tailwind 4, Radix primitives; no GSAP, no TanStack Query in Release 1 | REVISED |
| Perception | `@mediapipe/tasks-vision` 1.5.x, pinned exactly; Python `mediapipe` for extraction with the same model file | ACCEPTED with parity test |
| Inference | `onnxruntime-web` 1.31.x, WebGPU then WASM | ACCEPTED |
| Validation / tests | Zod 4, Vitest 5, Playwright, pytest, ruff | ACCEPTED |
| Training | PyTorch 2.x (CUDA build matched to driver), MLflow local, DVC | ACCEPTED |
| Backend, PostgreSQL, Redis, Celery, auth | none in Release 1 | REJECTED for now: no requirement needs them |
| Desktop | Tauri 2, no sidecar | NEEDS-VALIDATION |

---

# 10. Data collection, annotation and governance requirements

## 10.1 Data strategy

The model's quality is bounded by the relevance, diversity, correctness and legal usability of its data. The project must not assume that a large number of video files is enough. A smaller dataset with carefully validated continuous signing, diverse signers, meaningful sentence coverage and high-quality annotations may be more useful than a much larger collection of repetitive isolated gestures.

The agent must produce a dataset audit before selecting the training corpus. The audit must distinguish: (a) public research datasets; (b) official dictionaries and reference material; (c) project-collected recordings; (d) synthetic or generated samples; and (e) user corrections. Do not merge these into a single anonymous directory. Preserve a source identifier, consent and licence metadata, annotation version, signer/session identity and permitted use for every sample.

## 10.2 Project data collection

If existing lawful datasets do not adequately represent continuous conversational ISL, plan a co-designed collection programme with Deaf native ISL signers and qualified linguistic expertise. Participants must be paid or appropriately compensated. The collection programme must explain the study purpose, camera setup, recording storage, who can access the recordings, whether the data may train a model, whether trained model weights may be published or commercialised, how long recordings will be retained and how consent may be withdrawn. Consent for recording, research analysis, model training, public release and commercial use must not be bundled into one vague checkbox.

The recording task should include natural conversational scenarios, not only memorised isolated vocabulary. Scenarios should cover introductions, questions, requests, directions, shopping, health-service interactions, education, numbers, dates, names, negation, corrections, interruptions and short multi-turn exchanges. The team must avoid scripting every sample so rigidly that the model only learns one rehearsed style. Collect variation in signer, camera position, lighting, background, clothing, signing speed, handedness and regional usage, within an ethically approved protocol.

## 10.3 Annotation schema

Define a versioned schema that can represent, where the annotator can reliably identify it:

- Sample ID, source ID, signer ID pseudonym, recording-session ID and consent/rights record.
- Start and end time for the full phrase and, if available, each meaningful sign interval.
- Gloss/sign label where the chosen annotation convention supports one.
- Natural-language translation and its target language.
- Manual features: handshape, orientation, location, movement, two-hand relationship and contact where relevant.
- Non-manual features: face, eyebrows, mouth, gaze, head and body information where linguistically relevant and observable.
- Fingerspelling, numbers, names and unknown/OOV segments.
- Regional variant or signer/community notes where appropriate.
- Ambiguity, annotation confidence, reviewer identity and disagreement state.
- Camera view, frame rate, capture conditions and quality/occlusion flags.
- Permitted-use tag, attribution and restrictions.

Do not force annotators to label linguistic properties they cannot reliably judge. Keep an explicit “uncertain / requires adjudication” state. Annotations should be reviewed by people with the relevant ISL expertise. Measure inter-annotator agreement where multiple annotators are involved and document how disagreements are adjudicated.

## 10.4 Data split policy

Create train, validation and test splits by signer identity. Where possible, keep recording sessions and source contexts disjoint as well. A random frame-level split is prohibited because adjacent frames from the same recording may appear in both train and test, creating leakage. Maintain a separate stress-test set for unseen camera view, lighting, occlusion, regional variation and spontaneous signing. Freeze test labels and access before architecture tuning. If a dataset's metadata cannot support signer-disjoint splitting, label the result as limited and do not claim signer-independent performance.

## 10.5 Data augmentation policy

Augmentation must preserve the linguistic meaning of the sign. Random horizontal flipping may reverse handedness, spatial direction or signer-specific orientation and must not be applied without linguistic validation. Arbitrary rotation, crop, temporal speed change, frame dropping, colour variation and synthetic occlusion can alter movement or remove key information. Each augmentation must be assessed by qualified ISL reviewers on a sample of transformed sequences. Synthetic data may support pretraining or robustness experiments, but synthetic-only evaluation cannot demonstrate real-world translation quality.

# 11. Evaluation framework and measurable quality gates

No architecture can be declared the best without a shared, reproducible evaluation. Separate evaluation of detection, recognition, translation, live interaction and user experience. Report performance on the same signer-independent test data and describe dataset limitations.

## 11.1 Visual tracking and capture

- Hand detection and tracking availability under different lighting, motion, occlusion and camera distance.
- Landmark stability, left/right identity consistency and missing-landmark rate.
- Percentage of time that both relevant hands and required body/face areas are visible.
- Frame rate, dropped-frame rate, preprocessing latency and memory use.
- Performance across browsers and target devices.

## 11.2 Continuous recognition

- Word Error Rate (WER) or token error rate for a defined gloss/sign-token sequence, if a gloss convention is used.
- Character Error Rate (CER) for fingerspelling where appropriate.
- Macro-F1 for defined sign classes, reported separately from continuous sequence performance.
- Temporal boundary precision/recall/F1 when boundary annotations exist.
- Out-of-vocabulary detection precision/recall.
- Per-signer and per-region breakdowns, with confidence intervals where possible.

Do not compare isolated-sign accuracy with continuous sentence WER as though they are the same task. Clearly state the vocabulary, split, sample count and whether the test includes unseen signers.

## 11.3 Translation quality

- BLEU and chrF as automatic corpus-level indicators, interpreted cautiously.
- BERTScore or another semantic similarity measure as a supplementary indicator, not a definitive proof of faithful translation.
- Human assessment of meaning preservation, grammaticality, completeness, naturalness and unsupported content.
- Specific assessment for negation, questions, numbers, names, spatial references, fingerspelling, regional forms and context-dependent expressions.
- Error categories: omission, substitution, hallucinated content, wrong polarity, wrong participant, wrong quantity, wrong tense/aspect where applicable, wrong question type, incorrect name, and sentence fragmentation.

A model must not be selected solely on BLEU, ROUGE, WER or any single aggregate metric. ISL and target-language reviewers must judge whether the spoken sentence preserves the signed message.

## 11.4 Uncertainty and reliability

- Expected Calibration Error or another declared calibration metric.
- Risk-coverage curves for selective prediction.
- False acceptance rate for wrong high-confidence output.
- False abstention rate for understandable signing.
- Clarification frequency and success rate.
- Duplicate, premature or missed speech events.
- Recovery from camera loss, permission revocation, model failure and temporary network loss.

## 11.5 Real-time performance

Measure each pipeline stage independently and end-to-end:

1. Camera frame arrival.
2. Frame preprocessing and feature extraction.
3. Temporal model inference.
4. Recognition/translation generation.
5. Confidence and endpoint decision.
6. TTS queue and time to first audible output.

Report p50 and p95 latency, frame rate, CPU/GPU use, peak memory, model load time, warm-up time, storage footprint and thermal performance. Define acceptable targets only after profiling actual reference devices and agreeing the user experience threshold. “Zero latency” is not a meaningful engineering target.

## 11.6 User validation

Conduct tasks with Deaf ISL users and hearing conversation partners. Measure task completion, whether the hearing partner understood the message, correction rate, time to complete an interaction, user trust, perceived interruption and cognitive burden. Ask participants whether the system misrepresented their intent and whether the uncertainty prompts were helpful. Do not use only developers or hearing people who know a few signs as validation participants. Compensate participants and disclose study limitations.

## 11.7 Release gates added by review (2026-12-26) — [PROPOSED]

- Level gates from 0.6, reported with per-signer breakdown and confidence intervals.
- Parity: Python and TypeScript features match within 1e-4 on shared fixtures; PyTorch and ONNX outputs match within 1e-3, on WASM and WebGPU.
- Latency targets from F10 measured on the development laptop **and** one mid-range phone.
- Network test: zero off-origin requests during a session.
- One Deaf ISL reviewer signs off vocabulary and failure behaviour before any public claim.

---

# 12. Security, privacy and responsible product behaviour

1. Camera and microphone permissions must be initiated by a clear user action and displayed while active.
2. The user must be able to stop each capture stream immediately. Stopping a session must stop all media tracks and clear the relevant frame buffers.
3. Raw video and audio must not be stored or transmitted by default. Any exception must be a separate user-controlled action with a clear purpose and retention period.
4. Signer faces, bodies, voices and conversation content are sensitive personal data. Minimise collection and access.
5. Local history must be optional. Cloud sync must be separate, explicit and revocable.
6. Model-training donations must be independent of ordinary product use and require informed consent.
7. Do not log transcript text, raw frames, audio samples, access tokens or identifiable signer information in normal telemetry.
8. Protect local services and sidecars against unauthorised network access. Bind to loopback unless a reviewed use case requires otherwise.
9. Verify model and update artefacts; maintain dependency and licence records; run static analysis and vulnerability checks.
10. Present uncertainty honestly. Do not label machine output as certified interpretation or legally/medically reliable translation.
11. Include clear limitations and emergency guidance: the system is an assistive communication aid, not a substitute for a qualified interpreter in high-stakes medical, legal or emergency interactions until proven and appropriately approved.
12. Avoid discriminatory or exclusionary defaults. Support regional variation, allow user corrections, and evaluate performance across different signer groups.

# 13. Website and application experience

The website is the primary product. It should have a polished public-facing landing page and a functional application workspace, with responsive layouts for mobile and desktop. The design must be intentional, modern and technically credible without allowing visual effects to obstruct the core interaction.

## 13.1 Public website

- Clear product introduction describing what the system does and what it does not yet guarantee.
- Demonstration section showing the process from signing to translated text and speech.
- Feature overview, research approach and transparent limitations.
- Privacy and data-handling explanation.
- Supported languages, vocabularies and known limitations.
- Documentation, release notes and contact/feedback path.

## 13.2 Application workspace

- **Session start:** Explain camera use, permission and local/cloud processing state.
- **Camera setup:** Select camera, show framing guide and confirm that both hands and relevant body areas are visible.
- **Live status:** Display idle, detecting signing, interpreting, clarification needed, finalising and speaking states.
- **Transcript:** Display provisional and final text distinctly.
- **Confidence and correction:** Offer clear retry, alternative, edit, confirm and cancel actions.
- **Speech output:** Show voice/language controls, repeat, stop and volume/speed preferences.
- **Separate speech-to-text mode:** Require microphone activation and display a clear listening indicator.
- **Session history:** Optional and user-controlled; provide clear/delete/export controls.
- **Settings:** Language, locale, camera, output voice, privacy, processing mode, accessibility and data retention.

## 13.3 Design principles

Use a restrained visual hierarchy, high-contrast typography, accessible target sizes, consistent status language, and minimal modal interruption. Keep the live camera view useful but not dominant. Animation should communicate state changes, not decorate every action. The interface must be usable in bright environments and on smaller screens. Support reduced motion and keyboard navigation. Design for a Deaf signer as the primary operator, not only for a hearing person observing the screen.

# 14. Proposed repository and module organisation

> **Review 2026-12-26 — [REVISED]** Fewer packages, one home for docs, tests beside code, no backend folders until a backend exists. This tree is what the project archive contains.

```text
isl-interpreter/
├── README.md  AGENTS.md  CLAUDE.md  DECISIONS.md  AGENT_PROMPT.md
├── isl_interpreter_agent_build_plan.md
├── .env  .env.example  .gitignore
├── apps/
│   ├── web/              # Next.js static app
│   └── desktop/          # Tauri 2 shell (after web L1)
├── packages/
│   ├── contracts/        # schemas, types, events, feature schema
│   ├── capture/          # camera lifecycle, frame source, framing checks
│   ├── perception/       # MediaPipe worker adapter, normalisation
│   ├── inference/        # ONNX runtime, windowing, abstention
│   ├── session/          # state machine, transcript store
│   ├── speech/           # TTS now, STT later
│   └── ui/               # tokens and accessible components
├── ml/
│   ├── src/islml/        # data, preprocessing, models, training, evaluation, export
│   ├── configs/  annotations/  manifests/  model_cards/  tests/
├── data/                 # gitignored; raw and derived data
├── models/               # gitignored binaries + committed manifests
├── docs/                 # architecture, adr/, research/, rights/, design/, progress.md
├── .planr/specs/         # spec, stories, tasks
├── tests/                # repo checks, e2e, performance
├── scripts/
└── .github/workflows/
```

Dependency direction: `apps → packages → contracts`. Packages do not import apps; `ui` never imports `inference` directly.

<details><summary>Original proposal (superseded, kept for history)</summary>

> **Repository structure proposal.** Adjust only when an agent gives a clear maintainability or deployment reason. Avoid turning this into an unnecessarily complex microservice system.

```text
isl-interpreter/
├── apps/
│   ├── web/                         # Next.js website and application
│   ├── desktop/                     # Tauri 2 shell and desktop integration
│   └── docs/                        # User and developer documentation (optional)
├── packages/
│   ├── ui/                          # Shared design system and components
│   ├── contracts/                   # Shared API/event schemas and types
│   ├── camera/                      # Camera permissions and capture lifecycle
│   ├── perception/                  # Browser perception adapters
│   ├── inference/                   # Runtime interfaces and model adapters
│   ├── session/                     # Session state machine and events
│   ├── transcript/                  # Provisional/final transcript logic
│   └── accessibility/               # Accessibility helpers and patterns
├── backend/
│   ├── api/                         # FastAPI application
│   ├── services/                    # Optional application services
│   ├── persistence/                 # Database models and migrations
│   └── sidecar/                     # Optional local inference service
├── ml/
│   ├── configs/                     # Versioned experiment configurations
│   ├── data/                        # Data manifests; no restricted raw data committed
│   ├── datasets/                    # Dataset adapters and validators
│   ├── annotations/                 # Schemas, guidelines and exports
│   ├── preprocessing/               # Video/pose/audio preprocessing
│   ├── models/                      # Candidate architectures
│   ├── training/                    # Training entry points and losses
│   ├── evaluation/                  # Metrics, splits and reports
│   ├── export/                      # ONNX and deployment export
│   └── model_cards/                 # Model scope, metrics and limitations
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── e2e/
│   ├── performance/
│   └── model_regression/
├── research/
│   ├── literature/                  # Paper summaries and evidence register
│   ├── architecture-decisions/      # ADRs and proposal decisions
│   ├── dataset-rights/              # Rights and consent register
│   └── experiment-reviews/          # Reproducible comparison reports
├── scripts/                         # Developer and data utility scripts
├── .github/workflows/               # CI and release workflows
├── README.md
├── CONTRIBUTING.md
├── SECURITY.md
├── PRIVACY.md
└── LICENSE                          # Select only after rights review
```

</details>

Do not put licensed datasets into the repository unless the licence explicitly allows it. Keep raw data in access-controlled storage with versioned manifests. The public repository may contain schemas, code, synthetic test examples and links to approved data sources without redistributing restricted recordings.

# 15. Module boundaries and interface contracts

The agent must define versioned interfaces between modules before parallel implementation. The names below are conceptual contracts; the exact TypeScript/Python types may be refined during architecture review.

| Module | Responsibility | Contract / output |
|---|---|---|
| `CameraProvider` | Request, start, stop and enumerate camera devices. | Device state, media stream, dimensions, permission/error events. |
| `FrameSource` | Produce sampled frames and timing metadata. | Frame handle or transferable bitmap, timestamp, frame sequence ID. |
| `PerceptionAdapter` | Extract hand, face and body observations. | Landmark arrays, confidence, missing-data masks and frame timestamp. |
| `SigningActivityDetector` | Distinguish probable signing from idle/non-signing activity. | Activity state, confidence and transition events. |
| `TemporalFeatureBuffer` | Retain the bounded feature window and model state. | Feature sequence and timing window; explicit reset/cancel. |
| `SignSequenceModel` | Predict sign sequence or structured latent representation. | Hypotheses, temporal alignment, confidence and unknown regions. |
| `ISLTranslator` | Convert recognised representation into spoken-language text. | Sentence candidates, target language, provenance and confidence. |
| `UncertaintyPolicy` | Decide whether to accept, clarify or abstain. | Decision, reason code and next action. |
| `SessionStateMachine` | Coordinate session states and user interactions. | Typed state transitions and events. |
| `TranscriptStore` | Present provisional/final/corrected text and optional local history. | Transcript events with clear status and retention metadata. |
| `SpeechOutput` | Speak final approved text. | Audio state, queue status, cancel/repeat events. |
| `SpeechInput` | Separate ASR microphone mode. | Interim/final transcript and explicit recording state. |
| `PrivacyController` | Enforce capture, storage and network consent. | Permission state, processing mode, data-handling decision. |
| `ModelRegistry` | Identify compatible model versions and capabilities. | Model metadata, hash, supported inputs/languages and release status. |
| `Diagnostics` | Measure performance and failures. | Redacted metrics and user-approved diagnostic bundle. |

Every interface must define: input schema, output schema, error types, cancellation behaviour, timeouts, ownership of buffers, whether data is sensitive, version compatibility and test cases. Do not pass raw browser media objects across arbitrary modules without documenting lifetime and cleanup. Do not let the UI directly manipulate model internals. Keep model inference behind a stable adapter so the architecture can change without rewriting the application.

# 16. Required implementation and release acceptance

A feature is not complete merely because it renders a screen or returns a hard-coded value. Each implemented feature must include its expected behaviour, failure behaviour, tests, documentation and measured limitations.

## 16.1 Product requirements

- User can open the website on supported mobile and desktop browsers.
- User can start a session and grant camera access deliberately.
- User can see whether the camera is ready and whether signing is being detected.
- The system can recognise and translate only the vocabulary/scope it has actually been trained and validated for.
- Provisional and final results are visibly distinct.
- User can correct, reject, repeat or cancel a translation.
- Approved translations can be spoken through TTS.
- Microphone speech-to-text is a separate, explicitly activated mode.
- Camera/microphone capture stops reliably when the user stops the session or revokes permission.
- Privacy defaults and retention controls are implemented, not just described.
- Errors and limitations are visible and recoverable.

## 16.2 Model release gate

Before a model is integrated into a public demo or release, provide:

- Model architecture, version, parameter count and input/output specification.
- Dataset/source list with licences, rights and permitted use.
- Signer-disjoint train/validation/test methodology.
- Metrics with sample counts and confidence intervals where feasible.
- Human review of semantic translation quality.
- Error analysis and known limitations.
- Latency/memory/runtime benchmarks on target devices.
- Export parity test if using ONNX or another deployment format.
- Model card with supported languages, vocabulary/domain, camera conditions and out-of-scope use.

## 16.3 Desktop release gate

- Clean install and uninstall test on a supported Windows version.
- No developer toolchain required on the user's machine.
- Camera and microphone permissions work and can be revoked.
- Model artefacts are integrity-checked and versioned.
- Desktop updates are signed/verified according to the chosen distribution plan.
- Sidecar lifecycle and local API exposure are secured.
- Privacy and diagnostic controls match the website.

## 16.4 No fabricated performance

Never hard-code a success rate, pretend a model is real when it is mocked, or present a canned translation as live recognition. Demo mode must be labelled. If only a limited vocabulary has been validated, state the scope on-screen. Report failed cases and the conditions under which the model works. An honest limited product is more valuable than a false claim of universal translation.

# 17. Instructions to the next AI agent or development team

This document is the working product specification and research handoff. The agent receiving it must treat it as context and a set of requirements to assess, not as an unquestionable implementation recipe. The agent must first understand the product goal, scope, feature definitions, system boundaries, data constraints and evaluation requirements. It must then perform its own up-to-date research on the parts relevant to its task, inspect original papers, official documentation, dataset cards and licences, and compare the proposals with credible alternatives. It must not simply repeat this document or accept every proposed technique because it appears here.

## 17.1 Required first response after reading this document

Before writing production code, the agent must return a structured review containing:

1. **Understanding of the product:** Restate the sign-to-spoken-language goal, the primary user, the first target language and the distinction between the core system and separate/future modules.
2. **Scope confirmation:** Confirm that the current product is a software-only website; no wearable hardware is in current scope; a Windows executable is a later packaging target; mobile app packaging is a later independent delivery target; speech-to-text is separate; text-to-ISL is future scope.
3. **Research findings:** Identify current relevant research, official APIs, model/runtime options, datasets and licensing restrictions. Include publication dates and distinguish paper publication from dataset release/version dates.
4. **Feature review:** Identify missing, duplicated, ambiguous or incorrectly ordered features. Preserve the feature IDs when recommending changes; propose new IDs for additional features.
5. **Architecture review:** Compare all three system architecture proposals and recommend one with explicit trade-offs. A different architecture may be proposed.
6. **Model review:** Compare the three ranked neural model candidates and any better alternative. Explain why the proposed rank order should be accepted or changed.
7. **Stack review:** Verify package health, current support, compatibility, licences, target-platform support and model-runtime feasibility. Do not lock versions without checking the official release documentation.
8. **Data and rights review:** Identify which datasets are suitable for research, commercial work, evaluation or not usable until permission is obtained. Clearly identify unavailable or uncertain rights.
9. **Risks and unknowns:** State what cannot be established from public evidence, what requires Deaf/ISL expert input, and what experiments would resolve uncertainty.
10. **Decision register:** Mark each major proposal `[ACCEPTED]`, `[REJECTED]`, `[NEEDS-VALIDATION]` or `[BLOCKED]` with a reason and evidence.
11. **Recommended next implementation boundary:** Recommend one independently testable feature/module to implement first, with its dependencies and acceptance checks. Do not write a full codebase before the architecture and interfaces are agreed.

## 17.2 Proposal decision protocol

Every substantive technical proposal in this document is initially only a proposal. The reviewing agent must use one of these exact labels:

- `[PROPOSED]` — an option that has been identified but not yet accepted.
- `[ACCEPTED]` — a decision supported by evidence and approved for this project.
- `[REJECTED]` — an option that should not be used; record the exact rejection reason.
- `[NEEDS-VALIDATION]` — promising but requires an experiment, benchmark, expert review or rights check.
- `[BLOCKED]` — cannot proceed until a stated dependency, licence, consent, hardware, access or decision is resolved.
- `[IMPLEMENTED]` — implemented and merged, with commit or artifact reference.
- `[VERIFIED]` — acceptance criteria passed with test evidence.

When rejecting a proposal, use this format:

```text
Proposal ID: [exact section or proposal name]
Status: [REJECTED]
Reason: [specific technical/product/legal/privacy/deployment issue]
Evidence: [paper, official documentation, benchmark or reproduced test]
Replacement: [alternative, or “none yet”]
Migration impact: [what changes in the design, data, interface or repository]
Open question: [what remains unresolved]
```

Do not silently delete or rewrite another agent's decision. Add a new decision record that explains the change. If two agents disagree, preserve both positions and ask the user to resolve a product-level decision when evidence cannot settle it.

## 17.3 Rules for separate feature implementation sessions

A feature section is intended to be portable into a new AI session. When an agent receives an individual feature section, it must:

- Read the synopsis, scope, principles, dependencies, interface contracts and acceptance criteria from this document or request the complete document if the feature excerpt does not include them.
- Treat the feature's plain-language definition as the required product behaviour.
- Treat its technical research proposals as candidates, not mandated implementation choices.
- Check current official documentation and relevant papers for the chosen approach.
- Inspect the existing repository and current interfaces before modifying files.
- Reuse agreed contracts, design tokens and shared components.
- Implement only the requested feature and necessary dependencies; do not rewrite unrelated modules.
- Add unit, integration and end-to-end tests appropriate to the feature.
- Document setup, environment variables, model files, permissions, known limitations and manual validation steps.
- Report every changed file, command executed, test result, known failure and remaining task.
- Never claim a test passed if it was not executed. Never claim a real model exists if the feature is currently mocked.

## 17.4 Feature completion report template

```text
Feature ID and name:
Status: [IMPLEMENTED] / [NEEDS-VALIDATION] / [BLOCKED]
Product behaviour implemented:
Architecture/technique selected:
Alternatives evaluated:
Files created or changed:
Interface contracts used or changed:
Tests added:
Tests executed and results:
Manual verification performed:
Performance measurements:
Privacy/data-handling implications:
Known limitations and failure cases:
Open decisions:
Next dependency or recommended feature:
```

## 17.5 Collaboration between agents

Different agents may research datasets, model architecture, UI, backend, deployment or individual features. They must not independently redefine shared terms, API contracts, transcript states, model output schemas or privacy rules. Use the shared contract section and maintain a versioned architecture decision record. If an agent proposes a breaking change, it must describe which modules and existing work are affected. Keep model research separate from product UI implementation, and keep the separate speech-to-text module from contaminating the sign-recognition pipeline.

## 17.6 Research and evidence quality

Prefer original peer-reviewed papers, official project repositories, technical documentation, dataset cards, licence texts and independently reproducible benchmarks. Record dates. A vendor marketing page can help explain user-facing product behaviour but is not sufficient evidence for proprietary model internals or comparative accuracy. A preprint is useful research evidence but must be labelled as a preprint and assessed for experimental quality. Verify that the cited paper title, authors, URL and claims match. Where sources conflict, describe the disagreement rather than selecting the most convenient number.

## 17.7 Implementation priority without a timeline

The implementation order should follow dependencies, not a calendar. A sound first technical vertical slice is: camera permissions and capture → visible framing/status → landmark/feature extraction → stored test sequence → one baseline recognition model → transcript display → confidence/abstention → TTS. The team should first prove the data and inference contracts on a small, legally usable and signer-reviewed sample. Continuous natural conversation remains the product objective, but the system must expand from measured baselines rather than falsely claiming a complete solution from an isolated-sign demo.

---

# 18. Verified research register (2026-12-26)

**Scope of this review:** 14 web searches plus package-registry checks. Most evidence was read as search excerpts of the cited pages, not full papers. Licences must be re-read at the source before any data download. Not re-verified: the original references 1, 11–15, 30–40, and the 150-query count in Appendix A.

| ID | Source | Type / date | Supports |
|---|---|---|---|
| R1 | [Every Sign Counts (ISL-5K)](https://arxiv.org/abs/2612.41394) | preprint, 24 Dec 2026 | sign-level ISL data |
| R2 | [ISL-Connect](https://arxiv.org/abs/2612.32802) | preprint, 20 Dec 2026 | isolated-sign signer-independent results |
| R3 | [PoseStitch-SLT](https://arxiv.org/html/2511.00270v1) | preprint of EMNLP 2025 paper | iSign BLEU-4 |
| R4 | [Temporal motion features, ISL pose-to-text](https://arxiv.org/pdf/2609.12993) | preprint, Sep 2026 | iSign BLEU |
| R5 | [ISH-NEWS](https://www.nature.com/articles/s41598-026-60893-0) | Scientific Reports, Jul 2026 | scope, not signer-independent |
| R6 | [ISLTranslate repository](https://github.com/Exploration-Lab/ISLTranslate) | official repo | licence, reference-text check |
| R7 | [GloSL ISL card](https://huggingface.co/datasets/pedroodb/glosl-isl) | third-party dataset card | split leakage |
| R8 | [INCLUDE, Zenodo 4010759](https://zenodo.org/records/4010759) | official, CC BY 4.0 | L1 data |
| R9 | [Online CSLR and translation](https://aclanthology.org/2024.emnlp-main.619) | EMNLP 2024 | sliding-window method |
| R10 | [SHuBERT](https://arxiv.org/abs/2411.16765) | preprint, 2024–2025 | pose pretraining |
| R11 | [Uni-Sign](https://arxiv.org/pdf/2501.15187v2); [licence as reported](https://huggingface.co/0xRafie/uni-sign-sibi) | ICLR 2025; third-party card | pretraining, weight licence |
| R12 | [onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web) | registry | current runtime |
| R13 | [ONNX Runtime 1.29 summary](https://curiouslm.com/blog/onnx-runtime-1-29-webgpu-local-ai) | secondary | JSEP/WebGL deprecation |
| R14 | [Holistic Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker) | official docs | web API |
| R15 | [MediaPipe PR 6422](https://github.com/google-ai-edge/mediapipe/pull/6422) | project PR, Nov 2026 | WebGL requirement |
| R16 | [WebGPU support](https://en.wikipedia.org/wiki/WebGPU) | secondary | browser support |
| R17 | [piper1-gpl discussion](https://github.com/OHF-Voice/piper1-gpl/discussions/218) | project repo | GPL-3.0 |
| R18 | [DPDP commencement](https://www.consently.in/blog/dpdp-13-november-2026-not-your-deadline) | secondary; confirm in Gazette | 13 May 2027 |
| R19 | [IndicConformer ONNX export card](https://huggingface.co/mobilebytesensei/betterflow-indicconformer-ctc) | third-party card | upstream MIT |
| R20 | [MDN processLocally](https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition/processLocally) | official docs | on-device STT |
| R21 | [Browser INCLUDE recogniser](https://github.com/aJoshiG/isl-recognition) | open-source project | prior implementation |
| R22 | [iSign](https://aclanthology.org/2024.findings-acl.643) | ACL Findings 2024 | dataset |
| R23 | [BOBSL release note](https://bbc.in/3HIlw6v) | BBC | non-commercial |
| R24 | [Next.js release tracker](https://changelogs.us/nextjs/) and npm registry | secondary + registry | 16.5.3 |

**Corrections to the original text**

- Section 8.4 calls SignBind-LLM a "September 2026 version". Its arXiv identifier (2509.00030) indicates a 2025 first submission; the version date was not verified.
- Appendix A lists search strings; it is a topic checklist, not evidence.

---

# 19. Build order (dependency-based)

1. Foundation and contracts (US-001).
2. Capture, framing, perception worker (US-002, US-003).
3. Data manifests, rights register, splits, evaluation harness (US-004).
4. Baseline sign model, export parity (US-005).
5. Live recognition with abstention, transcript (US-006).
6. Speech, workspace, phrase board (US-007): **L1 release**.
7. Phrases, fingerspelling, sentence layer (US-008): L2 and L3.
8. Desktop (US-009) and speech-to-text (US-010).

Stories and tasks are in `.planr/specs/SPEC-001-isl-interpreter/`.

---

# Appendix A. Search audit — 150 distinct research queries

A total of **150 distinct search queries** were executed in the research pass for this document, grouped below by topic. This count refers to search query strings submitted, not to 150 unique sources or 150 papers. The queries were batched into five web-search calls for coverage. The list is included so future agents can see what was investigated, reproduce the search strategy, identify gaps and extend it. Research is time-sensitive; rerun searches before major model, framework, dataset or licence decisions.

## A1. ISL linguistics and task definition (001–030)

001. Indian Sign Language grammar linguistic structure non manual markers research  
002. Indian Sign Language continuous sign language recognition sentence translation research  
003. Indian Sign Language sign language recognition challenges regional variation dialect signer independent  
004. Indian Sign Language facial expressions grammatical markers head movement body posture linguistics  
005. Indian Sign Language gloss annotation conventions sign language corpus  
006. Indian Sign Language morphology spatial grammar classifier constructions research  
007. Indian Sign Language fingerspelling numbers proper nouns recognition research  
008. Indian Sign Language conversational corpus natural signing dataset  
009. Indian Sign Language regional variation Maharashtra Marathi language sign language  
010. Indian Sign Language sign language interpreters Deaf community evaluation co-design  
011. continuous sign language recognition survey 2024 2025 2026  
012. sign language translation survey gloss based gloss free 2025  
013. sign language recognition isolated vs continuous recognition distinction  
014. sign language translation spoken language grammar reordering evaluation  
015. sign language non manual features facial expression recognition translation  
016. sign language coarticulation transitional movements segmentation continuous signing  
017. sign language discourse context coreference spatial reference translation  
018. sign language ambiguity recognition confidence abstention human correction  
019. sign language natural language translation hallucination semantic adequacy  
020. sign language low resource languages dataset development guidelines  
021. Indian Sign Language Research and Training Centre official resources dictionary corpus  
022. ISLRTC Indian Sign Language dictionary API data licensing  
023. Indian Sign Language sign bank video dictionary research limitations  
024. Indian Sign Language corpus datasets academic research videos  
025. Indian Sign Language recognition datasets signer independent benchmark  
026. Indian Sign Language regional corpus dataset Maharashtra  
027. Indian Sign Language datasets consent copyright license research  
028. Indian Sign Language sign language annotation guidelines gloss sentence  
029. Indian Sign Language Deaf signer data collection ethical research consent  
030. Indian Sign Language benchmark evaluation metrics BLEU ROUGE WER human evaluation

## A2. Dataset coverage, access and annotation (031–060)

031. iSign dataset Indian Sign Language 118000 videos paper dataset details  
032. ISLTranslate dataset 31000 sentence phrase pairs download license  
033. INCLUDE Indian sign language dataset continuous sentences dataset paper  
034. ISH-NEWS Indian Sign Language dataset 4222 sentence videos dataset details  
035. Indian Sign Language INSIGNVID dataset details limitations  
036. Indian Sign Language ISL-CSLTR dataset continuous sign recognition dataset  
037. Indian Sign Language dataset data splits signer independent train validation test  
038. Indian Sign Language dataset signers diversity age gender regional variation  
039. Indian Sign Language dataset annotation gloss sentence level timestamps  
040. Indian Sign Language open datasets GitHub Kaggle Hugging Face  
041. Indian Sign Language dataset license commercial use iSign ISLTranslate  
042. Indian Sign Language vocabulary coverage common everyday conversation corpus  
043. Indian Sign Language dictionary video resources official ISLRTC  
044. ISL dataset synthetic data generation continuous signing SynICS 2025  
045. Indian Sign Language dataset domain shift broadcast videos conversational signing  
046. Indian Sign Language dataset collection protocol camera setup lighting signer consent  
047. sign language dataset annotation tool ELAN gloss time alignment  
048. sign language dataset annotation tools SignStream ELAN recommendations  
049. sign language corpus annotation inter annotator agreement sign gloss  
050. sign language dataset data augmentation pose video temporal augmentation  
051. sign language low resource sign language data augmentation self supervised learning  
052. sign language synthetic video generation signer avatars dataset augmentation limitations  
053. sign language signer independent evaluation split leakage identity  
054. sign language dataset benchmark WER BLEU ROUGE chrF COMET evaluation  
055. sign language translation evaluation human evaluation Deaf native signers  
056. ISL research dataset open access continuous sign language sentence level 2026  
057. Indian Sign Language video dataset regional dialect variants Maharashtra  
058. Indian Sign Language fingerspelling dataset letters numbers signs recognition  
059. sign language dataset privacy consent licensing participant rights video  
060. sign language dataset representation bias signers camera background demographics

## A3. Recognition and translation model architectures (061–090)

061. continuous sign language recognition architecture spatial temporal transformer CTC survey  
062. sign language recognition graph convolutional network skeleton landmarks temporal graph convolution  
063. sign language recognition spatio temporal graph convolution networks hands face body  
064. sign language recognition 3D CNN CNN LSTM architecture continuous sign recognition  
065. sign language translation transformer encoder decoder architecture video to text  
066. sign language translation multi stream transformer hand face body modalities  
067. sign language translation gloss free end to end architecture 2024 2025  
068. gloss based sign language translation gloss recognition CTC transformer  
069. sign language translation connectionist temporal classification CTC alignment gloss  
070. sign language recognition temporal segmentation boundary detection continuous stream  
071. sign language recognition temporal convolutional network TCN architecture  
072. sign language recognition bidirectional LSTM transformer comparison low resource  
073. sign language recognition conformer architecture temporal modeling  
074. sign language recognition vision transformer video Swin transformer architecture  
075. sign language translation multimodal fusion cross attention architecture  
076. sign language translation hierarchical transformer sign pose language model  
077. sign language translation sign gloss text multitask learning architecture  
078. sign language translation sequence to sequence attention beam search  
079. sign language recognition self supervised pretraining masked video modeling  
080. sign language recognition contrastive learning signer invariant representations  
081. sign language knowledge distillation lightweight student model real time  
082. sign language recognition domain adaptation camera viewpoint signer variation  
083. sign language translation uncertainty estimation confidence calibration abstention  
084. sign language translation hallucination mitigation constrained decoding  
085. sign language recognition few shot personalization adaptation  
086. sign language recognition online streaming causal transformer low latency  
087. sign language recognition sliding window streaming chunkwise processing  
088. sign language recognition transformer latency real time edge devices  
089. sign language translation semantic metrics COMET BLEURT BERTScore evaluation  
090. sign language models benchmark Phoenix 2014T CSL-Daily How2Sign WLASL

## A4. Visual perception, camera and robustness (091–120)

091. MediaPipe Holistic landmark model pose face hands official documentation web  
092. MediaPipe Tasks Vision Hand Landmarker web JavaScript official documentation  
093. MediaPipe Holistic Landmarker Python face hand pose landmark count  
094. MediaPipe hand tracking limitations occlusion fast movement lighting camera view  
095. OpenPose hand face body keypoints sign language recognition comparison  
096. MMPose hand pose estimation 2D 3D official docs  
097. RTMPose hand pose estimation real time on device model  
098. YOLO pose hand keypoint tracking real time sign language  
099. SAM 2 video segmentation hand occlusion sign language research  
100. hand shape recognition fine finger articulation RGB video limitations  
101. sign language facial expression recognition nonmanual markers face landmarks  
102. sign language body pose estimation upper body camera framing requirements  
103. sign language video preprocessing frame sampling temporal resolution FPS  
104. sign language motion blur low light occlusion robustness data augmentation  
105. sign language camera viewpoint invariance cross view recognition multi view  
106. sign language recognition egocentric first person camera wearable viewpoint  
107. sign language recognition chest mounted camera viewpoint  
108. sign language recognition mobile phone camera real time browser application  
109. sign language signer independent cross signer generalization domain adaptation  
110. sign language personalized adaptation few shot signer adaptation  
111. sign language domain generalization camera background lighting variation  
112. sign language coordinate normalization body relative hand pose camera scale  
113. sign language hand orientation 3D pose monocular estimation ambiguity  
114. sign language RGB video vs skeleton keypoint multimodal fusion comparison  
115. sign language hand face body multimodal feature fusion attention  
116. sign language data augmentation viewpoint rotation spatial temporal augmentation  
117. sign language real time hand tracking latency benchmark mobile CPU GPU  
118. sign language recognition occluded hands two hands tracking identity association  
119. sign language camera privacy processing video locally no storage  
120. Next.js official documentation App Router React TypeScript architecture current

## A5. Product engineering, runtimes and speech technology (121–150)

121. Next.js official documentation progressive web app service worker installable PWA  
122. Tauri 2 official docs Next.js React desktop Windows exe  
123. Tauri 2 architecture Rust webview desktop application official documentation  
124. Next.js static export limitations Tauri desktop integration  
125. React webcam getUserMedia MediaDevices API secure context browser permissions  
126. Web Workers OffscreenCanvas video processing browser machine learning performance  
127. WebGPU browser machine learning inference ONNX Runtime GPU execution provider  
128. ONNX Runtime WebGPU official documentation browser inference performance  
129. TensorFlow.js WebGPU backend browser machine learning documentation  
130. PyTorch export ONNX deployment browser onnxruntime web documentation  
131. WebNN API browser machine learning inference status 2026  
132. browser camera video frame processing requestVideoFrameCallback API  
133. web real time camera video streaming local inference no upload privacy architecture  
134. Next.js FastAPI backend architecture separate inference service  
135. FastAPI official docs async deployment websocket streaming  
136. FastAPI WebSocket streaming real time application docs  
137. Rust PyO3 Python integration performance extension official docs  
138. Rust axum websocket inference server python model serving tradeoffs  
139. Tauri 2 Python backend sidecar packaging windows exe official docs  
140. Python PyTorch CUDA inference model serving official docs  
141. TorchScript deprecated torch export ONNX PyTorch 2.6 2025 deployment  
142. ONNX Runtime quantization dynamic static quantization official docs  
143. TensorRT model optimization edge GPU official documentation  
144. OpenVINO model optimization CPU deployment official documentation  
145. PyTorch Lightning training reproducibility documentation  
146. Weights and Biases experiment tracking machine learning docs  
147. MLflow model registry experiment tracking docs  
148. DVC dataset version control machine learning documentation  
149. Hugging Face evaluate metric library WER BLEU docs  
150. Wispr Flow speech to text model architecture current Canto 2 research documentation

---

# Appendix B. Key source register

The sources below are a starting register, not a substitute for reading the exact versions and licence texts used by the project.

1. [Continuous Sign Language Recognition review](https://www.sciencedirect.com/science/article/pii/S0306457324001341)
2. [ISLTranslate: Dataset for Translating Indian Sign Language — ACL Anthology](https://aclanthology.org/2023.findings-acl.665/)
3. [ISLTranslate research repository](https://github.com/Exploration-Lab/ISLTranslate)
4. [iSign dataset card](https://huggingface.co/datasets/Exploration-Lab/iSign)
5. [FDMSE-ISL dataset page](https://cs.rkmvu.ac.in/~isl/dataset.html)
6. [ISH-NEWS, Scientific Reports (2026)](https://www.nature.com/articles/s41598-026-60893-0)
7. [ISLRTC FAQ and dictionary information](https://islrtc.nic.in/faq/)
8. [ISLRTC video gallery](https://islrtc.nic.in/video-gallery/)
9. [Sign Language Transformers, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Camgoz_Sign_Language_Transformers_Joint_End-to-End_Sign_Language_Recognition_and_Translation_CVPR_2020_paper.html)
10. [Gloss-Free End-to-End Sign Language Translation, ACL 2023](https://aclanthology.org/2023.acl-long.722/)
11. [Sign Language Translation survey](https://www.mdpi.com/2078-2489/14/2/79)
12. [Sign Language Processing research review](https://www.sciencedirect.com/science/article/pii/S0925231224017867)
13. [Hand-aware graph convolution network for skeleton-based sign language recognition, 2025](https://www.sciencedirect.com/science/article/pii/S294971592400074X)
14. [Gloss-free sign language translation based on fusion attention, Applied Soft Computing, December 2025](https://www.sciencedirect.com/science/article/pii/S1568494625011615)
15. [SignBind-LLM: Multi-Stage Modality Fusion for Sign Language Translation](https://arxiv.org/abs/2509.00030)
16. [MediaPipe Holistic Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker)
17. [MediaPipe Hand Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)
18. [MMPose project](https://github.com/open-mmlab/mmpose)
19. [ONNX Runtime Web documentation](https://onnxruntime.ai/docs/tutorials/web/)
20. [ONNX Runtime WebGPU execution provider](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html)
21. [Next.js App Router documentation](https://nextjs.org/docs/app)
22. [Next.js Progressive Web App guide](https://nextjs.org/docs/app/guides/progressive-web-apps)
23. [Tauri 2 architecture](https://v2.tauri.app/concept/architecture/)
24. [Tauri with Next.js](https://v2.tauri.app/start/frontend/nextjs/)
25. [OpenAI Whisper overview](https://openai.com/index/whisper/)
26. [Wispr Flow Canto-2](https://wisprflow.ai/canto-2)
27. [Wispr Flow: How speech-to-text works](https://wisprflow.ai/dictation-blogs/speech-to-text-how-it-works)
28. [Wispr Flow product overview](https://wisprflow.ai/why-flow)
29. [WCAG 2.2](https://www.w3.org/TR/WCAG22/)
30. [MDN: MediaDevices.getUserMedia](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)
31. [ST-GCN: Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition](https://arxiv.org/abs/1801.07455)
32. [Tauri 2 frontend integration documentation](https://v2.tauri.app/start/frontend/)
33. [PyTorch ONNX export documentation](https://pytorch.org/docs/stable/onnx.html)
34. [FastAPI documentation](https://fastapi.tiangolo.com/)
35. [ELAN linguistic annotation tool](https://archive.mpi.nl/tla/elan)
36. [CVAT documentation](https://docs.cvat.ai/)
37. [Label Studio documentation](https://labelstud.io/guide/)
38. [MLflow documentation](https://mlflow.org/docs/latest/index.html)
39. [DVC documentation](https://dvc.org/doc)
40. [Hugging Face Evaluate documentation](https://huggingface.co/docs/evaluate/index)

---

# Appendix C. Initial decision register

All entries begin as proposals unless the user explicitly approves them after review.

| Decision ID | Topic | Initial status | Required next action |
|---|---|---|---|
| ADR-001 | Primary product is a software-only ISL sign-to-spoken-language website | `[PROPOSED]` | Confirm scope; no wearable hardware in current project. |
| ADR-002 | React + TypeScript + Next.js website | `[PROPOSED]` | Verify current Next.js capabilities, browser camera requirements and deployment constraints. |
| ADR-003 | Python + FastAPI backend | `[PROPOSED]` | Define which backend features are actually required for local-first mode. |
| ADR-004 | PyTorch custom sign model research | `[PROPOSED]` | Compare three model families and validate from-scratch versus transfer-learning boundary. |
| ADR-005 | Multi-stream model with CTC and Transformer translation as first candidate | `[NEEDS-VALIDATION]` | Run baselines and ablations on lawful signer-disjoint ISL data. |
| ADR-006 | Gloss-free end-to-end translation | `[NEEDS-VALIDATION]` | Compare against gloss-assisted training on the same data and evaluation split. |
| ADR-007 | Landmark-first graph model | `[NEEDS-VALIDATION]` | Benchmark detail loss, robustness and speed against RGB features. |
| ADR-008 | MediaPipe as perception baseline | `[PROPOSED]` | Evaluate hand, face and body tracking on ISL samples and target devices. |
| ADR-009 | ONNX Runtime Web for browser inference | `[PROPOSED]` | Test WebGPU and WASM across actual browser/device matrix. |
| ADR-010 | Tauri 2 for Windows executable | `[PROPOSED]` | Build a minimal packaging proof and test Next.js integration, camera APIs and sidecar requirements. |
| ADR-011 | Rust for desktop/native boundary only | `[PROPOSED]` | Use profiling to identify any additional bottleneck requiring native implementation. |
| ADR-012 | Local-first camera processing | `[PROPOSED]` | Verify network behaviour and runtime feasibility. |
| ADR-013 | Optional explicit cloud fallback | `[PROPOSED]` | Threat-model data transfer and compare user value/cost. |
| ADR-014 | Speech-to-text as separate module | `[ACCEPTED AS PRODUCT SCOPE]` | Keep interface and model pipeline independent from ISL recognition. |
| ADR-015 | Future text-to-ISL/avatar output | `[FUTURE / NOT IN CURRENT RELEASE]` | Research separately with Deaf/native ISL reviewers. |
| ADR-016 | Dataset commercial rights | `[BLOCKED UNTIL RIGHTS AUDIT]` | Confirm dataset-specific licences and written permissions. |
| ADR-017 | 100% accuracy / zero latency | `[REJECTED AS GUARANTEE]` | Replace with measurable quality, latency and uncertainty targets. |

---

## C.1 Review entries, 2026-12-26 (reviewer recommendations; approve in `DECISIONS.md`)

| ID | Verdict | Decision and reason |
|---|---|---|
| ADR-001 | ACCEPTED | Software-only web product |
| ADR-002 | REVISED | Next.js static export so one build serves web and Tauri |
| ADR-003 | REVISED | No backend in Release 1; Python is for ML |
| ADR-004 | ACCEPTED | PyTorch |
| ADR-005 | REVISED | Landmark temporal model + sliding window first; multi-stream later |
| ADR-006 | REJECTED (Release 1) | Translation quality too low [R3][R4] |
| ADR-007 | REVISED | Promoted to primary; detail loss still NEEDS-VALIDATION |
| ADR-008 | ACCEPTED | Baseline, with parity contract |
| ADR-009 | ACCEPTED | WebGPU with WASM fallback |
| ADR-010 | NEEDS-VALIDATION | Prove in WebView2 |
| ADR-011 | ACCEPTED | Rust only at the desktop boundary |
| ADR-012 | ACCEPTED | Local-first |
| ADR-013 | REJECTED (Release 1) | No cloud fallback |
| ADR-014 | ACCEPTED | STT separate |
| ADR-015 | ACCEPTED | Future only |
| ADR-016 | REVISED | Two data lanes and a rights register |
| ADR-017 | ACCEPTED | No perfection guarantees |
| ADR-018 | NEEDS APPROVAL | Capability levels L1–L4 |
| ADR-019 | NEEDS APPROVAL | Own weights with own self-supervised pretraining |
| ADR-020 | PROPOSED | Versioned feature schema shared by training and runtime |
| ADR-021 | PROPOSED | Signer- and video-disjoint splits |
| ADR-022 | PROPOSED | Browser TTS first; Piper not bundled |
| ADR-023 | PROPOSED | STT on-device, or explicit consent |
| ADR-024 | NEEDS APPROVAL | English first |
| ADR-025 | PROPOSED | Consent records ready for DPDP |
| ADR-026 | BLOCKED | ISL-5K / news-derived data pending rights |
| ADR-027 | PROPOSED | pnpm + uv monorepo |

---

# Appendix D. Project completion definition

The project should be considered a credible first release only when it can demonstrate a clearly defined, signer-validated ISL scope through the website; capture and interpret live signing under stated camera conditions; produce a faithful spoken-language output or safely abstain; operate with transparent camera and privacy controls; show repeatable evaluation on held-out signers; distinguish validated capabilities from experimental ones; and provide a documented route to the Windows desktop package. A system that recognises a few isolated hand poses, plays a canned audio file, or displays a prewritten sentence is a prototype of a user interface, not a completed sign-language translation system.

The ultimate direction remains broader: continuous, context-aware, useful ISL communication that can operate in ordinary interactions. That goal must drive the research and engineering, while each released capability remains limited to what the data, validation and measured performance actually support.
