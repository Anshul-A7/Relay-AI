# Indian Sign Language Interpreter — Product, Research and Agent Build Specification

**Document type:** Product definition, technical research brief, architecture proposal and reusable AI-agent handoff  
**Research cut-off:** 26 December 2026  
**Primary product:** Browser-based web application  
**Current delivery:** Website only; responsive on desktop and mobile browsers.  
**Out of current scope:** Windows `.exe`, native Android/iOS applications, and wearable hardware. These may be reconsidered after the website is complete.  
**Primary source language:** Indian Sign Language (ISL)  
**Primary direction:** ISL video → spoken-language text → generated speech  
**Status:** FINALIZED EXECUTION SPECIFICATION. The product direction and primary architecture are approved. Agents must begin implementation directly; they must not restart the project-wide review or wait for another approval round.

---

> **Revision 2026-12-26.** The independent research review and subsequent user decisions have been incorporated. The final execution directive at the very bottom is authoritative. Historical review notes and research references are retained for context only; they do not reopen product scope or delay implementation. Source tags `[R#]` resolve in section 18.

---

# 0. Instructions to every AI agent reading this document

This document is the finalized product and execution specification. Read it completely, then begin work in the supplied repository. The overall product direction, website-first scope, server-side inference direction, and goal of building the complete continuous ISL interpreter are approved. Do not produce another project-wide research review, do not ask the user to re-approve the plan, and do not delay implementation while debating the architecture again.

The feature definitions describe the required product behaviour. Technical sections contain researched candidates and engineering guidance. Use them to make sound implementation decisions, verify details just in time, and record meaningful changes in the decision log. You have authority to choose the best compatible implementation among the documented candidates and to improve a technical detail when evidence or actual integration requires it. Do not stop for approval on ordinary engineering decisions. Ask the user only when a decision requires their credentials, incurs a material expense, changes the product scope, creates an irreversible/destructive action, or is blocked by a legal/data-access issue that cannot be resolved through an alternative.

Build the complete website product as one integrated, continuous ISL-to-text-and-speech interpreter. Do not downgrade the goal into an isolated-gesture demo or treat L1/L2/L3/L4 as separate products or release gates. Internal components may be implemented in dependency order and parallel workstreams, but they must be integrated continuously toward the complete system. Testing, metrics and honest reporting happen alongside implementation; they are not a separate pre-build phase or a reason to postpone coding.

The website sends live camera frames to the remote inference service. All primary visual perception, recognition and translation inference runs on the server. Do not download model weights or run the main sign-language model in a visitor's browser. The browser handles camera capture, stream transport, user experience, transcript display and speech playback.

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

Do not dismiss a desired capability by saying it is “impossible” without defining the exact operating conditions, reviewing research, and testing feasible alternatives. Investigate difficult requirements through strong architectures, available research, AI-assisted data workflows, alternative representations and combinations of methods. Build toward the complete continuous system from the beginning; do not use an easy isolated-sign demo as the final scope. At the same time, do not promise perfect recognition, 100% precision, perfectly grammatical translation, or zero latency. Define measurement conditions, report failures as well as successes, and never disguise an untested claim as a result.

## 0.3 Source and research rules

Use current primary research, peer-reviewed work, official dataset pages, model cards, licences, and official framework documentation wherever possible. Check the usage terms of each dataset and model before using it. Do not let one unavailable dataset stop unrelated engineering work: use other permitted datasets, build adapters, prepare annotation pipelines, and continue with data that is clearly authorised. Publicly viewable, downloadable, or free resources are not automatically authorised for model training, redistribution or commercial use.

For every major recommendation, state what is known, what is inferred, and what still needs verification. Record publication dates and distinguish a paper's publication date from the date of its experiments or dataset release. Do not compare benchmark numbers from different datasets or evaluation protocols as if they were directly comparable.

## 0.4 Coding and integration rules

Build features as separate, testable modules with explicit inputs, outputs, ownership and acceptance criteria. Integrate camera capture, remote visual perception, continuous sign recognition, sentence translation, confidence handling, transcript, text-to-speech and the separate speech-to-text module through versioned contracts. Keep the core model in the remote Python inference service. Stream camera frames to the server over an encrypted, low-latency connection; do not require model downloads in the browser. Keep video processing in memory by default and avoid persistent raw-video storage unless a separately approved research workflow requires it. Write tests as each component is implemented, fix failures immediately, and keep progressing through the dependency graph.

---

## 0.6 Final product and architecture decisions

The product goal is one complete, continuous Indian Sign Language interpreter delivered as a website. The system is not being split into separate L1, L2, L3 and L4 products. Those labels may be used internally to describe evaluation coverage, but they are not release gates and must not narrow the build objective. Build the full pipeline: live camera input, visual understanding of hands/face/body, signing activity and phrase boundaries, continuous sign-sequence recognition, ISL linguistic representation, context-aware English translation, uncertainty handling, transcript and speech output.

The selected system direction is a lightweight browser client connected to a remote Python inference service. Video frames are captured in the browser and streamed to the server, where the custom model performs visual perception and sign interpretation using available CPU/GPU compute. Results stream back to the website for display and speech. Model weights remain on the server; visitors do not download large model files. The frontend and inference service may be deployed separately.

The initial spoken-language output is English. Speech-to-text remains a separate companion mode. Text-to-ISL, native mobile apps, Windows packaging and wearable hardware are outside the current website build.

The model direction is a full continuous multi-cue architecture from the beginning. Combine detailed video information with hand/face/body or pose representations where useful; do not make a hand-landmark-only isolated-sign classifier the final architecture. Train the project's task model using our own weights and approved data. Use isolated-sign datasets as auxiliary training resources where suitable, and use sentence-level/continuous ISL data plus properly reviewed annotations for sequence recognition and translation. Where a public resource is limited, continue building data adapters, annotation tools, training pipelines and model components rather than stopping the project.

Quality checks, signer-disjoint evaluation, latency measurement and failure reporting are continuous engineering practices. They must not become a reason to postpone implementation or reduce the target to a toy demonstration. Do not claim capabilities or performance that have not been measured.

# 1. Project synopsis — what we are building

We are building a complete, real-time **Indian Sign Language Interpreter** as a responsive website whose purpose is to let an ISL signer communicate with someone who does not understand sign language by signing naturally in front of an ordinary computer or phone camera and having the system interpret the ongoing signing into clear English text and audible speech; the website will include guided onboarding and camera-permission handling, live camera preview and framing-quality assistance, continuous camera capture, secure low-latency streaming of video frames to a remote inference server, multi-cue visual understanding of both hands and fine finger configurations together with arm movement, upper-body posture, head movement, facial expression and other non-manual grammatical information, signing-activity and phrase-boundary detection, continuous temporal sign-sequence recognition, support for fingerspelling, numbers, names, regional variants and unknown signs, an ISL-aware linguistic representation and context-aware English sentence translation that does not mechanically substitute isolated dictionary words, incremental transcript updates, confidence estimation and a clarification flow for ambiguous or incomplete signing, configurable text-to-speech, a conversation workspace with turn history and user corrections, and a separate speech-to-text companion mode for a speaking conversation partner; the browser will handle the user interface, camera capture, stream transport, transcript display and speech playback, while a remote Python inference service will host the custom-trained ISL perception, recognition and translation model on suitable server compute so that visitors do not need to download model weights or run inference locally; the training and data pipeline will use available ISL datasets, permitted recordings, AI-assisted preparation and annotation tools, signer-independent evaluation and Deaf/native ISL review, while model architectures, training objectives, visual representations and deployment optimisations will be selected and improved during execution without reopening the approved product direction; the project is intended to be built as one integrated, ambitious continuous interpretation system rather than a limited isolated-gesture demo, with performance measured honestly under stated camera, signer, language and environment conditions. Windows packaging, native mobile applications, wearable hardware and text-to-ISL generation are outside the current website scope and may be considered separately after the website is complete.

---

# 2. Product definition and boundaries

## 2.1 The problem

A person who communicates through ISL may need to interact with someone who does not understand ISL. Dictionary-style demonstrations and isolated gesture classifiers can show or identify individual signs, but they do not by themselves provide dependable, continuous, context-aware interpretation of natural signing. Real signing uses handshape, movement, location, orientation, both hands, facial expression, head movement, body posture, spatial reference, fingerspelling, and linguistic context. A useful interpreter must connect these cues across time, understand the signed utterance, generate a spoken-language sentence, and make the result available as text and speech.

## 2.2 Intended user experience

A user opens the website, chooses the source-language profile and output language, grants camera access, positions themselves so the camera can see the required signing region, and starts an interpreter session. The application provides live visual feedback and a clear indication of whether the camera can see the hands and other relevant cues. When the user signs, the system detects signing activity, interprets the continuous sequence, updates the transcript, and speaks a completed or sufficiently stable translation. The user can stop speech, repeat it, edit or correct an inaccurate output, clear the session, and choose whether any correction may be shared for research. The other person can optionally respond by speaking, with their speech transcribed in a **separate speech-to-text mode**. Sign-to-speech is the primary product pipeline; speech-to-text is an independent companion pipeline; text-to-sign is a further independent research and product direction.

## 2.3 Current scope

**In scope:** A responsive website, live camera capture, remote server-side video inference, a custom-trained continuous ISL recognition/translation model, English text and speech output, conversation workspace, separate speech-to-text companion mode, Python training and inference services, deployment, testing and model evaluation.

**Separate website module:** Speech-to-text for a conversation partner. It has its own audio capture, recognition, transcript and settings. It may exchange text with the conversation workspace, but it must not be embedded into the sign-recognition model.

**Future direction, not part of the current build:** Text or speech transcript to ISL representation and visual sign output. This requires its own language-to-ISL translation and sign-production system, including a validated sign representation and potentially an animated signer.

**Not in current scope:** New gloves, wristbands, EMG, IMU, smart glasses, wearable camera products, other custom hardware, Windows `.exe` packaging or native Android/iOS applications. The current capture source is the ordinary camera already available on the user's device.

## 2.4 What “build our own model from scratch” means

The core ISL sequence-recognition and translation model must be designed and trained by us with our own task-model weights. Do not take a pretrained ISL/ASL sign-translation model and present fine-tuning as a model built from scratch. General-purpose libraries, training frameworks, video decoders and optional general-purpose visual encoders or landmark extractors may be used as components, with their provenance documented. They do not count as our ISL translation model. Build the complete multi-cue task model around the available data and compute; do not make training every generic detector from random initialisation a prerequisite for beginning the project.

> **Review 2026-12-26 — [REVISED]** Keep "our weights, our training". Add self-supervised pretraining **of our own encoder** on unlabelled pose sequences; this keeps the originality claim while addressing data scarcity, which pretraining work shows is decisive [R10][R11]. Importing sign checkpoints is allowed only as a labelled comparison experiment: Uni-Sign weights are reported as CC BY-NC 4.0 [R11], and BSL corpus BOBSL is non-commercial [R23]. Generic landmark detectors (MediaPipe) remain acceptable preprocessing, disclosed as such.

## 2.5 Language scope

The source language is Indian Sign Language and the initial spoken-language output is English. Build English translation and speech as part of the main integrated system. Hindi and Marathi are possible later additions only when suitable data and validation are available. Do not advertise a language unless the complete recognition, translation, text rendering and speech path has been tested.

---

> **Implementation note:** English is the initial output language for the complete website. Hindi and Marathi are not current build requirements. INCLUDE was recorded at one school in Chennai [R8]; its vocabulary must not be presented as all regional ISL, and users in Maharashtra and elsewhere may use different signs.

---

# 3. Core principles and non-negotiable requirements

1. **Language, not gesture toy:** Treat ISL as a natural language with its own grammar and regional variation. Do not equate an isolated hand-pose label with successful translation.
2. **Continuous signing:** Design for connected signing and sentences without requiring users to pause after every sign. Phrase-boundary detection is a real product requirement.
3. **Multi-cue understanding:** Hand configuration and movement are essential, but face, head and body information may change grammatical meaning. A hand-only baseline may be useful for comparison, not the assumed final solution.
4. **Signer-independent evaluation:** Test on signers excluded from training. A random clip split that places the same signer or recording session in both train and test sets is insufficient evidence of generalisation.
5. **Honest uncertainty:** When evidence is missing, occluded, ambiguous, out of vocabulary, or outside the supported domain, ask for repetition, show uncertainty, or abstain rather than invent a fluent sentence.
6. **Low latency with linguistic completeness:** Stream useful partial information when possible, but do not speak unstable guesses. Measure recognition delay, phrase-finalisation delay and audio-start delay separately.
7. **Server-side inference:** The browser streams live camera frames to the remote inference service over encrypted transport. The custom model runs on server compute, and its weights are never downloaded to website visitors. Normal inference sessions use transient frame buffers rather than permanent raw-video storage.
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
    F --> G[Secure frame streaming to inference server]
    G --> G1[Hand, face and body perception]
    G1 --> H[Signing activity detection]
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

The feature description defines the user-facing requirement in plain language. The technical research beneath it is implementation guidance and a set of candidates, not a requirement to use every listed method. The coding agent must understand the feature, choose the strongest compatible method, verify details just in time and implement it directly. It may improve or replace a candidate when evidence or integration requires it, and must record the reason. These proposals are not a separate research phase or approval gate. Do not wait for user approval on ordinary technical choices or narrow the plain-language product requirement.

Each feature is written to be independently copied into a separate agent session. An agent receiving only one feature must still read this product synopsis and relevant shared principles, and must preserve the feature ID, input/output contract, dependencies and acceptance criteria.

## F01 — First-time setup and language preferences

> > **Final implementation direction — [ACCEPTED]** Guest-first website; do not require account creation for the core interpreter. Store only ordinary UI preferences and optional transcript history in the browser where useful. Derive advertised language/model capabilities from the deployed model manifest.

**Feature definition**

The application must guide a new user through the minimum setup required to use the interpreter. The user must be able to identify that the source language is Indian Sign Language, choose the spoken language into which their signing should be translated, choose a preferred voice where available, and select basic preferences such as text size, interface language, speech speed and whether translations are spoken automatically or only after confirmation. Setup must explain why camera access is needed, what information is processed, whether video is stored, and how the user can stop or clear a session. The goal is to make the product understandable without technical knowledge, while ensuring the application never claims support for a language or feature that has not passed validation. The output is a saved preference profile that can be changed at any time; non-essential setup must be skippable.

**Technical research proposals — not decisions**

1. **Progressive onboarding:** Introduce only settings required for the next action, while exposing advanced settings separately. Use it to reduce setup friction without hiding privacy or language choices.
2. **Typed preference schema:** Represent language, voice, caption, auto-speech and accessibility settings as validated structured preferences. Use it consistently across responsive website views.
3. **Capability-aware configuration:** Show a setting as available only when the deployed model, browser or speech service actually supports it. Use it to avoid non-functional language/voice promises.

**Other candidates:** Guest-first use; optional account synchronisation; browser preference storage; account-backed settings if later required; device capability discovery; guided accessibility setup.

**Inputs:** User choices, browser capabilities and available language/voice configuration.  
**Outputs:** Validated preference profile and accurate list of enabled website/model capabilities.  
**Dependencies:** Product language policy, supported-language registry and privacy policy.  
**Acceptance criteria:** A user can complete or skip setup, change preferences later, and cannot select a falsely advertised language or voice.

## F02 — Camera permission and signing-area check

> **Final implementation direction — [ACCEPTED]** Add signer selection when several people are visible and a left/right self-test. Mirror the preview with CSS only; send unmirrored frames to the server. Camera readiness must not require a local sign-language model: use basic browser camera checks and, where needed, a lightweight remote server-side frame-quality response.

**Feature definition**

Before a signing session begins, the application must help the user make sure the camera can see the information needed to understand their signing. It must show a live preview and provide clear feedback when one or both hands are outside the image, when hands are too small or blurred, when the face or upper body is missing where those cues are required, or when lighting and framing are unsuitable. The user must be able to choose an available camera, mirror the preview for comfortable self-view without accidentally reversing the model's coordinate meaning, and retry permission if access was denied. The goal is to prevent avoidable recognition errors caused by poor capture conditions and explain what the user should adjust. The output is a readiness state and simple guidance such as moving farther back, improving light or repositioning the camera.

**Technical research proposals — not decisions**

1. **Camera capability and permission handling:** Use browser camera APIs with explicit permission states, device enumeration and secure-context checks. Use them to request, release and switch cameras safely.
2. **Remote visual framing assessment:** Send a small number of setup frames to the inference service and return whether the signing region, both hands and relevant upper-body/face regions are adequately visible. Use the same server-side visual preprocessing expected by the main model.
3. **Image-quality assessment:** Assess blur, exposure, occlusion and effective hand resolution. Begin with inexpensive image-quality checks and add a learned server-side quality model only where useful.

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
3. **Worker-based frame transport:** Move frame encoding and network preparation away from the UI thread to keep controls, preview and accessibility interactions responsive. Model perception and inference remain on the server.

**Other candidates:** `requestVideoFrameCallback`; WebCodecs `VideoFrame`; `OffscreenCanvas`; Web Workers; transferable typed arrays; worker pools; adaptive frame sampling; camera lifecycle state machine; explicit cancellation tokens. These are browser capture/transport tools only; visual-model inference remains server-side.

**Inputs:** User session command, camera stream and preferences.  
**Outputs:** Active session state, live preview and controlled stream of frames/features.  
**Dependencies:** F01, F02 and F04.  
**Acceptance criteria:** Start/pause/resume/stop work reliably; no stale processing continues after stop; camera indicator is accurate; UI remains responsive under model load.

## F04 — Full visual understanding of hands, face and body

> **Final implementation direction — [ACCEPTED]** The authoritative visual pipeline runs on the remote server and uses the full video/RGB model as its main input. Hand, face and body/pose representations are complementary signals. Do not run MediaPipe or another primary perception model in a visitor's browser. Resample and normalise server-side sequences consistently with the training pipeline. Preserve eyebrows, eyes, mouth and head cues where they are visible because they may carry grammatical meaning.

**Feature definition**

The system must understand signing from the complete visual scene, not from rough hand gestures or isolated landmarks alone. The remote model must learn from detailed RGB/video information needed to distinguish hand configurations, finger positions, hand orientation, movement, interactions between both hands, arm and upper-body movement, head movement and relevant facial expressions. It must preserve relationships between these signals over time so the recognition system can use the complete visible signing behaviour. The goal is to provide the interpreter model with a structured description of the signing area while recognising that a camera may fail to see a hand or facial cue. The output is a time-ordered multi-cue visual representation with visibility and confidence information, not a spoken sentence.

**Technical research proposals — not decisions**

1. **Multi-region RGB video perception:** Process full-frame video together with high-resolution hand, face and upper-body regions on the remote server. Preserve finger appearance, handshape, orientation, facial grammar and body context rather than reducing the input to points alone.
2. **Spatiotemporal video encoding:** Evaluate 3D convolutional encoders, video Transformers and related architectures that learn visual and motion patterns across connected frames. Use the best compatible encoder as the main visual representation for the continuous model.
3. **Complementary pose/landmark extraction:** Evaluate hand, face and body landmarks or spatial-temporal graphs as an additional stream for geometry, alignment, quality checks and robustness. They supplement the RGB representation and must not replace it as the assumed primary source of signing information.

**Other candidates:** Video Swin Transformer; TimeSformer; 3D CNNs; VideoMAE-style self-supervised objectives; optical flow; multi-scale RGB crops; hand-region super-resolution; MMPose/RTMPose; MediaPipe Holistic; OpenPose; 2D/3D hand pose; face action units or blendshapes; head-pose estimation; RGB-plus-pose fusion; confidence-aware missing-modality masks; adaptive server-side frame resolution.

**Inputs:** Camera frames and timestamps.  
**Outputs:** Server-side visual feature streams for hands, face and body, optional pose/landmark features, modality visibility/confidence and timestamps.  
**Dependencies:** F03.  
**Acceptance criteria:** The server-side perception pipeline preserves both hands, fine finger detail, face and body cues where visible; missing/occluded information is marked as unavailable rather than fabricated; RGB and optional pose streams retain timestamps and confidence; performance is measured across the camera test matrix.

## F05 — Signing activity and phrase-boundary detection

> **Implementation guidance:** Build signing-activity and phrase-boundary detection for continuous signing from the beginning. Combine visual motion/context cues with a learned boundary component where the available data supports it; retain a manual "done" control as a fallback.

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

> **Implementation guidance:** The primary recogniser is a continuous temporal model. Use overlapping/chunked windows for streaming inference where useful, while preserving cross-window state and co-articulation. Use CTC or another alignment objective within the continuous model when its assumptions fit the data. Isolated-sign datasets may provide auxiliary supervision but are not the product recogniser.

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

> **Implementation guidance:** Build sentence translation as part of the complete continuous pipeline. Use the recognised sequence, ISL linguistic context and aligned sentence supervision where available. Any generative decoder or language model must preserve meaning, remain grounded in visual/linguistic evidence and expose uncertainty rather than inventing content.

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

> **Implementation guidance:** Use browser Text-to-Speech for the website's English output as the first integration. Evaluate another speech engine only if browser voice quality or availability is inadequate; verify its licence and deployment implications.

**Feature definition**

The system must speak the final translated sentence aloud so that a person who does not understand sign language can hear and respond to the signer. Speech must begin only after the phrase is sufficiently stable and its confidence policy permits output. The user must be able to select a supported voice and spoken language, adjust speech rate and volume, repeat the last sentence, stop speech immediately, and choose whether the spoken sentence is also displayed as text. The system must handle consecutive sentences without overlapping voices, and it must not read provisional translations or hidden diagnostic information. When the output is uncertain, the system should request clarification rather than speak a potentially misleading sentence.

**Technical research proposals — not decisions**

1. **Browser SpeechSynthesis API:** Use the browser's native speech synthesis for the first website integration. It has no separate model download requirement, but voice availability, quality, pronunciation and behaviour vary by browser and operating system.
2. **Hosted neural text-to-speech API:** Evaluate a remote TTS provider if browser voices are inadequate. Compare supported English voices, naturalness, latency, reliability, usage limits and cost.
3. **Server-hosted neural TTS:** Run a separately hosted speech model beside the inference service if a consistent voice is required and compute/cost permit. This is a server-side option, not a browser model download.

**Other candidates:** Hosted TTS APIs, server-hosted neural TTS, SSML, pronunciation lexicons, phoneme normalisation, sentence queueing, audio ducking and voice accessibility preferences. Select the speech engine based on English quality, response time, reliability and cost; do not introduce a separate local TTS model-download workflow.

**Inputs:** Final approved sentence, target language, voice settings and confidence decision.  
**Outputs:** Audio speech, visible transcript, speech status and repeat/cancel controls.  
**Dependencies:** F08-F10 and F18.  
**Acceptance criteria:** Test intelligibility, voice availability, pronunciation of names and numbers, queue behaviour, interruption, network/service failures and recovery. Report time-to-first-audio and sentence completion latency. Never guarantee identical voices across devices.

## F12. Conversation workspace and session history

> **Implementation direction — [ACCEPTED]** Keep the core interpreter guest-first. Provide optional transcript history and clear-all controls. Store no raw video or model feature streams in ordinary history.

**Feature definition**

The application must provide a clear workspace in which a signer can start, pause, resume and end a conversation. During a session it must display the current camera state, signing status, translated text, confidence or clarification state, and speech controls. It may offer a history of completed translated sentences so the signer can review what was said, correct a transcript, repeat a message or clear the conversation. The user must understand what is being stored, where it is stored, and how to delete it. Raw camera footage must not be retained by default. Session history must be optional, easy to disable, and separate from the model's training data. The application must not silently use private conversations to retrain or personalise a model.

**Technical research proposals — not decisions**

1. **Event-based conversation model:** Represent session actions as ordered events such as session started, phrase provisional, phrase confirmed, correction applied and speech completed. In this project it provides auditability and allows the UI, transcript and speech queue to remain consistent. Avoid storing sensitive raw data in event payloads unnecessarily.
2. **Browser-side transcript cache:** Keep temporary interface state in the browser for responsiveness while the active model session remains on the remote inference service. Define what is retained after a session and provide clear delete/clear controls.
3. **Explicit retention and consent policy:** Separate ephemeral processing buffers, optional local transcript history, user-exported reports and any explicitly donated training samples. In this project each data category has its own consent and deletion rules.

**Other candidates:** IndexedDB; optional backend transcript sync; PostgreSQL only if account or session sync is later needed; export/import; session naming; clear-all controls; minimal retention settings.

**Inputs:** Session state, completed transcripts, user settings and consent settings.  
**Outputs:** Conversation interface, optional transcript history, session controls and deletion/export actions.  
**Dependencies:** F09-F11, F17 and F18.  
**Acceptance criteria:** A user can complete and clear a session; camera permissions are visible; transcript retention follows selected settings; raw video is not stored by default; deleting data removes the applicable local records and documented synced copies.

## F13. Separate speech-to-text input

> **Implementation guidance:** Keep speech-to-text as a separate companion pipeline. Select a remote ASR service or self-hosted speech model based on supported language, streaming latency, transcription quality and deployment cost. Do not couple ASR to the ISL recognition model.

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

**Other candidates:** Correction heatmaps; error taxonomy; reviewer queues; annotation disagreement workflows; server-side per-user vocabulary adapters; opt-in federated-learning research; dataset provenance tracking. Do not implement federated learning or differential privacy as a marketing claim without a threat model and measured guarantees.

**Inputs:** Original prediction, user's correction, consent state and optional reviewer feedback.  
**Outputs:** Corrected current transcript, local preference where enabled, and an optional reviewable contribution package.  
**Dependencies:** F07-F09, F12, F17 and F19.  
**Acceptance criteria:** Corrections are reversible and traceable; no training contribution occurs without separate consent; user data can be deleted according to the stated retention policy; reviewer validation is distinguished from user preference.

## F17. Remote inference and network reliability

> **Final direction — [ACCEPTED]** Live camera frames are sent to the remote inference service. The model is hosted on the server. Browser-side model inference and large model downloads are not part of the current product architecture.

**Feature definition**

The website must connect the signer’s camera session to the remote ISL inference service and keep the conversation responsive while video frames travel from the browser to the server and recognition results return to the website. The user must be able to see connection state, inference status and recoverable errors. When the connection is slow or interrupted, the application must reconnect safely, communicate that interpretation is paused, and resume without mixing old frames or transcripts into the current conversation. The normal session should process frames in memory and should not permanently store raw video. The priority of this feature is dependable, low-latency server-powered interpretation, with basic secure transport and access controls; advanced privacy engineering must not delay the core interpreter. The website must clearly indicate that camera frames are transmitted for live interpretation and obtain the required user permission before capture begins.

**Technical research proposals — implementation guidance**

1. **Server-side GPU inference:** Host the visual perception, continuous sign recognition and translation model in a Python service with access to suitable CPU/GPU compute. Keep model weights and runtime dependencies on the server so visitors do not download them.
2. **Low-latency bidirectional streaming:** Compare WebSocket frame streaming with WebRTC-based video transport. Use timestamped frames, bounded queues, backpressure, cancellation and incremental result messages. Prefer WebSocket for the first robust integration if it meets measured latency; use WebRTC if the test evidence shows it is necessary for sustained real-time video.
3. **Remote inference session management:** Give each active browser session an isolated server-side inference state, ordered frame sequence, timeout and cleanup lifecycle. Prevent frames or results from one session appearing in another.

**Other candidates:** JPEG/WebP frame sampling; binary WebSocket messages; WebRTC data/media channels; FastAPI; inference worker pools; GPU batching where latency permits; queue limits; reconnect tokens; heartbeat and health checks; rate limiting; TLS; ephemeral frame buffers; server-side observability; inference cancellation; session affinity.

**Inputs:** Camera frames and timestamps, active session identifier, model version and user session controls.
**Outputs:** Streaming recognition/translation events, connection state, latency measurements and recoverable error states.
**Dependencies:** F02, F03, F04, F05, F06 and the remote inference service.
**Acceptance criteria:** Live frames reach the correct inference session; results return in order; stale frames are discarded; disconnect/reconnect does not corrupt the transcript; model weights are not downloaded by the browser; normal inference sessions do not persist raw video.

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

> > **Implementation direction — [ACCEPTED]** Use one experiment-tracking workflow such as MLflow or Weights & Biases and DVC or equivalent dataset manifests. Keep the tracker simple; do not let experiment-management setup delay model training. Every model ships a manifest: hash, feature-schema version, dataset/data-rights lane, metrics and limitations.

**Feature definition**

The project must have a reproducible process for developing its own ISL recognition and translation models, comparing alternative architectures, measuring performance and deciding whether a model is ready to be used by the application. The system must keep training data, code revision, model configuration, random seed, evaluation results and model files connected so that an agent or developer can reproduce a result and understand why a particular model was selected. It must compare models under the same signer-independent test conditions and must not select a model solely because it achieves a high score on an easy or contaminated test set. Every released model must have a clear version, supported vocabulary/languages, known limitations and a rollback path.

**Technical research proposals — not decisions**

1. **PyTorch training pipeline:** Use PyTorch as the main framework for the approved full multi-stream continuous model, custom losses and integrated training objectives. Refine component choices during implementation, but do not postpone building the full model while conducting a separate architecture-selection phase.
2. **Experiment tracking and model registry:** Compare MLflow and Weights & Biases for recording configurations, metrics, model artefacts and experiment lineage. In this project the team must choose one primary tracking system and avoid fragmented records.
3. **Server inference export and validation:** Keep native PyTorch as the reference serving path. Evaluate ONNX or TensorRT only as server-side deployment optimisations when they improve throughput or latency on the selected GPU host; verify parity against the reference model.

**Other candidates:** TorchMetrics; Hugging Face Evaluate; TensorBoard; PyTorch Lightning; DVC; Optuna; Ray Tune; reproducible data loaders; unit tests for preprocessing; quantisation; pruning; distillation; model cards; signed model manifests; canary release; rollback; continuous integration for model evaluation.

**Inputs:** Approved datasets, annotations, model configurations, training code and target runtime requirements.  
**Outputs:** Versioned model artefacts, evaluation reports, model cards and reproducible experiment records.  
**Dependencies:** F19 and all training/evaluation specifications.  
**Acceptance criteria:** Every reported result is reproducible from a recorded configuration; tests use held-out signers and source videos; any server-side export parity is measured; unsupported use cases are listed; a model version can be rolled back. Training and integration continue in parallel.

## F21. Future Windows desktop application package — out of current scope

> **Final decision — [DEFERRED].** Do not implement Windows packaging, Tauri, Electron or a Python sidecar during the current project. The only current deliverable is the website and remote inference service. Keep interfaces clean enough that a desktop client can be added after the website is complete.

**Future feature definition:** A later desktop client may connect to the same remote inference service and preserve the website's camera, transcript, correction and speech experience. It must not duplicate or locally package the main model unless a future user decision explicitly changes the server-side architecture.

**Future technical candidates:** Tauri 2, Electron, WebView2, signed installers, secure update channels and desktop permission handling. These are reference options only and must not be implemented now.

**Current inputs, outputs and dependencies:** None for the current build.

## F22. Diagnostics, performance and reliability

> **Implementation guidance:** Collect stage timings from both browser and remote inference service. Keep diagnostic events free of raw frame, video, audio and transcript payloads by default.

**Feature definition**

The application must provide enough diagnostics for developers and authorised testers to identify why a session failed, why translation was slow, or why a model produced an incorrect result, without unnecessarily exposing private video or conversation content. It must report camera availability, dropped frames, inference delays, memory pressure, model-load failures, network state and application errors. Users must have a simple way to see whether the application is ready and recover from common failures. Developers must be able to produce a privacy-safe diagnostic report that records technical conditions but excludes raw video, audio and transcript content unless the user explicitly includes selected data for a support case. Reliability must be measured across supported browsers and devices.

**Technical research proposals — not decisions**

1. **Structured application telemetry:** Record well-defined events, error codes and runtime state transitions. In this project it enables reproducible debugging without logging sensitive content. Redact identifiers and set a clear retention policy.
2. **Performance tracing:** Measure camera-frame arrival, feature extraction, model inference, translation, endpointing and TTS separately. In this project it reveals which stage causes latency instead of reporting only one vague end-to-end number.
3. **Privacy-safe diagnostic export:** Generate a user-controlled report with versions, configuration, timing summaries and errors. In this project it helps support without automatically exporting a conversation.

**Other candidates:** OpenTelemetry; browser Performance API; Web Vitals for the landing/application UI; Sentry or self-hosted error monitoring; crash dumps with explicit consent; device capability detection; health checks; watchdogs; retry/backoff; circuit breakers; model warm-up; frame-drop metrics; synthetic test sequences.

**Inputs:** Application events, runtime timings, device/browser data and user-approved diagnostic options.  
**Outputs:** Technical health indicators, traces, error summaries and optional diagnostic bundle.  
**Dependencies:** All modules and F17 remote-inference/network policy.  
**Acceptance criteria:** Performance is measured stage by stage; common failures have recoverable messages; raw camera/audio/transcript content is absent from default telemetry; diagnostic export requires user action and can be inspected before sharing.

## F23. Phrase board and typed fallback

> **Review 2026-12-26 — [NEW / PROPOSED]** Recognition will sometimes fail; the signer must never be stuck.

**Feature definition:** A one-tap board of user-editable phrases (including "please repeat", "I need help") and a type-to-speak field, usable without starting a camera session or waiting for model inference.
**Inputs:** taps, typed text. **Outputs:** speech and transcript entry marked as typed/tapped, never as recognised. **Dependencies:** F11, F12.
**Acceptance criteria:** Works with camera denied and remains available during an inference-service interruption after the page has loaded; reachable in one tap from the session screen. This is a static communication fallback, not offline sign-language inference.

## F24. Personal sign enrolment and signer adaptation

> **Implementation direction — [PROPOSED]** Evaluate few-shot prototypes or small server-side user-specific adapters on the shared encoder for personal names and regional variants. No model execution or model-weight download is required on the user's device.

**Feature definition:** A user may contribute examples of a personal name, regional sign or frequently used expression and label its intended meaning. The system can associate the example with that user's profile so future recognition can consider it without changing the shared base model for everyone. The user can review and delete the enrolment.
**Inputs:** Consent, video examples, intended label and signer/session profile. **Outputs:** A versioned personal vocabulary entry or adapter stored with the remote service. **Dependencies:** F04, F06, F09, F16 and F19.
**Acceptance criteria:** Personal entries are isolated from other users; visually similar signs are flagged; enrolment can be deleted; personalisation is evaluated separately and does not silently affect global evaluation.

## F25. Recorded-sequence replay harness

> **Review 2026-12-26 — [NEW / PROPOSED]** Live camera tests are not reproducible.

**Feature definition:** Feed consented or synthetic video clips with original timestamps through the browser-to-server streaming and inference contracts, then compare outputs with expected events.
**Inputs:** versioned video fixtures and expected events. **Outputs:** pass/fail report, stream stability and latency per stage. **Dependencies:** F03 to F10 and the remote inference API.
**Acceptance criteria:** Runs in CI without a physical camera; detects client/server timing, preprocessing and model-serving regressions.

## F26. Consented recording tool

> **Implementation direction — [NEEDS-VALIDATION for collecting new human data]** Build the recording workflow and consent/provenance controls, but do not collect or train on new participant recordings until the applicable consent and rights process is in place. The absence of a reviewer must not stop unrelated website, model, data-adapter or training-pipeline work.

**Feature definition:** An authorised website workflow for collecting prompted and free signing with clear per-purpose consent, a pseudonymous signer identifier and a withdrawal process. Collected videos enter a protected research-data workflow and are not automatically used for training until reviewed.
**Inputs:** consent choices, camera stream, prompt list and signer metadata. **Outputs:** authorised research clips, annotation jobs and rights-register rows. **Dependencies:** F19, F17 and an approved consent/reviewer workflow.
**Acceptance criteria:** No research recording without recorded consent; each purpose is separate; access is restricted; withdrawal is tracked and affected samples are excluded from future dataset versions.

---

# 6. End-to-end software architecture — finalized direction

> **Final direction — [ACCEPTED]** Use a thin browser client with remote server-side inference. The local-first and hybrid architectures below are not part of the current build. They are retained only as future alternatives and must not redirect implementation.

## 6.1 Selected architecture — browser client with remote inference server

**Status:** `[ACCEPTED — IMPLEMENT NOW]`

**Concept:** The browser captures camera frames and streams them to a remote Python inference service. The server hosts the complete custom visual perception, continuous sign recognition and translation pipeline using appropriate CPU/GPU resources. The browser displays live state, transcript and confidence information, and plays translated speech. The website and model service may be deployed separately. Model files remain on the server and are never downloaded by each website visitor.

**Flow:** Website → camera permission → live frame capture → timestamped, compressed frame stream over encrypted WebSocket or WebRTC → server-side visual perception → continuous sign-sequence recognition → ISL linguistic representation → English sentence translation → confidence/clarification logic → incremental result stream → website transcript → browser text-to-speech.

**Advantages:** One centrally updated model; access to larger server GPUs; consistent inference environment; no large browser model downloads; simpler visitor-device requirements; a single model version can serve the competition demonstration.

**Engineering requirements:** Maintain ordered frame timestamps, bounded queues, backpressure, stale-frame dropping, per-session isolation, cancellation, reconnection, GPU worker health checks and end-to-end latency metrics. Do not let network buffering create seconds of hidden delay. Keep the browser responsive while inference is remote.

**Deployment guidance:** Use Render or another suitable platform for the website and lightweight API/control services where its limits are adequate. Do not assume Render's free web service is suitable for GPU inference: its published free instance is 512 MB RAM / 0.1 CPU, spins down after 15 minutes without inbound traffic, and may take about a minute to wake. Use an inference provider with suitable GPU capability for the model service. GPU hosting is not assumed to be free; evaluate available credits, free quotas and pay-per-use options before deployment. Kaggle and Google Colab are suitable for training/research sessions, not a guaranteed always-on production inference endpoint. See [Render free-service limits](https://render.com/docs/free), [Render free-service spin-down behaviour](https://render.com/articles/do-render-apps-sleep-or-have-cold-starts), and [Runpod Serverless GPU inference](https://www.runpod.io/product/serverless).

## 6.2 Rejected for current build — local-first browser inference

**Status:** `[REJECTED FOR CURRENT SCOPE]`

This design downloads or serves model weights to each visitor and runs the model in the browser. It conflicts with the approved product priority: visitors should not wait for large model downloads, and the project needs centralized server GPU inference. Browser-side camera capture, lightweight frame preparation and user-interface logic remain in scope; browser-side execution of the custom sign translation model does not.

## 6.3 Rejected alternative — hybrid local perception and remote translation

**Status:** `[REJECTED FOR THIS PROJECT]`

Do not split visual perception between the visitor's device and the inference server. All model-side visual perception and sign interpretation run remotely. The browser performs only camera acquisition, preview, frame timestamping, encoding and network transport.

## 6.4 Architecture operating criteria

Use these criteria continuously while implementing and tuning the selected architecture. They are engineering measurements, not a reason to restart the architecture review:

- Translation quality and signer-independent generalisation.
- Camera-to-transcript and camera-to-speech latency at p50 and p95.
- Server GPU/CPU, RAM, throughput and concurrent-session capacity.
- Browser compatibility, camera permission reliability and frame-drop behaviour.
- Network bandwidth, jitter, reconnect behaviour and queue growth.
- Deployment cost, cold starts, service availability and model update process.
- Security of session isolation and live frame transport.
- User experience for an ISL signer and a hearing conversation partner.

If an implementation detail underperforms, improve that component or select a better streaming/runtime provider. Do not introduce local or hybrid model inference into the current project scope.

# 7. Proposed custom sign-to-language model architectures

> **Execution direction — [ACCEPTED].** Build the complete continuous multi-cue model from the beginning. Rank 1 is the primary design direction: video/RGB information with hand, face and body/pose streams, temporal sequence modelling and a sentence translation decoder. Landmark and graph features are complementary streams, not a reason to reduce the project to an isolated-sign recogniser. The agent may improve internal components through evidence and measurements without reopening the approved product scope. Train the project-specific task model with our own weights; do not pass off a pretrained sign translator as our model.

## Rank 1 — Full multi-stream continuous video model with spatiotemporal Transformer/Conformer, alignment and sentence translation

> **Final direction — [ACCEPTED PRIMARY MODEL].** Use full-frame/region video information with detailed hand, face and body/pose streams. The model runs on the remote server, so browser inference limits are not a reason to exclude visual branches.

**Status:** `[ACCEPTED — IMPLEMENT THIS MODEL DIRECTION]`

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

**Risks and open questions:** Gloss conventions may not fully describe ISL; labels are expensive; streams may be inconsistently annotated; fusion may overfit; face information may be unavailable due to camera angle; model size may affect server GPU memory and concurrent-session throughput; a separate decoder may produce fluent but inaccurate text. CTC output is not a complete linguistic theory and must not be treated as such.

**Engineering evaluations during implementation:** Measure the contribution of each visual stream; compare practical alignment/decoder variants as part of model development; measure signer generalisation, viewpoint and occlusion robustness, confidence calibration, GPU memory and end-to-end latency; obtain native signer assessment of output meaning. These evaluations refine the selected model rather than delaying implementation.

## Rank 2 — Gloss-free end-to-end multi-stream video-to-text Transformer

> **Implementation note:** Gloss-free visual-to-text remains a candidate within the full continuous translation programme. Existing results and noisy target annotations show why it must be grounded and evaluated carefully; they do not justify excluding continuous translation from the project objective.

**Status:** `[SUPPORTING MODEL OPTION — IMPLEMENT WHEN IT STRENGTHENS THE CONTINUOUS PIPELINE]`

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

## Rank 3 — Landmark/graph temporal network with sentence decoder (complementary or fallback architecture)

> **Status:** `[SUPPORTING ARCHITECTURE — NOT THE SOLE PRODUCT MODEL]`

**Concept:** Convert server-extracted body, hand and face landmarks into structured spatial-temporal graphs. A graph model learns relationships among joints and landmarks, a temporal network learns their motion over time, and a sentence decoder maps the recognised representation into spoken language. It may use less GPU memory than a full RGB video branch, but it can lose fine visual information that is not captured by landmarks.

**Possible model components:**

- Hand, body and face landmark graphs with explicit node and edge definitions.
- Relative coordinates, joint angles, orientation, velocity and acceleration features.
- Dynamic graph convolution or graph attention over spatial relationships.
- Temporal Conformer, TCN or Transformer to learn movement sequences.
- Optional separate fingerspelling model.
- Recognition/sequence alignment head and target-language decoder.
- Missing-landmark masks and uncertainty features for occlusion or tracking failures.

**Role in the selected system:** Use landmark/graph features as a complementary stream, alignment aid or fallback component where they improve the full video model. Landmark-only input must not replace detailed visual information needed for handshape, facial grammar and signing nuance.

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
- **Personal adaptation:** Investigate opt-in server-side personalisation or vocabulary adapters without contaminating shared test sets.
- **Distillation and quantisation:** Apply only after establishing a strong reference model; verify quality loss and runtime benefit.
- **Open-set recognition:** Detect unknown signs and abstain instead of forcing a known label.
- **Uncertainty calibration:** Evaluate probability calibration and risk-coverage behaviour.

## 7.5 Meaning of “build from scratch”

For this project, “build our own model from scratch” means that the project team owns the sign-specific model design, training pipeline, data treatment, loss functions, experiments, trained weights, evaluation and release process. Unless a documented and accepted experiment says otherwise, randomly initialise the sign-recognition and translation parameters and train them on legally usable data. It does not require reimplementing every generic computer-vision primitive, tokenizer, numerical library or operating-system service. A generic hand/pose detector may be used as a separately identified pre-processing component for a baseline, but it must not be described as our own ISL translation model. Compare a generic pre-trained perception component against a custom-trained visual front end so the team can determine whether transfer learning is necessary for available data and compute. Document any imported weights, licence, source, training lineage and effect on the claim of originality.

## 7.6 No impossible performance promises

The desired engineering direction is high accuracy, faithful meaning preservation, reliable generalisation and low latency. However, 100% precision, 100% translation quality and zero latency cannot be guaranteed for an open-world human language task. Agents must not declare the goal impossible and stop research, but they must also not claim perfection. They must define measurable targets, collect evidence, identify failure modes, reduce them iteratively and clearly state residual uncertainty. A system that confidently mistranslates a signer is worse than a slower system that asks for clarification.

## 7.7 Model input and training specification — continuous multi-cue architecture

The model must accept a time-ordered video sequence and retain enough detail to interpret fine hand configuration and non-manual ISL information. Use the following as the initial shared data/model contract; agents may improve tensor layouts and sampling when required by the architecture, but must preserve the information content.

- **Primary input:** timestamped RGB video frames covering both hands, signing space, upper body and face. Maintain sufficient input resolution for finger articulation and facial movement.
- **Supporting inputs:** hand, face and upper-body landmarks/pose with confidence and missing-data masks where available. These are complementary model streams, not the sole input.
- **Temporal representation:** retain frame timestamps, sequence order, phrase boundaries and bounded streaming state. Use an appropriate frame rate and chunk/overlap strategy based on the model and capture bandwidth; do not discard temporal context at every window boundary.
- **Encoder:** multi-stream spatiotemporal visual encoder with modality-specific projections and temporal fusion. Transformer/Conformer or a hybrid temporal architecture is the primary candidate.
- **Recognition/linguistic heads:** continuous sign-unit or gloss representation, temporal alignment, phrase boundaries, fingerspelling/number support and relevant non-manual markers where labels permit.
- **Translation decoder:** generate English sentences from the sequence representation with context, uncertainty and anti-hallucination constraints. Recognition and translation may be jointly trained or separate modules, but their interfaces must remain inspectable.
- **Pretraining:** use self-supervised learning on approved unlabelled ISL video/pose data where permitted. Train the task-specific model with our own weights.
- **Data augmentation:** apply only transformations that preserve sign semantics. Do not horizontally flip or rotate signing samples without verifying that hand dominance, spatial reference and directional meaning remain valid.
- **Model serving:** run the trained model in the remote Python/PyTorch inference service. Optimise GPU memory, throughput and streaming latency on the selected host. Do not design around a browser model-size ceiling.

**Implementation principle:** Do not start with a gesture-only or landmark-only recogniser and treat the rest as a later model. Build the RGB/video input, detailed hand and non-manual visual branches, temporal continuous recognition and sentence translation as one integrated model programme. Auxiliary sign classification, gloss prediction, CTC alignment and graph/landmark streams may help train the full model, but they are supporting objectives and representations.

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

**Dataset decision rule:** No agent may treat public availability, a GitHub URL, a Hugging Face card, a paper's supplementary link or a public video page as proof of permission for commercial model training. Maintain a data-rights register with the exact dataset version, creator/rights holder, licence text, source-video rights, consent status, allowed research/commercial uses, redistribution rights, model-weight implications, attribution and restrictions. If rights are unclear, mark `[BLOCKED — RIGHTS REVIEW]` and use only data for which the permitted use has been established. This project may initially remain a non-commercial research prototype if that is what the available data licences permit. Lack of a commercial-use dataset is not a reason to stop implementation; keep training runs and model artefacts clearly labelled by permitted-use lane.

**Review 2026-12-26 — verified additions and corrections**

| Resource | Use here | Licence / rights | Verdict |
|---|---|---|---|
| INCLUDE, 263 signs [R8] | auxiliary isolated-sign supervision and vocabulary coverage | CC BY 4.0 (Zenodo) | ACCEPTED. Signer-disjoint split is **not** established by the published lists; verify or derive signer IDs before claiming generalisation |
| ISL-Connect, 15 Deaf signers, 500 concepts, leave-one-signer-out [R2] | isolated-sign auxiliary training and signer-independent evaluation | Preprint states CC BY 4.0; confirm it covers the videos and get access | NEEDS-VALIDATION |
| ISL-5K, 33.5K verified exemplars, 5,560 signs; ISL-Spot benchmark [R1] | sign-in-context auxiliary supervision | Mined from ISH News broadcasts; preprint two days old at review | BLOCKED until licence and source rights are read |
| iSign [R22] | video/pose-to-text continuous translation research and training | CC BY-NC-SA 4.0 | research lane only |
| ISLTranslate [R6] | sentence/phrase translation research and training | CC BY-NC 4.0 | research lane only; noisy text targets |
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

The following are perception/preprocessing candidates for the server-side model pipeline. None independently solves continuous ISL translation.

- [MediaPipe Holistic Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker) — a candidate for face, pose and hand landmark extraction. Its documented output can include 33 pose landmarks, 478 face landmarks and 21 landmarks per hand. These point estimates do not themselves encode ISL grammar, and a landmark may be wrong or unavailable under occlusion or camera limitations.
- [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) — candidate for hand tracking and hand landmarks in a live camera feed. Evaluate tracking stability, handedness, occlusion, rapid movement and mobile/browser runtime.
- [MMPose](https://github.com/open-mmlab/mmpose) — research option for pose estimation and alternative keypoint models.
- [ONNX Runtime](https://onnxruntime.ai/) — optional server-side export/runtime optimisation candidate only if it outperforms the native PyTorch service. It is not required in the website visitor's browser.
- [OpenCV](https://opencv.org/) — image/video operations and dataset tooling, not a semantic translation engine.

## 8.6 Website camera and remote-inference references

- [Next.js App Router](https://nextjs.org/docs/app) — primary web application framework documentation.
- [Next.js Progressive Web App guide](https://nextjs.org/docs/app/guides/progressive-web-apps) — service worker, installability and PWA implementation reference. PWA offline behaviour must be tested; it does not guarantee that large models or all server-dependent functions work offline.
- [Browser camera API: getUserMedia](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia) — camera/microphone permissions and secure-context behaviour.
- [FastAPI](https://fastapi.tiangolo.com/) — candidate Python API and WebSocket service for remote inference.
- [WebSocket API](https://developer.mozilla.org/en-US/docs/Web/API/WebSocket) — browser-to-server bidirectional stream transport.
- [WebRTC](https://developer.mozilla.org/en-US/docs/Web/API/WebRTC_API) — alternative real-time media transport if frame-over-WebSocket does not meet measured latency/bandwidth needs.
- [Render free-service limits](https://render.com/docs/free) — deployment limits to account for when choosing a website/API host.
- [Runpod Serverless](https://www.runpod.io/product/serverless) — example of a GPU inference service; compare current pricing, availability and cold starts before selecting a provider.

## 8.7 Speech-to-text research: Whisper and Wispr Flow

Speech-to-text is a separate product direction from sign-language recognition. The project may use speech input to help a signer read what a hearing person says, but this does not solve sign-to-speech. Integrate it as a separate website mode after the core stream contracts are in place; do not hold the main sign-to-speech system for it.

[OpenAI Whisper](https://openai.com/index/whisper/) is a public speech-recognition research reference. Its public description explains a large-scale multilingual speech model; the technical paper describes a Transformer encoder-decoder operating on log-Mel audio features and using special task tokens for transcription and translation. The agent should compare it with smaller and streaming-oriented ASR approaches rather than assume the largest model is the best fit for a responsive website.

The user mentioned “WhisperFlow”. The current search identified a product named [Wispr Flow](https://wisprflow.ai/), including a public product page for [Canto-2](https://wisprflow.ai/canto-2) and a [speech-to-text explanation](https://wisprflow.ai/dictation-blogs/speech-to-text-how-it-works). Study the visible user experience, cleanup behaviour, context-aware formatting and interaction model. Its internal proprietary architecture should not be invented or described as known from marketing pages. If the user intended a different product called WhisperFlow, request its exact URL and study that product separately.

## 8.8 Accessibility and quality standards

Use [WCAG 2.2](https://www.w3.org/TR/WCAG22/) as a baseline for web accessibility. It does not replace Deaf-user research or ISL linguistic validation. Include Deaf signers in usability tests from the earliest prototype and pay them or compensate them appropriately for their expertise. Never treat an automated benchmark as a substitute for user validation.

# 9. Proposed technical stack and library responsibilities

> **Final stack direction.** The website uses Next.js/React/TypeScript; the remote inference service uses Python/FastAPI/PyTorch. Agents may update package versions or replace an incompatible library, but must preserve the approved website + remote-inference architecture. Do not add libraries without a clear responsibility.

## 9.1 Frontend and website

| Technology / library | Proposed responsibility | Selection notes |
|---|---|---|
| **React** | Component model and interactive application UI. | Use client components for camera, live state, transcript and controls. Keep rendering predictable and avoid unnecessary re-renders during frame processing. |
| **Next.js App Router** | Main website framework, routing, layouts, server-rendered informational pages and client application shell. | Preferred over a plain React-only SPA because the product also needs a polished website, documentation, landing pages and an application experience. Keep camera capture and stream transport in client-side modules; the primary model runs remotely. Use Next.js server features only for website and lightweight application services. |
| **TypeScript** | Types for application state, model interfaces, API contracts, session events and settings. | Enable strict mode. Do not use broad `any` types to avoid defining model/runtime contracts. |
| **Tailwind CSS** | Responsive styling, spacing, typography and design tokens. | Use a coherent design system; avoid uncontrolled utility duplication. |
| **Radix UI primitives** | Accessible interaction foundations such as dialogs, menus, tooltips and popovers. | Prefer accessible primitives over implementing keyboard and focus management from scratch. |
| **shadcn/ui** | Adaptable component patterns built on accessible primitives. | Treat as source code to own and refine, not as a rigid design system. |
| **Motion for React** | UI transitions and state-aware interface animation. | Use for purposeful transitions only. Respect reduced-motion preferences and do not animate the live camera feed unnecessarily. |
| **GSAP (optional)** | Carefully controlled high-fidelity landing-page or marketing sequences. | Do not put GSAP in the live inference path. Add only if Motion for React is insufficient and bundle/performance are measured. |
| **Lucide React** | Consistent interface icons. | Icons require accessible labels or accompanying text where meaning is not obvious. |
| **TanStack Query** | Server-state fetching, cache invalidation and request lifecycle. | Not required for high-frequency camera frames or the WebSocket stream itself. Keep live session/inference state in a dedicated state layer. |
| **Zod** | Runtime validation of settings, API responses and imported/exported session objects. | Do not trust network payloads or persisted local data merely because TypeScript types exist. |
| **React Hook Form (optional)** | Accessible settings and onboarding forms. | Use only where form complexity justifies it. |
| **Vitest + React Testing Library** | Unit and component tests. | Test behaviour and accessible interactions rather than implementation details. |
| **Playwright** | Browser end-to-end tests and camera/microphone permission scenarios. | Use synthetic or consented test media in CI; avoid collecting private participant recordings in build pipelines. |

## 9.2 Browser camera capture and streaming

| Technology / library | Responsibility | Selection notes |
|---|---|---|
| **MediaDevices.getUserMedia** | Request camera access after an explicit user action. | Handle permissions, camera selection, track cleanup and secure-context requirements. |
| **requestVideoFrameCallback** | Capture frames in sync with the browser's video pipeline where supported. | Provide a tested scheduler fallback. Carry capture timestamps end-to-end. |
| **ImageBitmap / Canvas** | Resize and encode frames before transmission. | Preserve sufficient resolution for fingers, hand orientation and facial cues; do not downsample based only on bandwidth. |
| **WebSocket** | Send timestamped image frames and receive incremental recognition/translation events. | Preferred initial transport if the measured latency and bandwidth are acceptable. Use binary messages, backpressure, bounded queues and reconnect handling. |
| **WebRTC** | Alternative real-time media transport for sustained video streaming. | Adopt if WebSocket frame transport creates unacceptable bandwidth, latency or reliability problems. |
| **Web Workers** | Keep encoding and stream preparation away from the UI thread. | Browser-side workers are for capture/transport and lightweight preparation, not running the large sign translation model. |
| **Zod** | Validate server events and client settings. | Use shared/versioned schemas to prevent malformed stream events from corrupting the session. |

The browser must not download the custom sign-language model or execute the main perception, recognition or translation pipeline. It performs camera capture, preview, timestamping and video encoding/transport. All authoritative visual perception, including optional MediaPipe or other landmark extraction used by the model, runs on the remote server.

## 9.3 Backend and remote inference service

| Technology / library | Responsibility | Selection notes |
|---|---|---|
| **Python** | Main inference service, data processing, training and evaluation. | Keep research notebooks separate from the deployable service. |
| **FastAPI** | HTTP API, WebSocket streaming, health checks, session lifecycle and model-serving endpoints. | Primary backend candidate. Use async for network I/O; isolate model execution in controlled inference workers. |
| **PyTorch** | Server-side visual perception, continuous recognition and sentence translation. | Model weights are hosted server-side. Do not send model files to website visitors. |
| **Pydantic** | Request, response and streaming-event schemas. | Keep versioned contracts between Next.js and the inference service. |
| **Uvicorn** | ASGI server for FastAPI. | Configure workers to match model/GPU process lifecycle; avoid loading duplicate model copies unintentionally. |
| **PostgreSQL (optional)** | User profiles, settings, feedback metadata and session records if required. | Do not block live inference on a database. Raw video is not stored as ordinary session history. |
| **Redis (optional)** | Session coordination, rate limiting, queue metadata or multi-worker state. | Add only when the deployed service requires shared state or multiple inference workers. |
| **Object storage (optional)** | Store approved model artefacts and explicitly consented research recordings. | Keep model artefacts versioned. Research recordings require permissions, access controls and retention rules. |
| **WebSocket / WebRTC** | Browser-to-server real-time transport. | Use one transport initially; keep the transport layer replaceable behind a stable session interface. |
| **Docker** | Reproducible server and GPU inference deployment. | Pin CUDA/runtime dependencies and verify the target host's GPU compatibility. |

**Service separation:** Deploy the public website separately from the Python inference API when that makes the system more reliable. The website host may serve static/SSR pages and lightweight API routes. The inference service must run where the selected model's RAM, GPU, CUDA and persistent-process requirements are met.

**Hosting rule:** Render may host the website or lightweight API/control service if its current plan supports the workload. Do not assume its free web service can host real-time GPU inference. Current Render documentation lists 512 MB RAM and 0.1 CPU for the free web service and idle spin-down after 15 minutes, with roughly a minute to wake. GPU inference should use a suitable GPU host or a confirmed available GPU allocation. Runpod Serverless is one possible paid-per-use candidate, not a free-tier guarantee. Training may use Kaggle, Google Colab or the user's local GPU; those notebook sessions are not guaranteed always-on inference servers.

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

## 9.5 Model serving and performance optimisation

- **Native PyTorch serving:** Start with the trained model running in the Python inference service. Keep a stable model-loading and inference interface.
- **GPU acceleration:** Use the CUDA-enabled PyTorch build on a compatible GPU host. Measure GPU memory, throughput, batch size, concurrency and per-stage latency.
- **Model optimisation:** Evaluate `torch.compile`, mixed precision, efficient attention and other current PyTorch-supported optimisations after a correct reference model exists. Keep an unoptimised checkpoint for parity comparisons.
- **ONNX / TensorRT (optional server-side):** Export or compile only if the deployment host and model operators support it and measured latency/throughput improves without unacceptable quality loss. These are server optimisations, not browser deployment requirements.
- **Quantisation:** Test suitable dynamic/static or lower-precision methods and report the accuracy/quality impact.
- **Knowledge distillation:** Use only if it improves deployed throughput while preserving translation quality. It is an optimisation of the full model, not a replacement of the product objective.
- **Rust (selective):** Rust is not required for model training or initial inference. Consider it only for a measured bottleneck or future desktop integration.

## 9.6 Windows and native applications — future scope only

Do not implement Windows `.exe`, Tauri, native Android or native iOS applications during the current project. The immediate deliverable is the website. Keep frontend/backend interfaces clean so that a desktop or mobile client can be added later without rewriting the inference service.

## 9.7 Recommended stack baseline — finalized direction

- **Website:** Next.js App Router + React + strict TypeScript.
- **UI:** Tailwind CSS + Radix UI/shadcn/ui + Motion for React; GSAP only for selected non-core visual sequences if justified.
- **Camera and streaming:** Browser `getUserMedia`, `requestVideoFrameCallback`, frame encoding, WebSocket first; WebRTC if measured requirements justify it.
- **Backend/API:** Python + FastAPI + Pydantic + Uvicorn.
- **Inference:** Custom PyTorch model hosted on a remote GPU-capable inference service.
- **Training:** PyTorch in Kaggle, Google Colab and the user's local GPU as available.
- **Data:** Dataset adapters, manifests, annotations, signer-disjoint splits and model artefact versioning.
- **Speech:** Browser Text-to-Speech for translated output; a separate ASR service or provider for speech-to-text, selected independently.
- **Testing:** Vitest, React Testing Library, Playwright, pytest and model evaluation scripts.
- **Deployment:** Website host plus separate remote inference service. Choose the inference host based on actual GPU/RAM/runtime requirements and current free-credit or pricing availability.

The browser must not download or execute the primary model. The final model and all large weights remain on the inference server.

## 9.8 Verified stack baseline (2026-12-26)

| Layer | Choice | Status / purpose |
|---|---|---|
| Runtime | Node 24 LTS, pnpm, Python 3.12, uv | Pin exact versions in lockfiles and project configuration. |
| Web | Next.js, React, strict TypeScript | Website-first application. Verify compatible stable versions when installing. |
| UI | Tailwind CSS, Radix primitives, Motion for React | Responsive, accessible interface and purposeful animation. |
| Camera/transport | Browser MediaDevices, WebSocket; WebRTC if required | Camera capture and remote video-frame transport. |
| API | FastAPI, Pydantic, Uvicorn | Remote inference API and session streaming. |
| Model | PyTorch | Custom model training and server-side inference. |
| Data/evaluation | OpenCV, Hugging Face Datasets where licences permit, ELAN exports, pytest | Reproducible data processing and evaluation. |
| Validation/tests | Zod, Vitest, Playwright, pytest, Ruff | Runtime contracts, browser tests and Python quality checks. |
| Deployment | Render/Vercel or another website host; separate GPU-capable inference provider | Do not assume free GPU availability or use Render Free as a production GPU inference host. |

# 10. Data collection, annotation and governance requirements

## 10.1 Data strategy

The model's quality is bounded by the relevance, diversity, correctness and permitted use of its data. Build data pipelines and training code in parallel with the product. If one dataset is unavailable or restricted, continue with other permitted datasets, synthetic pipeline fixtures and properly consented collection rather than stalling the entire project. The project must not assume that a large number of video files is enough. A smaller dataset with carefully validated continuous signing, diverse signers, meaningful sentence coverage and high-quality annotations may be more useful than a much larger collection of repetitive isolated gestures.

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

# 11. Evaluation framework and measurable quality criteria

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

## 11.7 Continuous quality checks — not staged release gates

- Evaluate isolated signs, connected phrases and continuous sentences as separate task metrics, but keep them inside one continuous product roadmap rather than separate product releases.
- Report signer-disjoint and source-video-disjoint results, per-signer breakdowns and confidence intervals where feasible.
- Measure browser-to-server transport, server inference and end-to-end speech latency.
- Monitor frame drops, queue growth, network reconnects, GPU memory and concurrent sessions.
- Use Deaf/native ISL review for vocabulary, grammar, meaning preservation and failure behaviour as soon as reviewers are available. Continue implementation of unblocked modules while arranging this review.

---

# 12. Security, privacy and responsible product behaviour

**Priority for this project:** Make the remote inference system work reliably first. Maintain ordinary security, permission and safe-data-handling requirements from the beginning, but do not build a local-first architecture or add advanced privacy infrastructure as a prerequisite. Improve privacy controls after the core end-to-end interpreter is functioning.

1. Camera and microphone permissions must be initiated by a clear user action and displayed while active.
2. The user must be able to stop each capture stream immediately. Stopping a session must stop all media tracks and clear the relevant frame buffers.
3. Live video frames are transmitted to the remote inference server because server-side inference is the approved architecture. Use encrypted transport, process frames in memory, do not persist raw session video by default, and require a separate clear consent workflow for research recording or retention.
4. Signer faces, bodies, voices and conversation content are sensitive personal data. Minimise collection and access.
5. Session history and transcript retention must be user-controlled. Store only the minimum session data required for the product.
6. Model-training donations must be independent of ordinary product use and require informed consent.
7. Do not log transcript text, raw frames, audio samples, access tokens or identifiable signer information in normal telemetry.
8. Protect the public inference API, session identifiers, WebSocket/WebRTC endpoints and model-serving infrastructure against unauthorised access, abuse and cross-session data leakage.
9. Verify model and update artefacts; maintain dependency and licence records; run static analysis and vulnerability checks.
10. Present uncertainty honestly. Do not label machine output as certified interpretation or legally/medically reliable translation.
11. Include clear limitations and emergency guidance: the system is an assistive communication aid, not a substitute for a qualified interpreter in high-stakes medical, legal or emergency interactions until proven and appropriately approved.
12. Avoid discriminatory or exclusionary defaults. Support regional variation, allow user corrections, and evaluate performance across different signer groups.

# 13. Website and application experience

The website is the only current product deliverable. It should have a polished public-facing landing page and a fully functional application workspace, responsive on desktop and mobile browsers. The website must connect to the remote inference service; no model download or local inference setup should be required from visitors. The design must be intentional, modern and technically credible without allowing visual effects to obstruct the core interaction.

## 13.1 Public website

- Clear product introduction describing what the system does and what it does not yet guarantee.
- Demonstration section showing the process from signing to translated text and speech.
- Feature overview, research approach and transparent limitations.
- Privacy and data-handling explanation.
- Supported languages, vocabularies and known limitations.
- Documentation, release notes and contact/feedback path.

## 13.2 Application workspace

- **Session start:** Explain camera use, permission and remote server processing state.
- **Camera setup:** Select camera, show framing guide and confirm that both hands and relevant body areas are visible.
- **Live status:** Display idle, detecting signing, interpreting, clarification needed, finalising and speaking states.
- **Transcript:** Display provisional and final text distinctly.
- **Confidence and correction:** Offer clear retry, alternative, edit, confirm and cancel actions.
- **Speech output:** Show voice/language controls, repeat, stop and volume/speed preferences.
- **Separate speech-to-text mode:** Require microphone activation and display a clear listening indicator.
- **Session history:** Optional and user-controlled; provide clear/delete/export controls.
- **Settings:** Language, locale, camera, output voice, accessibility, session history and data retention preferences.

## 13.3 Design principles

Use a restrained visual hierarchy, high-contrast typography, accessible target sizes, consistent status language, and minimal modal interruption. Keep the live camera view useful but not dominant. Animation should communicate state changes, not decorate every action. The interface must be usable in bright environments and on smaller screens. Support reduced motion and keyboard navigation. Design for a Deaf signer as the primary operator, not only for a hearing person observing the screen.

# 14. Repository and module organisation

The repository must contain the website, remote inference API, full model/training code, shared contracts, tests, data adapters and deployment configuration. Keep the structure modular without introducing unnecessary microservices. The deployable inference service must be capable of running the complete model on an appropriate remote GPU host.

```text
isl-interpreter/
├── README.md
├── AGENTS.md
├── CLAUDE.md
├── DECISIONS.md
├── AGENT_PROMPT.md
├── isl_interpreter_agent_build_plan.md
├── .env.example
├── .gitignore
├── package.json / pnpm-workspace.yaml
├── pyproject.toml / uv.lock
├── apps/
│   └── web/                     # Next.js website and camera/stream client
├── packages/
│   ├── contracts/               # Shared API, frame and transcript schemas
│   ├── capture/                 # Browser camera lifecycle and frame capture
│   ├── streaming/               # WebSocket/WebRTC transport client
│   ├── session/                 # Conversation/session state machine
│   └── ui/                      # Design tokens and accessible components
├── backend/
│   ├── api/                     # FastAPI application and streaming endpoints
│   ├── sessions/                # Per-signer inference session lifecycle
│   ├── inference/               # Model loading, GPU execution and decoding
│   ├── services/                # Translation, TTS/ASR integration and settings
│   └── persistence/             # Optional metadata; no default raw-video storage
├── ml/
│   ├── src/islml/               # Datasets, preprocessing, models and utilities
│   ├── configs/                 # Reproducible training configurations
│   ├── annotations/             # Schemas and annotation exports
│   ├── manifests/               # Dataset/split/model manifests
│   ├── training/                # Training and checkpoint scripts
│   ├── evaluation/              # Recognition/translation metrics and reports
│   └── model_cards/             # Scope, metrics and limitations
├── data/                        # Gitignored; authorised datasets only
├── models/                      # Gitignored model weights; manifests tracked
├── docs/                        # Architecture, research, design and progress
├── .planr/specs/                # User stories and dependency-ordered tasks
├── tests/                       # Unit, integration, E2E and performance tests
├── scripts/                     # Setup, data and deployment utilities
└── .github/workflows/            # CI and deployment workflows
```

Dependency direction: `apps/web → packages → contracts`; `backend → ml`; shared schemas define the browser/server boundary. The web app must not import the PyTorch model or contain its weights. Keep raw datasets and model binaries out of Git unless their licences and repository size explicitly permit distribution.

# 15. Module boundaries and interface contracts

The agent must define versioned interfaces between modules before parallel implementation. The names below are conceptual contracts; the exact TypeScript/Python types may be refined during implementation. Camera frames are transported from the browser to the backend; all model-side visual perception and inference modules execute on the server.

| Module | Responsibility | Contract / output |
|---|---|---|
| `CameraProvider` | Request, start, stop and enumerate camera devices. | Device state, media stream, dimensions, permission/error events. |
| `FrameSource` | Produce sampled frames and timing metadata. | Frame handle or transferable bitmap, timestamp, frame sequence ID. |
| `PerceptionAdapter` | Server-side visual perception of full frames and hand/face/body regions, with optional landmark extraction. | Multi-cue visual features, optional landmark arrays, confidence, missing-data masks and frame timestamp. |
| `SigningActivityDetector` | Distinguish probable signing from idle/non-signing activity. | Activity state, confidence and transition events. |
| `TemporalFeatureBuffer` | Retain the bounded feature window and model state. | Feature sequence and timing window; explicit reset/cancel. |
| `SignSequenceModel` | Predict sign sequence or structured latent representation. | Hypotheses, temporal alignment, confidence and unknown regions. |
| `ISLTranslator` | Convert recognised representation into spoken-language text. | Sentence candidates, target language, provenance and confidence. |
| `UncertaintyPolicy` | Decide whether to accept, clarify or abstain. | Decision, reason code and next action. |
| `SessionStateMachine` | Coordinate session states and user interactions. | Typed state transitions and events. |
| `TranscriptStore` | Present provisional/final/corrected text and optional local history. | Transcript events with clear status and retention metadata. |
| `SpeechOutput` | Speak final approved text. | Audio state, queue status, cancel/repeat events. |
| `SpeechInput` | Separate ASR microphone mode. | Interim/final transcript and explicit recording state. |
| `SessionDataController` | Enforce camera/microphone permission and baseline session-data handling. | Permission state, transmission state and data-handling decision. |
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
- Secure server streaming, camera controls and retention defaults are implemented, not just described.
- No model weights are downloaded by the website visitor; the live model runs remotely.
- Errors and limitations are visible and recoverable.

## 16.2 Model quality and integration requirements

As the model is built and integrated, maintain the following evidence. Do not wait for every metric to reach its eventual target before continuing work on the website, API, data tooling or other unblocked model components. Before describing a model as validated or presenting it as a working capability, provide:

- Model architecture, version, parameter count and input/output specification.
- Dataset/source list with licences, rights and permitted use.
- Signer-disjoint train/validation/test methodology.
- Metrics with sample counts and confidence intervals where feasible.
- Human review of semantic translation quality.
- Error analysis and known limitations.
- Latency/memory/runtime benchmarks on the target remote inference server and supported client browsers.
- Export parity test if using ONNX or another deployment format.
- Model card with supported languages, vocabulary/domain, camera conditions and out-of-scope use.

## 16.3 Website and inference deployment gate

- Website deploys to a public HTTPS address and opens on supported desktop and mobile browsers.
- The website connects to the deployed inference API using the agreed streaming transport.
- Model weights remain server-side; visitor browsers do not download the custom model.
- Remote model loading, health checks, session creation/cleanup and inference errors are observable.
- Test a cold start, normal active session, network interruption and reconnection.
- The server host has sufficient RAM/GPU resources for the selected model; do not claim a free CPU tier is adequate without measurements.
- No raw video is persisted as normal session history.

## 16.4 No fabricated performance

Never hard-code a success rate, pretend a model is real when it is mocked, or present a canned translation as live recognition. Demo mode must be labelled. If only a limited vocabulary has been validated, state the scope on-screen. Report failed cases and the conditions under which the model works. An honest limited product is more valuable than a false claim of universal translation.

# 17. Instructions to the next AI agent or development team

This is the finalized product specification. Read it and the repository instructions, then execute. Do not return another project-wide research/design review, do not ask the user to approve the plan again, and do not stop after presenting alternatives. The project direction is already decided: build the complete website-based continuous ISL-to-English-text-and-speech system with remote server-side inference.

The agent is expected to own implementation. Inspect the actual repository, verify the environment, configure the website and remote inference service, and begin the dependency-based build order. Research is performed just in time for concrete engineering choices, not as a separate phase that delays coding. If a documented library is outdated or unsuitable, replace it with a current compatible option, record the reason in the decision log and continue. Do not ask the user to resolve routine package, architecture or implementation choices.

## 17.1 First actions after reading this document

1. Inspect the repository and read `README.md`, `AGENTS.md`, `CLAUDE.md`, `DECISIONS.md`, the feature specifications and task dependencies.
2. Check the development environment, available GPU/VRAM, storage, Python/Node toolchains and environment variables. Never print secrets.
3. Initialise or repair Git and create a working branch if needed.
4. Establish the website, remote FastAPI inference service, shared contracts and local development workflow.
5. Implement the camera-to-server streaming path and the complete model-serving contract. Do not create browser-side model downloads.
6. Build the full multi-cue continuous recognition and translation pipeline, connecting each module as it becomes available. Do not stop at isolated signs or a canned demo.
7. Use the permitted datasets and available Kaggle/Colab/local GPU compute. If a dataset or Deaf/native ISL reviewer is unavailable, continue with lawful available data, data adapters, annotation tooling, model code and all unblocked engineering work. Clearly mark linguistic validation as pending; never fabricate human labels or claim reviewer approval.
8. Deploy the website and inference service to suitable providers when the code can run end-to-end. Select hosting based on actual resource requirements; do not assume a free plan includes a GPU or an always-on service.
9. Keep tests, model evaluation, documentation and `docs/progress.md` updated throughout implementation.

## 17.2 Technical decision protocol

The product scope and server-side website architecture are accepted. The agent may choose or replace implementation details autonomously when necessary for correctness, compatibility, performance or maintainability. Record substantive choices as `[ACCEPTED]`, `[REVISED]`, `[REJECTED]`, `[NEEDS-VALIDATION]`, `[BLOCKED]`, `[IMPLEMENTED]` or `[VERIFIED]` in the decision log. Do not wait for user approval for ordinary engineering choices. Ask only before material expenditure, use of user credentials, irreversible/destructive actions, a product-scope change, or a genuinely blocked legal/data-consent decision.

When rejecting a technical proposal, record its name, precise reason, evidence, affected requirement, replacement and consequences. Preserve the history rather than silently deleting earlier decisions.

## 17.3 Rules for separate feature implementation sessions

A feature section may be copied into a separate AI session. The agent receiving it must read the project synopsis, scope, core principles, dependencies, interface contracts and acceptance criteria. It must implement the requested feature against the existing repository and remote-inference architecture, reuse existing contracts and design tokens, and avoid rewriting unrelated modules. It may choose better technical methods without waiting for approval, but must preserve user-visible behaviour and record material changes.

## 17.4 Feature completion report template

```text
Feature ID and name:
Status: [IMPLEMENTED] / [NEEDS-VALIDATION] / [BLOCKED]
Product behaviour implemented:
Architecture/technique selected:
Files created or changed:
Interface contracts used or changed:
Tests added and executed:
Test results:
Manual verification performed:
Performance measurements:
Known limitations and failure cases:
Open blockers:
Next dependency or recommended task:
```

## 17.5 Collaboration between agents

Different agents may work on the website, backend, model, data pipeline, evaluation and deployment. They must not independently redefine shared API contracts, model input/output schemas, stream events, transcript states or session identifiers. Use shared contracts and keep changes compatible. If a breaking change is necessary, update all affected modules and document it. Parallel agents must work on separate files or branches and reconcile changes before merge.

## 17.6 Research and evidence quality

Research only what is needed to make or improve an implementation decision. Prefer original peer-reviewed papers, official project repositories, technical documentation, dataset cards and licence texts. Record source dates and distinguish preprints from peer-reviewed work. Never claim unsupported accuracy, latency or universal ISL coverage. This evidence discipline must improve implementation, not become a reason to pause it.

## 17.7 Implementation priority — complete integrated system

Follow dependencies, but keep the final system target intact. Build and connect: website foundation and contracts → camera capture and remote streaming → server-side multi-cue perception → signing activity and temporal sequence modelling → ISL linguistic representation → context-aware English translation → confidence/clarification → transcript and TTS → separate speech-to-text companion mode → session correction/history → deployment, diagnostics and evaluation. In parallel, build dataset adapters, annotation/data tooling, training scripts, model checkpoints and evaluation harnesses.

Do not treat isolated-sign recognition as the product endpoint. Use isolated-sign data as one source of learning where appropriate, while developing the continuous sequence and sentence-translation pipeline. Do not defer the complete architecture to a later product level. Integrate end-to-end frequently, run tests as part of each task, fix problems, and continue until the website can demonstrate real live signing flowing through the remote model to text and speech.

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
| R8 | [INCLUDE, Zenodo 4010759](https://zenodo.org/records/4010759) | official, CC BY 4.0 | isolated-sign data; not continuous sentence translation |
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
| R25 | [Render free services](https://render.com/docs/free) | official docs, checked 26 Dec 2026 | free web-service constraints; not GPU model hosting |
| R26 | [Runpod Serverless pricing](https://docs.runpod.io/serverless/pricing) | official docs, updated 11 Dec 2026 | pay-per-second serverless GPU inference; compute and cold-start billing |
| R27 | [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) | official docs, checked 26 Dec 2026 | GPU availability and runtime limits are variable, not guaranteed |

**Corrections to the original text**

- Section 8.4 calls SignBind-LLM a "September 2026 version". Its arXiv identifier (2509.00030) indicates a 2025 first submission; the version date was not verified.
- Appendix A lists search strings; it is a topic checklist, not evidence.

---

# 19. Execution organisation — integrated workstreams, not staged releases

The coding agent owns the complete deliverable. Run the following workstreams in parallel wherever dependencies allow, and integrate them continuously. This is not a sequence of reduced product releases.

**Workstream A — Website and live interaction:** Build the polished responsive site, application workspace, camera permission/framing, live capture, stream state, transcript, TTS, controls and accessible conversation flow.

**Workstream B — Remote inference platform:** Build the FastAPI service, session lifecycle, streaming transport, model-serving adapter, GPU worker management, result events, health checks and deployment configuration.

**Workstream C — Complete continuous ISL model:** Build the multi-cue RGB video perception model, detailed hand/face/body branches, complementary pose/landmark features, temporal sequence encoder, signing activity and boundary components, linguistic representation, English translation decoder, confidence and clarification logic. Do not substitute isolated-sign recognition for the continuous model objective.

**Workstream D — Data and training:** Implement dataset adapters, rights/provenance manifests, annotation imports, signer/source-video-disjoint splits, preprocessing, training, checkpointing, evaluation and reproducible experiment records. Use Kaggle, Colab and local GPU compute as available. Continue with lawful available sources and synthetic engineering fixtures when one dataset or reviewer is unavailable; do not fabricate real ISL labels or validation results.

**Workstream E — Integration, quality and deployment:** Maintain shared contracts, automated tests, end-to-end replay, performance measurement, hosted website, remote GPU inference deployment, demo preparation and documentation.

Integrate a real camera-to-server-to-model-to-English-text-to-speech path as early as the components permit, then continuously improve the full model and user experience. Never stop at an isolated-word demo, mocked output, canned audio or disconnected UI. Keep the complete product objective unchanged. Update `.planr/specs/SPEC-001-isl-interpreter/` and `docs/progress.md` to match this finalized direction.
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

# Appendix C. Final decision register

The following decisions are final for the current build. The agent may refine implementation details and record evidence, but must not reopen the product scope or wait for another approval round.

| Decision ID | Topic | Final status | Execution direction |
|---|---|---|---|
| ADR-001 | Product scope | `[ACCEPTED]` | Website only; responsive desktop/mobile browser experience. |
| ADR-002 | Frontend | `[ACCEPTED]` | React + TypeScript + Next.js. |
| ADR-003 | Inference architecture | `[ACCEPTED]` | Remote server-side inference; no browser model download or local model execution. |
| ADR-004 | Backend | `[ACCEPTED]` | Python + FastAPI service with streaming session support. |
| ADR-005 | Custom model | `[ACCEPTED]` | Build our own continuous multi-cue ISL recognition and translation model with our own task-model weights. |
| ADR-006 | Model direction | `[ACCEPTED]` | Full multi-stream RGB video model is the primary architecture; hand/face/body and optional pose/landmark streams support continuous temporal recognition and translation. |
| ADR-007 | Landmark/graph features | `[SUPPORTING COMPONENT]` | Use as optional complementary visual/geometry features; do not make landmark-only recognition the main model. |
| ADR-008 | Training compute | `[ACCEPTED]` | Use Kaggle, Google Colab and local GPU as available; deploy inference separately on suitable server compute. |
| ADR-009 | Output language | `[ACCEPTED]` | English for the initial integrated website experience. |
| ADR-010 | Continuous signing | `[ACCEPTED]` | Full continuous sequence and sentence translation is the product target from the beginning; no L1-L4 release gates. |
| ADR-011 | Speech-to-text | `[ACCEPTED]` | Separate companion module and model pipeline. |
| ADR-012 | Text-to-ISL | `[FUTURE]` | Not part of the current website build. |
| ADR-013 | Desktop/mobile native apps | `[DEFERRED]` | No Windows `.exe` or native mobile apps in the current project. |
| ADR-014 | Wearable hardware | `[OUT OF SCOPE]` | No gloves, wristbands, EMG, IMU or custom camera hardware. |
| ADR-015 | Data rights | `[ACTIVE ENGINEERING REQUIREMENT]` | Use datasets only under their actual permitted terms; continue with alternative lawful data and unblocked tasks if one source is unavailable. |
| ADR-016 | Quality claims | `[ACCEPTED]` | No fabricated metrics, no 100% accuracy or zero-latency guarantees; continuously measure real results. |
| ADR-017 | Hosting | `[ACCEPTED DIRECTION]` | Deploy the website and remote inference service separately when needed. Use suitable GPU hosting for the model; Render Free may host lightweight services only if measured limits permit. |
| ADR-018 | Security/data handling | `[BASELINE REQUIREMENT]` | Use encrypted transport, session isolation and safe handling. Do not build a local-first privacy architecture or let advanced privacy work block the core remote interpreter. |

### C.1 Superseded review decisions

The earlier review proposed local-first browser inference, staged L1-L4 product releases, no backend for Release 1, ONNX Runtime Web as the primary model runtime, and early desktop packaging. Those recommendations are superseded by the user's final direction recorded in the execution directive at the end of this document. They remain only as historical research context and must not be used to redirect the current implementation.

# Appendix D. Project completion definition

The website project is complete when it can capture live signing, stream it to the remote inference service, interpret continuous ISL with the integrated custom multi-cue model, produce a faithful English text translation and spoken output, handle uncertainty and connection failures, and provide repeatable evaluation evidence on held-out signers. It must be a functioning end-to-end system rather than a collection of disconnected screens or isolated-sign examples. A system that recognises a few isolated hand poses, plays a canned audio file, or displays a prewritten sentence is not the intended deliverable.

The website must be engineered toward the complete continuous, context-aware interpreter defined in this specification. Evaluation must report what works and where it fails, but capability levels must not be used to reduce the required build scope.

---

# FINAL EXECUTION DIRECTIVE — USER APPROVED

**This section is the final authority for every AI agent, coding agent and development session that reads this document. It supersedes any earlier proposal, review note, architecture comparison, release-level table, repository note or agent instruction that conflicts with it.**

The plan is finalized. Do not ask the user to review the plan again. Do not produce another project-wide research report. Do not stop to debate whether to build the whole system or whether the project should be reduced to a smaller demonstration. Read the specification, inspect the repository and begin implementation immediately.

## Approved product

Build the complete Indian Sign Language Interpreter as a **website first**. The primary user experience is live ISL signing captured through the visitor's ordinary camera and translated into meaningful English text and audible speech. The intended system includes continuous signing, both hands and detailed hand configurations, facial and body/non-manual cues, phrase boundaries, sequence recognition, ISL-aware linguistic representation, context-aware sentence translation, confidence and clarification, live transcript, TTS, conversation workspace and a separate speech-to-text companion mode. Do not reduce the product to a fixed gesture dictionary or isolated-word-only demo.

## Approved runtime architecture

The website is a lightweight client. It captures and streams timestamped camera frames to a **remote Python inference service** over an encrypted, low-latency connection. The server hosts the custom model and performs visual perception, continuous recognition and translation using available CPU/GPU compute. The server streams results back to the website. The website displays the transcript and plays speech. **Do not run the main ISL model in the visitor's browser and do not require visitors to download model weights.**

Use Next.js, React and TypeScript for the website, and Python, FastAPI and PyTorch for the inference backend unless an implementation-level compatibility issue requires a documented replacement. Use WebSocket as the initial stream transport; choose WebRTC if implementation measurements show that it is materially better for continuous video. Deploy the web frontend and model inference service separately where necessary. Render may be used for the website or lightweight API components when suitable, but do not assume a free Render service can host GPU inference. Use available Kaggle, Google Colab and local GPU compute for training, and a suitable remote GPU provider for hosted inference. The hosting provider is an engineering choice; the requirement for remote server inference is fixed.

## Approved model direction

Build our own continuous, multi-cue sign recognition and translation model. The primary architecture should preserve detailed video information while using hand, face, body and pose/landmark streams as useful supporting representations. Use temporal sequence modelling and a sentence-generation/translation component. The model must be designed for connected signing and sentence interpretation from the start. Isolated-sign datasets may contribute to auxiliary learning, but isolated recognition is not the product endpoint. Do not treat a lack of continuous data as permission to pretend isolated labels are sentence translations; use lawful sentence data, build annotation/data tooling and continue all unblocked model engineering. Use our own task-model weights and training pipeline. Improve the architecture where evidence and implementation results justify it, without changing the approved product objective.

## Explicitly removed from current scope

- Local-first browser inference, browser-side execution of the main model, and large model downloads to visitors.
- L1/L2/L3/L4 as separate product releases or gates that postpone continuous translation.
- A further project-wide review or approval phase before coding.
- Windows `.exe`, Tauri packaging and native Android/iOS applications.
- Gloves, wristbands, EMG, IMU, smart glasses and all other custom hardware.
- Business plans, monetisation work or commercial product strategy.

Speech-to-text remains a separate companion feature. Text-to-ISL remains a future direction. The current deliverable is the website and its remote inference service.

## Execution rules

1. Start coding immediately after inspecting the supplied repository and environment.
2. Build the full integrated architecture through dependency-ordered implementation, not through separate reduced product releases.
3. Work autonomously on ordinary technical choices. Do not ask the user to approve every library, method, code change or model experiment.
4. Use AI tools, coding agents, Kaggle, Colab, the user's local GPU and available permitted datasets to accelerate development.
5. If one dataset, package or hosting option is unavailable, continue with suitable alternatives and all unblocked work. Do not let a single blocker stop the project.
6. Implement tests and evaluate continuously, but do not use testing as a reason to postpone implementation. Never fabricate results or claim an unimplemented feature works.
7. Keep the website, API, model, data pipeline and deployment connected. After each meaningful task, update progress, tests and the next executable task.
8. Ask the user only for credentials, explicit spending approval, destructive actions, a genuine scope change or a blocker that cannot be resolved independently.

**Final instruction:** Treat the entire specification as the approved target system. Make the best technically sound version that can be built with the available AI assistance and compute. Begin the actual work now. Do not wait for another plan approval.

---

# FINAL PROJECT LOCK — BUILD THE COMPLETE WEBSITE NOW

This is the user's final and explicit instruction for the current project. The product plan is finalized and approved. Every AI agent reading this specification must treat the decisions below as binding project direction, not as options for another review.

1. **Deliverable:** Build the complete responsive website. Do not spend current effort on Windows installers, native Android/iOS apps, glasses, gloves, wristbands or other custom hardware.
2. **Runtime:** The website captures camera video and streams it to a remote server. The full visual perception, continuous ISL recognition and English translation model runs remotely. Visitors must not download model weights or wait for browser-side model setup.
3. **Model ambition:** Build the full continuous, multi-cue system from the beginning. Use detailed RGB/video information as the primary visual source, including hand detail, facial/non-manual cues and body context. Add pose/landmark/graph information as supporting signals where useful. Use temporal sequence modelling and a sentence-level translation component. Do not turn the project into a landmark-only or isolated-sign classifier.
4. **No capability staging:** L1/L2/L3/L4 labels, isolated-sign datasets and internal experiments may be used for training diagnostics, but they are not separate product releases, approval gates or reasons to postpone the continuous model. The finished target remains continuous ISL-to-English text and speech.
5. **No second plan review:** Do not write another project-wide review, do not ask the user to approve this architecture again and do not wait for a separate research phase. Research concrete implementation questions just in time while coding. Choose the best compatible methods autonomously and document material decisions.
6. **Compute:** Use Kaggle, Google Colab and the user's local GPU for training and experiments as available. Use a suitable remote GPU inference provider for the deployed model. Render may host the website or lightweight API/control components where appropriate; do not assume Render Free can run the GPU model. Colab/Kaggle notebook runtimes are training resources, not guaranteed always-on public inference endpoints. See R25-R27.
7. **Privacy priority:** Normal permissions, encrypted transport, session isolation and safe handling remain required. However, advanced privacy architecture and local-first inference are not project priorities and must not block implementation of the functioning remote interpreter. Do not store raw camera video by default.
8. **Work style:** Use AI coding agents and AI-assisted development heavily. Build the website, inference backend, data/training pipeline and model in integrated workstreams. Tests and evaluation are continuous development activities; they are not a stop-and-review phase.
9. **Truthfulness:** Do not fake model outputs, training data, accuracy, latency or user validation. Keep working around blocked datasets or services with other lawful and technically useful tasks. State the exact blocker, then continue all unblocked work.

**Agent instruction:** Read this specification and the supplied repository instructions, inspect the actual files and environment, then start implementation immediately. The agent is responsible for carrying the project through to the complete website defined here. The plan is finalized; build it.
