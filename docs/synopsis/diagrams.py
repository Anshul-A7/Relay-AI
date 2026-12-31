"""Regenerate the synopsis figures (needs Graphviz). The PNGs are committed, so users need not run this."""
import subprocess
from pathlib import Path

OUT = Path(__file__).parent / "figures"
HEAD = """digraph G { graph [dpi=220, fontname="Times New Roman", bgcolor=white, nodesep=0.3, ranksep=0.4, pad=0.15];
node [fontname="Times New Roman", fontsize=13, shape=box, style="rounded,filled", color="#333333", fillcolor="#E8F0FA", penwidth=1.1, margin="0.16,0.09"];
edge [fontname="Times New Roman", fontsize=11, color="#333333", arrowsize=0.7];
"""
B, C, G, Y = '#E8F0FA', '#FBEDE6', '#EAF4EC', '#FDF6E0'

FIGS = {
"architecture": f"""rankdir=TB;
subgraph cluster_b {{ label="Client: web browser (Next.js)"; style="rounded"; color="#3f63a8";
 cam [label="Camera and microphone"]; ui [label="Interpret, Listen, Phrases,\\nHistory, Teach Relay"]; tts [label="Speech output\\n(Web Speech API)"]; }}
subgraph cluster_s {{ label="Server: Python (FastAPI)"; style="rounded"; color="#b4532f";
 ws [label="WebSocket session\\n(origin and token checks)", fillcolor="{C}"];
 lm [label="MediaPipe Holistic\\nlandmarks", fillcolor="{C}"]; seg [label="Sign boundary\\ndetector", fillcolor="{C}"];
 model [label="Relay-Sign model\\n(PyTorch)", fillcolor="{Y}"]; comp [label="Sentence composer\\n(phrase book and rules)", fillcolor="{C}"]; }}
auth [label="Supabase Auth\\n(optional accounts)", fillcolor="{G}"]; store [label="Recordings and\\nmodel files", shape=cylinder, fillcolor="{G}"];
cam -> ws [label="JPEG frames, max 3 unacknowledged"]; ws -> lm -> seg -> model -> comp; comp -> ui [label="sentence"]; ui -> tts;
ws -> auth [label="verify token", dir=both]; model -> store [dir=back, label="weights"]; ws -> store [style=dashed, label="consented clips"];""",

"usecase": f"""rankdir=LR; ranksep=1.1;
signer [shape=none, style="", label="Deaf signer\\n(primary user)"]; partner [shape=none, style="", label="Hearing partner"]; dev [shape=none, style="", label="Developer /\\ntrainer"];
node [shape=ellipse, style=filled];
subgraph cluster_s {{ label="Relay"; style=rounded;
 u1 [label="Sign to camera"]; u2 [label="Review and correct text"]; u3 [label="Speak the sentence"]; u4 [label="Use saved phrases"];
 u5 [label="Read live captions", fillcolor="{C}"]; u6 [label="Manage history"]; u7 [label="Record teaching clips", fillcolor="{G}"];
 u8 [label="Sign up and sign in"]; u9 [label="Train and install model", fillcolor="{G}"]; }}
signer -> {{u1 u2 u3 u4 u6 u7 u8}} [arrowhead=none];
u5 -> partner [arrowhead=none, dir=back]; u3 -> partner [style=dashed, label="hears"];
dev -> {{u7 u9}} [arrowhead=none];""",

"dfd0": f"""rankdir=LR; ranksep=1.3;
signer [shape=box, style=filled, fillcolor="{G}", label="Signer"]; partner [shape=box, style=filled, fillcolor="{G}", label="Hearing partner"];
auth [shape=box, style=filled, fillcolor="{G}", label="Authentication\\nservice"];
sys [shape=circle, style=filled, fillcolor="{C}", label="0\\nRelay sign\\ninterpretation\\nsystem", width=1.7];
signer -> sys [label="video frames, typed text"]; sys -> signer [label="sentence, status"];
sys -> partner [label="speech, text"]; partner -> sys [label="speech"];
sys -> auth [label="credentials, token"]; auth -> sys [label="user identity"];""",

"dfd1": f"""rankdir=TB; nodesep=0.7; ranksep=0.32;
signer [fillcolor="{G}", label="Signer"];
node [shape=ellipse, fillcolor="{C}", fontsize=13];
p1 [label="1.0 Capture and validate"]; p2 [label="2.0 Extract landmarks"]; p3 [label="3.0 Detect sign boundaries"];
p4 [label="4.0 Recognise sign"]; p5 [label="5.0 Compose sentence"]; p6 [label="6.0 Present and speak"];
node [shape=cylinder, fillcolor="{B}"];
d1 [label="D1 Model weights"]; d2 [label="D2 Phrase book"]; d3 [label="D3 History"];
signer -> p1 [label=" frames"]; p1 -> p2 [label=" valid frames"]; p2 -> p3 [label=" key points"]; p3 -> p4 [label=" sign segment"];
p4 -> p5 [label=" word, confidence"]; p5 -> p6 [label=" sentence"]; d1 -> p4; d2 -> p5; p6 -> d3; p6 -> signer [label=" text and audio", constraint=false];
{{rank=same; p4 d1}} {{rank=same; p5 d2}} {{rank=same; p6 d3}}""",

"er": f"""rankdir=LR; node [shape=record, style=filled, fillcolor="{B}"];
user [label="{{USER (Supabase Auth)|id : uuid  PK\\lemail : text\\lcreated_at : time\\l}}"];
session [label="{{SESSION (server memory)|session_id  PK\\luser_id  FK\\lstarted_at\\l}}", fillcolor="{C}"];
segment [label="{{SIGN SEGMENT (memory)|segment_no  PK\\lsession_id  FK\\lframes, duration_ms\\lword, confidence\\l}}", fillcolor="{C}"];
rec [label="{{RECORDING (server disk)|id  PK\\lowner  FK\\lsigner_code\\lgloss, english_text\\lsplit, video_file\\l}}", fillcolor="{G}"];
model [label="{{MODEL (manifest.json)|name, version  PK\\lsha256\\llabels\\lthreshold, mode\\lmetrics\\l}}", fillcolor="{Y}"];
phrase [label="{{PHRASE (browser)|user_id  FK\\ltext\\l}}"]; hist [label="{{HISTORY ITEM (browser)|user_id  FK\\ltext, source, time\\l}}"];
user -> session [label="1 : N", arrowhead=crow]; session -> segment [label="1 : N", arrowhead=crow]; model -> segment [label="1 : N", arrowhead=crow];
user -> rec [label="1 : N", arrowhead=crow]; user -> phrase [label="1 : N", arrowhead=crow]; user -> hist [label="1 : N", arrowhead=crow];""",

"model": f"""rankdir=TB; ranksep=0.28;
in [label="Sign clip: T frames at 15 fps, up to 192 frames"];
a [label="81 key points x (x, y, z, visibility)\\nhands 42, face 24, upper body 15"]; v [label="Frame-to-frame velocity\\n(difference of positions)"]; m [label="Cue presence mask\\n(hands, face, pose)"];
proj [label="Linear projection, 658 -> 256, LayerNorm, SiLU", fillcolor="{C}"]; conv [label="Temporal convolutions (kernel 5, residual)", fillcolor="{C}"];
down [label="Temporal downsampling by 2", fillcolor="{C}"]; conf [label="6 x Conformer block\\n(half FFN, self-attention with 4 heads, convolution 15, half FFN)", fillcolor="{Y}"];
pool [label="Attention pooling over time", fillcolor="{G}"]; cls [label="Sign classifier (softmax)", fillcolor="{G}"];
ctc [label="CTC head (auxiliary)", fillcolor="{G}"]; rec [label="Key-point reconstruction head\\n(self-supervised pretraining)", fillcolor="{G}", style="rounded,filled,dashed"];
in -> {{a v m}} -> proj -> conv -> down -> conf; conf -> pool -> cls; conf -> ctc; conf -> rec [style=dashed];""",

"pipeline": f"""rankdir=TB; nodesep=0.5;
a [label="Download one INCLUDE archive\\n(resume, checksum)"]; b [label="Extract landmarks\\nfrom every video"]; c [label="Delete archive and video;\\nkeep numbers only"];
d [label="All archives\\ndone?", shape=diamond, fillcolor="{Y}"]; e [label="Self-supervised pretraining\\n(10 epochs, masked spans)", fillcolor="{C}"];
f [label="Supervised training on 263 signs\\n(early stopping, checkpoint each epoch)", fillcolor="{C}"]; g [label="Evaluate on official test split;\\ncalibrate rejection threshold", fillcolor="{G}"];
h [label="Fine-tune demo vocabulary\\n+ Teach Relay clips", fillcolor="{G}"]; i [label="Package weights and manifest\\n(SHA-256)", fillcolor="{G}"];
a -> b -> c -> d; d -> a [label="no", constraint=false]; d -> e [label="yes"]; e -> f -> g -> h -> i; {{rank=same; e f}} {{rank=same; g h}}""",

"sentence": f"""rankdir=LR;
idle [label="Waiting", shape=circle, width=1.1, fixedsize=true]; sign [label="Signing", shape=circle, width=1.1, fixedsize=true, fillcolor="{C}"];
word [label="Word\\nrecognised", shape=circle, width=1.1, fixedsize=true, fillcolor="{Y}"]; done [label="Sentence\\ncomposed", shape=circle, width=1.1, fixedsize=true, fillcolor="{G}"];
idle -> sign [label="hands raised and moving"]; sign -> word [label="0.6 s pause"]; word -> sign [label="next sign"];
word -> done [label="2.5 s rest or Done"]; done -> idle [label="speak"]; sign -> sign [label="continue"];""",
}

for name, body in FIGS.items():
    subprocess.run(["dot", "-Tpng", "-o", str(OUT / f"{name}.png")], input=HEAD + body + "\n}", text=True, check=True)
    print(name)
