---
title: "Relay: Training and Testing Guide"
subtitle: "Everything you need to do by hand, in order"
---

# Read this first

## What you will have at the end

A website on your own laptop where you stand in front of the webcam, sign words from a fixed list one after another, and see them turned into an English sentence that the computer can read aloud.

In technical words: **isolated-sign recognition over a closed vocabulary, with rule-based sentence composition.** In plain words: it knows a list of signs very well, and a small "phrase book" joins them into sentences.

## What it is not, and why

It will not understand any sentence that anyone signs. That is called open-domain continuous translation, and it is not solved for Indian Sign Language. The largest ISL research benchmark, iSign, was built at IIT Kanpur with over 118,000 sentence videos. Their published baseline models score about **1.5 out of 100 or lower** on BLEU-4, the standard translation score. That is effectively random text. They trained on a professional data-centre GPU. A laptop will not beat that, and showing it to judges would hurt you.

So we chose the route that can actually work on stage: sign-by-sign recognition. Say exactly this to the judges. It is honest and it is a respectable engineering result.

## How you should sign

Sign one word. **Lower your hands to your lap or sides.** Sign the next word. When you finished the sentence, keep your hands down for about three seconds, or press **Done**. The pause is how the computer knows where one sign ends.

# What you need

| Item | You have | Needed | Verdict |
|---|---|---|---|
| Graphics card | RTX 3050, 4 GB | 4 GB is enough for the laptop model | Good |
| Memory (RAM) | 16 GB | 8 GB or more | Good |
| Free disk | 100 GB | about 20 GB at the busiest moment | Plenty. Do not free more |
| Internet | your connection | about 57 GB of download in total | Check your data cap |
| Webcam | laptop camera | any 720p camera | Good |
| Cloud storage | none | none | Not needed |

**Why so little disk:** the program downloads one compressed part of the dataset, reads the hand, face and body positions from every video, saves only those numbers, and deletes the videos before fetching the next part. The saved numbers for the whole dataset are well under 1 GB.

**Why no free cloud storage:** because the final data is tiny, Google Drive's free 15 GB is more than enough even if you later use Colab.

# The dataset we chose

**INCLUDE** (Indian Lexicon Sign Language Dataset), by researchers from IIT Madras and AI4Bharat.

- 4,287 videos, 263 everyday signs, recorded by experienced Deaf signers.
- Licence CC BY 4.0: you may use it, including in a project, if you credit the authors.
- Its authors report 85.6% accuracy on all 263 signs and 94.5% on a 50-sign subset (their models used pretrained video networks).

| Dataset | What it holds | Why we did or did not choose it |
|---|---|---|
| INCLUDE | 263 signs, about 16 videos each | **Chosen.** Enough examples per sign to learn reliably |
| CISLR | 4,765 words, about 1.5 videos each | Too few examples per sign to train a classifier |
| iSign | 118,000 sentence clips | Translation from it does not work yet, and it is huge and research-only |
| Your own recordings | your demo signs, your camera | **Added on top.** This is what makes the demo reliable |

# The model, in one page

The computer does not look at raw pixels in the laptop model. A free Google tool called MediaPipe finds the positions of your hands (21 points each), face (24 chosen points) and upper body (15 points) in every frame. Our own neural network, built from zero with no downloaded weights, learns which movement of those points means which sign.

- Size: 10.4 million parameters (the adjustable numbers the network learns).
- **Self-supervised learning: yes, included.** For the first 10 rounds the model gets no answers. Parts of each video are hidden and it must guess the hidden positions. This teaches how hands move before it learns sign names.
- **Reinforcement learning: deliberately not used.** It learns by trial and reward, which suits games and robots. Here every video already has the correct answer, so ordinary supervised learning is faster and better.
- It trains two models: a **full** model on all 263 signs (your benchmark numbers), then a **demo** model that specialises in about 30 useful signs (what the website uses).

# Step by step

## Step 1. Put the project in the right place

1. Delete nothing yet. Rename your old `Relay` folder on the Desktop to `Relay-old`.
2. Right-click the new `relay.zip`, choose **Extract All**, and extract to `C:\Relay`.
3. Do **not** keep it on the Desktop or inside OneDrive. OneDrive would try to upload tens of GB.
4. If you had added Supabase keys, copy the two lines from the old `.env` into the new one after Step 3.

## Step 2. Update the graphics driver

1. Open **GeForce Experience** (or the NVIDIA App), go to **Drivers**, download and install the latest.
2. Restart the laptop.
3. Check: press Start, type `cmd`, open it, type `nvidia-smi`, press Enter. You should see "RTX 3050". If you see "not recognised", the driver is not installed.

## Step 3. First start of the website

1. Open `C:\Relay` and double-click **START.bat**.
2. If Windows says "Windows protected your PC", click **More info**, then **Run anyway**.
3. A black window installs Python and the libraries. This needs internet and can take several minutes.
4. Your browser opens at `http://localhost:8000`. Click **Start signing** and allow the camera. You should see coloured points on your hands.
5. Close the black window when done. The website stops; that is normal.

## Step 4. Train

1. Plug in the charger. Put the laptop on a hard surface so it can cool. Close games and heavy programs.
2. Double-click **TRAIN.bat**.
3. The first time it installs the GPU version of PyTorch (about 3 GB).
4. Read the message and press **Y**.
5. Leave the window open. You may dim or lock the screen, but do not close the lid unless you set Windows to "do nothing" when the lid closes (Control Panel, Power Options, "Choose what closing the lid does").

What you will see:

| Screen says | Meaning |
|---|---|
| Step 1 of 4, `[3/46] ...zip` | Downloading and reading part 3 |
| `features 200/350` | Turning videos into point positions |
| Step 2 of 4, `"stage": "pretrain"` | Self-supervised warm-up |
| `"stage": "supervised"` with `isolated_top1` | Learning signs. `0.80` means 80% correct on validation videos |
| `no improvement ... stopping early` | Finished learning; this is good |
| Step 4 of 4 | Training the demo model |
| `DONE` | Restart START.bat |

## Time estimate

These are estimates, not measurements from your laptop.

| Stage | Estimate |
|---|---|
| Download 57 GB | 1.3 h at 100 Mbps, 3 h at 40 Mbps, 6 h at 20 Mbps |
| Reading points from videos (CPU) | 1 to 2 h |
| Training both models (GPU) | 0.5 to 1.5 h |

So 9 hours is enough on a connection of about 30 Mbps or faster. **If it is not finished, just stop and run TRAIN.bat again another time. It continues.**

## Step 5. Check the result

1. Open `C:\Relay\models\training_summary.json` in Notepad. Find `isolated_top1` under `demo` and under `full`.
2. Start the website, open **Model**. It should show the sign model as installed.

How to read the numbers: `isolated_top1` is the share of test videos answered correctly first time. `isolated_top5` is the share where the right answer was in the top five. These videos were recorded in a studio, so your webcam will score lower until Step 7.

## Step 6. Learn the signs and test

1. Open `C:\Relay\data\include\videos`. There is a folder for every demo sign with real Deaf signers performing it. **Copy their movement exactly.** If you sign it differently, the model will not recognise it.
2. Start the website, open **Interpret**, press **Start signing**.
3. Sit so your head, shoulders and both hands are visible, with light on your face and a plain wall behind.
4. Try: HELLO, hands down, HOW ARE YOU, hands down, wait three seconds. You should see "Hello, how are you?"

## Step 7. Teach it your own signing (most important for the demo)

This step usually matters more than anything else.

1. Open **Teach Relay** on the website.
2. For each demo sign, record it **10 times**. In "Sign name" type the exact name from `config\demo_signs.txt`, for example `how are you`. In "English meaning" type the sentence or word. In "Signer code" type `s01`.
3. Change small things between takes: distance, position, speed, clothes, lighting.
4. Ask a teammate to do the same with code `s02`. Ask their consent.
5. Run **TRAIN.bat** again. It will not download again. It retrains only the demo model with your clips counted three times as strongly. This takes well under an hour.

Keep two or three people **out** of the recordings and test with them. That is the only way to know whether it works for a new person.

## Step 8. Add your own sentences

Open `config\sentences.json` in Notepad. Each line is `"signs in order": "English sentence"`. Add the sentences you will demonstrate, save, restart START.bat. Signs must be lower-case and exactly as in the sign list.

## Step 9. Add your own signs (optional)

Add a new name, for example `water`, to `config\demo_signs.txt`, record it at least 20 times in Teach Relay, and run TRAIN.bat.

# Backup plan: Kaggle or Colab

Use this only if the laptop fails. Reading points from videos still happens on your laptop (it uses the CPU), and only a small file is uploaded.

| | Kaggle (recommended) | Google Colab free |
|---|---|---|
| Graphics | 2 x T4, 16 GB each | 1 x T4, when available |
| Weekly limit | about 30 GPU hours | not published |
| One session | up to 12 hours | up to 12 hours, often less; idle disconnect about 90 minutes |
| Saved disk | 20 GB | none; use Google Drive |

Limits were checked from public guides in December 2026 and can change.

1. In `C:\Relay`, open a command window (type `cmd` in the folder's address bar) and run `TRAIN.bat --features-only`.
2. It creates `relay-cloud.zip`.
3. **Kaggle:** verify your phone number, create a new **Dataset**, upload the zip, keep it private. New **Notebook**, File, Import, choose `ml\notebooks\train_isl.ipynb`. Add your dataset. Settings: Accelerator GPU T4 x2, Internet on, Persistence "Files only". Run all.
4. **Colab:** put the zip in Google Drive (top level), open the notebook in Colab, Runtime, Change runtime type, T4 GPU, Run all.
5. Download `relay-model.zip`, extract its contents into `C:\Relay\models`, restart START.bat.

# What happens if something fails

| Problem | What happens / what to do |
|---|---|
| Internet drops | It waits and retries, and resumes the half-downloaded file |
| Power cut, crash, you close the window | Run TRAIN.bat again. Finished parts are skipped; training resumes from the last completed round |
| Colab disconnects | Reconnect, run all cells again. Checkpoints are in Drive |
| A video is damaged | It is skipped and listed; training continues |
| "GPU ran out of memory" | Close other programs, run `TRAIN.bat --batch-size 8` |
| PyTorch cannot see the GPU | Update the NVIDIA driver, restart |
| "cannot reach Zenodo" | Zenodo may be busy. Try again later |
| "not enough free disk" | Free at least 15 GB |
| Website says no model | Check `models\current\manifest.json` exists, then restart START.bat |
| "Not sure about that sign" | Sign larger and slower, improve light, record more examples |
| Wrong sign again and again | Compare with the reference video; add Teach Relay clips for that sign |
| Signs run together | Lower your hands fully between signs |

If you need help, copy the **last 30 lines** of the black window and send them with a description of what you did.

# Competition day

1. Use the same laptop, the same spot and similar light as when you recorded.
2. Prepare five short sentences and rehearse them.
3. Keep the **Phrases** page ready as a fallback.
4. Explain honestly: "Relay recognises a fixed set of ISL signs and composes sentences. Open sentence translation is our future work."
5. Invite feedback from a Deaf signer or ISL teacher before the event if you can. Judges value that.

# Checklist

- [ ] Project in `C:\Relay`
- [ ] NVIDIA driver updated, `nvidia-smi` works
- [ ] START.bat opens the website
- [ ] TRAIN.bat finished with DONE
- [ ] Numbers noted from `training_summary.json`
- [ ] Demo signs learned from the videos
- [ ] 10 recordings per demo sign, then TRAIN.bat again
- [ ] Sentences added to `sentences.json`
- [ ] Tested with a person who did not record
- [ ] Synopsis filled with your real results (see below)

## Putting your results into the synopsis

In `C:\Relay` run: `.venv\Scripts\python.exe docs\synopsis\build_synopsis.py`. It reads `models\training_summary.json` and fills the result tables, then writes a new `Relay_Synopsis.docx`. Open it in Word, right-click the index and choose **Update field** if page numbers moved.
