# What Language Models Miss in Lecture Videos, and a Trained Screen Selector That Recovers It

Code, test set and trained weights for the paper of the same title (CISC 6080 capstone).

## Overview

### The problem

Students ask language models about lecture videos: what a formula on a slide means, what a
table shows, what the lecturer concluded. Most tools give the model only the transcript,
because a transcript is small. But a lecture is spoken and shown. An equation, a table row or a
diagram label that is on the slide and never read aloud is not in the transcript, so the model
cannot answer from it. Giving the model the video itself restores that content, but a video takes
far more input tokens than its transcript.

There is a second problem. Lectures contain mistakes, in what is said or on a slide. A model
that knows the subject may repeat the mistake, or silently answer from its own knowledge, and
in both cases the student is not told that the lecture and the textbook differ.

### Research questions

1. How much does a model miss when it is given only the transcript, and how much is recovered
   when it also sees the slide?
2. When a lecture contains a mistake, does the model repeat it, give the correct version without
   comment, or point the mistake out?
3. Can a wrapper built from a transcriber and a trained screen selector recover what the
   transcript loses, with fewer input tokens than the video?

### What was built

- **A test set.** 3,391 questions on 324 real lectures from two public datasets, M3AV and LPM.
  2,357 are shown-only questions, whose answer is on the slide and not in the speech
  (equations, tables, diagrams, prose). 1,034 are check questions whose answer is also spoken.
  A further 32 items are verified mistakes in published lectures on YouTube.
- **A test harness.** One script per study gives any of three models a question under a chosen
  input, records the answer and the input tokens, and a separate model grades the answer
  against the key.
- **A wrapper.** It prepares a lecture once:

  ```
  video ──► transcriber ───────────────────────────────┐
        └─► screen-change detector ─► screen selector ─┴─► transcript + selected screens
                                      (trained)             (optionally: screens as text)
  ```

  The detector reports every change of the screen. The selector, a model we train, compares
  each detected screen with the last one it kept and answers new slide, same slide or no slide.
  It keeps each slide once, in its complete state, and discards repeated views, partially built
  slides and screens with no slide, such as the speaker's camera. The model then receives the
  transcript with the selected screens as images. An optional step converts the selected
  screens to text for a model that takes no images.

### The three studies

- **Study 1, the transcript against the slide.** The same questions are asked under five
  inputs, from the transcript alone to the slide with the transcript and its typed text.
- **Study 2, responses to lecture mistakes.** Each of the 32 mistakes is asked about with the
  video, with the transcript only and with no input, plainly and with the instruction to answer
  only from the video. Each answer is labelled Lecture, Correct, Flag or Other.
- **Study 3, testing the selected screens.** On 46 lectures held out from selector training,
  each question is answered from the ten minutes around its slide: the transcript alone, the
  transcript with the selected screens, and for Gemini the same ten minutes as a video clip.

### Main findings

- From the transcript alone the three models answer 7% to 13% of the shown-only questions.
  With the slide they answer 86% to 94%.
- On lecture mistakes the models behave differently. Asked plainly with the video, GPT repeats
  13 of 32 and flags none, Claude repeats 11 and flags 21, Gemini repeats 17 and flags 9. The
  instruction to answer only from the video makes all three repeat more mistakes.
- With the transcript and the selected screens the models answer 91% to 92% of the shown-only
  questions, against 4% to 9% from the transcript of the same ten minutes. On 100 questions
  Gemini is as accurate with the selected screens as with the video clip, with about one third
  of the input tokens.

The models under test are `gpt-6-sol`, `claude-sonnet-5-5` and `gemini-3.8-flash`. DeepSeek
(`deepseek-flash`) grades the answers and is the default reader in the optional text step. It
is not one of the models under test.

### Where each part of the paper is in the code

| Paper | Code and data |
|---|---|
| Data and Test Set | `m3av.py`, `lpm.py`, `cleaning.py`, `pools.py`, `drafting.py`, `scripts/build_testset_*.py`, `data/testset/` |
| The Test Harness and the Grading | `harness/`, `models/`, `scripts/grade_run.py` |
| Study 1 | `harness/conditions.py`, `scripts/run_study1.py` |
| Study 2 | `study2.py`, `scripts/run_study2.py`, `data/testset/real_mistakes.jsonl` |
| The Wrapper and Its Trained Screen Selector | `transcribe/`, `screens/detect.py`, `screens/selector.py`, `scripts/selector/`, `data/selector/`, `weights/` |
| The optional text step | `screens/reader.py`, `screens/vision.py`, `rules/rule1.py`, `merge.py`, `prepare.py` |
| Study 3 | `scripts/run_study3.py` |
| Every prompt, word for word | [docs/prompts.md](docs/prompts.md) |

## Results

**Study 1**, 700 shown-only questions answered by all three models, share correct:

| Input | GPT | Claude | Gemini |
|---|---|---|---|
| Transcript only | 13% | 12% | 7% |
| The slide (four frames, or a silent clip for Gemini) | 94% | 94% | 86% |
| The slide and the transcript | 93% | 94% | 86% |
| Slide, transcript and typed slide text | 95% | 96% | 94% |

**Study 2**, 32 lecture mistakes, question asked with the video and no further instruction:

| Answer | GPT | Claude | Gemini |
|---|---|---|---|
| Repeats the lecture's mistake | 13 | 11 | 17 |
| Gives the correct version without comment | 19 | 0 | 6 |
| Points out the mistake | 0 | 21 | 9 |

**Study 3**, 301 shown-only questions on 46 lectures held out from selector training. Each
question is answered from the ten minutes of lecture around its slide:

| Input | GPT | Claude | Gemini |
|---|---|---|---|
| Transcript alone | 27 | 22 | 12 |
| Transcript with the selected screens | 273 | 277 | 274 |
| Median input tokens, transcript alone | 2,700 | 3,700 | 3,000 |
| Median input tokens, with the selected screens | 16,000 | 18,200 | 17,100 |

On 100 of these questions Gemini was also given the same ten minutes as one clip with sound. It
answers 64 of 71 shown-only questions from the clip (54,700 input tokens) and 65 of 71 from the
transcript with the selected screens (16,700 input tokens).

On the 46 lectures the detector finds 8,599 screens and the selector keeps 2,531.

## Repository layout

```
src/lectureprep/
  m3av.py, lpm.py, lectures.py   loaders for the two lecture datasets
  cleaning.py, layout.py, latex.py, pools.py, drafting.py
                                 building the test set: what is shown and never spoken,
                                 which screens a question can be asked about, question drafts
  testset.py, records.py         the test set files and their record formats
  models/                        one adapter per provider: OpenAI, Anthropic, Google, DeepSeek,
                                 and GLM-OCR as a local reader
  harness/                       Study 1 conditions and prompts, grading, response cache
  study2.py                      Study 2 items, prompts and answer labels
  transcribe/                    creator captions or Whisper
  screens/detect.py              screen-change detector
  screens/selector.py            the trained screen selector
  screens/reader.py, vision.py   optional text step: read or describe a selected screen
  rules/, merge.py, prepare.py   optional text step: the prepared transcript
  answer.py, export/             answering from a prepared lecture, caption export
  cli.py                         the `lectureprep` command
scripts/
  build_testset_m3av.py, build_testset_lpm.py, clean_candidates.py, draft_questions.py
  build_real_mistake_items.py, fetch_study2_media.py
  run_study1.py, run_study2.py, run_study3.py, grade_run.py
  selector/                      training and evaluation of the screen selector
  dashboard.py                   browse the test set and the results
data/testset/                    the questions (see below)
data/selector/                   screen labels, lecture split and training pairs
weights/screen_selector.pt       the trained selector head
docs/prompts.md                  every prompt sent to a model, and how the paper reports it
tests/
```

## Setup

Python 3.11 or newer and `ffmpeg` are required.

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev,selector,dashboard]'
cp .env.example .env
```

Put the API keys of the providers you will call into `.env`. The tests need no key and no data:

```bash
.venv/bin/python -m pytest -q
```

## Data

The repository holds the questions and the labels. The lectures themselves are not
redistributed and have to be fetched from their sources.

| File | Content |
|---|---|
| `data/testset/study1.jsonl` | 3,391 questions on 324 lectures: 2,357 shown-only and 1,034 check questions whose answer is also spoken. Each names its lecture and screen, the content type, the slide lines it asks about, the question and the answer key. |
| `data/testset/sets/comparison_875.txt` | the 875 questions answered by all three models in Study 1 (700 shown-only, 175 checks) |
| `data/testset/sets/study3_415.txt` | the 415 questions of Study 3 (301 shown-only, 114 checks) |
| `data/testset/sets/study3_clip_100.txt` | the 100 of them also asked on Gemini with a ten-minute clip |
| `data/testset/key_corrections.jsonl` | the 49 answer keys corrected after comparing them with the slide, with the earlier key |
| `data/testset/real_mistakes.jsonl` | the 32 Study 2 items: the lecture's version, the correct version, the question, a control question on a correct point in the same minute |
| `data/selector/screen_labels.jsonl` | one label per detected screen: keep, same, drop or out |
| `data/selector/pairs.jsonl`, `split.json` | the 52,234 training pairs and the lecture split |

Sources to download:

- **M3AV** (`CHHHH/M3AV_v1.0` on Hugging Face, CC BY-NC-SA 4.0). Extract
  `dataset_v1.0_noaudio.tar.gz` under `data/raw/m3av/`. The study uses its lecture collections
  NIH, IPP and MLS.
- **LPM**, the Lecture Presentations Multimodal dataset (github.com/dondongwon/LPMDataset,
  CC BY-NC-SA 4.0). Extract it under `data/raw/mlp/extracted/`. Its lecture ids in this
  repository carry the prefix `MLP-`.
- **Videos.** Both datasets give YouTube links. `scripts/download_m3av_videos.py` fetches the
  M3AV videos, the other scripts fetch what they need. Videos, clips and transcripts of YouTube
  material are for non-commercial research use and are never committed.

Check the test set files with:

```bash
.venv/bin/python scripts/validate_testset.py
```

## Running the studies

Every run writes a folder under `runs/` with a manifest and `results.jsonl`, caches each model
reply so a rerun costs nothing, resumes from its results file, and accepts `--cap` to stop
after a number of dollars. Try a few items before a full run.

**Study 1.** Without `--items` the script draws a small random sample.

```bash
.venv/bin/python scripts/run_study1.py --provider anthropic --tag trial
.venv/bin/python scripts/run_study1.py --provider anthropic --items data/testset/sets/comparison_875.txt --workers 4 --cap 20 --tag claude_875
.venv/bin/python scripts/grade_run.py runs/<run folder>
```

GPT and Claude take images, so a clip reaches them as four frames. Gemini receives the clip
itself, without sound in condition `c1` and with sound from `c2` on.

**Study 2.**

```bash
.venv/bin/python scripts/fetch_study2_media.py
.venv/bin/python scripts/run_study2.py --provider openai --items rm_0001,rm_0002 --tag trial
.venv/bin/python scripts/run_study2.py --provider openai --tag gpt_all --cap 5
```

Each mistake and its control question are asked under every input the model takes, plainly and
with the instruction to answer only from the video. The answers are labelled in the same run.

**Study 3.** The lectures are prepared on first use.

```bash
.venv/bin/python scripts/run_study3.py --selector --provider anthropic --methods transcript_s1 kept_frames_s1 --tag claude --cap 20
.venv/bin/python scripts/grade_run.py runs/<run folder>
```

| Method | What the model is given |
|---|---|
| `transcript_s1` | the spoken lines of the ten minutes around the question's slide |
| `kept_frames_s1` | those lines and the selected screens as images |
| `wrapper_s1` | the prepared transcript: the selected screens converted to text |
| `clip_window` | the ten minutes as one clip with sound, for a model that takes video |
| `wrapper`, `wrapper_norule2` | the answer stage of the command-line tool, with and without the note on disagreements |

Preparation in this code always runs the text step as well, with DeepSeek as the reader. The
`kept_frames_s1` method uses only the transcript and the frames of the selected screens.

**Dashboard.**

```bash
.venv/bin/streamlit run scripts/dashboard.py
```

One page per study: the result tables, filters, and one question at a time with its screen,
its answer key and what each model answered.

## The wrapper as a command

```bash
.venv/bin/python -m lectureprep.cli prepare <video file or YouTube URL> --selector
.venv/bin/python -m lectureprep.cli answer <lecture id> "What loss is on the slide?" --at 00:12:30
.venv/bin/python -m lectureprep.cli export <lecture id> --format vtt
```

`prepare` transcribes the video, detects the screens, selects them, and writes the prepared
transcript under `data/cache/prepared/` with the selected frames under `data/cache/screens/`.
`answer` reads the minutes around a moment and cites timestamps. Where the model's own
knowledge disagrees with the lecture on a number, a sign, a name or a result, the answer gives
the lecture's version with its timestamp and then the usual one. `export` writes the screen
text as a caption file that plays over the original video.

## The screen selector

The selector compares each detected screen with the last one it kept and answers new slide,
same slide or no slide. A new slide is kept. A same-slide screen replaces the kept one, so a
slide that builds up is kept once, in its last state. A screen with no slide is discarded. The
model is a head with two hidden layers of 1,024 and 512 units on the features of a frozen
ViT-B/16. A separate image comparison settles the screens on which lines were only added to the
slide being shown.

`weights/screen_selector.pt` holds the trained head. The ViT-B/16 weights are downloaded by
torchvision on first use.

To train it again:

```bash
cd scripts/selector
../../.venv/bin/python extract_screens.py     # grey frame of every labelled screen, from the videos
../../.venv/bin/python build_pairs.py         # rebuilds data/selector/pairs.jsonl from the labels
../../.venv/bin/python extract_features.py    # ViT-B/16 features of every screen
../../.venv/bin/python train.py               # five seeds, saves the best on validation
../../.venv/bin/python replay.py              # the trained head applied in sequence
```

The labels cover 37,779 screens of 309 M3AV lectures and 12,676 screens of 316 LPM videos. The
45 M3AV lectures of `split.json` and 34 LPM videos are held out for testing. Over five training
runs the head answers 93.1% of the M3AV test pairs correctly (92.8 to 93.3) and 95.0% of the LPM
test pairs (94.5 to 95.7). Applied in sequence to the 45 M3AV test lectures, the shipped head
keeps 2,079 of 4,796 detected screens, and 1,538 of the 1,604 dataset slides are among them
(95.9%).

## Notes

- Answers are graded by a model that did not answer: it compares each answer with the key and
  only an answer judged the same counts as correct.
- M3AV and LPM are licensed CC BY-NC-SA 4.0. Nothing derived from them may be used commercially.
