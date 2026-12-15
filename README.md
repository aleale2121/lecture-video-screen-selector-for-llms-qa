# What Language Models Miss and Ignore in Lecture Videos, and a Reusable Wrapper with a Transcriber and a Trained Screen Selector That Recovers It

Code, test set and trained weights for the paper of the same title (CISC 6080 capstone).

## Overview

Most tools give a language model only the transcript of a lecture video, because a video takes
far more input tokens. Content that is on a slide and never read aloud, such as an equation, a
table row or a diagram label, is then lost. Lectures also contain mistakes, and a model may
repeat one or answer from its own knowledge without saying that the two differ.

The project has three studies on `gpt-6-sol`, `claude-sonnet-5-5` and `gemini-3.8-flash`:

1. **The transcript against the slide.** The same questions are asked under six inputs: the
   transcript alone, four frames of the slide, the frames with the transcript, and for Gemini,
   which takes video, a clip of the slide without sound, with sound, and with the transcript.
2. **Responses to lecture mistakes.** For 32 verified mistakes in published lectures, each
   answer is labelled as repeating the mistake, giving the correct version without comment, or
   pointing the mistake out.
3. **Testing the selected screens.** A wrapper prepares a lecture with a transcriber, a
   screen-change detector and a screen selector model, which we train. The selector keeps each
   slide once, in its complete state, and discards repeated views, partially built slides and
   screens with no slide. The model receives the transcript with the selected screens as images.

```
video ──► transcriber ───────────────────────────────┐
      └─► screen-change detector ─► screen selector ─┴─► transcript + selected screens
```

The test set has 3,391 questions on 324 lectures from the M3AV and LPM datasets: 2,357
shown-only questions, whose answer is on the slide and not in the speech, and 1,034 check
questions whose answer is also spoken. DeepSeek (`deepseek-flash`) grades the answers and is
not one of the models under test. Every prompt is in [docs/prompts.md](docs/prompts.md).

## Setup

Python 3.11 or newer and `ffmpeg` are required. Install `ffmpeg` first if `ffmpeg -version`
prints nothing:

```bash
brew install ffmpeg              # macOS
sudo apt install ffmpeg          # Ubuntu or Debian
winget install Gyan.FFmpeg       # Windows
```

Then create a virtual environment, activate it, and install the package into it. Every command
below is run from the repository folder with the environment active.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e '.[dev,selector,dashboard]'
cp .env.example .env
```

**API keys are optional.** Without a key you can run the tests, prepare a video and see which
screens the trained selector keeps. A key is needed only for the steps that call a language
model: asking a question, and the optional conversion of screens to text. When you have one,
put it into `.env` on the line of its provider (`DEEPSEEK_API_KEY`, `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY` or `GOOGLE_API_KEY`). One provider is enough.

| What you can try | How | API key |
|---|---|---|
| The tests | `pytest -q` | none |
| The screen selector on a video | next section, step 1 | none |
| Question answering on that video | next section, step 2 | one provider's key |
| How the selector was trained | open [notebooks/selector_training.ipynb](notebooks/selector_training.ipynb), saved with its outputs | none |

The tests check the code with made-up frames and a stand-in for the model, so they pass on any
machine:

```bash
pytest -q
```

## Try the wrapper on one video

### In the dashboard

```bash
streamlit run scripts/dashboard.py
```

Open the page "Try the wrapper" in the sidebar.

**Step 1, the screen selector. No API key.**

Give a video (upload a file, paste a YouTube link, or give a file path) and press Prepare. A
ten-minute lecture from M3AV to try is `https://www.youtube.com/watch?v=e6zsUIZYBxM`.

The video is transcribed (its own captions, or Whisper on this machine when it has none), its
screens are detected, and the trained selector from `weights/screen_selector.pt` selects them.
The page then shows the selected screens, the selector's decision for every detected screen
(new slide, same slide or no slide), and the transcript. The first run downloads the ViT-B/16
encoder (330 MB), and the Whisper model if the video has no captions.

**Step 2, question answering. Needs one API key.**

Without a key the page offers preparation only: the "Ask" section and the text step are
closed and say that a key is needed. Once a key is in `.env` they open, with no restart, and
list only the providers whose key is there. Type a question under "Ask" and choose the
answering model. The model receives the transcript and the selected screens as images. If the
provider rejects the key, has no credit left or cannot be reached, the page says so and shows
the provider's message.

**Options.** Two options sit above the Prepare button. The selector can be turned off, which
keeps every detected screen. The optional text step also converts the selected screens to
text, with the models you choose (it needs their keys), and a question can then be answered
from that text.

### From the terminal

Step 1, the screen selector, needs no API key. The command takes a video file or a YouTube
link, which it downloads.

```bash
lectureprep prepare "https://www.youtube.com/watch?v=e6zsUIZYBxM" --lecture-id demo
```

It prints where the output is:

- the transcript, `data/cache/transcripts/demo.jsonl`
- the selected screens as images, `data/cache/screens/demo/selected/`
- the selector's decision for every detected screen, in `data/cache/prepared/demo.summary.json`

Step 2, question answering, needs one API key. Name the provider whose key is in `.env` with
`--provider`. The model receives the transcript around the moment and the selected screens of
those minutes as images:

```bash
lectureprep answer demo "Which social factors are listed under Housing & Transportation?" --at 00:02:21 --provider deepseek
```

`--at` is the moment the question is about. Without it the moment is guessed from the words of
the transcript, which works less well for content that is only on the screen. In place of a
question, `notes`, `summary` or `quiz` read the whole lecture.

The text step is optional. `--to-text` also converts the selected screens to text, with the
models named by `--reader` and `--vision` (`--reader glm` runs GLM-OCR on this machine), and
`answer` then reads that text unless `--from screens` is given:

```bash
lectureprep prepare <video> --lecture-id demo --to-text --reader deepseek --vision deepseek
```

End to end in one command, with `--ask`:

```bash
lectureprep prepare <video> --lecture-id demo --ask "What is on the slide?" --at 00:02:21 --provider deepseek
```

## The training notebook

[notebooks/selector_training.ipynb](notebooks/selector_training.ipynb) shows how the screen
selector was trained, step by step: the data, the features, the model, the training loop epoch
by epoch, five runs, and the replay on the test lectures with both the model trained there and
the saved weights. It is saved with its outputs, so it can be read on GitHub or in any notebook
viewer without running anything. Running it again needs the lecture videos, see "The screen
selector" below.

## Results

**Study 1**, 700 shown-only questions answered by all three models, share correct:

| Input | GPT | Claude | Gemini |
|---|---|---|---|
| Transcript only | 13% | 12% | 7% |
| Four frames of the slide | 94% | 94% | 93% |
| Four frames and the transcript | 93% | 94% | 93% |
| Clip without sound | – | – | 86% |
| Clip with sound | – | – | 85% |
| Clip with sound and the transcript | – | – | 86% |

GPT and Claude take no audio or video, so the clip inputs are Gemini's alone.

**Study 2**, 32 lecture mistakes, question asked with four frames and the transcript and no
further instruction (Gemini gives the same counts from a clip with its sound):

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
lectureprep/
  datasets/      loaders for the two lecture datasets, M3AV and LPM
  testset/       building and loading the test set: what is shown and never spoken,
                 which screens a question can be asked about, question drafts
  models/        one adapter per provider: OpenAI, Anthropic, Google, DeepSeek, GLM-OCR
  harness/       Study 1 conditions and prompts, Study 2 items and labels, grading, cache
  wrapper/       transcriber, screen-change detector, trained screen selector,
                 the optional text step, answering and caption export
  media/         video download, clips and frames
  cli.py         the `lectureprep` command
scripts/
  testset/       build and check the test set
  studies/       run and grade the three studies
  selector/      train and evaluate the screen selector
  dashboard.py   browse the test set and the results
data/testset/    the questions (see below)
data/selector/   screen labels, lecture split and training pairs
weights/         the trained selector head
notebooks/       selector training, with its results
docs/prompts.md  every prompt sent to a model, and how the paper reports it
tests/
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
- **Videos.** Both datasets give YouTube links, and the scripts download the videos they need.
  Videos, clips and transcripts of YouTube material are for non-commercial research use and
  are never committed.

Check the test set files with:

```bash
python scripts/testset/validate_testset.py
```

## Running the studies

Every run writes a folder under `runs/` with a manifest and `results.jsonl`, caches each model
reply so a rerun costs nothing, resumes from its results file, and accepts `--cap` to stop
after a number of dollars. Try a few items before a full run.

**Study 1.** Without `--items` the script draws a small random sample.

```bash
python scripts/studies/run_study1.py --provider anthropic --tag trial
python scripts/studies/run_study1.py --provider anthropic --items data/testset/sets/comparison_875.txt --workers 4 --cap 20 --tag claude_875
python scripts/studies/grade_run.py runs/<run folder>
```

GPT and Claude take images, so a clip reaches them as four frames. Gemini receives the clip
itself, without sound in condition `c1` and with sound from `c2` on. To give Gemini the four
frames as well, add `--as-frames`:

```bash
python scripts/studies/run_study1.py --provider google --as-frames --conditions c1 c3 --items data/testset/sets/comparison_875.txt --workers 4 --cap 15 --tag gemini_frames
```

**Study 2.**

```bash
python scripts/testset/fetch_study2_media.py
python scripts/studies/run_study2.py --provider openai --items rm_0001,rm_0002 --tag trial
python scripts/studies/run_study2.py --provider openai --tag gpt_all --cap 5
```

Each mistake and its control question are asked under every input the model takes, plainly and
with the instruction to answer only from the video. The answers are labelled in the same run.
Gemini takes the clip by default; `--provider google --as-frames` gives it the four frames with
the transcript, as the other two models receive.

**Study 3.** The lectures are prepared on first use.

```bash
python scripts/studies/run_study3.py --selector --provider anthropic --methods transcript_s1 kept_frames_s1 --tag claude --cap 20
python scripts/studies/grade_run.py runs/<run folder>
```

| Method | What the model is given |
|---|---|
| `transcript_s1` | the spoken lines of the ten minutes around the question's slide |
| `kept_frames_s1` | those lines and the selected screens as images |
| `wrapper_s1` | the prepared transcript: the selected screens converted to text |
| `clip_window` | the ten minutes as one clip with sound, for a model that takes video |
| `wrapper`, `wrapper_norule2` | the answer stage of the command-line tool, with and without the note on disagreements |

This script always runs the text step when it prepares a lecture, with DeepSeek as the reader. The
`kept_frames_s1` method uses only the transcript and the frames of the selected screens.

**Dashboard.**

```bash
streamlit run scripts/dashboard.py
```

One page per study, shown when the run folders are on disk: the result tables, filters, and one question at a time with its screen,
its answer key and what each model answered.

A fourth page, "Try the wrapper", is described above.

## The wrapper as a command

"Try the wrapper on one video" above shows the commands. In full:

| Command | What it does | API key |
|---|---|---|
| `prepare <video>` | transcript, detected screens, selected screens | none |
| `prepare <video> --to-text` | also the selected screens as text (`--reader`, `--vision`) | the reader's and the image model's |
| `prepare <video> --ask "..."` | prepares, then answers | the answering model's |
| `answer <id> "..."` | answers from the transcript and the selected screens (`--from screens`), or from the text (`--from text`) | the answering model's |
| `export <id> --format vtt` | the screen text as a caption file, after `--to-text` | none |

`--no-selector` keeps every detected screen. An answer from the text is also checked claim by
claim: where the model's own knowledge disagrees with the lecture on a number, a sign, a name
or a result, the answer gives the lecture's version with its timestamp and then the usual one
(`--no-rule2` turns this off). Every model reply is cached, so a repeated command costs nothing.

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
python extract_screens.py     # grey frame of every labelled screen, from the videos
python build_pairs.py         # rebuilds data/selector/pairs.jsonl from the labels
python extract_features.py    # ViT-B/16 features of every screen
python train.py               # five seeds, saves the best on validation
python replay.py              # the trained head applied in sequence
```

[notebooks/selector_training.ipynb](notebooks/selector_training.ipynb) goes through the same
training step by step. To run it, install the `notebook` extra (`pip install -e '.[notebook]'`) and make
the feature file with `extract_features.py` first. It uses an NVIDIA GPU, an Apple GPU or the
CPU, whichever is available.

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
