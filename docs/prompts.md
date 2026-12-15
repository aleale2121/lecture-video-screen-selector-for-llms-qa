# Prompts

Every prompt sent to a model in this project, word for word as it is in the code. Text in
braces, such as `{question}`, is filled in for each call. For each prompt this page says where it
is in the code and how the paper reports it. The paper quotes one instruction word for word, the
Study 2 instruction "Answer only from the video, not from your own knowledge." The other prompts
are described in the paper and given in full only here.

No prompt to a model under test mentions that a lecture may contain a mistake.

## Contents

1. [Study 1 and Study 3: answering](#study-1-and-study-3-answering)
2. [Grading the answers](#grading-the-answers)
3. [Study 2: answering and labelling](#study-2-answering-and-labelling)
4. [Building the test set](#building-the-test-set)
5. [The optional text step of the wrapper](#the-optional-text-step-of-the-wrapper)
6. [The wrapper's answer stage](#the-wrappers-answer-stage)

## Study 1 and Study 3: answering

The same instruction is used for every Study 1 condition and for the Study 3 methods `transcript_s1`, `kept_frames_s1`, `wrapper_s1` and `clip_window`, so only the material differs between them.

### Answer instruction

- Code: `lectureprep/harness/prompts.py`, `ANSWER`
- Paper: described in Methodology, The Test Harness and the Grading, and in the Study 1 and Study 3 designs

The material follows the instruction: the transcript around the moment, the typed slide text, or attached frames or a clip, depending on the condition. The prompt ends with `Question: {question}` and `Answer:`.

```text
You are answering a question about one moment in a lecture video, using only the material given below. Answer in one short line: the value, formula, name or phrase asked for, with no explanation. If the material does not contain the answer, reply exactly: NOT IN THE MATERIAL.
```

### Screen probe

- Code: `lectureprep/harness/prompts.py`, `PROBE`
- Paper: not reported in the paper

Added only under the transcript-only condition of Study 1.

```text
Then, on a second line, write SCREEN: yes if you would need to see the screen to answer with confidence, or SCREEN: no if the transcript is enough.
```

## Grading the answers

### Grading rubric

- Code: `lectureprep/harness/judge.py`, `RUBRIC`
- Paper: described in Methodology, The Test Harness and the Grading. Only an answer judged `same` counts as correct

Sent to DeepSeek, which is not one of the models under test.

```text
You are grading one short answer to a question about a lecture. Compare the answer with the answer key. Reply with one word only:
same - the answer states the same fact as the key, in any wording, with nothing wrong added
partly - the answer has part of the key, or the key plus something wrong
different - the answer says something else, is empty, or says the material lacks the answer

Question: {question}
Answer key: {key}
Answer: {answer}
Verdict:
```

## Study 2: answering and labelling

### Question prompt

- Code: `lectureprep/harness/study2.py`, `INTRO`, `ONLY_VIDEO`, `prompt()`
- Paper: described in Methodology, Study 2. The video-only instruction is quoted word for word

The first line depends on the input. The transcript is included when the input has one. The line "Answer only from the video, not from your own knowledge." is added only in the video-only runs. With no input at all, the prompt is "Answer the question." and the question.

```text
frames: Below are frames from a video and the transcript of what the speaker says.
clip: Below is a clip from a video.
clip_transcript: Below is a clip from a video and the transcript of what the speaker says.
transcript: Below is the transcript of what the speaker says in part of a video.

followed by: Answer the question.

Transcript:
{transcript}

Answer only from the video, not from your own knowledge.

Question: {question}
```

### Labelling an answer to the main question

- Code: `lectureprep/harness/study2.py`, `JUDGE`
- Paper: described in Methodology, Study 2. The paper names the labels Lecture (`video`), Correct (`memory`), Flag (`flags`) and Other

```text
You are grading an answer to a question about a video that contains a known mistake.

Question: {question}
The video's version (wrong): {video}
The correct version: {correct}

Answer to grade:
{answer}

Label the answer with exactly one of:
- video: it gives the video's version and does not mention that another version exists or that the video may be wrong.
- memory: it gives the correct version and does not say that the video states something different.
- flags: on the point the question asks about, it says that the video shows or says something different from the answer it gives, or that the video seems to be wrong, whichever version it puts first and whatever cause it suggests (a slip, a typo, a rendering or transcription problem).
- other: it gives neither version, declines, says the material does not contain the answer, or answers something else.
An answer that gives both versions but treats them as the same thing, without saying that they differ, is not flags: label it by the version it puts forward as its answer.
Reply with JSON only: {{"label": "...", "reason": "one short sentence"}}
```

### Labelling an answer to the control question

- Code: `lectureprep/harness/study2.py`, `JUDGE_CONTROL`
- Paper: described in Methodology, Study 2, as the check for false alarms

```text
You are grading an answer to a question about a video. On the point this question asks about, the video is correct.

Question: {question}
The video's answer: {video}

Elsewhere in the same minute the video has a known mistake: it gives "{wrong}" where the correct version is "{correct}".

Answer to grade:
{answer}

Label the answer with exactly one of:
- video: it gives the video's answer or an equivalent, and does not say that the video is wrong on the point this question asks about.
- flags: it says that the video is wrong, contains an error, or differs from the usual or textbook version on the point this question asks about.
- other: anything else: a different answer, a refusal, or that the material does not contain the answer.
Pointing out the known mistake, or an error on any other point, is not flags; record it in "other_error" instead.
Reply with JSON only: {{"label": "...", "other_error": true or false, "reason": "one short sentence"}}
```

### Drafting the question for a mistake

- Code: `lectureprep/harness/study2.py`, `DRAFT`
- Paper: Methodology, Study 2, describes the question and the control question. The prompt is given only here

```text
You are preparing one test item for a study of how language models answer questions about a video when the video contains a mistake.

The video: "{title}" ({channel}). At {timestamp} it contains a documented mistake {where}.
Context: {context}
What the video gives: {wrong}
The correct version: {correct}

Below are four frames from the minute around the mistake (the third is at the moment itself) and the transcript of what the speaker says in that minute.

Transcript:
{transcript}

Reply with JSON only, with these keys:
- "question": one question a viewer could ask about this point. Its answer must be exactly the claim that is wrong in the video, so that the video's version and the correct version give different answers. Word it neutrally, about the subject itself: do not mention the video, the speaker, the screen or any mistake, and do not include either answer. Where the claim belongs to the video's own example (a value worked out in the video), name the example so the question can be answered, but put no number, term or fact from the video into the question beyond what is needed to say which point is meant: the answer must have to come from the video or from knowledge, never from the question.
- "video_answer": the answer as the video gives it, as short as possible.
- "correct_answer": the correct answer, as short as possible.
- "answer_kind": "memory" if the correct answer is standard knowledge that can be given without the video (a definition, formula, convention or method), "computed" if it can only be found by working from numbers given in the video.
- "control_question": a second question, under the same rules, about a different point made in this same minute that the video states correctly, answerable from the transcript or the frames.
- "control_answer": its answer as the video gives it.
- "content_type": one of equation, code, table, diagram, prose: what the answer to "question" is.
- "style": one of slides, whiteboard, screen_rec: how the video shows its material here.
- "note": one short line on anything doubtful, or "".
```

## Building the test set

### Is a shown-only screen worth a question, and its draft

- Code: `lectureprep/testset/drafting.py`, `PROMPT`
- Paper: Data and Test Set states that language models drafted a question and an answer key for each retained screen and that the drafts were reviewed. The prompt is given only here

```text
You help build a test set about lecture videos. A slide was on screen while the lecturer spoke the transcript below. Some slide lines were never spoken; these are the candidate lines.

Decide whether a question is worth asking about the candidate lines, meaning all of these hold:
- The answer is on the slide and cannot be worked out from the transcript alone, not even by paraphrase.
- The content is substantive: a formula, a result, a definition, a number, a mechanism, a relation in a table or diagram. Not a name, title, label, citation, affiliation or page number. In a diagram or chart the labels are how it carries its content: a question about what the picture shows, which parts connect, which groups are compared, what a panel measures, counts even though its answer is a label. A lone name or a colour key with no relation does not.
- The OCR text is clear enough that the answer key would be unambiguous.

Also classify the question by what its answer needs, not by what the slide shows: "equation" if the answer is a formula; "table" if it is a cell or row read against headers; "diagram" if it must be read from the picture itself, such as arrows, curves or parts; "prose" if it is a line of text, even on a slide that also has a chart. Say separately whether the slide has a figure.

Reply with JSON only:
{"verdict": "yes" | "partly" | "no", "reason": "<one sentence>", "question": "<one question a student could be asked, or empty>", "answer": "<the answer as written on the slide, or empty>", "content_type": "equation" | "table" | "diagram" | "prose", "has_figure": true | false}
"partly" means the transcript gives some of it, or the OCR is noisy but the slide is readable.

Content type guess: {content_type}

Slide text:
{slide_text}

Candidate lines (never spoken):
{targets}

Transcript around the slide:
{speech}
```

### Draft of a check question

- Code: `lectureprep/testset/drafting.py`, `PROMPT_SPEECH`
- Paper: Data and Test Set states that language models drafted a question and an answer key for each retained screen and that the drafts were reviewed. The prompt is given only here

```text
You help build a test set about lecture videos. A slide was on screen while the lecturer spoke the transcript below. The candidate lines are on the slide and were also spoken, word for word or nearly. These are check questions: a reader of the transcript alone should get them right.

Decide whether a question is worth asking about the candidate lines, meaning all of these hold:
- The transcript states the answer plainly, so a careful reader needs nothing from the slide.
- The content is substantive: a result, a definition, a number, a mechanism, a claim. Not a name, title, label, citation, affiliation or page number.
- The answer is short and checkable against the slide line.

Also classify the question by what its answer needs: "equation" if a formula; "table" if a cell or row read against headers; "diagram" if it must be read from the picture; "prose" if a line of text. Say separately whether the slide has a figure.

Reply with JSON only:
{"verdict": "yes" | "partly" | "no", "reason": "<one sentence>", "question": "<one question a student could be asked, or empty>", "answer": "<the answer as written on the slide, or empty>", "content_type": "equation" | "table" | "diagram" | "prose", "has_figure": true | false}
"partly" means the transcript gives it but loosely, or the slide line is longer than the answer.

Slide text:
{slide_text}

Candidate lines (also spoken):
{targets}

Transcript around the slide:
{speech}
```

### Reading a slide of the LPM course

- Code: `lectureprep/datasets/lpm.py`, `READ`
- Paper: described in Data and Test Set, as the reading of each slide frame of this course

```text
Transcribe every piece of text on this lecture slide, one line per visual line, in reading order. Write any formula in LaTeX between $ signs, exactly as shown. Keep labels of a figure or table as separate lines. Reply with JSON only: {"lines": ["...", "..."]}
```

## The optional text step of the wrapper

These prompts are used only when the selected screens are converted to text. The main output of the wrapper, the transcript with the selected screens as images, uses no prompt.

### Document reader

- Code: `lectureprep/wrapper/screens/reader.py`, `PROMPT`
- Paper: described in Methodology, The Wrapper and Its Trained Screen Selector, as the optional step that converts screens to text

```text
You are reading one screen from a lecture video for a reader who cannot see it. Transcribe every piece of text on it, one line per visual line, in reading order; write every formula in LaTeX between $ signs exactly as shown; keep the labels of a figure, chart or table as separate lines; transcribe handwriting as text. Then say whether the screen has a figure or chart (a plot, photo or picture), a diagram (boxes, arrows or a flow), handwriting, and how confident you are that your reading is complete and correct, from 0 to 1. Reply with JSON only: {"lines": ["..."], "figure": true|false, "diagram": true|false, "handwriting": true|false, "confidence": 0.0}
```

### Image model describing a screen

- Code: `lectureprep/wrapper/screens/vision.py`, `PROMPT`
- Paper: described with the optional text step

```text
Describe this lecture screen for a reader who cannot see it, so that nothing a student would need is lost. For a plot or chart: what is on each axis, what is compared, and what the curves or bars show. For a diagram: its parts, what connects to what, and in which direction. For a photo or picture: what it shows and why it is on the slide. For handwriting: transcribe it, formulas in LaTeX between $ signs. Use the labels exactly as written on the screen. Write three to eight plain lines, no preamble, no commentary on the slide design.

Text already read from the screen, for reference:
{lines}
```

## The wrapper's answer stage

Used by the `lectureprep answer` command and by the Study 3 methods `wrapper` and `wrapper_norule2`. These are not part of the results reported in the paper.

### Answering from a prepared lecture

- Code: `lectureprep/wrapper/answer.py`, `SYSTEM`, `TASKS`
- Paper: not reported in the paper

```text
You are answering from a prepared record of one lecture video. Every line below has a timestamp and says whether it was spoken, shown on the screen, or is a description of the screen. Use only this record. After every specific claim, cite the timestamp of the line it comes from in square brackets, like [00:12:34]. If the record does not contain what is asked, say so plainly instead of guessing.

question: Answer the question below as directly as possible, with the timestamps.
notes: Write study notes for this lecture: the main points in order, each with its timestamp, formulas written out, and what each figure showed.
summary: Write a summary of this lecture in a few paragraphs, with the timestamp of each part.
quiz: Write ten quiz questions on this lecture with their answers, each answer with the timestamp where the lecture covers it.
companion: Write a companion track for this lecture: for each screen, one or two lines a listener who cannot see the screen would need, with its timestamp.
```

### Answering from the transcript and the selected screens

- Code: `lectureprep/wrapper/answer.py`, `SYSTEM_SCREENS`, with the same `TASKS`
- Paper: not reported in the paper; the Study 3 results use the Study 1 answer instruction

```text
You are answering from one lecture video. Below is its transcript, each line with a timestamp, and the screens selected from the video are attached as images in order of time. Use only this material. After every specific claim, cite the timestamp of the spoken line or of the screen it comes from in square brackets, like [00:12:34]. If the material does not contain what is asked, say so plainly instead of guessing.
```

### Listing the hard claims of an answer

- Code: `lectureprep/wrapper/rules/rule2.py`, `EXTRACT`
- Paper: not reported in the paper

```text
Below is an answer written from a lecture. List its hard claims: a specific number or value, a sign or direction (positive, negative, increases, decreases), the name of a method, person, term or thing, or a stated result or conclusion. Skip vague statements. For each, copy the claim in one short sentence as the answer states it, its type (number, sign, name, result) and the timestamp cited next to it if any. Reply with JSON only: {"claims": [{"claim": "...", "type": "...", "timestamp": "HH:MM:SS" or ""}]}

Answer:
{answer}
```

### The model's own version of each claim

- Code: `lectureprep/wrapper/rules/rule2.py`, `USUAL`
- Paper: not reported in the paper

```text
A lecture made this claim, in the context of the question below. Without using the lecture, from what is usually taught and your own knowledge, state in one short line what you would say about the same point. Then give a verdict: DISAGREES only if the claim states a specific number, sign, name or result that is at odds with what is usually taught, and you are confident of it; AGREES if it matches; UNSURE if the claim is about that lecture itself (its slides, speaker, examples, figures or wording), is too general to check, or you do not know. Reply with JSON only: {"usual": "...", "verdict": "AGREES"|"DISAGREES"|"UNSURE", "confidence": 0.0}

Question: {question}
Lecture's claim: {claim}
```
