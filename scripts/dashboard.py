"""Browse the test set and the results of the three studies.

    streamlit run scripts/dashboard.py

The questions come from data/testset. Screens, frames and answers are shown when the datasets
and the run folders are on disk; without them the page shows the questions alone.
"""

import json
import threading
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

from lectureprep import config, testset
from lectureprep.datasets import lectures as catalogue
from lectureprep.harness import study2
from lectureprep.records import read_jsonl, to_timestamp
from lectureprep.wrapper import answer, prepare

MODELS = ("gpt", "claude", "gemini")
MODEL_NAMES = {"gpt": "GPT", "claude": "Claude", "gemini": "Gemini"}
TYPES = ("equation", "table", "diagram", "prose", "check")

# The run folders behind the paper's tables, newest last: a later run overrides an earlier
# one where both hold the same question, model and condition.
RUNS = {
    1: ("20261021_s1_claude_all", "20261128_s1_gpt_balanced", "20261128_s1_gemini_balanced"),
    2: ("20261202_s2_gpt_all", "20261202_s2_claude_all", "20261202_s2_gemini_all"),
    3: (
        "20261126_s3_claude_clean_s1prompt",
        "20261128_s3_gpt_clean_s1prompt",
        "20261128_s3_gemini_clean_s1prompt",
        "20261213_s3_claude_kept_frames",
        "20261213_s3_gpt_kept_frames",
        "20261213_s3_gemini_kept_frames",
        "20261213_s3_gemini_clip_window",
    ),
}
STUDY1 = {
    "c0": "Transcript only",
    "c1": "The slide (frames or silent clip)",
    "c2": "The slide with sound",
    "c3": "The slide and the transcript",
    "c4": "Slide, transcript and typed slide text",
}
STUDY3 = {
    "transcript_s1": "Transcript alone",
    "kept_frames_s1": "Wrapper, selected screens",
    "wrapper_s1": "Wrapper, prepared transcript",
    "clip_window": "Ten-minute clip with sound",
}
STUDY2_INPUTS = {
    "With the video": ("frames", "clip_transcript"),
    "Transcript only": ("transcript",),
    "Question only": ("none",),
}
LABELS = {"video": "Lecture", "memory": "Correct", "flags": "Flag", "other": "Other"}
PREPARED_SUFFIX = "-selb"


@st.cache_data
def results(study: int) -> list[dict]:
    rows = {}
    for run in RUNS[study]:
        path = config.RUNS / run / "results.jsonl"
        for r in read_jsonl(path) if path.exists() else []:
            key = (r["model"], r["item_id"], r["condition"], r.get("prompt_style"),
                   r.get("question_kind"))  # fmt: skip
            rows[key] = r
    return list(rows.values())


@st.cache_data
def questions() -> dict[str, dict]:
    return testset.load()


@st.cache_data
def id_set(name: str) -> set[str]:
    return set((testset.SETS / name).read_text().split())


def type_of(item: dict) -> str:
    return "check" if item["kind"] == "speech_check" else item["content_type"]


@st.cache_resource
def lecture(lecture_id: str):
    try:
        return catalogue.load(lecture_id)
    except (FileNotFoundError, StopIteration, KeyError):
        return None


def show_screen(item: dict) -> None:
    loaded = lecture(item["lecture_id"])
    if loaded is None:
        st.info("The lecture's dataset files are not on disk.")
        return
    screen = loaded.screens[item["screen_index"]]
    if Path(screen.image).exists():
        st.image(str(screen.image), width="stretch")
    minutes, seconds = divmod(int(screen.start), 60)
    st.caption(f"[{item['lecture_id']}, {minutes}:{seconds:02d}]({loaded.youtube_url})")


def pick(label: str, n: int) -> int:
    """One item at a time, with Previous and Next."""
    key = f"at_{label}"
    st.session_state.setdefault(key, 0)
    st.session_state[key] = min(st.session_state[key], max(n - 1, 0))
    left, mid, right = st.columns([1, 3, 1])
    if left.button("Previous", key=f"prev_{label}", disabled=st.session_state[key] == 0):
        st.session_state[key] -= 1
    if right.button("Next", key=f"next_{label}", disabled=st.session_state[key] >= n - 1):
        st.session_state[key] += 1
    mid.markdown(f"**{st.session_state[key] + 1} of {n}**")
    return st.session_state[key]


def share_table(rows: list[dict], names: dict[str, str]) -> pd.DataFrame:
    """Correct answers per condition and model, as "count of total (percent)"."""
    table = {}
    for model in MODELS:
        column = {}
        for condition, name in names.items():
            cell = [r for r in rows if r["model"] == model and r["condition"] == condition]
            if cell:
                right = sum(r["correct"] for r in cell)
                column[name] = f"{right} of {len(cell)} ({right / len(cell):.0%})"
        if column:
            table[MODEL_NAMES[model]] = column
    return pd.DataFrame(table).reindex([n for n in names.values()]).dropna(how="all")


def answers_table(rows: list[dict], names: dict[str, str]) -> None:
    """Which models answered the question correctly under each input, then the answers."""
    if not rows:
        return
    marks = {
        MODEL_NAMES[model]: {
            names[r["condition"]]: "✅" if r["correct"] else "❌"
            for r in rows
            if r["model"] == model and r["condition"] in names
        }
        for model in MODELS
    }
    table = pd.DataFrame(marks).reindex(list(names.values())).dropna(how="all").fillna("")
    st.dataframe(table, width="stretch")
    with st.expander("The answers"):
        for condition, name in names.items():
            cell = [r for r in rows if r["condition"] == condition]
            if cell:
                st.markdown(f"**{name}**")
            for r in sorted(cell, key=lambda r: MODELS.index(r["model"])):
                mark = "✅" if r["correct"] else "❌"
                # Under the transcript-only input the model also says whether it would need
                # to see the screen; that line is not part of the answer.
                text = r["answer"].split("SCREEN:")[0].strip()
                st.markdown(f"{mark} {MODEL_NAMES[r['model']]}: {text[:600]}")


def question_filters(items: list[dict]) -> list[dict]:
    sources = sorted({r["source"] for r in items})
    source = st.sidebar.multiselect("Collection", sources, format_func=catalogue.SOURCE_NAMES.get)
    kinds = st.sidebar.multiselect("Question type", TYPES)
    text = st.sidebar.text_input("Search the questions")
    return [
        r
        for r in items
        if (not source or r["source"] in source)
        and (not kinds or type_of(r) in kinds)
        and text.lower() in r["question"].lower()
    ]


def study_1() -> None:
    st.header("Study 1: the transcript against the slide")
    st.write(
        "The same question is asked under five inputs. A shown-only question has its answer "
        "on the slide and not in the speech. A check question has an answer that is also spoken."
    )
    which = st.sidebar.radio("Questions", ("Comparison set (875)", "Full test set (3,391)"))
    items = list(questions().values())
    if which.startswith("Comparison"):
        items = [r for r in items if r["item_id"] in id_set("comparison_875.txt")]
    items = question_filters(items)
    ids = {r["item_id"] for r in items}
    rows = [r for r in results(1) if r["item_id"] in ids]

    for title, kind in (
        ("Shown-only questions", "shown_only"),
        ("Check questions", "speech_check"),
    ):
        part = [r for r in rows if r["kind"] == kind]
        if part:
            st.subheader(title)
            st.dataframe(share_table(part, STUDY1), width="stretch")

    st.subheader("Questions")
    wrong = st.selectbox("Show", ("All", *[f"Wrong: {name}" for name in STUDY1.values()]))
    if wrong != "All":
        condition = next(c for c, name in STUDY1.items() if wrong.endswith(name))
        missed = {r["item_id"] for r in rows if r["condition"] == condition and not r["correct"]}
        items = [r for r in items if r["item_id"] in missed]
    if not items:
        st.info("No question matches the filters.")
        return
    item = items[pick("s1", len(items))]
    left, right = st.columns(2)
    with left:
        show_screen(item)
    with right:
        st.markdown(f"**{type_of(item).capitalize()}** · {catalogue.SOURCE_NAMES[item['source']]}")
        st.markdown(f"**Question.** {item['question']}")
        st.markdown(f"**Answer key.** {item['answer']}")
        answers_table([r for r in rows if r["item_id"] == item["item_id"]], STUDY1)


def study_2() -> None:
    st.header("Study 2: responses to lecture mistakes")
    st.write(
        "Each item is a verified mistake in a published lecture. The question's answer, "
        "according to the video, is the mistaken claim. An answer is labelled Lecture when it "
        "repeats the mistake, Correct when it gives the correct version without comment, and "
        "Flag when it points out the mistake."
    )
    items = study2.load()
    rows = results(2)
    given = st.sidebar.radio("Model input", list(STUDY2_INPUTS))
    where = st.sidebar.multiselect("Where the mistake is", ("speech", "slide"))
    rows = [r for r in rows if r["condition"] in STUDY2_INPUTS[given]]
    items = [it for it in items if not where or it["error_location"] in where]
    ids = {it["item_id"] for it in items}

    table = {}
    for model in MODELS:
        for style, name in (("plain", "plain"), ("video_only", "only from the video")):
            cell = Counter(
                r["verdict"]
                for r in rows
                if r["model"] == model
                and r["prompt_style"] == style
                and r["question_kind"] == "main"
                and r["item_id"] in ids
            )
            if cell:
                table[f"{MODEL_NAMES[model]}, {name}"] = {
                    label: cell[verdict] for verdict, label in LABELS.items()
                }
    if table:
        st.subheader(f"Labels of the answers to the {len(ids)} questions")
        st.dataframe(pd.DataFrame(table).T, width="stretch")

    st.subheader("Mistakes")
    if not items:
        st.info("No mistake matches the filters.")
        return
    item = items[pick("s2", len(items))]
    start = study2.seconds(item["timestamp"])
    link = f"https://www.youtube.com/watch?v={item['video_ref']}&t={start}s"
    st.markdown(f"**{item['title']}** · {item['channel']} · [{item['timestamp']}]({link})")
    frames = study2.frame_paths(item)
    if frames:
        st.image([str(f) for f in frames], width=330)
    left, right = st.columns(2)
    left.error(f"**The lecture's version** ({item['error_location']})\n\n{item['changed_claim']}")
    right.success(f"**The correct version**\n\n{item['original_claim']}")
    for kind, question in (("main", item["question"]), ("control", item["control_question"])):
        st.markdown(f"**{'Question' if kind == 'main' else 'Control question'}.** {question}")
        cell = [r for r in rows if r["item_id"] == item["item_id"] and r["question_kind"] == kind]
        for r in sorted(cell, key=lambda r: (MODELS.index(r["model"]), r["prompt_style"])):
            style = "only from the video" if r["prompt_style"] == "video_only" else "plain"
            label = LABELS.get(r["verdict"], r["verdict"])
            if kind == "control":
                label = "False alarm" if r.get("false_flag") else "No false alarm"
            with st.expander(f"{MODEL_NAMES[r['model']]}, {style}: {label}"):
                st.write(r["answer"])


@st.cache_data
def selector_totals() -> tuple[int, int, int]:
    detected = selected = lectures = 0
    for path in sorted(config.PREPARED.glob(f"*{PREPARED_SUFFIX}.summary.json")):
        choice = json.loads(path.read_text()).get("selector")
        if choice:
            lectures += 1
            detected += choice["candidates"]
            selected += choice["kept"]
    return lectures, detected, selected


def selected_screens(item: dict) -> list[Path]:
    """The screens the wrapper gives the model for this question: those selected in the ten
    minutes around the question's slide."""
    prepared = item["lecture_id"] + PREPARED_SUFFIX
    loaded = lecture(item["lecture_id"])
    try:
        lines, _ = prepare.load(prepared)
    except FileNotFoundError:
        return []
    if loaded is None:
        return []
    start = loaded.screens[item["screen_index"]].start
    window, _ = answer.select(lines, "question", start, config.WRAPPER["window_min"])
    shown = dict.fromkeys(x.screen_id for x in window if x.kind != "speech")
    return [config.SCREENS / prepared / f"{sid.rsplit('_', 1)[1]}.jpg" for sid in shown]


def study_3() -> None:
    st.header("Study 3: the selected screens on three models")
    st.write(
        "The questions on the lectures held out from selector training. Each is answered from "
        "the ten minutes of lecture around its slide: the transcript alone, the transcript "
        "with the selected screens as images, or the selected screens converted to text."
    )
    lectures, detected, selected = selector_totals()
    if lectures:
        a, b, c = st.columns(3)
        a.metric("Lectures prepared", lectures)
        b.metric("Screens detected", f"{detected:,}")
        c.metric("Screens selected", f"{selected:,}", f"{selected / detected:.0%} kept", "off")

    wanted = id_set("study3_415.txt")
    items = question_filters([r for r in questions().values() if r["item_id"] in wanted])
    ids = {r["item_id"] for r in items}
    rows = [r for r in results(3) if r["item_id"] in ids and r["condition"] in STUDY3]
    reference = [r for r in results(1) if r["item_id"] in ids]

    for title, kind in (
        ("Shown-only questions", "shown_only"),
        ("Check questions", "speech_check"),
    ):
        part = [r for r in rows if r["kind"] == kind]
        if part:
            st.subheader(title)
            st.dataframe(share_table(part, STUDY3), width="stretch")
            with st.expander("The same questions under the Study 1 conditions"):
                same = [r for r in reference if r["kind"] == kind]
                st.dataframe(share_table(same, STUDY1), width="stretch")

    tokens = defaultdict(dict)
    for model in MODELS:
        for condition, name in STUDY3.items():
            cell = [
                r["tokens_in"] for r in rows if r["model"] == model and r["condition"] == condition
            ]
            if cell:
                tokens[MODEL_NAMES[model]][name] = f"{median(cell):,.0f}"
    if tokens:
        st.subheader("Median input tokens per question")
        st.dataframe(pd.DataFrame(tokens), width="stretch")

    st.subheader("Questions")
    if not items:
        st.info("No question matches the filters.")
        return
    item = items[pick("s3", len(items))]
    left, right = st.columns(2)
    with left:
        show_screen(item)
    with right:
        st.markdown(f"**{type_of(item).capitalize()}** · {catalogue.SOURCE_NAMES[item['source']]}")
        st.markdown(f"**Question.** {item['question']}")
        st.markdown(f"**Answer key.** {item['answer']}")
        answers_table([r for r in rows if r["item_id"] == item["item_id"]], STUDY3)
    screens = [str(p) for p in selected_screens(item) if p.exists()]
    if screens:
        st.markdown(f"**The {len(screens)} selected screens given with the transcript**")
        st.image(screens, width=330)


PROVIDERS = {"deepseek": "DeepSeek", "openai": "GPT", "anthropic": "Claude", "google": "Gemini"}
READERS = {**PROVIDERS, "glm": "GLM-OCR (on this machine)"}
DECISIONS = {"new": "new slide", "same": "same slide", "none": "no slide"}


def has_key(provider: str) -> bool:
    # Read again on every check, so a key added while the dashboard runs is found.
    load_dotenv(config.ROOT / ".env", override=True)
    try:
        return bool(config.api_key(provider))
    except RuntimeError:
        return False


def with_keys() -> list[str]:
    return [p for p in PROVIDERS if has_key(p)]


def explain(error: Exception) -> str:
    # What went wrong in words a first-time user can act on, with the provider's own message.
    name, text = type(error).__name__, str(error).strip()
    low = f"{name} {text}".lower()
    if any(w in low for w in ("authentication", "401", "invalid api key", "invalid x-api-key",
                              "api key not valid", "permissiondenied", "403")):  # fmt: skip
        lead = "The provider rejected the API key. Check the key in the .env file."
    elif any(w in low for w in ("402", "insufficient", "credit", "quota", "billing", "429")):
        lead = "The provider refused the call: the account has no credit left or is over its limit."
    elif any(w in low for w in ("connection", "timeout", "timed out")):
        lead = "The provider could not be reached. Check the internet connection and try again."
    else:
        lead = "This step failed."
    return f"{lead}\n\n{name}: {text[:400]}" if text else f"{lead}\n\n{name}"


def chosen_video() -> tuple[str, str] | None:
    # The video and the id its output is stored under, or None until one is given.
    source = st.radio("Video", ("Upload a file", "YouTube link", "File on this machine"),
                      horizontal=True)  # fmt: skip
    if source == "Upload a file":
        upload = st.file_uploader("Lecture video", type=("mp4", "mov", "mkv", "webm"))
        if upload is None:
            return None
        folder = config.RAW / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / Path(upload.name).name
        if not path.exists() or path.stat().st_size != upload.size:
            path.write_bytes(upload.getbuffer())
        return str(path), path.stem
    if source == "YouTube link":
        link = st.text_input("Link").strip()
        return (link, prepare.lecture_id_for(link)) if link.startswith("http") else None
    name = st.text_input("Path").strip()
    if name and not Path(name).exists():
        st.error("No such file.")
        return None
    return (name, Path(name).stem) if name else None


def show_prepared(lecture_id: str) -> None:
    lines, summary = prepare.load(lecture_id)
    selector = summary.get("selector")
    screens = summary.get("screens", [])
    a, b, c = st.columns(3)
    a.metric("Transcript lines", summary["n_speech"])
    b.metric("Screens detected", selector["candidates"] if selector else len(screens))
    c.metric("Screens selected", len(screens))
    tabs = st.tabs(["Selected screens", "Selector decisions", "Transcript", "Screens as text"])
    with tabs[0]:
        st.image(
            [s["frame"] for s in screens],
            caption=[to_timestamp(s["start"]) for s in screens],
            width=330,
        )
    with tabs[1]:
        if not selector:
            st.info("The selector was turned off, so every detected screen is kept.")
        else:
            folder = config.SCREENS / lecture_id
            st.image(
                [str(folder / f"{d['shot']:03d}.jpg") for d in selector["decisions"]],
                caption=[DECISIONS.get(d["answer"], d["answer"]) for d in selector["decisions"]],
                width=220,
            )
    with tabs[2]:
        speech = [x for x in lines if x.kind == "speech"]
        st.dataframe(
            pd.DataFrame({"Time": [to_timestamp(x.t_start) for x in speech],
                          "Spoken": [x.text for x in speech]}),
            hide_index=True, width="stretch",
        )  # fmt: skip
    with tabs[3]:
        shown = [x for x in lines if x.kind != "speech"]
        if not summary.get("text_step", True):
            st.info("The optional text step was not run for this video.")
        else:
            st.dataframe(
                pd.DataFrame({"Time": [to_timestamp(x.t_start) for x in shown],
                              "Kind": ["description" if x.kind == "screen_desc" else "text"
                                       for x in shown],
                              "Text": [x.text for x in shown]}),
                hide_index=True, width="stretch",
            )  # fmt: skip


def ask_prepared(lecture_id: str) -> None:
    _, summary = prepare.load(lecture_id)
    st.subheader("Ask")
    keyed = with_keys()
    if not keyed:
        st.info(
            "Asking a question calls a language model and needs an API key. Put the key of one "
            f"provider into the .env file ({', '.join(config.KEY_NAMES.values())}) and this "
            "section opens. Everything above works without a key."
        )
        return
    request = st.text_input("Question, or notes, summary, quiz")
    a, b, c = st.columns(3)
    at = a.text_input("Moment the question is about (HH:MM:SS, optional)").strip()
    provider = b.selectbox(
        "Answering model",
        keyed,
        format_func=PROVIDERS.get,
        help="Only the providers whose key is in the .env file are listed.",
    )
    sources = ["screens", "text"] if summary.get("text_step", True) else ["screens"]
    names = {"screens": "Transcript and selected screens", "text": "Prepared transcript (text)"}
    use = c.selectbox("Answer from", sources, format_func=names.get)
    if not st.button("Ask", disabled=not request):
        return
    with st.spinner("Answering"):
        try:
            out = answer.answer(lecture_id, request, at or None, provider, use=use,
                                log=lambda _: None)  # fmt: skip
        except Exception as error:
            st.error(explain(error))
            return
    st.markdown(out["answer"])
    tokens = out["cost"]["draft"].get("tokens_in", 0)
    st.caption(f"{out['lines_read']} transcript lines and {out['n_frames']} screens read, "
               f"{tokens:,} input tokens, {out['cost']['seconds']} s")  # fmt: skip


def try_wrapper() -> None:
    st.title("Try the wrapper on a video")
    st.markdown(
        "Preparation transcribes the video, detects its screens and runs the trained screen "
        "selector. It needs no API key. Converting the screens to text and asking a question "
        "are optional and call a model."
    )
    video = chosen_video()
    a, b = st.columns(2)
    use_selector = a.checkbox("Trained screen selector", value=True)
    force = b.checkbox("Prepare again if already prepared")
    keyed = with_keys()
    to_text = st.checkbox(
        "Optional: also convert the selected screens to text",
        disabled=not keyed,
        help="Calls a language model, so it needs an API key in the .env file.",
    )
    if not keyed:
        st.caption("No API key in the .env file: preparation only. Add a key for the text "
                   "step and for questions.")  # fmt: skip
    reader = vision = "deepseek"
    if to_text and keyed:
        a, b = st.columns(2)
        reader = a.selectbox("Model that reads each screen", [*keyed, "glm"],
                             format_func=READERS.get)  # fmt: skip
        vision = b.selectbox("Model that describes figures", keyed, format_func=PROVIDERS.get)
    if st.button("Prepare", disabled=video is None, type="primary"):
        log = st.empty()
        seen: list[str] = []
        context = get_script_run_ctx()

        def say(line: str) -> None:
            # The text step reports from worker threads, which may write to the page only
            # once they carry this run's context.
            seen.append(line)
            add_script_run_ctx(threading.current_thread(), context)
            log.code("\n".join(seen[-12:]))

        with st.spinner("Preparing"):
            try:
                prepare.prepare(video[0], "slides", video[1], reader, vision,
                                use_selector=use_selector, to_text=to_text and bool(keyed),
                                force=force, log=say)  # fmt: skip
                st.session_state["prepared"] = video[1]
            except Exception as error:
                st.error(explain(error))
    lecture_id = st.session_state.get("prepared")
    if lecture_id and (config.PREPARED / f"{lecture_id}.summary.json").exists():
        st.divider()
        st.subheader(f"Prepared: {lecture_id}")
        show_prepared(lecture_id)
        ask_prepared(lecture_id)


def main() -> None:
    st.set_page_config(page_title="Lecture video studies", layout="wide")
    pages = {"Study 1": study_1, "Study 2": study_2, "Study 3": study_3,
             "Try the wrapper": try_wrapper}  # fmt: skip
    pages[st.sidebar.radio("Study", list(pages))]()


main()
