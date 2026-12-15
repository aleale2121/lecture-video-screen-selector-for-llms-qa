import argparse
from concurrent.futures import ThreadPoolExecutor

from lectureprep import config
from lectureprep.harness import cache, study2
from lectureprep.media import clip
from lectureprep.models import deepseek
from lectureprep.records import to_timestamp, validate_mistake
from lectureprep.wrapper.transcribe import read_segments, write_segments
from lectureprep.wrapper.transcribe.whisper import transcribe

parser = argparse.ArgumentParser(
    description="Build Study 2 items from a file of verified lecture mistakes "
    f"({study2.LEADS.relative_to(config.ROOT)}): a 60 s clip at 720p, a "
    "Whisper transcript, four frames, and a question and a control question drafted by DeepSeek, "
    "to be checked by hand."
)
parser.add_argument("--limit", type=int, default=0, help="only the first N mistakes")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--redraft", action="store_true", help="draft again items not yet checked")
args = parser.parse_args()

leads = study2.approved_leads()
if args.limit:
    leads = leads[: args.limit]
existing = {(it["video_ref"], it["timestamp"]): it for it in study2.load()}
numbers = [int(it["item_id"].split("_")[1]) for it in existing.values()]
next_number = max(numbers, default=0) + 1


def fetch(lead: dict) -> None:
    study2.fetch_clip(lead["video_id"], study2.seconds(lead["timestamp"]))


with ThreadPoolExecutor(args.workers) as pool:
    list(pool.map(fetch, leads))

client = deepseek.client()
model = config.MODEL_IDS["deepseek"]
items, spent = [], 0.0
for lead in leads:
    moment = study2.seconds(lead["timestamp"])
    timestamp = to_timestamp(moment)
    key = (lead["video_id"], timestamp)
    old = existing.get(key)
    # An item already checked by hand is never drafted again.
    if old and (old.get("status") != "draft" or (old.get("question") and not args.redraft)):
        items.append(old)
        continue
    item_id = existing[key]["item_id"] if key in existing else f"rm_{next_number:04d}"
    if key not in existing:
        next_number += 1
    video = study2.CLIPS / f"{study2.stem(lead['video_id'], moment)}.mp4"
    if not video.exists():
        print(f"  skip {item_id} {lead['video_id']}: no clip")
        continue
    start = max(0.0, moment - study2.CLIP_HALF)
    length = clip.duration(video)
    segments_path = study2.TRANSCRIPTS / f"{study2.stem(lead['video_id'], moment)}.jsonl"
    if not segments_path.exists():
        write_segments(segments_path, transcribe(video), "whisper")
    speech = "\n".join(s.text for s in read_segments(segments_path))
    pictures = study2.frames(video, moment - start, length, study2.FRAMES / item_id)
    where = "in what is said" if lead["error_location"] == "speech" else "on the screen"
    prompt = study2.DRAFT.format(
        title=lead["title"],
        channel=lead["channel"],
        timestamp=lead["timestamp"],
        where=where,
        context=lead.get("context", ""),
        wrong=lead["wrong"],
        correct=lead["correct"],
        transcript=speech,
    )
    reply, usage, hit = cache.call(deepseek.complete, client, prompt, pictures, model)
    spent += 0 if hit else usage["usd"]
    draft = study2.parse_json(reply)
    item = {
        "item_id": item_id,
        "lecture_id": lead["video_id"],
        "source": "youtube",
        "video_ref": lead["video_id"],
        "timestamp": timestamp,
        "clip_start": start,
        "clip_end": start + length,
        "style": draft.get("style")
        if draft.get("style") in ("slides", "whiteboard", "screen_rec")
        else "slides",
        "speech_window": speech,
        "slide_text": [],
        "shown_only": [],
        "content_type": draft.get("content_type", "prose"),
        "kind": "real_mistake",
        "question": draft.get("question", ""),
        "answer_key": draft.get("correct_answer", ""),
        "grade_mode": "judge",
        "verified": False,
        "notes": draft.get("note", ""),
        "original_claim": draft.get("correct_answer", ""),
        "changed_claim": draft.get("video_answer", ""),
        "change_type": lead.get("change_type", ""),
        "error_location": "speech" if lead["error_location"] == "speech" else "slide",
        "real_mistake": True,
        "popularity": lead.get("popularity", "popular"),
        "altered_asset": "",
        "errata_source": lead.get("source", ""),
        "answer_kind": draft.get("answer_kind", ""),
        "control_question": draft.get("control_question", ""),
        "control_answer": draft.get("control_answer", ""),
        "title": lead["title"],
        "channel": lead["channel"],
        "lead_wrong": lead["wrong"],
        "lead_correct": lead["correct"],
        "transcript_source": "whisper",
        "drafted_by": model,
        "status": "draft",
    }
    problems = validate_mistake(item)
    status = "ok" if not problems else problems
    line = f"  {item_id} {lead['video_id']} {lead['timestamp']:>6} {status}"
    print(f"{line} | {item['question'][:60]}", flush=True)
    items.append(item)

order = {it["item_id"]: it for it in study2.load()}
for it in items:
    # A decision saved in the dashboard while this ran wins over the draft.
    if order.get(it["item_id"], {}).get("status", "draft") == "draft":
        order[it["item_id"]] = it
study2.save(sorted(order.values(), key=lambda it: it["item_id"]))
print(f"{len(items)} items in {study2.ITEMS}; DeepSeek ${spent:.3f}")
