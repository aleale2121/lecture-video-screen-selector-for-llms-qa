from pathlib import Path

from lectureprep.harness import prompts

# What each Study 1 condition gives the model. A model that cannot take video or audio gets
# frames instead, and `input_mode` records what was really sent.
CONDITIONS = {
    "c0": {"transcript": True, "clip": False, "sound": False, "slide_text": False},
    "c1": {"transcript": False, "clip": True, "sound": False, "slide_text": False},
    "c2": {"transcript": False, "clip": True, "sound": True, "slide_text": False},
    "c3": {"transcript": True, "clip": True, "sound": True, "slide_text": False},
    "c4": {"transcript": True, "clip": True, "sound": True, "slide_text": True},
}


def build(
    condition: str,
    question: str,
    transcript: str,
    slide_text: str,
    frames: list[Path],
    accepts_video: bool = False,
    clips: dict[str, Path] | None = None,
) -> dict:
    spec = CONDITIONS[condition]
    images: list[Path] = []
    if spec["clip"] and accepts_video and clips:
        images = [clips["sound"] if spec["sound"] else clips["silent"]]
    elif spec["clip"] and not accepts_video:
        images = list(frames)
    if spec["clip"]:
        input_mode = "video" if accepts_video else "frames"
    else:
        input_mode = "text"
    prompt = prompts.build(
        question,
        transcript if spec["transcript"] else None,
        slide_text if spec["slide_text"] else None,
        probe=condition == "c0",
    )
    if input_mode == "frames":
        prompt = f"{len(images)} frames from the clip are attached.\n\n{prompt}"
    elif input_mode == "video":
        sound = "with its sound" if spec["sound"] else "without sound"
        prompt = f"A clip of the lecture {sound} is attached.\n\n{prompt}"
    return {
        "prompt": prompt,
        "images": images,
        "input_mode": input_mode,
        "n_frames": len(images) if input_mode == "frames" else 0,
        # Frames carry no sound, so for an image-only model c2 collapses onto c1.
        "sound_sent": spec["sound"] and accepts_video,
    }
