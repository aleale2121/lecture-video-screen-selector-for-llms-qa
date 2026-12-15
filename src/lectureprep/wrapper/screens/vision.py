from pathlib import Path

from lectureprep.harness import cache

PROMPT = """\
Describe this lecture screen for a reader who cannot see it, so that nothing a student would \
need is lost. For a plot or chart: what is on each axis, what is compared, and what the curves \
or bars show. For a diagram: its parts, what connects to what, and in which direction. For a \
photo or picture: what it shows and why it is on the slide. For handwriting: transcribe it, \
formulas in LaTeX between $ signs. Use the labels exactly as written on the screen. Write \
three to eight plain lines, no preamble, no commentary on the slide design.

Text already read from the screen, for reference:
{lines}
"""


def describe(complete, client, frame: Path, lines: list[str], model: str) -> tuple[str, dict, bool]:
    prompt = PROMPT.replace("{lines}", "\n".join(lines) or "(none)")
    text, usage, hit = cache.call(complete, client, prompt, [frame], model)
    return text.strip(), usage, hit
