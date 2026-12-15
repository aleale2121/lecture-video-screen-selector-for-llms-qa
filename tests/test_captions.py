from lectureprep.wrapper.transcribe.captions import parse_vtt

VTT = """WEBVTT
Kind: captions
Language: en

00:00:01.000 --> 00:00:03.000 align:start position:0%
so this is our update rule

00:00:03.000 --> 00:00:05.000
so this is our update rule
and the <c>step</c> size

00:00:05.000 --> 00:00:07.000
and the step size
controls how far we move

00:00:07.000 --> 00:00:08.000
controls how far we move
"""


def test_rolling_lines_are_kept_once():
    segments = parse_vtt(VTT)
    assert " ".join(s.text for s in segments) == (
        "so this is our update rule and the step size controls how far we move"
    )
    assert segments[0].start == 1.0
    assert segments[-1].end == 8.0
