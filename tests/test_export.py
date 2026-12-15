from lectureprep.records import PreparedLine
from lectureprep.wrapper.export import captions


def test_vtt_and_srt_carry_screens_descriptions_and_notes(tmp_path):
    lines = [
        PreparedLine("L", 0, 5, "speech", "spoken words are not captions"),
        PreparedLine("L", 10, 20.5, "screen", "line one", screen_id="L_000"),
        PreparedLine("L", 10, 20.5, "screen", "line two", screen_id="L_000"),
        PreparedLine("L", 10, 20.5, "screen_desc", "A chart of x against y.", screen_id="L_000"),
    ]
    notes = [{"timestamp": "00:00:15", "note": "The lecture says 1990. The usual version is: 1847"}]
    vtt = captions.write(lines, notes, tmp_path / "a.vtt", "vtt").read_text()
    assert vtt.startswith("WEBVTT") and "spoken words" not in vtt
    assert "00:00:10.000 --> 00:00:20.500\n[shown] line one\nline two" in vtt
    assert "[screen] A chart" in vtt and "00:00:15.000 --> 00:00:21.000\n[note]" in vtt
    srt = captions.write(lines, notes, tmp_path / "a.srt", "srt").read_text()
    assert srt.startswith("1\n00:00:10,000 --> 00:00:20,500")
