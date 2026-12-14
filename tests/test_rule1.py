from lectureprep.rules import rule1
from lectureprep.screens.reader import Reading, parse


def test_missing_lines_ignore_names_and_count_formulas():
    lines = ["Carnegie Mellon University", "$E = mc^2$", "The loss decreases with more data"]
    speech = "so as we add data the loss goes down"
    assert rule1.missing_lines(lines, speech) == ["$E = mc^2$"]


def test_reasons_fire_in_order():
    reading = Reading(lines=["$E = mc^2$"], figure=True, confidence=0.9)
    assert rule1.decide(reading, "energy is m c squared, so 2 is the power") == (True, "figure")
    assert rule1.decide(reading, "nothing said") == (True, "missing_from_speech")
    assert rule1.decide(reading, "the power is 2", reasons=("low_conf",)) == (False, "none")
    low = Reading(lines=["a plain line"], confidence=0.3)
    assert rule1.decide(low, "a plain line was said") == (True, "low_conf")


def test_reader_parse_is_forgiving():
    r = parse('```json\n{"lines": [" $a+b$ ", ""], "figure": "yes", "confidence": "0.7"}\n```')
    assert r.lines == ["$a+b$"] and r.figure and r.confidence == 0.7 and r.latex == ["$a+b$"]
    assert parse("not json").confidence == 0.0


def test_reader_quarters_cover_the_frame_and_are_sent_after_it(tmp_path, monkeypatch):
    from PIL import Image

    from lectureprep.harness import cache
    from lectureprep.screens import reader

    frame = tmp_path / "000.jpg"
    Image.new("RGB", (640, 360), "white").save(frame)
    parts = reader.quarters(frame)
    assert [p.name for p in parts] == ["000_0.jpg", "000_1.jpg", "000_2.jpg", "000_3.jpg"]
    assert all(Image.open(p).size == (1280, 720) for p in parts)

    sent = {}

    def complete(client, prompt, pictures, model):
        sent.update(prompt=prompt, pictures=pictures)
        return '{"lines": ["x"], "confidence": 1}', {}

    monkeypatch.setattr(cache, "RESPONSES", tmp_path / "responses")
    assert reader.read(complete, None, frame, "m", with_quarters=True).lines == ["x"]
    assert sent["pictures"] == [frame, *parts]
    assert sent["prompt"].endswith(reader.QUARTERS)
    reader.read(complete, None, frame, "m")
    assert sent["pictures"] == [frame] and sent["prompt"] == reader.PROMPT


def test_a_reader_that_only_transcribes_gives_lines_and_no_confidence(tmp_path, monkeypatch):
    from lectureprep.harness import cache
    from lectureprep.screens import reader

    frame = tmp_path / "000.jpg"
    frame.write_bytes(b"x")
    monkeypatch.setattr(cache, "RESPONSES", tmp_path / "responses")

    def complete(client, prompt, pictures, model):
        return "Title\n\n$$E = mc^2$$\n", {}

    got = reader.read(complete, None, frame, "m", as_text=True)
    assert got.lines == ["Title", "$$E = mc^2$$"]
    assert got.confidence == 0.0 and got.latex == ["$$E = mc^2$$"]
    assert rule1.decide(got, "the title was said, E equals m c squared")[0]
