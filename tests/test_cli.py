import pytest

from lectureprep.cli import main


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "prepare" in capsys.readouterr().out


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out


def test_missing_video_is_refused(capsys):
    assert main(["prepare", "no-such-lecture.mp4"]) == 2
    assert "no such video" in capsys.readouterr().err


def test_text_step_and_answering_are_optional():
    from lectureprep.cli import build_parser

    args = build_parser().parse_args(["prepare", "lecture.mp4"])
    assert args.selector and not args.to_text and args.ask is None
    args = build_parser().parse_args(
        [
            "prepare",
            "lecture.mp4",
            "--to-text",
            "--reader",
            "glm",
            "--ask",
            "notes",
            "--from",
            "text",
        ]
    )
    assert args.to_text and args.reader == "glm" and args.ask == "notes" and args.use == "text"
    assert build_parser().parse_args(["answer", "L", "notes"]).use is None


def test_prepare_without_text_calls_no_model(tmp_path, monkeypatch):
    from lectureprep import config
    from lectureprep.wrapper import prepare
    from lectureprep.wrapper.screens.detect import Shot
    from lectureprep.wrapper.transcribe import Segment

    for name in ("PREPARED", "SCREENS", "TRANSCRIPTS"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
        (tmp_path / name.lower()).mkdir()
    shots = [Shot(0, 0.0, 30.0, tmp_path / "000.jpg"), Shot(1, 30.0, 60.0, tmp_path / "001.jpg")]
    monkeypatch.setattr(prepare, "transcribe", lambda *a: ([Segment(0.0, 4.0, "hello")], "whisper"))
    monkeypatch.setattr(prepare.detect, "detect", lambda *a: shots)

    def no_model(provider):
        raise AssertionError("a model was loaded without the text step")

    monkeypatch.setattr(prepare, "adapter", no_model)
    video = tmp_path / "lecture.mp4"
    video.touch()
    lines, summary = prepare.prepare(str(video), to_text=False, log=lambda _: 0)
    assert [x.kind for x in lines] == ["speech"]
    assert summary["text_step"] is False and [s["index"] for s in summary["screens"]] == [0, 1]
    # Asking for the text afterwards prepares the video again instead of reusing this result.
    try:
        prepare.prepare(str(video), to_text=True, log=lambda _: 0)
    except AssertionError as error:
        assert "model was loaded" in str(error)
    else:
        raise AssertionError("the stored result was reused for the text step")
