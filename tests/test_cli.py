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
