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


def test_unbuilt_command_says_so(capsys):
    assert main(["prepare", "lecture.mp4"]) == 2
    assert "not built yet" in capsys.readouterr().err
