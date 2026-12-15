from pathlib import Path

from lectureprep import config
from lectureprep.datasets import lpm, m3av
from lectureprep.datasets.m3av import Lecture

SOURCE_NAMES = {**m3av.SOURCES, lpm.SOURCE: lpm.NAME}


def load(lecture_id: str) -> Lecture:
    return lpm.load(lecture_id) if lpm.is_lpm(lecture_id) else m3av.load(lecture_id)


def lecture_ids() -> list[str]:
    return m3av.lecture_ids() + lpm.lecture_ids()


def video_dir(lecture_id: str) -> Path:
    return lpm.VIDEOS if lpm.is_lpm(lecture_id) else config.RAW / "youtube" / "m3av"
