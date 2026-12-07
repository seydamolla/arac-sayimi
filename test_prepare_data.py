"""Checks for detection label conversion."""

from pathlib import PurePosixPath
from xml.etree import ElementTree

import pytest

from prepare_data import box_label, parallel_label, remap


def test_coco_mapping_and_background() -> None:
    raw = "2 .5 .6 .1 .2\n0 .5 .6 .1 .2\n\n"
    assert remap(raw, {2: 0}) == ["0 .5 .6 .1 .2"]
    assert remap("", {}) == []
    with pytest.raises(ValueError):
        remap("2 -1 .6 .1 .2", {2: 0})


def test_cvat_box_clipping_and_visibility() -> None:
    inside = ElementTree.fromstring('<box xtl="-5" ytl="10" xbr="50" ybr="50"/>')
    assert box_label(inside, 100, 100) == "3 0.2500000 0.3000000 0.5000000 0.4000000"
    assert box_label(ElementTree.fromstring('<box outside="1"/>'), 100, 100) is None
    inside.set("xbr", "-1")
    assert box_label(inside, 100, 100) is None


def test_label_path() -> None:
    assert (
        parallel_label(PurePosixPath("train/images/car.jpg")) == "train/labels/car.txt"
    )
