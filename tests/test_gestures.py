"""Manos sintéticas apuntando hacia arriba, con cada dedo extendido o doblado."""

import numpy as np
import pytest

from gesturecatcher.gestures import classify, classify_pair, extended_fingers
from gesturecatcher.hand import Hand, L

_MCP_X = {"index": 0.46, "middle": 0.50, "ring": 0.54, "pinky": 0.58}
_FIRST = {"index": L.INDEX_MCP, "middle": L.MIDDLE_MCP, "ring": L.RING_MCP, "pinky": L.PINKY_MCP}


def make_hand(thumb=False, index=False, middle=False, ring=False, pinky=False, **kw) -> Hand:
    pts = np.zeros((21, 3))
    pts[L.WRIST] = (0.5, 0.9, 0)
    pts[L.THUMB_CMC] = (0.42, 0.85, 0)
    pts[L.THUMB_MCP] = (0.38, 0.78, 0)
    pts[L.THUMB_IP], pts[L.THUMB_TIP] = ((0.30, 0.72, 0), (0.22, 0.68, 0)) if thumb else (
        (0.43, 0.70, 0), (0.47, 0.66, 0))  # fmt: skip
    for name, up in (("index", index), ("middle", middle), ("ring", ring), ("pinky", pinky)):
        x, base = _MCP_X[name], int(_FIRST[name])
        ys = (0.62, 0.50, 0.42, 0.35) if up else (0.62, 0.50, 0.55, 0.62)
        for i, y in enumerate(ys):
            pts[base + i] = (x, y, 0)
    return Hand(pts, "Right", **kw)


@pytest.mark.parametrize(
    "fingers,expected",
    [
        ({"thumb": True, "index": True}, "Pistol"),
        ({"index": True, "middle": True, "ring": True}, "Three"),
        ({"index": True, "middle": True, "ring": True, "pinky": True}, "Four"),
    ],
)
def test_own_gestures(fingers, expected):
    assert classify(make_hand(**fingers)) == expected


def test_extended_fingers():
    f = extended_fingers(make_hand(thumb=True, middle=True))
    assert f == {"thumb": True, "index": False, "middle": True, "ring": False, "pinky": False}


def test_falls_back_to_mediapipe():
    hand = make_hand(index=True, middle=True, gesture="Victory", score=0.9)
    assert classify(hand) == "Victory"


def test_no_gesture_gives_none():
    assert classify(make_hand()) is None


def test_low_confidence_gives_none():
    assert classify(make_hand(gesture="Victory", score=0.2)) is None


def _moved(hand: Hand, **tips: tuple[float, float]) -> Hand:
    pts = hand.points.copy()
    for name, (x, y) in tips.items():
        pts[getattr(L, name)] = (x, y, 0)
    return Hand(pts, hand.handedness)


def test_ok_sign():
    ok = _moved(make_hand(thumb=True, index=True, middle=True, ring=True, pinky=True),
                THUMB_TIP=(0.47, 0.40))  # fmt: skip
    assert classify(ok) == "OK"


def test_pinch_with_fingers_curled_is_not_ok():
    assert classify(_moved(make_hand(thumb=True, index=True), THUMB_TIP=(0.47, 0.40))) != "OK"


def test_heart_two_hands():
    a = make_hand(thumb=True, index=True)
    b = _moved(a, THUMB_TIP=tuple(a.points[L.THUMB_TIP, :2] + 0.02),
               INDEX_TIP=tuple(a.points[L.INDEX_TIP, :2] + 0.02))  # fmt: skip
    assert classify_pair(a, b) == "Heart"


def test_no_heart_when_tips_apart():
    a = make_hand(thumb=True, index=True)
    b = _moved(a, THUMB_TIP=(0.9, 0.9), INDEX_TIP=(0.9, 0.2))
    assert classify_pair(a, b) is None
