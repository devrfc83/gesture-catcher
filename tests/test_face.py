import numpy as np

from gesturecatcher.face import Face, classify_face


def face(**shapes: float) -> Face:
    return Face(np.zeros((478, 3)), shapes)


def test_neutral():
    assert classify_face(face()) == []


def test_smile_and_open_mouth():
    f = face(mouthSmileLeft=0.8, mouthSmileRight=0.7, jawOpen=0.6)
    assert classify_face(f) == ["Smile", "MouthOpen"]


def test_brows():
    assert classify_face(face(browInnerUp=0.9)) == ["BrowsUp"]


def test_blink_vs_wink():
    assert classify_face(face(eyeBlinkLeft=0.9, eyeBlinkRight=0.9)) == ["Blink"]
    assert classify_face(face(eyeBlinkLeft=0.9, eyeBlinkRight=0.1)) == ["Wink"]
    assert classify_face(face(eyeBlinkLeft=0.1, eyeBlinkRight=0.9)) == ["Wink"]
