from gesturecatcher.smoothing import Debouncer


def feed(d: Debouncer, key: str, values: list[str | None], step: int = 50, t0: int = 0):
    return [d.update(key, v, t0 + i * step) for i, v in enumerate(values)]


def test_gesture_needs_to_be_held():
    d = Debouncer(hold_ms=150)
    out = feed(d, "h", ["Fist"] * 6)  # frames cada 50 ms
    assert out == [None, None, None, "Fist", "Fist", "Fist"]


def test_single_frame_glitch_is_ignored():
    d = Debouncer(hold_ms=150)
    out = feed(d, "h", ["Fist"] * 5 + ["Victory"] + ["Fist"] * 4)
    assert "Victory" not in out
    assert out[-1] == "Fist"


def test_real_change_is_accepted_after_hold():
    d = Debouncer(hold_ms=150)
    out = feed(d, "h", ["Fist"] * 5 + ["Victory"] * 5)
    assert out[-1] == "Victory"


def test_gesture_clears_to_none_after_hold():
    d = Debouncer(hold_ms=150)
    out = feed(d, "h", ["Fist"] * 5 + [None] * 5)
    assert out[4] == "Fist" and out[-1] is None


def test_keys_are_independent():
    d = Debouncer(hold_ms=100)
    for t in range(0, 300, 50):
        d.update("a", "Fist", t)
        d.update("b", "Open_Palm", t)
    assert d.update("a", "Fist", 300) == "Fist"
    assert d.update("b", "Open_Palm", 300) == "Open_Palm"


def test_state_resets_after_disappearing():
    d = Debouncer(hold_ms=100, forget_ms=500)
    feed(d, "h", ["Fist"] * 5)
    assert d.update("h", "Victory", 5000) is None  # volvió tras 5 s: empieza de cero


def test_zero_hold_disables_smoothing():
    d = Debouncer(hold_ms=0)
    assert feed(d, "h", ["Fist", "Victory", None]) == ["Fist", "Victory", None]


def test_clearing_also_needs_to_be_held():
    d = Debouncer(hold_ms=150)
    out = feed(d, "h", ["Fist"] * 5 + [None] * 5)
    # None empieza en t=250; hasta t=400 sigue "Fist", desde ahí es None
    assert out[5:] == ["Fist", "Fist", "Fist", None, None]
