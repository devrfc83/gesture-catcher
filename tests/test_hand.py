import numpy as np
import pytest

from gesturecatcher.hand import Hand


def test_hand_rejects_wrong_shape():
    with pytest.raises(ValueError):
        Hand(np.zeros((20, 3)), "Left")
