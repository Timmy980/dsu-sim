import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from random_streams import activation_draw


def test_activation_draw_is_repeatable():
    assert activation_draw(17, 1, 4, 0).uniform() == activation_draw(17, 1, 4, 0).uniform()


def test_activation_draws_are_independent_by_activation_and_stream():
    values = {activation_draw(17, 1, k, stream).uniform()
              for k in range(8) for stream in (0, 1)}
    assert len(values) == 16


def test_negative_activation_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        activation_draw(17, 1, -1, 0)
