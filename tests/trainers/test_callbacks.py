import pytest

from hi_extrapolation_model.trainers.callbacks import EarlyStopping


def test_early_stopping_stops_after_patience_without_improvement():
    callback = EarlyStopping(monitor="loss", mode="min", patience=2, min_delta=0.0)

    assert callback.step({"loss": 1.0}) is False
    assert callback.best_score == 1.0
    assert callback.num_bad_steps == 0

    assert callback.step({"loss": 1.1}) is False
    assert callback.num_bad_steps == 1

    assert callback.step({"loss": 1.2}) is True
    assert callback.num_bad_steps == 2


def test_early_stopping_resets_bad_steps_on_improvement():
    callback = EarlyStopping(monitor="loss", mode="min", patience=2, min_delta=0.0)

    callback.step({"loss": 1.0})
    callback.step({"loss": 1.1})

    assert callback.step({"loss": 0.9}) is False
    assert callback.best_score == 0.9
    assert callback.num_bad_steps == 0


def test_early_stopping_raises_when_monitor_is_missing():
    callback = EarlyStopping(monitor="mae")

    with pytest.raises(ValueError, match="Monitor key 'mae' not found"):
        callback.step({"loss": 1.0})


def test_early_stopping_raises_when_logs_are_none():
    callback = EarlyStopping()

    with pytest.raises(ValueError, match="logs=None"):
        callback.step(None)
