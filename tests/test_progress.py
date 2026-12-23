import pytest

from llm_verifier import ProgressTracker


@pytest.mark.parametrize("repeats", [1, 2])
def test_retry_failed_update_preserves_trajectory(monkeypatch, repeats):
    calls = []
    fail = False

    def verify(client, prompt, model, images):
        calls.append((prompt, list(images)))
        if fail:
            raise TimeoutError
        return "<c1>A</c1>", [], []

    monkeypatch.setattr("llm_verifier.progress.call_verifier", verify)
    tracker = ProgressTracker("Solve", client=object(), images="task.png",
                              n_evaluations=repeats)
    tracker.update("Start")
    fail = True
    with pytest.raises(TimeoutError):
        tracker.update("Inspect", images="frame.png")
    failed_call = calls[-1]

    fail = False
    tracker.update("Inspect", images="frame.png")
    assert tracker.result().steps == [1, 2]
    assert calls[-1] == failed_call
    tracker.update("Finish")
    prompt, images = calls[-1]
    assert prompt.count("Inspect") == 1
    assert images == ["task.png", "frame.png"]
