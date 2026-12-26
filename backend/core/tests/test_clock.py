from distill_core import clock


def test_a_corrected_machine_clock_does_not_move_it_back(monkeypatch):
    before = clock.now()
    monkeypatch.setattr("time.time", lambda: 5.0)
    assert before <= clock.now() < before + 5
