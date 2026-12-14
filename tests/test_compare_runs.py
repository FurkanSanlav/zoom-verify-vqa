"""Paired comparison and sign test in scripts/compare_runs.py."""

from scripts.compare_runs import first_vs_final, paired_counts, sign_test


def make_run(results):
    """A tiny run: {sample_id: record} from a list of True/False answers."""
    run = {}
    for index, correct in enumerate(results):
        run[f"q{index}"] = {"sample_id": f"q{index}", "dataset": "vstar_bench", "correct": correct}
    return run


def test_paired_counts_only_counts_disagreements():
    """Questions both runs got right or both got wrong are not counted."""
    run_a = make_run([True, True, False, False])
    run_b = make_run([True, False, True, False])
    assert paired_counts(run_a, run_b) == (1, 1)


def test_sign_test_known_values():
    """An even split is not significant; 10 to 0 is (p = 2 / 1024)."""
    assert sign_test(5, 5) == 1.0
    assert sign_test(0, 0) == 1.0
    assert abs(sign_test(10, 0) - 2 / 1024) < 1e-12


def test_first_vs_final_counts_fixed_answers():
    """A wrong first answer replaced by a right final one counts as fixed."""
    record = {
        "ground_truth": "B",
        "correct": True,
        "steps": [
            {"action": "zoom", "args": {}},
            {"action": "answer", "args": {"option": "A"}},
            {"action": "answer", "args": {"option": "B"}},
        ],
    }
    assert first_vs_final({"q0": record}) == {(False, True): 1}
