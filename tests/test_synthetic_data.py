import random

import pytest

import synthetic_data_pick_place as sdp


def test_convert_solution_roundtrip():
    actions = [[51, 43, 17, 0, 60, 90, 1]]
    converted = sdp.convert_solution(actions, to_tokenized=True)
    assert converted == [["<|12-10|>", "<|local-3-3|>", 17, 0, 60, 90, 1]]


def test_generate_task_types():
    random.seed(42)
    for task_type in ("placing", "stacking", "move"):
        sample = sdp.generate_task(task_type)
        assert "Conversation" in sample
        assert len(sample["solution"]) == 7

    for task_type in ("placing", "stacking"):
        sample = sdp.generate_task_unique(task_type)
        assert "Conversation" in sample
        assert len(sample["solution"]) == 7


def test_generate_task_rejects_invalid_type():
    with pytest.raises(ValueError, match="Unsupported task_type"):
        sdp.generate_task("unknown")
    with pytest.raises(ValueError, match="Unsupported task_type"):
        sdp.generate_task_unique("unknown")


def test_generate_position_with_min_distance_raises_when_impossible():
    with pytest.raises(RuntimeError, match="Could not place object"):
        sdp.generate_position_with_min_distance([(50, 50)], min_distance=100, max_attempts=20)


def test_generate_robotic_data_without_hub():
    random.seed(7)
    samples = sdp.generate_robotic_data(
        num_placing_samples=1,
        num_stacking_samples=1,
        num_move_samples=1,
        number_unique_placing=1,
        number_unique_stacking=1,
        push_to_hub=False,
    )
    assert len(samples) == 5
