import json

import pytest

from utils import SYSTEM_PROMPT, tokenize_desk


def test_tokenize_desk_valid_objects():
    objects = [
        {"red-cube": [51, 43, 17]},
        {"purple-triangular prism": [74, 59, 18]},
    ]
    desk, heights_json = tokenize_desk(objects)
    heights = json.loads(heights_json)

    assert desk.startswith("<desk>\n")
    assert desk.endswith("</desk>")
    # 51 // 4 = 12, 43 // 4 = 10, local = (3, 3)
    assert "<|12-10|><|local-3-3|><|red|><|cube|>" in desk
    # 74 // 4 = 18, 59 // 4 = 14, local = (2, 3)
    assert "<|18-14|><|local-2-3|><|purple|><|triangular prism|>" in desk
    assert heights == {
        "<|red|><|cube|>": 17,
        "<|purple|><|triangular prism|>": 18,
    }


def test_tokenize_desk_multi_hyphen_name():
    desk, heights_json = tokenize_desk([{"dark-blue-cube": [8, 12, 5]}])
    assert "<|2-3|><|local-0-0|><|dark|><|blue-cube|>" in desk
    assert json.loads(heights_json) == {"<|dark|><|blue-cube|>": 5}


def test_tokenize_desk_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="color-object"):
        tokenize_desk([{"redcube": [10, 10, 5]}])

    with pytest.raises(ValueError, match="3 coordinates"):
        tokenize_desk([{"red-cube": [10, 10]}])

    with pytest.raises(ValueError, match="grid_size"):
        tokenize_desk([{"red-cube": [10, 10, 5]}], grid_size=0)


def test_system_prompt_formatting():
    desk, heights = tokenize_desk([{"red-cube": [51, 43, 17]}])
    formatted = SYSTEM_PROMPT.format(
        object_height=heights,
        instruction="Pick up the red cube",
        TABLE_MAP=desk,
    )
    assert "Pick up the red cube" in formatted
    assert "<desk>" in formatted
