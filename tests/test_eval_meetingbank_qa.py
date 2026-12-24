# Copyright (c) Microsoft. All rights reserved.
# Licensed under The MIT License [see LICENSE for details]

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock


def test_resume_with_stale_answer_list(tmp_path, monkeypatch):
    script = (
        Path(__file__).resolve().parents[1]
        / "experiments/llmlingua2/evaluation/eval_meetingbank_qa.py"
    )
    data = tmp_path / "data.json"
    data.write_text(
        json.dumps(
            [
                {"idx": 0},
                {
                    "idx": 1,
                    "prompt": "minutes",
                    "QA_pairs": [{"question": "Who?", "answer": "Lee"}],
                },
            ]
        )
    )
    cached = {"questions": ["Where?"], "answers": ["Rome"], "model_answers": ["Paris"]}
    checkpoint = tmp_path / "answer.json"
    checkpoint.write_text(json.dumps({"0": cached}))
    flat = tmp_path / "answer_list.json"
    flat.write_text(json.dumps({key: [] for key in cached}))

    utils = Mock()
    utils.load_model_and_tokenizer.return_value = (None, str)
    utils.query_llm.return_value = "Lee"
    metrics = Mock()
    metrics.evaluate_with_gt.return_value = {}
    monkeypatch.setitem(sys.modules, "utils", utils)
    monkeypatch.setitem(sys.modules, "metrics", metrics)
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script), "--load_prompt_from", str(data), "--save_path", str(checkpoint)],
    )

    for _ in range(2):
        runpy.run_path(str(script))
        metrics.evaluate_with_gt.assert_called_once_with(
            ["Paris", "Lee"], [["Rome"], ["Lee"]]
        )
        metrics.evaluate_with_gt.reset_mock()
        assert json.loads(flat.read_text()) == {
            "questions": ["Where?", "Who?"],
            "answers": ["Rome", "Lee"],
            "model_answers": ["Paris", "Lee"],
        }
    utils.query_llm.assert_called_once()
