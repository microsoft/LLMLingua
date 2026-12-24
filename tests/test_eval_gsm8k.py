# Copyright (c) Microsoft. All rights reserved.
# Licensed under The MIT License [see LICENSE for details]

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "prediction, gold, correct",
    [
        ("-42", "42", 0),
        ("42", "-42", 0),
        ("-42", "-42", 1),
        ("1,200.00", "1200", 1),
        ("42.5", "42", 0),
        ("unknown", "42", 0),
        ("unknown", "missing", 0),
        ("9007199254740993", "9007199254740992", 0),
    ],
)
def test_gsm8k_accuracy(tmp_path, monkeypatch, capsys, prediction, gold, correct):
    script = (
        Path(__file__).resolve().parents[1]
        / "experiments/llmlingua2/evaluation/eval_gsm8k.py"
    )
    workdir = tmp_path / "experiments/llmlingua2/evaluation"
    workdir.mkdir(parents=True)
    monkeypatch.chdir(workdir)
    dataset = tmp_path / "results/gsm8k/origin/gsm8k_test.json"
    dataset.parent.mkdir(parents=True)
    dataset.write_text(
        json.dumps([{"idx": 0, "question": "How many?", "answer": f"#### {gold}"}])
    )
    demos = tmp_path / "demos.json"
    demos.write_text(json.dumps({"0": {"prompt": []}}))
    utils = Mock()
    utils.load_model_and_tokenizer.return_value = (None, str)
    utils.query_llm.return_value = f"The answer is {prediction}."
    monkeypatch.setitem(sys.modules, "utils", utils)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--load_prompt_from",
            str(demos),
            "--save_path",
            str(tmp_path / "answer.json"),
        ],
    )

    runpy.run_path(str(script))
    assert f"num_q 1 correct {correct} ratio {correct:.4f}" in capsys.readouterr().out
