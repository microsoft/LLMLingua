# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import os
import tempfile
import unittest
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, BertConfig, BertForTokenClassification

from llmlingua import PromptCompressor


class KeepProbabilityByToken(torch.nn.Module):
    """Token classifier stub: the keep probability depends only on the token."""

    def __init__(self, tokenizer, probs, default=0.5):
        super().__init__()
        table = torch.full((len(tokenizer),), default)
        for token, prob in probs.items():
            table[tokenizer.convert_tokens_to_ids(token)] = prob
        self.register_buffer("table", table)

    def forward(self, input_ids, attention_mask=None):
        p = self.table[input_ids]
        logits = torch.stack([torch.log1p(-p), torch.log(p)], dim=-1)
        return SimpleNamespace(loss=None, logits=logits)


class LLMLingua2ContextFilterTester(unittest.TestCase):
    """
    The context-level filter of LLMLingua-2 ranks contexts by the mean keep
    probability of their words. A word's probability must be computed from all
    of its subword tokens, as in the token-level filter.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        # "tinybert" selects the WordPiece code path, like the TinyBERT models
        path = os.path.join(cls.tmpdir.name, "tinybert-llmlingua2")
        tokenizer = AutoTokenizer.from_pretrained(
            "google-bert/bert-base-multilingual-cased"
        )
        config = BertConfig(
            vocab_size=tokenizer.vocab_size,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=37,
            max_position_embeddings=512,
            num_labels=2,
        )
        BertForTokenClassification(config).save_pretrained(path)
        tokenizer.save_pretrained(path)
        cls.compressor = PromptCompressor(path, device_map="cpu", use_llmlingua2=True)
        # "unbelievably" -> un ##beli ##eva ##bly: mean keep probability 0.3
        # "good" is a single token: keep probability 0.5
        cls.compressor.model = KeepProbabilityByToken(
            cls.compressor.tokenizer,
            {"un": 0.9, "##beli": 0.1, "##eva": 0.1, "##bly": 0.1, "good": 0.5},
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_unforced_word_probability_uses_every_subword(self):
        tokens = self.compressor.tokenizer.tokenize("unbelievably good")
        self.assertEqual(tokens, ["un", "##beli", "##eva", "##bly", "good"])
        (
            words,
            probs,
            probs_no_force,
        ) = self.compressor._PromptCompressor__merge_token_to_word(
            tokens,
            [0.9, 0.1, 0.1, 0.1, 0.5],
            force_tokens=[],
            token_map={},
            force_reserve_digit=False,
        )
        self.assertEqual(words, ["unbelievably", "good"])
        self.assertEqual(probs, [[0.9, 0.1, 0.1, 0.1], [0.5]])
        self.assertEqual(probs_no_force, probs)

    def test_context_level_filter_ranks_by_mean_word_probability(self):
        context = [" ".join(["unbelievably"] * 20), " ".join(["good"] * 20)]
        res = self.compressor.compress_prompt(
            context,
            use_context_level_filter=True,
            use_token_level_filter=False,
            target_context=1,
        )
        self.assertEqual(res["compressed_prompt"], context[1])


if __name__ == "__main__":
    unittest.main()
