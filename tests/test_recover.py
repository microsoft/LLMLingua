# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import unittest

from transformers import AutoTokenizer

from llmlingua import PromptCompressor


class RecoverTester(unittest.TestCase):
    """
    recover() maps the words of a response that appear in the compressed
    prompt back to the original prompt. It only needs the tokenizer.
    """

    ORIGINAL = "The meeting is on Tuesday at 10am in room 4B with Alice and Bob."
    COMPRESSED = "meeting Tuesday 10am room 4B Alice Bob."

    @classmethod
    def setUpClass(cls):
        cls.compressor = object.__new__(PromptCompressor)
        cls.compressor.tokenizer = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")

    def recover(self, response):
        return self.compressor.recover(self.ORIGINAL, self.COMPRESSED, response)

    def test_recover(self):
        self.assertEqual(
            self.recover("It is on Tuesday at 10am."), "It is on Tuesday at 10am."
        )

    def test_recover_keeps_leading_and_trailing_spaces(self):
        # completion APIs often return text with a leading space
        self.assertEqual(
            self.recover(" It is on Tuesday at 10am."), " It is on Tuesday at 10am."
        )
        self.assertEqual(
            self.recover("It is on Tuesday at 10am. "), "It is on Tuesday at 10am. "
        )
        self.assertEqual(self.recover("Room:  4B"), "Room:  4B")
        self.assertEqual(self.recover(" "), " ")


if __name__ == "__main__":
    unittest.main()
