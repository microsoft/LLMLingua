# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import unittest

from llmlingua import PromptCompressor
from llmlingua.utils import is_begin_of_new_word, merge_words_without_space

BERT = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
XLMR = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"


class XLMRWordBoundaryTester(unittest.TestCase):
    """
    Unit tests for XLM-RoBERTa word boundaries in scripts written without spaces
    """

    def is_new_word(self, token, prev_token, model_name=XLMR):
        return is_begin_of_new_word(token, model_name, [], {}, prev_token)

    def test_cjk_tokens_start_new_words(self):
        # "東京で会議" -> ["▁", "東京", "で", "会議"]
        self.assertTrue(self.is_new_word("▁", None))
        # a bare "▁" is joined with the next token
        self.assertFalse(self.is_new_word("東京", "▁"))
        self.assertTrue(self.is_new_word("で", "東京"))
        self.assertTrue(self.is_new_word("会議", "で"))
        self.assertTrue(self.is_new_word("。", "会議"))

    def test_mixed_script_boundaries(self):
        # "使用GPT模型" -> ["▁", "使用", "G", "PT", "模型"]
        self.assertTrue(self.is_new_word("G", "使用"))
        self.assertFalse(self.is_new_word("PT", "G"))
        self.assertTrue(self.is_new_word("模型", "PT"))

    def test_space_delimited_boundaries_are_unchanged(self):
        self.assertTrue(self.is_new_word("▁Hello", None))
        self.assertFalse(self.is_new_word("ello", "▁H"))
        self.assertFalse(self.is_new_word("었다", "▁열"))
        self.assertTrue(self.is_new_word(",", "▁world"))
        # without prev_token the previous behaviour is kept
        self.assertFalse(self.is_new_word("東京", None))
        # WordPiece models are not affected
        self.assertFalse(self.is_new_word("##京", "東", BERT))

    def merge(self, words, labels, spaces, model_name=XLMR):
        return merge_words_without_space(words, labels, spaces, model_name)

    def test_dropped_gaps(self):
        # "2024年3月": dropping "年" must not fuse the numbers
        self.assertEqual(
            self.merge(["▁2024", "年", "3", "月"], [1, 0, 1, 1], [False] * 4),
            ["▁2024", "▁3月"],
        )
        # whitespace in the dropped gap is kept
        self.assertEqual(
            self.merge(["▁2567", "▁ใน", "การประชุม"], [1, 0, 1], [False, True, False]),
            ["▁2567", "▁การประชุม"],
        )
        # CJK words are joined without spaces
        self.assertEqual(
            self.merge(["▁東京", "で", "会議"], [1, 0, 1], [False] * 3),
            ["▁東京会議"],
        )
        # same handling for other "▁"-marked model names
        self.assertEqual(
            self.merge(["▁2024", "年", "3"], [1, 0, 1], [False] * 3, "x-slingua"),
            ["▁2024", "▁3"],
        )
        # space-delimited text is left to convert_tokens_to_string
        words = ["▁need", "▁to", ",", "▁make", "-", "mail"]
        spaces = [w.startswith("▁") for w in words]
        self.assertIsNone(self.merge(words, [1, 0, 1, 1, 0, 1], spaces))


class LLMLingua2XLMRCJKTester(unittest.TestCase):
    """
    End2end test for LLMLingua-2 (XLM-RoBERTa) on Chinese and Japanese text
    """

    JA_PROMPT = "東京で開かれた会議では、来年度の予算について議論され、特に教育と医療への支出を増やすべきだという意見が多く出されました。大阪では、新しい空港の建設計画が発表されました。"
    ZH_PROMPT = "委员会周二决定将明年的公共交通预算提高百分之十二，因为多个市民团体投诉郊区的公交车过于拥挤。"
    EN_QUESTION = "\nQuestion: By how much will the budget increase?"
    EN_PROMPT = "John: So, um, I've been thinking about the project, you know, and I believe we need to, uh, make some changes. I mean, we want the project to succeed, right? So, like, I think we should consider maybe revising the timeline (e.g. the Q3 e-mail plan).\n\nSarah: I totally agree, John. I mean, we have to be realistic, and the timeline is, like, too tight. You know what I mean? We should definitely extend it by $5,000 or 10%."
    EN_COMPRESSED_PROMPT = "John:,, thinking project,, believe need,, make changes., want project succeed, right?, like, consider revising timeline. g. Q3 e-mail plan).\n\n Sarah agree, John., be realistic, timeline, like, tight.? extend by $5, 000 or 10%."
    FORCE_TOKENS = ["\n", "?"]
    WORD_SEP = "\t\t|\t\t"

    @classmethod
    def setUpClass(cls):
        cls.llmlingua = PromptCompressor(
            model_name=XLMR,
            device_map="cpu",
            use_llmlingua2=True,
        )

    def kept_words(self, result):
        words = []
        for line in result["fn_labeled_original_prompt"].split(self.WORD_SEP):
            word, label = line.rsplit(" ", 1)
            if label == "1":
                words.append(word)
        return words

    def test_cjk_prompt_is_compressed(self):
        for prompt in [self.JA_PROMPT, self.JA_PROMPT * 3, self.ZH_PROMPT]:
            result = self.llmlingua.compress_prompt(
                prompt,
                rate=0.5,
                force_tokens=self.FORCE_TOKENS,
                return_word_label=True,
            )
            # used to be "" because the whole text was a single word
            self.assertGreater(
                result["compressed_tokens"], 0.3 * result["origin_tokens"]
            )
            self.assertLess(result["compressed_tokens"], 0.7 * result["origin_tokens"])
            self.assertEqual(
                "".join(self.kept_words(result)), result["compressed_prompt"]
            )

    def test_cjk_context_with_english_question(self):
        result = self.llmlingua.compress_prompt(
            self.ZH_PROMPT + self.EN_QUESTION,
            rate=0.5,
            force_tokens=self.FORCE_TOKENS,
        )
        compressed_prompt = result["compressed_prompt"]
        # the Chinese context used to be dropped entirely
        self.assertTrue(any("一" <= c <= "鿿" for c in compressed_prompt))
        self.assertIn("?", compressed_prompt)

    def test_space_delimited_output_is_unchanged(self):
        result = self.llmlingua.compress_prompt(
            self.EN_PROMPT, rate=0.5, force_tokens=["\n", ".", "!", "?", ","]
        )
        self.assertEqual(result["compressed_prompt"], self.EN_COMPRESSED_PROMPT)


if __name__ == "__main__":
    unittest.main()
