# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import unittest

from llmlingua import PromptCompressor
from llmlingua.utils import is_no_space_script_char, merge_words_without_space

BERT = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
XLMR = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"


class MergeWordsWithoutSpaceTester(unittest.TestCase):
    """
    Unit tests for the word grouping used to build LLMLingua-2 outputs (#131)
    """

    def test_no_space_script_char(self):
        for c in "東京会议のカ。，「Ａก":
            self.assertTrue(is_no_space_script_char(c), c)
        for c in "aZ5 .,(\n한é":
            self.assertFalse(is_no_space_script_char(c), c)

    def test_cjk_words_are_merged(self):
        words = ["東", "京", "で", "会", "議", "。"]
        self.assertEqual(
            merge_words_without_space(words, [1] * 6, [False] * 6, BERT),
            ["東京で会議。"],
        )

    def test_original_whitespace_is_kept(self):
        words = ["東", "京", "大", "阪"]
        spaces = [False, False, True, False]
        self.assertEqual(
            merge_words_without_space(words, [1] * 4, spaces, BERT),
            ["東京", "大阪"],
        )

    def test_whitespace_in_dropped_gap_is_kept(self):
        words = ["東", "京", "大", "阪"]
        # nothing to merge (None): the usual output "東 阪" is kept
        # whitespace before a dropped word
        self.assertIsNone(
            merge_words_without_space(
                words, [1, 0, 0, 1], [False, False, True, False], BERT
            )
        )
        # dropped restored force token "\n"
        self.assertIsNone(
            merge_words_without_space(["会", "\n", "明"], [1, 0, 1], [False] * 3, BERT)
        )
        # dropped word without whitespace around it
        self.assertEqual(
            merge_words_without_space(words, [1, 0, 0, 1], [False] * 4, BERT),
            ["東阪"],
        )

    def test_mixed_script_junctions(self):
        words = ["2024", "年", "3", "月", "GPT", "-", "4", "模", "型"]
        self.assertEqual(
            merge_words_without_space(words, [1] * 9, [False] * 9, BERT),
            ["2024年3月GPT", "-", "4模型"],
        )

    def test_restored_newline_between_cjk(self):
        self.assertEqual(
            merge_words_without_space(["会", "\n", "明"], [1] * 3, [False] * 3, BERT),
            ["会\n明"],
        )

    def test_xlmr_word_marker(self):
        self.assertEqual(
            merge_words_without_space(
                ["▁会议", "\n", "▁明天", "▁后天"], [1] * 4, [False, False, False, True], XLMR
            ),
            ["▁会议\n明天", "▁后天"],
        )

    def test_space_delimited_text_is_not_changed(self):
        # None means the caller keeps the convert_tokens_to_string output
        cases = [
            (["Hello", ",", "world", "(", "test", ")"], BERT),
            (["Sarah", ":", "I", "agree", "\n", "\n", "John"], BERT),
            (["서울", "(", "AI", ")", "를"], BERT),
            (["▁Hello", ",", "\n", "▁Sarah"], XLMR),
        ]
        for words, model_name in cases:
            n = len(words)
            self.assertIsNone(
                merge_words_without_space(words, [1] * n, [False] * n, model_name)
            )


class LLMLingua2SpacingTester(unittest.TestCase):
    """
    End2end test for LLMLingua-2 output spacing with the mBERT model (#131)
    """

    ZH_PROMPT = "从前有个可爱的小姑娘，谁见了都喜欢，但最喜欢她的是她的奶奶，简直是她要什么就给她什么。一次，奶奶送给小姑娘一顶用丝绒做的小红帽，戴在她的头上正好合适。\n一天，妈妈对小红帽说：来，小红帽，这里有一块蛋糕和一瓶葡萄酒，快给奶奶送去，奶奶生病了，身子很虚弱，吃了这些就会好一些的。"
    JA_PROMPT = (
        "東京都議会は来年度の予算案について審議を行いました。会議では、デジタル化の推進や子育て支援について議論されました。\n予算は前年比で増える見込みです。"
    )
    EN_PROMPT = "John: So, um, I've been thinking about the project, you know, and I believe we need to, uh, make some changes. I mean, we want the project to succeed, right? So, like, I think we should consider maybe revising the timeline (e.g. the Q3 e-mail plan).\n\nSarah: I totally agree, John. I mean, we have to be realistic, and the timeline is, like, too tight. You know what I mean? We should definitely extend it by $5,000 or 10%."
    EN_COMPRESSED_PROMPT = "John,, thinking project,, need,, changes., want project succeed,?,, consider revising timeline.. Q3 e - mail plan. \n \n Sarah agree, John., realistic, timeline,, tight.? extend by $ 5, 000 or 10 %."
    EN_RATE1_PROMPT = "John : So, um, I ' ve been thinking about the project, you know, and I believe we need to, uh, make some changes. I mean, we want the project to succeed, right? So, like, I think we should consider maybe revising the timeline ( e. g. the Q3 e - mail plan ). \n \n Sarah : I totally agree, John. I mean, we have to be realistic, and the timeline is, like, too tight. You know what I mean? We should definitely extend it by $ 5, 000 or 10 %."
    FORCE_TOKENS = ["\n", ".", "!", "?", ","]
    WORD_SEP = "\t\t|\t\t"

    @classmethod
    def setUpClass(cls):
        cls.llmlingua = PromptCompressor(
            model_name=BERT,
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

    def test_cjk_compressed_prompt_has_no_spurious_spaces(self):
        for prompt in [self.ZH_PROMPT, self.JA_PROMPT]:
            result = self.llmlingua.compress_prompt(
                prompt,
                rate=0.6,
                force_tokens=self.FORCE_TOKENS,
                drop_consecutive=True,
                return_word_label=True,
            )
            compressed_prompt = result["compressed_prompt"]
            self.assertLess(result["compressed_tokens"], result["origin_tokens"])
            # the prompts have no spaces, so neither should the output
            self.assertNotIn(" ", compressed_prompt)
            self.assertIn("\n", compressed_prompt)
            # word labels: one entry per word, kept words make up the output
            self.assertEqual("".join(self.kept_words(result)), compressed_prompt)

    def test_cjk_without_compression(self):
        for prompt in [self.ZH_PROMPT, self.JA_PROMPT, "東京 大阪\n会議"]:
            result = self.llmlingua.compress_prompt(
                prompt, rate=1.0, force_tokens=self.FORCE_TOKENS
            )
            self.assertEqual(result["compressed_prompt"], prompt)

    def test_space_delimited_output_is_unchanged(self):
        result = self.llmlingua.compress_prompt(
            self.EN_PROMPT, rate=0.5, force_tokens=self.FORCE_TOKENS
        )
        self.assertEqual(result["compressed_prompt"], self.EN_COMPRESSED_PROMPT)
        result = self.llmlingua.compress_prompt(
            self.EN_PROMPT, rate=1.0, force_tokens=self.FORCE_TOKENS
        )
        self.assertEqual(result["compressed_prompt"], self.EN_RATE1_PROMPT)


if __name__ == "__main__":
    unittest.main()
