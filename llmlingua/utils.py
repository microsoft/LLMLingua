import json
import os
import random
import re
import string

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset


class TokenClfDataset(Dataset):
    def __init__(
        self,
        texts,
        max_len=512,
        tokenizer=None,
        model_name="bert-base-multilingual-cased",
    ):
        self.len = len(texts)
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.model_name = model_name
        if "bert-base-multilingual-cased" in model_name:
            self.cls_token = "[CLS]"
            self.sep_token = "[SEP]"
            self.unk_token = "[UNK]"
            self.pad_token = "[PAD]"
            self.mask_token = "[MASK]"
        elif "xlm-roberta-large" in model_name:
            self.bos_token = "<s>"
            self.eos_token = "</s>"
            self.sep_token = "</s>"
            self.cls_token = "<s>"
            self.unk_token = "<unk>"
            self.pad_token = "<pad>"
            self.mask_token = "<mask>"
        else:
            raise NotImplementedError()

    def __getitem__(self, index):
        text = self.texts[index]
        tokenized_text = self.tokenizer.tokenize(text)

        tokenized_text = (
            [self.cls_token] + tokenized_text + [self.sep_token]
        )  # add special tokens

        if len(tokenized_text) > self.max_len:
            tokenized_text = tokenized_text[: self.max_len]
        else:
            tokenized_text = tokenized_text + [
                self.pad_token for _ in range(self.max_len - len(tokenized_text))
            ]

        attn_mask = [1 if tok != self.pad_token else 0 for tok in tokenized_text]

        ids = self.tokenizer.convert_tokens_to_ids(tokenized_text)

        return {
            "ids": torch.tensor(ids, dtype=torch.long),
            "mask": torch.tensor(attn_mask, dtype=torch.long),
        }

    def __len__(self):
        return self.len


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def is_begin_of_new_word(token, model_name, force_tokens, token_map, prev_token=None):
    if "bert-base-multilingual-cased" in model_name \
            or "tinybert" in model_name.lower() \
            or "mobilebert" in model_name.lower():
        if token.lstrip("##") in force_tokens or token.lstrip("##") in set(
            token_map.values()
        ):
            return True
        return not token.startswith("##")
    elif "xlm-roberta-large" in model_name \
            or 'slingua' in model_name.lower() \
            or 'securitylingua' in model_name.lower():
        if (
            token in string.punctuation
            or token in force_tokens
            or token in set(token_map.values())
        ):
            return True
        if token.startswith("▁"):
            return True
        # SentencePiece only marks word starts after whitespace, so text in
        # scripts written without spaces (e.g. Chinese, Japanese) would merge
        # into one "word" per sentence. Split it at token boundaries instead.
        return (
            prev_token is not None
            and prev_token != "▁"
            and (
                is_no_space_script_char(token[0])
                or is_no_space_script_char(prev_token[-1])
            )
        )
    else:
        raise NotImplementedError()


def replace_added_token(token, token_map):
    for ori_token, new_token in token_map.items():
        token = token.replace(new_token, ori_token)
    return token


def get_pure_token(token, model_name):
    if "bert-base-multilingual-cased" in model_name \
            or "tinybert" in model_name.lower() \
            or "mobilebert" in model_name.lower():
        return token.lstrip("##")
    elif "xlm-roberta-large" in model_name \
            or 'slingua' in model_name.lower() \
            or 'securitylingua' in model_name.lower():
        return token.lstrip("▁")
    else:
        raise NotImplementedError()


# Scripts that are written without spaces between words: CJK ideographs, kana,
# CJK and fullwidth punctuation, Thai, Lao, Myanmar and Khmer. Hangul is not
# included because Korean separates words with spaces.
_NO_SPACE_SCRIPT_RANGES = (
    (0x0E00, 0x0EFF),  # Thai, Lao
    (0x1000, 0x109F),  # Myanmar
    (0x1780, 0x17FF),  # Khmer
    (0x2E80, 0x2FDF),  # CJK radicals, Kangxi radicals
    (0x3000, 0x303F),  # CJK symbols and punctuation
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x3100, 0x312F),  # Bopomofo
    (0x31A0, 0x31FF),  # Bopomofo extended, CJK strokes, Katakana extensions
    (0x3300, 0x4DBF),  # CJK compatibility, CJK extension A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0xFE30, 0xFE4F),  # CJK compatibility forms
    (0xFF00, 0xFF9F),  # Fullwidth forms, halfwidth Katakana
    (0x20000, 0x323AF),  # CJK extensions B-H
)


def is_no_space_script_char(char):
    code = ord(char)
    return any(start <= code <= end for start, end in _NO_SPACE_SCRIPT_RANGES)


def is_sentencepiece_model(model_name):
    # models whose words are marked with "▁" (XLM-RoBERTa based)
    return (
        "xlm-roberta-large" in model_name
        or "slingua" in model_name.lower()
        or "securitylingua" in model_name.lower()
    )


def merge_words_without_space(words, labels, space_before, model_name):
    """
    Group the kept words (label 1) of a chunk so that
    `tokenizer.convert_tokens_to_string` does not insert a space between two
    words that the original text wrote without whitespace, when at least one
    side of that junction is a character of a script written without spaces
    (e.g. "東 京" -> "東京"). `space_before[i]` tells whether the original text
    had whitespace right before word i. A dropped word or a dropped whitespace
    word (e.g. a restored "\\n") between two kept words also counts as a space.

    For "▁"-marked (XLM-RoBERTa) words, `convert_tokens_to_string` glues a kept
    word without "▁" to the previous one. When the dropped words between them
    contain text of a script written without spaces, a "▁" is added if the
    original had whitespace in that gap, or if gluing would fuse two letters or
    digits (e.g. "2024" + "3" when "年" is dropped from "2024年3月").

    Returns the grouped words, or None if nothing changed, so that callers can
    keep the previous output unchanged for space-delimited text.
    """
    is_xlmr = is_sentencepiece_model(model_name)
    groups, last_text = [], ""
    has_space, gap_no_space_script, changed = False, False, False
    for word, label, space in zip(words, labels, space_before):
        has_space = has_space or space
        if not label:
            has_space = has_space or any(c.isspace() for c in word)
            gap_no_space_script = gap_no_space_script or any(
                is_no_space_script_char(c) for c in word
            )
            continue
        text = word[1:] if is_xlmr and word.startswith("▁") else word
        if (
            groups
            and not has_space
            and last_text
            and text
            and (
                is_no_space_script_char(last_text[-1])
                or is_no_space_script_char(text[0])
            )
        ):
            groups[-1] += text
            changed = True
        else:
            if (
                is_xlmr
                and groups
                and gap_no_space_script
                and not word.startswith("▁")
                and (
                    has_space
                    or (
                        last_text
                        and text
                        and last_text[-1].isalnum()
                        and text[0].isalnum()
                        and not is_no_space_script_char(last_text[-1])
                        and not is_no_space_script_char(text[0])
                    )
                )
            ):
                word = "▁" + word
                changed = True
            groups.append(word)
        last_text = text
        has_space, gap_no_space_script = False, False
    return groups if changed else None


def process_structured_json_data(json_data, json_config):
    if isinstance(json_config, str):
        with open(json_config, "r") as file:
            json_config = yaml.safe_load(file)
    elif not isinstance(json_config, dict):
        raise ValueError(
            "Invalid json config file. It should be a dictionary or a path to a yaml file."
        )
    assert set(json_data.keys()) == set(
        json_config.keys()
    ), "Keys in json data and json config file do not match."
    context = ["<llmlingua, compress=False>{</llmlingua>"]
    forced_context_ids = [0]
    for i, (k, v) in enumerate(json_data.items()):
        if not json_config[k]["pair_remove"]:
            forced_context_ids.append(i + 1)
        rate, compress, value_type = (
            json_config[k]["rate"],
            json_config[k]["compress"],
            json_config[k]["value_type"],
        )
        if not compress:
            rate = 1
        context.append(precess_jsonKVpair(k, v, value_type, rate))
    context[-1] = context[-1][:-14] + "</llmlingua>"
    context.append("<llmlingua, compress=False>}</llmlingua>")
    forced_context_ids.append(len(json_data) + 1)

    return context, forced_context_ids


def precess_jsonKVpair(k, v, value_type, rate):
    if rate == 1:
        return (
            "<llmlingua, compress=False>"
            + f"{json.dumps({k:v})[1:-1]}, "
            + "</llmlingua>"
        )
    if value_type == "str" or value_type == "string":
        v = str(v)
        new_v = (
            f"</llmlingua><llmlingua, rate={rate}>"
            + v
            + "</llmlingua><llmlingua, compress=False>"
        )
        return (
            "<llmlingua, compress=False>"
            + f"{json.dumps({k:new_v})[1:-1]}, "
            + "</llmlingua>"
        )
    elif value_type in ["int", "float", "integer", "number"]:
        if value_type in ["int", "integer"]:
            v = int(v)
        if value_type in ["float", "number"]:
            v = float(v)
        return (
            "<llmlingua, compress=False>"
            + f'"{k}": </llmlingua><llmlingua, rate={rate}>{v}</llmlingua><llmlingua, compress=False>, </llmlingua>'
        )
    elif value_type == "bool" or value_type == "boolean":
        if v in ["True", "true", "TRUE", True]:
            v = "true"
        elif v in ["False", "false", "FALSE", False]:
            v = "false"
        else:
            raise ValueError(f"Invalid boolean value: {v}")
        new_v = (
            f"</llmlingua><llmlingua, rate={rate}>"
            + v
            + "</llmlingua><llmlingua, compress=False>"
        )
        return (
            "<llmlingua, compress=False>"
            + f"{json.dumps({k:new_v})[1:-1]}, "
            + "</llmlingua>"
        )
    elif value_type == "list" or value_type == "List":
        return (
            "<llmlingua, compress=False>"
            + f'"{k}": {process_sequence_data(rate, "[", "]", v)}'
        )
    elif value_type == "dict" or value_type == "dictionary":
        return (
            "<llmlingua, compress=False>"
            + f'"{k}": {process_sequence_data(rate, "[", "]", v, is_dict=True)}'
        )
    elif value_type == "set":
        raise ValueError(f"Invalid value type: {value_type}")
        # return '<llmlingua, compress=False>' + f'"{k}": {process_sequence_data(rate, "{", "}", v)}'
    elif value_type == "tuple":
        return (
            "<llmlingua, compress=False>"
            + f'"{k}": {process_sequence_data(rate, "(", ")", v)}'
        )
    else:
        raise ValueError(f"Invalid value type: {value_type}")


def process_sequence_data(rate, start, end, sequence, is_dict=False):
    res = f'{start}"'
    n = len(sequence)
    if not is_dict:
        for i, item in enumerate(sequence):
            item = str(item)
            res += f"</llmlingua><llmlingua, rate={rate}>{item}</llmlingua><llmlingua, compress=False>"
            if i != n - 1:
                res += '", "'
    else:
        for i, (k, v) in enumerate(sequence.items()):
            item = f"{k}: {v}"
            item.replace('"', "'")
            res += f"</llmlingua><llmlingua, rate={rate}>{item}</llmlingua><llmlingua, compress=False>"
            if i != n - 1:
                res += '", "'
    res += f'"{end}, </llmlingua>'
    return res


def remove_consecutive_commas(text):
    text = re.sub(r",\s*", ",", text)
    text = re.sub(r",+", ",", text)
    return text
