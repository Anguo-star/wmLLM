"""Extract the action digits and signs used by the nanoAstra loss."""

import json
import re
from bisect import bisect_right
from functools import lru_cache


_STEPS = re.compile(r'"steps"\s*:\s*(?=\[)')
_ACTION_NUMBER = re.compile(r'"(?:move [xyz]|rotate (?:roll|pitch|yaw)|grip(?:per)?) ([+-]?\d+(?:\.\d+)?)"')


def action_numbers(text):
    close_think = text.rfind("</think>")
    search_pos = (close_think + len("</think>")) if close_think >= 0 else 0
    steps = _STEPS.search(text, search_pos)
    if steps is None:
        return ()
    try:
        _, end = json.JSONDecoder().raw_decode(text, steps.end())
    except json.JSONDecodeError:
        return ()
    return tuple(_ACTION_NUMBER.finditer(text, steps.end(), end))


class NumberTargets:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.digit_ids = [self.single_token(str(digit)) for digit in range(10)]

    @lru_cache(maxsize=64)
    def single_token(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"FineART number loss expects a single token for {text!r}")
        return ids[0]

    def token_offsets(self, text, ids):
        # Qwen4 exposes its tiktoken encoding directly and omits HF's offset_mapping.
        decode_offsets = getattr(getattr(self.tokenizer, "model", None), "decode_with_offsets", None)
        if decode_offsets is not None:
            decoded, starts = decode_offsets(ids)
            if decoded != text:
                raise ValueError("Cannot align FineART numeric targets with the supervised tokens")
            return list(zip(starts, [*starts[1:], len(text)], strict=True))
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded.input_ids != ids:
            raise ValueError("Cannot align FineART numeric targets with the supervised tokens")
        return encoded.offset_mapping

    def terms(self, labels):
        """Return target indices and weights for one response, averaged over its numbers."""
        positions = [position for position, token in enumerate(labels) if token != -100]
        ids = [labels[position] for position in positions]
        text = self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        numbers = action_numbers(text)
        if not numbers:
            return [], []
        offsets = self.token_offsets(text, ids)
        starts = [start for start, _ in offsets]

        digits, signs = [], []
        for match in numbers:
            number = match[1]
            places = [index for index, char in enumerate(number) if char.isdigit()]
            integer_digits = len(number.lstrip("+-").split(".", 1)[0])
            weights = [10.0 ** (integer_digits - i - 1) for i in range(len(places))]
            normalizer = sum(weights) * len(numbers)
            for index, weight in zip(places, weights, strict=True):
                char_position = match.start(1) + index
                token = bisect_right(starts, char_position) - 1
                digit = int(number[index])
                if offsets[token] != (char_position, char_position + 1) or ids[token] != self.digit_ids[digit]:
                    raise ValueError("FineART number loss requires one token per action digit")
                digits.append((positions[token], digit, weight / normalizer))

            if number[0] in "+-":
                token = bisect_right(starts, match.start(1)) - 1
                piece = self.tokenizer.decode([ids[token]], clean_up_tokenization_spaces=False)
                flipped = piece.replace(number[0], "-" if number[0] == "+" else "+", 1)
                if piece == flipped:
                    raise ValueError("Cannot align the sign of a FineART action number")
                signs.append((positions[token], ids[token], self.single_token(flipped),
                              2 * abs(float(number)) / normalizer))
        return digits, signs
