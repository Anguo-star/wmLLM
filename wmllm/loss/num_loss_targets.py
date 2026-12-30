"""Extract the action digits and signs used by the nanoAstra loss."""

import json
import re
from bisect import bisect_right

_STEPS = re.compile(r'"steps"\s*:\s*(?=\[)')
_ACTION_NUMBER = re.compile(r'"(?:move [xyz]|rotate (?:roll|pitch|yaw)|grip(?:per)?) ([+-]?\d+(?:\.\d+)?)"')
_JSON_START = re.compile(r'\s*(?:```(?:json)?\s*)?(?=\{)')
_JSON_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)')
_FIELDS = {
    **dict.fromkeys(("arm", "left_arm", "right_arm"), ("x", "y", "z", "roll", "pitch", "yaw")),
    **dict.fromkeys(("gripper", "left_gripper", "right_gripper"), ("width",)),
}


def _delta_numbers(text, search_pos):
    start = _JSON_START.match(text, search_pos)
    if not start:
        return ()
    # The decoder visits numbers in source order. Keep the original matches as
    # leaf values so even repeated numbers have exact offsets into the response.
    matches = (m for m in _JSON_TOKEN.finditer(text, start.end()) if m[1] is not None)

    def number(literal):
        match = next(matches, None)
        if match is None or match[1] != literal:
            raise ValueError("Invalid JSON number")
        return match

    try:
        obj, _ = json.JSONDecoder(parse_int=number, parse_float=number).raw_decode(text, start.end())
    except (ValueError, RecursionError):
        return ()
    if "action" in obj:
        actions = [obj["action"]]
    elif isinstance(obj.get("rollout"), list):
        actions = [item.get("action") for item in obj["rollout"] if isinstance(item, dict)]
    else:
        actions = obj.get("actions")
    if not isinstance(actions, list):
        return ()
    return tuple(
        value
        for action in actions if isinstance(action, dict)
        for part, values in action.items() if isinstance(values, dict)
        for key, value in values.items() if key in _FIELDS.get(part, ()) and isinstance(value, re.Match)
    )


def action_numbers(text):
    close_think = text.rfind("</think>")
    search_pos = (close_think + len("</think>")) if close_think >= 0 else 0
    steps = _STEPS.search(text, search_pos)
    if steps is None:
        # Swift concatenates supervised turns within a document, retaining the
        # Qwen end token. Keep absolute offsets and skip each turn's reasoning.
        result = []
        start = 0
        for turn in text.split("<|im_end|>"):
            _, closing, body = turn.rpartition("</think>")
            if closing or "<think>" not in turn:
                result.extend(_delta_numbers(text, start + len(turn) - len(body)))
            start += len(turn) + len("<|im_end|>")
        return tuple(result)
    try:
        _, end = json.JSONDecoder().raw_decode(text, steps.end())
    except json.JSONDecodeError:
        return ()
    return tuple(_ACTION_NUMBER.finditer(text, steps.end(), end))


class NumberTargets:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._tokens = {}
        self.digit_ids = [self.single_token(str(digit)) for digit in range(10)]

    def single_token(self, text):
        if text in self._tokens:
            return self._tokens[text]
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"FineART number loss expects a single token for {text!r}")
        self._tokens[text] = ids[0]
        return ids[0]

    def sign_alternative(self, piece, sign):
        flipped = piece.replace(sign, "-" if sign == "+" else "+", 1)
        if piece == flipped:
            raise ValueError("Cannot align the sign of a FineART action number")
        # Compact JSON has no explicit '+'. Qwen merges the closing quote,
        # colon and minus into one token, but splits the plus version in two.
        if sign == "-" and piece.endswith(":-"):
            return self.single_token(piece[:-1])
        try:
            return self.single_token(flipped)
        except ValueError:
            if sign != "-" or piece == "-":
                raise
            return self.single_token(piece.replace("-", "", 1))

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
            number = match[1].lower().partition("e")[0]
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
                signs.append((positions[token], ids[token], self.sign_alternative(piece, number[0]),
                              2 * abs(float(number)) / normalizer))
        return digits, signs
