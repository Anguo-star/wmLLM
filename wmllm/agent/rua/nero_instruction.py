"""The supported, ordered Nero rice-pouring commands."""

import re

COLORS = dict(zip("红黄蓝绿", ("red", "yellow", "blue", "green")))


def parse_instruction(text):
    """Only positive, unambiguous commands, with an explicit ordered source and targets."""
    if not isinstance(text, str) or len(text) > 360:
        raise ValueError("Expected a short pouring instruction")
    if text.startswith("The right arm "):
        color = "(red|yellow|green|blue)"
        prefix = rf"The right arm picks up the {color} pouring cup and pours rice into the "
        match = re.fullmatch(
            prefix + rf"{color} receiving cup\. The left arm holds the receiving cup and places it on its "
            r"matching coaster\. Finally, the \1 cup is also placed on the \1 coaster\.",
            text,
        ) or re.fullmatch(
            prefix + rf"{color}, {color}, and {color} receiving cups one by one\. "
            r"The left arm holds each receiving cup and places it on its matching coaster\. "
            r"Finally, the \1 cup is also placed on its designated coaster\.",
            text,
        )
        if not match or len(set(match.groups())) != len(match.groups()):
            raise ValueError("Invalid Nero dataset instruction")
        return list(match.groups())
    text = re.sub(r"\s+", "", text.lower()).removesuffix("。")
    for zh, en in COLORS.items():
        text = text.replace(en, zh)
    cup = r"([红黄蓝绿])(?:色)?(?:杯子?|杯中)?"
    sep = r"(?:、|,|，|和|再到|→|->)"
    target = rf"{cup}(?:{sep}{cup}{sep}{cup})?"
    match = re.fullmatch(
        rf"(?:请)?(?:把|将|从|用)?{cup}(?:中|里)?(?:的)?(?:大?米)?(?:依次|分别)?倒(?:米)?(?:入|到|进){target}(?:中|里)?",
        text,
    ) or re.fullmatch(rf"{cup}(?:→|->){target}", text)
    if not match:
        raise ValueError("请写明供米杯与一只或三只接米杯，例如 蓝杯→红杯 或 蓝→红→黄→绿")
    colors = [COLORS[c] for c in match.groups() if c]
    if len(set(colors)) != len(colors):
        raise ValueError("供米杯与各接米杯必须不同色")
    return colors
