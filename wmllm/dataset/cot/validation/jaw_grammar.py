"""Identify effector motion in English clauses, including negation and object states."""

from __future__ import annotations

import re
from collections.abc import Sequence

_SPATIAL_CLOSE_PROXIMITY_RE = re.compile(
    r"(?:\b(?:moves?|moved|moving|shifts?|shifted|shifting|hovers?|hovered|hovering|"
    r"stays?|stayed|staying|remains?|remained|remaining|rests?|rested|resting|"
    r"lies?|lay|lying|sits?|sat|sitting|waits?|waited|waiting|lingers?|lingered|"
    r"gets?|got|getting|comes?|came|coming|stops?|stopped|stopping|pauses?|paused|"
    r"slides?|slid|glides?|glided|drifts?|drifted|"
    r"positioned|aligned|parked|placed|located|situated|held|kept|"
    r"is|are|was|were|be|been|being)\s+"
    r"(?:(?:very|quite|too|so|fairly|pretty|right|just|still|already)\s+)?close\s+to\b"
    r"|(?<!\bto\s)\bclose\s+to(?=\s+(?:the|a|an|its|their|this|that|these|those|"
    r"each|every|either|neither|both|all|some|any|other|another|several|many|"
    r"two|three|four|five|six|it|them|one|ones|[a-z]+(?:'s|s')|[a-z]+_[a-z0-9_]+)\b)"
    r"|(?<!\bto\s)\bclose\s+enough\b"
    r"|\b(?:up\s+close|close\s+by)\b"
    r"|(?:\b(?:is|are|was|were|stays?|stayed|remains?|remained|rests?|rested)\s+(?:very\s+|quite\s+|too\s+|so\s+|fairly\s+)?close\b(?!\s+(?:around|onto|on)\b)))",
    re.IGNORECASE,
)
_NOMINAL_OPENING_MOD_TOKEN = (
    r"(?!(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|effectors?|ones?|"
    r"is|are|was|were|while|and|or|but|then|by|without|before|after|from|for|with|into|onto)\b)"
    r"[a-z][a-z0-9_-]*(?:'s|s')?"
)
_NOMINAL_OPENING_NOUN_RE = re.compile(
    r"(?:\b(?P<nom_det>the|a|an|its|their|this|that|these|those|each|every|either|neither|both|all|some|any|other|another|two|three|four)\s+"
    r"(?:" + _NOMINAL_OPENING_MOD_TOKEN + r"\s+){0,3}"
    r"|\b" + _NOMINAL_OPENING_MOD_TOKEN + r"(?:'s|s')\s+"
    r"(?:" + _NOMINAL_OPENING_MOD_TOKEN + r"\s+){0,2})"
    r"(?P<nom_head>openings?)\b"
    r"(?!\s+(?:(?:the|its|both)\s+)?(?:(?:left|right)(?:[- ]hand)?\s+)?(?:grippers?|jaws?|fingers?|hands?)\b)"
    r"(?!\s+of\s+(?:(?:the|its|both)\s+)?(?:(?:left|right)(?:[- ]hand)?\s+)?(?:grippers?|jaws?|fingers?|hands?)\b)",
    re.IGNORECASE,
)
_PROGRESSIVE_AUX_BEFORE_DET_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|starts?|started|begins?|began|continues?|continued|keeps?|kept)\s+$",
    re.IGNORECASE,
)
_SPATIAL_SINGLE_PREP_PAT = (
    r"(?:above|below|over|under|underneath|beneath|near|nearby|beside|behind|inside|outside|"
    r"next\s+to|adjacent\s+to|in\s+front\s+of|on\s+top\s+of|to\s+the\s+(?:left|right)\s+of)"
)
_LANDMARK_ARM_NP_PAT = (
    r"(?:(?:the|its|their)\s+(?:tips?|ends?|sides?|edges?|pads?|base|front|back)\s+of\s+)?"
    r"(?:the\s+|its\s+|their\s+)?(?:(?:first|second|other|opposite)\s+)?(?:left|right)(?:[- ]hand)?\s+"
    r"(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|effectors?|ones?)\b"
)
_SPATIAL_LANDMARK_ARM_PP_RE = re.compile(
    r"(?:(?:\b(?:(?:directly|right|just|immediately|slightly|straight|well|far)\s+)?"
    + _SPATIAL_SINGLE_PREP_PAT
    + r"(?:\s+(?:and|or)\s+(?:(?:directly|right|just|immediately|slightly|straight|well|far)\s+)?"
    + _SPATIAL_SINGLE_PREP_PAT
    + r")?)|\[spatial_close\])\s+"
    + _LANDMARK_ARM_NP_PAT,
    re.IGNORECASE,
)
_BETWEEN_WORD_RE = re.compile(r"\bbetween\b", re.IGNORECASE)


# Syntactic role & argument structure separation for jaw opening/closing:
# 1) `_mask_attributive_jaw_adj`: masks prenominal `the open/closed <N>` while protecting bimanual clause-subject ellipsis (`and the right open twice`).
# 2) `_RESULTATIVE_OBJ_STATE_RE`: masks external-object resultatives (`push the drawer closed`, `pull the drawer open`, `the lid pops open`).
# 3) `_is_external_jaw_direct_object`: parses complete post-verb NPs to distinguish measure/degree complements (`a tiny bit`, `a little`, `a lot`, `the entire way`),
#    effector direct objects (`the right gripper`), and external direct objects (`a little bag`, `a little drawer`, `the drawer`, `close the drawer`).
_NON_HEAD_NOUN_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "but",
        "nor",
        "so",
        "yet",
        "then",
        "while",
        "whereas",
        "as",
        "when",
        "whenever",
        "where",
        "wherever",
        "before",
        "after",
        "until",
        "till",
        "once",
        "twice",
        "thrice",
        "since",
        "because",
        "although",
        "though",
        "if",
        "unless",
        "whether",
        "to",
        "toward",
        "towards",
        "around",
        "about",
        "onto",
        "on",
        "upon",
        "in",
        "into",
        "inside",
        "outside",
        "within",
        "without",
        "at",
        "by",
        "for",
        "from",
        "with",
        "of",
        "off",
        "over",
        "under",
        "underneath",
        "beneath",
        "above",
        "below",
        "near",
        "nearby",
        "beside",
        "besides",
        "between",
        "among",
        "amid",
        "amidst",
        "against",
        "across",
        "through",
        "throughout",
        "during",
        "despite",
        "via",
        "per",
        "along",
        "alongside",
        "behind",
        "beyond",
        "past",
        "the",
        "a",
        "an",
        "its",
        "their",
        "his",
        "her",
        "this",
        "that",
        "these",
        "those",
        "it",
        "them",
        "they",
        "each",
        "every",
        "either",
        "neither",
        "both",
        "all",
        "some",
        "any",
        "another",
        "up",
        "down",
        "out",
        "inward",
        "inwards",
        "outward",
        "outwards",
        "apart",
        "away",
        "together",
        "ahead",
        "aside",
        "wide",
        "wider",
        "widest",
        "shut",
        "halfway",
        "partway",
        "midway",
        "further",
        "farther",
        "more",
        "less",
        "again",
        "still",
        "already",
        "just",
        "only",
        "even",
        "also",
        "too",
        "very",
        "quite",
        "rather",
        "enough",
        "almost",
        "nearly",
        "barely",
        "hardly",
        "scarcely",
        "now",
        "here",
        "there",
        "instead",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "may",
        "might",
        "must",
        "should",
    }
)


_BARE_OPENABLE_OBJECT_NOUNS: frozenset[str] = frozenset(
    {
        "drawer",
        "drawers",
        "door",
        "doors",
        "lid",
        "lids",
        "bag",
        "bags",
        "box",
        "boxes",
        "bottle",
        "bottles",
        "jar",
        "jars",
        "can",
        "cans",
        "tin",
        "tins",
        "container",
        "containers",
        "carton",
        "cartons",
        "packet",
        "packets",
        "pouch",
        "pouches",
        "package",
        "packages",
        "case",
        "cases",
        "cabinet",
        "cabinets",
        "cupboard",
        "cupboards",
        "oven",
        "ovens",
        "microwave",
        "microwaves",
        "folder",
        "folders",
        "book",
        "books",
        "notebook",
        "notebooks",
        "envelope",
        "envelopes",
        "cap",
        "caps",
        "cover",
        "covers",
        "flap",
        "flaps",
        "latch",
        "latches",
        "lock",
        "locks",
        "clasp",
        "clasps",
        "buckle",
        "buckles",
        "zipper",
        "zippers",
        "valve",
        "valves",
        "tap",
        "taps",
        "faucet",
        "faucets",
        "gate",
        "gates",
        "window",
        "windows",
    }
)
_JAW_NP_STOP_WORDS: frozenset[str] = frozenset(
    {
        "of",
        "in",
        "on",
        "at",
        "to",
        "toward",
        "towards",
        "into",
        "onto",
        "upon",
        "around",
        "about",
        "over",
        "under",
        "underneath",
        "beneath",
        "above",
        "below",
        "near",
        "nearby",
        "beside",
        "besides",
        "between",
        "among",
        "amid",
        "amidst",
        "against",
        "across",
        "through",
        "throughout",
        "during",
        "despite",
        "within",
        "without",
        "inside",
        "outside",
        "from",
        "for",
        "with",
        "by",
        "off",
        "along",
        "alongside",
        "behind",
        "beyond",
        "past",
        "via",
        "per",
        "as",
        "than",
        "and",
        "or",
        "but",
        "nor",
        "so",
        "yet",
        "then",
        "while",
        "whereas",
        "when",
        "whenever",
        "where",
        "wherever",
        "before",
        "after",
        "until",
        "till",
        "once",
        "twice",
        "thrice",
        "halfway",
        "partway",
        "midway",
        "since",
        "because",
        "although",
        "though",
        "if",
        "unless",
        "whether",
        "up",
        "down",
        "out",
        "apart",
        "away",
        "back",
        "together",
        "again",
        "still",
        "already",
        "enough",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "may",
        "might",
        "must",
        "should",
    }
)
_JAW_MEASURE_HEAD_NOUNS: frozenset[str] = frozenset(
    {
        "little",
        "bit",
        "tad",
        "hair",
        "crack",
        "fraction",
        "touch",
        "shade",
        "notch",
        "smidge",
        "smidgen",
        "sliver",
        "breadth",
        "quarter",
        "third",
        "amount",
        "degree",
        "degrees",
        "way",
        "ways",
        "time",
        "times",
        "lot",
        "deal",
        "couple",
        "few",
        "mm",
        "millimeter",
        "millimeters",
        "millimetre",
        "millimetres",
        "cm",
        "centimeter",
        "centimeters",
        "centimetre",
        "centimetres",
        "inch",
        "inches",
        "percent",
        "gap",
        "aperture",
        "clearance",
        "width",
        "distance",
        "margin",
    }
)
_JAW_EFFECTOR_HEAD_NOUNS: frozenset[str] = frozenset(
    {
        "arm",
        "arms",
        "hand",
        "hands",
        "gripper",
        "grippers",
        "jaw",
        "jaws",
        "finger",
        "fingers",
        "thumb",
        "thumbs",
        "pad",
        "pads",
        "claw",
        "claws",
        "pincer",
        "pincers",
        "blade",
        "blades",
        "tip",
        "tips",
        "wrist",
        "wrists",
        "effector",
        "effectors",
        "end-effector",
        "end-effectors",
    }
)
_JAW_DET_OR_QUANT_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "its",
        "their",
        "his",
        "her",
        "each",
        "every",
        "either",
        "neither",
        "another",
        "some",
        "any",
        "all",
        "both",
        "half",
        "part",
        "most",
        "rest",
        "several",
        "many",
        "multiple",
        "few",
        "couple",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
    }
)
DYNAMIC_JAW_OPEN_VERB_PARADIGMS: dict[str, tuple[str, ...]] = {
    "spread": ("spread", "spreads", "spreading"),
    "swing": ("swing", "swings", "swung", "swinging"),
    "spring": ("spring", "springs", "sprang", "sprung", "springing"),
    "snap": ("snap", "snaps", "snapped", "snapping"),
    "pop": ("pop", "pops", "popped", "popping"),
    "part": ("part", "parts", "parted", "parting"),
    "come": ("come", "comes", "came", "coming"),
    "fall": ("fall", "falls", "fell", "fallen", "falling"),
}
_DYNAMIC_JAW_OPEN_VERB_FORMS: tuple[str, ...] = tuple(
    dict.fromkeys(
        form for forms in DYNAMIC_JAW_OPEN_VERB_PARADIGMS.values() for form in forms
    )
)
_DYNAMIC_JAW_OPEN_VERB_ALT_PAT = "(?:" + "|".join(_DYNAMIC_JAW_OPEN_VERB_FORMS) + ")"
_JAW_DYNAMIC_SPREAD_OPEN_PHRASE = (
    _DYNAMIC_JAW_OPEN_VERB_ALT_PAT
    + r"\s+"
    + r"(?:(?:very|quite|just|almost|nearly|wide|widely|fully|partly|partially|slightly|slowly|gently|gradually|quickly|halfway)\s+){0,2}open\b"
)
_ATTRIBUTIVE_JAW_ADJ_CANDIDATE_RE = re.compile(
    r"(\b(?:(?:between|near|beside|around|into|from|to|with|above|below|over|under|by|on|in|at)\s+"
    r"(?:the|a|an|its|their|this|that)\s+(?:[a-z][a-z0-9_-]*\s+){1,2}(?:and|or)\s+|"
    r"(?:the|a|an|its|their|this|that|these|those|each|every|either|neither|both|all|some|any|"
    r"other|another|several|many|two|three|four|five|six|[a-z][a-z0-9_-]*(?:'s|s'))\s+"
    r"(?:(?:wide|widely|fully|partly|partially|half[- ]?|slightly|nearly|already|still|completely|"
    r"tightly|loosely|top|bottom|front|back|rear|side|left|right|upper|lower|inner|outer|"
    r"small|large|big|tiny|narrow|broad)\s+){0,2}))"
    r"(open|closed)\b"
    r"(?=\s+([a-z][a-z0-9_-]*)\b)",
    re.IGNORECASE,
)
_ELLIPTICAL_ARM_ATTR_PREFIX_RE = re.compile(
    r"^\s*(?:the|its)\s+(?:left|right)\s+$",
    re.IGNORECASE,
)
_CLAUSE_SUBJECT_PRE_BOUNDARY_RE = re.compile(
    r"(?:^|[.;,!?—–]\s*|\b(?:and|but|or|nor|so|yet|while|whereas|then|as|when|before|after|until|once)\s+)$",
    re.IGNORECASE,
)
_RIGHT_ADVERB_FOLLOW_RE = re.compile(
    r"^\s*(?:above|below|over|under|near|beside|next|away|now|back|after|before|at|on|in|into|onto|through|up|down|out)\b",
    re.IGNORECASE,
)
_POST_MEASURE_DEGREE_TAIL_WORDS: frozenset[str] = frozenset(
    {
        "just",
        "only",
        "merely",
        "simply",
        "almost",
        "nearly",
        "barely",
        "hardly",
        "scarcely",
        "roughly",
        "approximately",
        "right",
        "even",
        "still",
        "ever",
        "yet",
        "already",
        "also",
        "again",
        "once",
        "twice",
        "somewhat",
        "fairly",
        "pretty",
        "way",
        "well",
        "too",
        "so",
        "very",
        "quite",
        "rather",
        "enough",
        "wide",
        "wider",
        "widest",
        "narrow",
        "narrower",
        "narrowest",
        "fast",
        "faster",
        "fastest",
        "slow",
        "slower",
        "slowest",
        "quick",
        "quicker",
        "quickest",
        "far",
        "further",
        "farther",
        "furthest",
        "farthest",
        "much",
        "more",
        "less",
        "close",
        "closer",
        "closest",
        "tight",
        "tighter",
        "tightest",
        "loose",
        "looser",
        "loosest",
        "early",
        "earlier",
        "late",
        "later",
        "soon",
        "sooner",
        "hard",
        "harder",
        "soft",
        "softer",
        "gentle",
        "gentler",
        "firm",
        "firmer",
        "high",
        "higher",
        "low",
        "lower",
        "deep",
        "deeper",
        "broad",
        "broader",
        "apart",
        "together",
        "open",
        "closed",
        "shut",
        "flat",
        "straight",
        "free",
        "clear",
    }
)
_NEW_NP_BOUNDARY_DETS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "its",
        "their",
        "his",
        "her",
        "this",
        "that",
        "these",
        "those",
        "each",
        "every",
        "either",
        "neither",
        "another",
        "some",
        "any",
        "all",
        "both",
        "half",
        "several",
        "many",
        "multiple",
    }
)
_PRE_NUMERAL_NP_ADJS: frozenset[str] = frozenset(
    {
        "first",
        "next",
        "last",
        "other",
        "remaining",
        "top",
        "bottom",
        "upper",
        "lower",
    }
)
_CARDINAL_WORD_NUMS: frozenset[str] = frozenset(
    {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}
)
_FORBIDDEN_INSIDE_EXTERNAL_OBJ_NP: frozenset[str] = frozenset(
    {
        "but",
        "nor",
        "so",
        "yet",
        "then",
        "while",
        "whereas",
        "as",
        "when",
        "whenever",
        "where",
        "wherever",
        "before",
        "after",
        "until",
        "till",
        "once",
        "since",
        "because",
        "although",
        "though",
        "if",
        "unless",
        "whether",
        "in",
        "on",
        "at",
        "to",
        "toward",
        "towards",
        "into",
        "onto",
        "upon",
        "around",
        "about",
        "over",
        "under",
        "underneath",
        "beneath",
        "above",
        "below",
        "near",
        "nearby",
        "beside",
        "besides",
        "between",
        "among",
        "amid",
        "amidst",
        "against",
        "across",
        "through",
        "throughout",
        "during",
        "despite",
        "within",
        "inside",
        "outside",
        "from",
        "for",
        "by",
        "off",
        "along",
        "alongside",
        "behind",
        "beyond",
        "past",
        "via",
        "per",
        "than",
        "now",
        "soon",
        "later",
        "afterward",
        "afterwards",
        "thereafter",
        "meanwhile",
        "also",
        "too",
        "opens",
        "closes",
        "widens",
        "narrows",
        "clamps",
        "pinches",
        "squeezes",
        "releases",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "may",
        "might",
        "must",
        "should",
    }
)
_FORBIDDEN_AS_EXTERNAL_OBJ_HEAD: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "of",
        "left",
        "right",
        "left-hand",
        "right-hand",
        "one",
        "ones",
        "aperture",
        "gap",
        "width",
        "it",
        "them",
        "this",
        "that",
        "these",
        "those",
        "they",
        "open",
        "opens",
        "opened",
        "opening",
        "close",
        "closes",
        "closed",
        "closing",
        "shut",
        "wide",
        "wider",
        "widest",
        "tight",
        "tighter",
        "tightest",
        "loose",
        "looser",
        "loosest",
        "broad",
        "broader",
        "apart",
        "together",
        "inward",
        "inwards",
        "outward",
        "outwards",
        "upward",
        "upwards",
        "downward",
        "downwards",
        "forward",
        "forwards",
        "backward",
        "backwards",
        "further",
        "farther",
        "more",
        "less",
        "halfway",
        "partway",
        "midway",
        "already",
        "still",
        "nearly",
        "almost",
        "very",
        "quite",
        "too",
        "so",
        "just",
        "only",
        "enough",
        "fast",
        "faster",
        "slow",
        "slower",
        "quick",
        "quicker",
        "hard",
        "harder",
        "soft",
        "softer",
        "gentle",
        "firm",
        *_DYNAMIC_JAW_OPEN_VERB_FORMS,
        "widen",
        "widens",
        "widened",
        "widening",
        "narrow",
        "narrows",
        "narrowed",
        "narrowing",
        "release",
        "releases",
        "released",
        "releasing",
        "clamp",
        "clamps",
        "clamped",
        "pinch",
        "pinches",
        "pinched",
        "squeeze",
        "squeezes",
        "squeezed",
        "move",
        "moves",
        "moved",
        "lift",
        "lifts",
        "lifted",
        "lower",
        "lowers",
        "lowered",
        "rise",
        "rises",
        "rose",
        "descend",
        "descends",
        "descended",
    }
)
_RESULTATIVE_MANIP_VERB_RE = re.compile(
    r"\b(?:push(?:es|ed|ing)?|pull(?:s|ed|ing)?|slid(?:e|es|ing)|press(?:es|ed|ing)?|"
    r"forc(?:e|es|ed|ing)|slam(?:s|med|ming)?|snap(?:s|ped|ping)?|flip(?:s|ped|ping)?|"
    r"fold(?:s|ed|ing)?|twist(?:s|ed|ing)?|turn(?:s|ed|ing)?|click(?:s|ed|ing)?|"
    r"latch(?:es|ed|ing)?|lock(?:s|ed|ing)?|nudg(?:e|es|ed|ing)|tap(?:s|ped|ping)?|"
    r"bump(?:s|ed|ing)?|driv(?:e|es|en|ing)|drove|swing(?:s|ing)?|swung|"
    r"pr(?:y|ies|ied|ying)|pop(?:s|ped|ping)?|cut(?:s|ting)?|tear(?:s|ing)?|tore|"
    r"keep(?:s|ing)?|kept|hold(?:s|ing)?|held|leav(?:e|es|ing)|left|set(?:s|ting)?|with)\b",
    re.IGNORECASE,
)
_INCHOATIVE_CLAUSE_HEAD_RE = re.compile(
    r"(?:^|[.;,!?]\s*|\b(?:and|but|or|while|whereas|as|when|once|until|after|before|so|causing|letting|making|allowing)\s+)",
    re.IGNORECASE,
)
_INCHOATIVE_OBJ_MOTION_VERBS: frozenset[str] = frozenset(
    {
        "slide",
        "slides",
        "slid",
        "snap",
        "snaps",
        "snapped",
        "click",
        "clicks",
        "clicked",
        "slam",
        "slams",
        "slammed",
        "fall",
        "falls",
        "fell",
        "swing",
        "swings",
        "swung",
        "pop",
        "pops",
        "popped",
        "spring",
        "springs",
        "sprang",
        "come",
        "comes",
        "came",
        "drop",
        "drops",
        "dropped",
        "flip",
        "flips",
        "flipped",
        "fold",
        "folds",
        "folded",
    }
)
_RESULT_PRE_STATE_MOD_WORDS: frozenset[str] = frozenset(
    {
        "tight",
        "shut",
        "wide",
        "halfway",
        "partway",
        "midway",
        "very",
        "quite",
        "too",
        "so",
        "just",
        "only",
        "even",
        "almost",
        "nearly",
        "still",
        "already",
        "also",
    }
)
_STATIC_JAW_STATE_RE = re.compile(
    r"(?:\b(?:(?:is|are|was|were|be|been|being)(?:\s+left)?|remains?|remained|remaining|"
    r"stays?|stayed|staying|keeps?|kept|keeping)\s+"
    r"(?:(?:[a-z]{2,14}ly|both|all|each|just|only|even|now|then|too|so|fairly|pretty|rather|"
    r"still|already|quite|very|almost|nearly|half|partly|partially|wide|widely|slightly|fully|completely)\s+){0,4}"
    r"(?:closed|open|opened)\b|"
    r"\bin\s+the\s+open\b|"
    r"\b(?:from|to|through|at|into|in)\s+(?:a\s+|an\s+)?"
    r"(?:nearly\s+|fully\s+|wide\s+|widely\s+|partly\s+|partially\s+|slightly\s+|completely\s+|half[- ]?)+"
    r"(?:closed|open|opened)\b|"
    r"\b(?:a|an|the|its)\s+(?:(?:nearly|fully|wide|widely|partly|partially|slightly|completely)\s+)?"
    r"(?:open|closed)\s+(?:aperture|position|posture|state|configuration|width|gap|stance)\b|"
    r"(?:\b(?:keeping|keeps|kept|holding|holds|held|leaving|leaves|with)\s+(?:the\s+|its\s+|both\s+)?|"
    r"(?<!\bthe\s)(?<!\bits\s)\bleft\s+(?:the|its|both)\s+)"
    r"(?:(?:left|right)\s+)?(?:grippers?|jaws?|fingers?)\s+"
    r"(?:(?:[a-z]{2,14}ly|nearly|fully|wide|widely|partly|slightly)\s+)?(?:closed|open|opened)\b|"
    r"\b(?:the|an|its)\s+open\s+(?:gripper|jaws?|fingers?|hand|container|box|lid|jar|can|cup|tray|bin|drawer|door|slot|top)\b)",
    re.IGNORECASE,
)
_SPATIAL_PREPOSITION_BEFORE_SIDE_RE = (
    r"(?<!\bto\s)(?<!\btoward\s)(?<!\btowards\s)(?<!\bon\s)(?<!\bat\s)(?<!\bfrom\s)(?<!\bin\s)"
    r"(?<!\bnear\s)(?<!\bbeside\s)(?<!\baround\s)(?<!\binto\s)(?<!\bonto\s)"
    r"(?<!\babove\s)(?<!\bbelow\s)(?<!\bover\s)(?<!\bunder\s)(?<!\bbetween\s)(?<!\bby\s)(?<!\bwith\s)"
)
_JAW_CLOSE_TEXT_RE = re.compile(
    r"(?:(?P<eff_vc>(?:^|[.;,/!?—–]\s*|\b(?:and|then|before|after|while|to|or|but)\s+)"
    r"(?:(?:[a-z]{2,14}ly|very|quite|just|fully|partly|partially|firmly|tightly)\s+){0,2}"
    r"\bclos(?:e|es|ed|ing)\s+(?:(?:up|shut|tight)\s+)?(?:the\s+|its\s+|both\s+)?(?:(?:other|opposite|second|remaining)\s+)?"
    r"(?:(?:left|right)(?:[- ]hand)?\s+)?(?:grippers?|jaws?|fingers?|hands?|claws?|pincers?|ones?)\b(?!'s|s'))"
    r"|(?P<en_close>\b(?:closes|closing)\b"
    r"|(?:^|[.;,/!?—–]\s*)(?:(?:[a-z]{2,14}ly|very|quite|just|fully|partly|partially|firmly|tightly)\s+){0,2}\bclos(?:e|ed)\b"
    r"|\b(?:starts?|started|starting|begins?|began|beginning|continues?|continued|continuing|proceeds?|proceeded)\s+to\s+"
    r"(?:(?:[a-z]{2,14}ly|very|quite|just|fully|partly|partially|firmly|tightly)\s+){0,2}close\b"
    r"|\b(?:and|or|but|then|to)\s+(?:(?:[a-z]{2,14}ly|very|quite|just|then|also|both|all|fully|partly|partially|firmly|tightly)\s+){0,3}clos(?:e|ed)\b"
    r"|\b(?:has|have|had|having|do|does|did|can|could|will|would|may|might|must|should)\s+"
    r"(?:(?:[a-z]{2,14}ly|already|just|then|also|fully|partly|partially|firmly|tightly)\s+){0,2}clos(?:e|ed)\b"
    r"|\b(?:(?:left|right)(?:[- ]hand)?\s+(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|ones?)|"
    + _SPATIAL_PREPOSITION_BEFORE_SIDE_RE
    + r"(?:the|its)\s+(?:left|right)|both\s+(?:arms|hands|grippers|jaws|fingers|ones)|"
    r"grippers?|jaws?|fingers?|hands?|arms?|claws?|pincers?|robot)\b"
    r"(?:\s+(?:[a-z]{2,14}ly|very|quite|just|right|only|even|still|already|almost|nearly|then|also|both|all|"
    r"has|have|had|do|does|did|can|could|will|would|may|might|must|should|to|"
    r"starts?|started|begins?|began|continues?|continued|proceeds?|proceeded)){0,4}\s+"
    r"clos(?:e|ed)\b"
    r"|\bclosed\b(?=\s+(?:(?:up|shut|tight|together|inward)\b|(?:around|onto|over|upon)\b)))"
    r"|\b(?:clamp(?:s|ed|ing)?|pinch(?:es|ed|ing)?|squeez(?:e|es|ed|ing))\b"
    r"|(?<!\bthe\s)(?<!\ba\s)(?<!\ban\s)(?<!\bits\s)\bnarrow(?:s|ed|ing)?\b"
    r"|(?:(?:左|右|双)?(?:夹爪|爪|手指))[^，。；,.]{0,8}(?:闭合|收拢|夹紧|合拢)"
    r"|(?:闭合|收拢|夹紧|合拢)[^，。；,.]{0,6}(?:(?:左|右|双)?(?:夹爪|爪|手指))|夹紧)",
    re.IGNORECASE,
)
_JAW_OPEN_TEXT_RE = re.compile(
    r"(?:(?P<eff_vo>(?:^|[.;,/!?—–]\s*|\b(?:and|then|before|after|while|to|or|but)\s+)"
    r"(?:(?:[a-z]{2,14}ly|very|quite|just|fully|partly|partially)\s+){0,2}"
    r"\bopen(?:s|ed|ing)?\s+(?:(?:up|wide)\s+)?(?:the\s+|its\s+|both\s+)?(?:(?:other|opposite|second|remaining)\s+)?"
    r"(?:(?:left|right)(?:[- ]hand)?\s+)?(?:grippers?|jaws?|fingers?|hands?|ones?)\b(?!'s|s'))"
    r"|(?P<lex_open>\b(?:releas(?:e|es|ed|ing)|widen(?:s|ed|ing)?)\b)"
    r"|(?P<en_open>\b(?:opens|opened|opening)\b"
    r"|\b(?:starts?|started|starting|begins?|began|beginning|continues?|continued|continuing|proceeds?|proceeded)\s+to\s+"
    r"(?:(?:[a-z]{2,14}ly|very|quite|just|fully|partly|partially|wide|widely|halfway)\s+){0,2}open\b"
    r"|\b(?:and|or|but|then)\s+(?:(?:[a-z]{2,14}ly|very|quite|just|then|also|both|all|fully|partly|partially|wide|widely|halfway)\s+){0,3}open\b"
    r"|\b"
    + _JAW_DYNAMIC_SPREAD_OPEN_PHRASE
    + r"|\b(?:(?:left|right)(?:[- ]hand)?\s+(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|ones?)|"
    + _SPATIAL_PREPOSITION_BEFORE_SIDE_RE
    + r"(?:the|its)\s+(?:left|right)|both\s+(?:arms|hands|grippers|jaws|fingers|ones)|"
    r"grippers?|jaws?|fingers?|hands?)\b"
    r"(?:\s+(?:[a-z]{2,14}ly|very|quite|just|right|only|even|still|already|almost|nearly|then|also|both|all|"
    r"do|does|did|can|could|will|would|may|might|must|should|to|"
    r"starts?|started|begins?|began|continues?|continued|proceeds?|proceeded)){0,4}\s+"
    r"(?:" + _JAW_DYNAMIC_SPREAD_OPEN_PHRASE + r"|open(?:s|ed|ing)?\b))"
    r"|(?P<zh_open>(?:(?:左|右|双)?(?:夹爪|爪|手指))[^，。；,.]{0,8}(?:张开|松开|打开|放开)"
    r"|(?:张开|松开|打开|放开)[^，。；,.]{0,6}(?:(?:左|右|双)?(?:夹爪|爪|手指))))",
    re.IGNORECASE,
)


# Strip spatial noun modifiers ("the lower shelf", "upper rack") before matching vertical motion claims
_SPATIAL_VERTICAL_NOUN_RE = re.compile(
    r"\b(?:(?:the|a|an|its|this|that)\s+)?(?:lower|upper|higher)\s+"
    r"(?:shelf|shelves|tray|rack|bin|drawer|tier|edge|rim|part|half|side|surface|corner|level|jaw|finger|pad|lip|section|area|zone|platform|holder|box|slot)\b",
    re.IGNORECASE,
)


Z_UP_TEXT_RE = re.compile(
    r"(?:\b(?:lifts?|lifted|lifting|raises?|raised|raising|rises?|risen|rising|rose|elevates?|elevated|elevating|ascends?|ascended|ascending)\b"
    r"|\beas(?:e|es|ed|ing)\s+up(?:ward)?\b"
    r"|\b(?:mov(?:e|es|ed|ing)|shifts?|shifted|shifting|continu(?:e|es|ed|ing))\s+(?:[^.;]{0,48}?\s+)?(?<!\bface\s)(?<!\bside\s)(?<!\bline\s)(?<!\bset\s)(?<!\bclose\s)up(?:ward)?\b"
    r"|\b(?:left|right|forward|back(?:ward)?|nearer|farther|inward|outward)\s+and\s+up(?:ward)?\b"
    r"|\bupward\b|向上抬|抬升|提起)",
    re.IGNORECASE,
)
Z_DOWN_TEXT_RE = re.compile(
    r"(?:(?<!\bthe\s)(?<!\ba\s)(?<!\ban\s)(?<!\bits\s)(?<!\bthis\s)(?<!\bthat\s)\b(?:lowers|lowering|lowered|lower)\b"
    r"|\b(?:descends?|descended|descending|dips?|dipped|dipping)\b"
    r"|\b(?:drops?|dropped|dropping|press(?:es|ed|ing)?|mov(?:e|es|ed|ing)|shifts?|shifted|shifting|continu(?:e|es|ed|ing))\s+(?:[^.;]{0,48}?\s+)?(?<!\bupside\s)(?<!\bface\s)down(?:ward)?\b"
    r"|\b(?:left|right|forward|back(?:ward)?|nearer|farther|inward|outward)\s+and\s+down(?:ward)?\b"
    r"|\bdownward\b|下压|下降|向下放)",
    re.IGNORECASE,
)
_ELLIPTICAL_ARM_VERB_AHEAD_RE = (
    r"(?=\s+(?:(?:[a-z]{2,14}ly|very|quite|just|right|only|even|almost|nearly|fully|partly|"
    r"wide|halfway|now|first|next|soon|later|then|also|still|already|both|all|never|cannot|not)\s+){0,3}"
    r"(?:"
    + _JAW_DYNAMIC_SPREAD_OPEN_PHRASE
    + r"|open(?:s|ed|ing)?\b"
    + r"|clos(?:e|es|ed|ing)\b|(?:releas(?:e|es|ed|ing)|clamp(?:s|ed|ing)?|"
    r"pinch(?:es|ed|ing)?|squeez(?:e|es|ed|ing)|narrow(?:s|ed|ing)?|widen(?:s|ed|ing)?|"
    r"pull(?:s|ed|ing)?|push(?:es|ed|ing)?|slid(?:e|es|ing)?|pr(?:y|ies|ied|ying)|"
    r"lifts?|lifted|lifting|lowers?|lowered|lowering|raises?|raised|raising|"
    r"rises?|rose|rising|descends?|descended|descending|moves?|moved|moving|"
    r"hovers?|hovered|hovering|holds?|held|holding|grasps?|grasped|grasping|reaches?|reached|reaching|"
    r"starts?|started|begins?|began|continues?|continued|keeps?|kept|"
    r"remains?|remained|stays?|stayed|is|are|was|were|has|have|had|do|does|did|can|could|will|would)\b))"
)
LEFT_ARM_SUBJECT_RE = re.compile(
    r"\b(?:left\s+(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|ones?)|left[- ]hand\s+grippers?)\b|"
    + _SPATIAL_PREPOSITION_BEFORE_SIDE_RE
    + r"\b(?:the|its)\s+left\b"
    + _ELLIPTICAL_ARM_VERB_AHEAD_RE
    + r"|左(?:臂|手|夹爪|爪|腕|侧(?:那只|一侧))",
    re.IGNORECASE,
)
RIGHT_ARM_SUBJECT_RE = re.compile(
    r"\b(?:right\s+(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|ones?)|right[- ]hand\s+grippers?)\b|"
    + _SPATIAL_PREPOSITION_BEFORE_SIDE_RE
    + r"\b(?:the|its)\s+right\b"
    + _ELLIPTICAL_ARM_VERB_AHEAD_RE
    + r"|右(?:臂|手|夹爪|爪|腕|侧(?:那只|一侧))",
    re.IGNORECASE,
)
BOTH_ARMS_SUBJECT_RE = re.compile(
    r"\bboth\s+(?:arms|hands|grippers|wrists)\b|双(?:臂|手|爪)|两只(?:手臂|机械臂|夹爪)",
    re.IGNORECASE,
)
_UNICODE_APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u201b\u02bc`´]")
_ARM_NP_AHEAD_RE = (
    r"(?:with\s+)?(?:(?:the|its)\s+)?(?:(?:left|right)(?:[- ]hand)?\s+"
    r"(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|ones?)|"
    r"both\s+(?:arms|hands|grippers|jaws|fingers|wrists))\b|"
    r"(?:the|its)\s+(?:left|right)\b" + _ELLIPTICAL_ARM_VERB_AHEAD_RE + r"|"
    r"(?:(?:slowly|gradually|gently|slightly|quickly|firmly)\s+)?"
    r"(?:open(?:s|ed|ing)?|clos(?:e|es|ed|ing)|releas(?:e|es|ed|ing)|clamp(?:s|ed|ing)?|"
    r"pinch(?:es|ed|ing)?|squeez(?:e|es|ed|ing)|narrow(?:s|ed|ing)?|widen(?:s|ed|ing)?|"
    r"lifts?|lifted|lifting|lowers?|lowered|lowering|raises?|raised|raising|"
    r"rises?|rose|rising|descends?|descended|descending|moves?|moved|moving)\s+"
    r"(?:(?:the|its)\s+)?(?:(?:left|right)(?:[- ]hand)?|both)\s+"
    r"(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|ones?)\b|"
    r"(?:缓慢|逐渐|慢慢|轻轻|快速)?(?:张开|松开|打开|放开|闭合|收拢|夹紧|合拢|抬升|抬起|下降|下压)?"
    r"(?:左|右|双)(?:臂|手|夹爪|爪|腕|侧(?:那只|一侧))"
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.;—–]+|\b(?:while|whereas)\b|"
    r",\s*(?:(?:and|but|or|so)\s+)?(?:(?:then|next|meanwhile|simultaneously)\s+)?(?="
    + _ARM_NP_AHEAD_RE
    + r")|"
    r"\s+\b(?:and\s+then|and|but|or|then|before|after|as|when|until|once|so|followed\s+by|with)\s+(?="
    + _ARM_NP_AHEAD_RE
    + r")|"
    r"，|；|。|(?:同时|然后|随后|接着|再|后|而|并)(?=(?:缓慢|逐渐|慢慢|轻轻|快速)?(?:张开|松开|打开|放开|闭合|收拢|夹紧|合拢|抬升|抬起|下降|下压)?(?:左|右|双)))",
    re.IGNORECASE,
)
_SECOND_ARM_NP_RE = re.compile(
    r"(?:(?:the|its)\s+)?(?:left|right)(?:[- ]hand)?\s+"
    r"(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|ones?)\b|"
    + _SPATIAL_PREPOSITION_BEFORE_SIDE_RE
    + r"\b(?:the|its)\s+(?:left|right)\b"
    + _ELLIPTICAL_ARM_VERB_AHEAD_RE
    + r"|"
    r"(?:左|右)(?:臂|手|夹爪|爪|腕|侧(?:那只|一侧))",
    re.IGNORECASE,
)
_NEGATED_JAW_CLAIM_RE = re.compile(
    r"(?:\b(?:cannot|(?:does|do|did|is|are|was|were|has|have|had|will|would|can|could|should|may|might|must)\s+not|"
    r"(?:doesn|don|didn|isn|aren|wasn|weren|hasn|haven|hadn|won|wouldn|can|couldn|shouldn|mustn)'t|"
    r"without|rather\s+than|never|not|neither|nor|hardly|barely|scarcely|unable\s+to|fails?\s+to|failed\s+to|refuses?\s+to|avoids?|stops?\s+from)\b"
    r"(?:\s+(?:to|ever|further|fully|completely|yet|still|quite|even|really|actually|at\s+all|[a-z]{2,14}ly|"
    r"starts?|started|starting|begins?|began|beginning|tries|tried|trying|try|attempts?|attempted|attempting|"
    r"continues?|continued|continuing|manages?|managed|needs?|needed)){0,3}\s+"
    r"(?:"
    + _JAW_DYNAMIC_SPREAD_OPEN_PHRASE
    + r"|(?:clos(?:e|es|ed|ing|ure)|open(?:s|ed|ing)?|releas(?:e|es|ed|ing)|"
    r"clamp(?:s|ed|ing)?|pinch(?:es|ed|ing)?|squeez(?:e|es|ed|ing)|"
    r"narrow(?:s|ed|ing)?|widen(?:s|ed|ing)?)\b)|"
    r"\bno\s+(?:(?:additional|further|subsequent|appreciable|measurable|visible|clear|actual|real|jaw|gripper|finger|object|target|shelf|insertion|placement|contact|transport)\s+|(?:or|and)\s+){0,4}"
    r"(?:clos(?:e|es|ed|ing|ure)|open(?:s|ed|ing)?|releas(?:e|es|ed|ing)|"
    r"clamp(?:s|ed|ing)?|pinch(?:es|ed|ing)?|squeez(?:e|es|ed|ing)|"
    r"narrow(?:s|ed|ing)?|widen(?:s|ed|ing)?)\b|"
    r"(?:不|未|没有|并未|并不|无需|不再|无法|不能)[^，。；,.]{0,5}(?:闭合|收拢|夹紧|合拢|张开|松开|打开|放开)(?:夹爪)?|"
    r"(?:左|右|双)?(?:夹爪|爪)(?:不|未|没有|并未|并不|不再|无法|不能)[^，。；,.]{0,5}(?:闭合|收拢|夹紧|合拢|张开|松开|打开|放开))",
    re.IGNORECASE,
)
_PRIOR_PARTICIPLE_JAW_OBJ_RE = re.compile(
    r"\b(?:already|previously|earlier|newly|recently)[-\s]+"
    r"(?:released|opened|closed|grasped|clamped|pinched)\s+"
    r"(?!(?:jaws?|grippers?|fingers?|arms?|hands?|aperture)\b)[a-z][a-z0-9_-]*\b",
    re.IGNORECASE,
)
_NOMINAL_NARROW_PART_RE = re.compile(
    r"(?:\b(?:a|an|the|its|their|this|that)\s+|[a-z][a-z0-9_-]*'s\s+)"
    r"narrow\s+(?:jaw\s+opening|waists?|necks?|rims?|collars?|handles?|stems?|slots?|gaps?|channels?|"
    r"tips?|bases?|body|bodies|edges?|ends?|parts?|sections?|portions?|openings?|mouths?)\b",
    re.IGNORECASE,
)
STRICT_POST_Z_PHRASE_FOLLOW_RE = (
    r"(?=\s*(?:[.,;]|$|\b(?:farther|further|nearer|closer|"
    r"and|or|but|then|while|as|when|before|after|until|during|through|"
    r"at|in|on|to|toward|towards|from|with|without)\b))"
)
AFTER_SLIGHTLY_FOLLOW_RE = (
    r"(?=\s*(?:[.,;]|$|\b(?:farther|further|nearer|closer|left|right|forward|"
    r"back(?:wards?)?|inwards?|outwards?|"
    r"and|or|but|then|while|as|when|before|after|until|during|through|"
    r"at|in|on|to|toward|towards|from|with|without)\b))"
)
STRICT_INTRANSITIVE_Z_TAIL_RE = (
    r"(?=\s*(?:[.,;]|$|"
    r"\b(?:slightly|gently|slowly)\b" + AFTER_SLIGHTLY_FOLLOW_RE + r"|"
    r"\ba\s+little\b" + STRICT_POST_Z_PHRASE_FOLLOW_RE + r"))"
)
EFFECTOR_VERB_PREFIX_RE = (
    r"((?:^|[.;]\s*)"
    r"(?:(?:the|its)\s+(?:(?:left|right)\s+)?(?:arm|hand|gripper|jaws?|fingers?|wrist|end[- ]effector)\s+|it\s+|then\s+)?|"
    r"(?:,\s*then\s+|\band\s+then\s+|\bwhile\s+))"
)
NEGATION_GUARD_RE = re.compile(
    r"\b(?:cannot|not|never|no|without|neither|nor|hardly|barely|unable|instead\s+of|rather\s+than)\b|"
    r"\w+n't\b|(?:不|未|没|无)(?:曾|再|会)?(?:下降|下压|上升|抬升)",
    re.IGNORECASE,
)
RELATIVE_PRONOUN_GUARD_RE = re.compile(
    r"\b(?:which|that|who|whom|whose|whereby|where)\b",
    re.IGNORECASE,
)
_NON_EFFECTOR_DETERMINER_NP_RE = re.compile(
    r"\b(?:the|a|an|its|their|this|that|these|those)\s+"
    r"(?!(?:(?:left|right)(?:[- ]hand)?\s+)?(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?)\b)"
    r"(?!(?:(?:small|slight|brief|minor|gentle|further|additional|little|steeper|steep|unchanged)\s+)*"
    r"(?:(?:leftward|rightward|forward|backward|inward|outward|upward|downward)\s+)?"
    r"(?:correction|adjustment|shift|motion|movement|turn|rotation|withdrawal|pause|end|front|back|side|aperture|change|grade|opening|closure|lift|descent|ascent)\b)"
    r"[a-z]{2,}",
    re.IGNORECASE,
)
PURE_EFFECTOR_KINEMATIC_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "its",
        "and",
        "or",
        "but",
        "then",
        "while",
        "as",
        "after",
        "before",
        "during",
        "through",
        "throughout",
        "from",
        "to",
        "toward",
        "towards",
        "into",
        "at",
        "in",
        "on",
        "of",
        "with",
        "for",
        "most",
        "more",
        "little",
        "less",
        "again",
        "still",
        "arm",
        "arms",
        "hand",
        "hands",
        "gripper",
        "grippers",
        "jaw",
        "jaws",
        "finger",
        "fingers",
        "wrist",
        "wrists",
        "end",
        "effector",
        "effectors",
        "move",
        "moves",
        "moved",
        "moving",
        "shift",
        "shifts",
        "shifted",
        "shifting",
        "continue",
        "continues",
        "continued",
        "continuing",
        "turn",
        "turns",
        "turned",
        "turning",
        "rotate",
        "rotates",
        "rotated",
        "rotating",
        "rise",
        "rises",
        "rose",
        "risen",
        "rising",
        "ascend",
        "ascends",
        "ascended",
        "ascending",
        "lift",
        "lifts",
        "lifted",
        "lifting",
        "lower",
        "lowers",
        "lowered",
        "lowering",
        "descend",
        "descends",
        "descended",
        "descending",
        "dip",
        "dips",
        "dipped",
        "dipping",
        "ease",
        "eases",
        "eased",
        "easing",
        "hover",
        "hovers",
        "hovered",
        "hovering",
        "hold",
        "holds",
        "held",
        "holding",
        "remain",
        "remains",
        "remained",
        "remaining",
        "stay",
        "stays",
        "stayed",
        "staying",
        "withdraw",
        "withdraws",
        "withdrew",
        "withdrawing",
        "retreat",
        "retreats",
        "retreated",
        "retreating",
        "advance",
        "advances",
        "advanced",
        "advancing",
        "extend",
        "extends",
        "extended",
        "extending",
        "retract",
        "retracts",
        "retracted",
        "retracting",
        "finish",
        "finishes",
        "finished",
        "finishing",
        "begin",
        "begins",
        "began",
        "beginning",
        "start",
        "starts",
        "started",
        "starting",
        "reach",
        "reaches",
        "reached",
        "reaching",
        "open",
        "opens",
        "opened",
        "opening",
        "close",
        "closes",
        "closed",
        "closing",
        "narrow",
        "narrows",
        "narrowed",
        "narrowing",
        "widen",
        "widens",
        "widened",
        "widening",
        "left",
        "right",
        "leftward",
        "rightward",
        "forward",
        "forwards",
        "back",
        "backward",
        "backwards",
        "inward",
        "inwards",
        "outward",
        "outwards",
        "up",
        "upward",
        "upwards",
        "down",
        "downward",
        "downwards",
        "straight",
        "level",
        "vertical",
        "vertically",
        "horizontal",
        "horizontally",
        "lateral",
        "laterally",
        "farther",
        "further",
        "nearer",
        "closer",
        "away",
        "front",
        "side",
        "height",
        "posture",
        "pose",
        "slightly",
        "slight",
        "small",
        "minor",
        "brief",
        "briefly",
        "gently",
        "gentle",
        "slowly",
        "slow",
        "gradually",
        "gradual",
        "steadily",
        "steady",
        "smoothly",
        "smooth",
        "steeply",
        "steeper",
        "steep",
        "nearly",
        "almost",
        "fully",
        "completely",
        "widely",
        "partly",
        "partially",
        "unchanged",
        "additional",
        "aperture",
        "change",
        "correction",
        "adjustment",
        "motion",
        "movement",
        "withdrawal",
        "descent",
        "ascent",
        "closure",
    }
)
MAJOR_Z_CLAUSE_SEP_RE = re.compile(
    r"(?:[.;!?]+|\b(?:while|whereas|as|when|where|because|since|although|though|if|unless)\b)",
    re.IGNORECASE,
)
EFFECTOR_NOUN_IN_CLAUSE_RE = re.compile(
    r"\b(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|effectors?)\b",
    re.IGNORECASE,
)
TRANSITIVE_EFFECTOR_OBJECT_RE = re.compile(
    r"\b(?:moves?|moved|moving|shifts?|shifted|shifting|lowers?|lowered|lowering|"
    r"lifts?|lifted|lifting|dips?|dipped|dipping|turns?|turned|turning|"
    r"rotates?|rotated|rotating|holds?|held|holding)\s+"
    r"(?:(?:the|a|an|its|this|that)\s+(?:(?:left|right)(?:[- ]hand)?\s+)?"
    r"(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|end[- ]effectors?|effectors?)|"
    r"it|them|this|that|one|ones)\b",
    re.IGNORECASE,
)
CLAUSE_INITIAL_SUBJECT_IT_RE = re.compile(
    r"^\s*it\s+(?:rises|rose|risen|ascends|ascended|lowers|lowered|descends|descended|"
    r"dips|dipped|moves|moved|shifts|shifted|continues|continued|turns|turned|rotates|rotated|"
    r"eases|eased|hovers|hovered|remains|remained|stays|stayed|withdraws|withdrew|"
    r"retreats|retreated|advances|advanced|extends|extended|retracts|retracted|"
    r"opens|opened|closes|closed|narrows|narrowed|widens|widened|"
    r"holds\s+(?:height|posture|pose))\b",
    re.IGNORECASE,
)
ANY_IT_WORD_RE = re.compile(r"\bit\b", re.IGNORECASE)
ENGLISH_WORD_RE = re.compile(r"[A-Za-z]+")
_PREP_NOMINAL_MOTION_RE = re.compile(
    r"\b(?:of|during|through|throughout|after|before|from|into|onto|toward|towards|"
    r"across|along|around|over|under|above|below|near|beside|within|between|without|with|for|at|in|on|by)\s+"
    r"(?:(?:the|a|an|this|that|its|each)\s+)?"
    r"(?:lift|drop|rise|descent|dip|fall|lower)\b",
    re.IGNORECASE,
)
_VERTICAL_ACTION_VERB_RE = re.compile(
    r"(?:\b(?:drops?|dropped|dropping|descends?|descended|descending|falls?|fell|falling|"
    r"lowers?|lowered|lowering|dips?|dipped|dipping|rises?|rose|rising|risen|"
    r"lifts?|lifted|lifting|raises?|raised|raising|elevates?|elevated|elevating|"
    r"ascends?|ascended|ascending)\b|"
    r"(?<!\ba\s)(?<!\ban\s)(?<!\bthe\s)(?<!\bslight\s)(?<!\bsmall\s)"
    r"\b(?:moves?|moved|moving|slides?|slid|sliding|shifts?|shifted|shifting|"
    r"rolls?|rolled|rolling|tips?|tipped|tipping|tilts?|tilted|tilting|"
    r"slips?|slipped|slipping|settles?|settled|settling|swings?|swung|swinging|"
    r"glides?|glided|gliding|travels?|traveled|traveling|continues?|continued|continuing|"
    r"goes|went|going|comes?|came|coming|tumbles?|tumbled|tumbling|sinks?|sank|sinking)\b"
    r"(?:(?![.;]|,\s*(?:and|but|or|then|while|as|[a-z]+ing)\b).){0,48}?"
    r"\b(?<!\bupside\s)(?<!\bface\s)(?<!\bside\s)(?:up|upwards?|down|downwards?)\b)",
    re.IGNORECASE,
)
_CLAUSE_PREFIX_BOUNDARY_RE = re.compile(
    r"(?:[.;,]+|\b(?:as|while|when|where|after|before|until|once|because|since|so|"
    r"whereas|although|though|if|unless|causing|letting|allowing|making|leaving|and|but|or|then)\b)",
    re.IGNORECASE,
)
_SUBJECT_TRAILING_MOD_RE = re.compile(
    r"(?:\s+\b(?:is|are|was|were|has|have|had|be|been|being|to|"
    r"slowly|gradually|slightly|gently|briefly|quickly|rapidly|steadily|smoothly|"
    r"quietly|suddenly|immediately|further|farther|again|still|also|just|only|then|now|"
    r"nearly|almost|partially|partly|fully|completely)\b)+\s*$",
    re.IGNORECASE,
)
_EFFECTOR_HEAD_NOUN_RE = re.compile(
    r"\b(?:arms?|hands?|grippers?|jaws?|fingers?|wrists?|effectors?)$",
    re.IGNORECASE,
)
WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def normalize_apostrophes(text: str) -> str:
    return _UNICODE_APOSTROPHE_RE.sub("'", text)


_JAW_POST_TOKEN_RE = re.compile(
    r"\[[a-z_]+\]|\d+(?:\.\d+)?|[A-Za-z0-9][A-Za-z0-9_'\u2010\u2011-]*|[.,;!?()\[\]/]"
)
_NUMERIC_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?$")
_NON_ADVERB_LY_NOUNS: frozenset[str] = frozenset(
    {"supply", "assembly", "family", "belly", "jelly", "lily", "ally", "rally", "tally"}
)


def _mask_attributive_jaw_adj(text: str) -> str:
    """Mask prenominal `the open/closed <N>` while preserving bimanual elliptical arm clauses (`and the right open twice`, `and the right open fast`)."""

    def _repl(m: re.Match[str]) -> str:
        prefix_g = m.group(1)
        next_w = m.group(3)
        next_low = next_w.lower()
        if _ELLIPTICAL_ARM_ATTR_PREFIX_RE.match(
            prefix_g
        ) and _CLAUSE_SUBJECT_PRE_BOUNDARY_RE.search(text[: m.start()]):
            return m.group(0)
        if next_low in _NON_HEAD_NOUN_WORDS:
            return m.group(0)
        if (
            next_low.endswith("ly")
            and len(next_low) >= 4
            and next_low not in _NON_ADVERB_LY_NOUNS
        ):
            return m.group(0)
        if next_low.endswith("ing") and len(next_low) >= 6:
            return m.group(0)
        after_next = text[m.end() + 1 + len(next_w) :]
        if next_low == "right" and _RIGHT_ADVERB_FOLLOW_RE.match(after_next):
            return m.group(0)
        if next_low in {"fast", "slow", "hard"} and (
            not after_next.strip() or after_next.lstrip()[0] in ".,;!?"
        ):
            return m.group(0)
        return f"{prefix_g}[static_jaw_adj]"

    return _ATTRIBUTIVE_JAW_ADJ_CANDIDATE_RE.sub(_repl, text)


def _is_adverbial_ly_word(low: str) -> bool:
    return low.endswith("ly") and len(low) >= 4 and low not in _NON_ADVERB_LY_NOUNS


def _strip_trailing_result_state_mods(words: list[str]) -> list[str]:
    out = list(words)
    changed = True
    while changed and out:
        changed = False
        if len(out) >= 3 and tuple(out[-3:]) == ("all", "the", "way"):
            out = out[:-3]
            changed = True
        elif len(out) >= 2 and tuple(out[-2:]) in {("a", "little"), ("a", "bit")}:
            out = out[:-2]
            changed = True
        elif out[-1] in _RESULT_PRE_STATE_MOD_WORDS or _is_adverbial_ly_word(out[-1]):
            out.pop()
            changed = True
    return out


_EXTERNAL_OBJ_LOCATIVE_SINGLE_PREPS: frozenset[str] = frozenset(
    {
        "of",
        "on",
        "in",
        "at",
        "near",
        "nearby",
        "beside",
        "above",
        "below",
        "over",
        "under",
        "underneath",
        "beneath",
        "behind",
        "inside",
        "outside",
        "within",
        "between",
        "among",
        "across",
        "along",
        "alongside",
        "against",
        "around",
        "by",
        "from",
        "with",
        "without",
        "holding",
        "containing",
        "carrying",
        "supporting",
        "covering",
        "facing",
        "touching",
        "contacting",
        "surrounding",
        "flanking",
        "blocking",
        "bearing",
        "housing",
        "[spatial_close]",
    }
)
_EXTERNAL_OBJ_COMPOUND_PREPS: tuple[tuple[str, ...], ...] = (
    ("to", "the", "left", "of"),
    ("to", "the", "right", "of"),
    ("at", "the", "top", "of"),
    ("at", "the", "bottom", "of"),
    ("in", "the", "middle", "of"),
    ("in", "the", "center", "of"),
    ("in", "front", "of"),
    ("on", "top", "of"),
    ("next", "to"),
    ("adjacent", "to"),
    ("closest", "to"),
    ("closer", "to"),
    ("prior", "to"),
    ("relative", "to"),
    ("close", "to"),
    ("out", "of"),
    ("away", "from"),
    ("apart", "from"),
    ("across", "from"),
    ("left", "of"),
    ("right", "of"),
)
_PP_FORBIDDEN_WORDS: frozenset[str] = frozenset(
    {
        "but",
        "nor",
        "so",
        "yet",
        "then",
        "while",
        "whereas",
        "as",
        "when",
        "whenever",
        "where",
        "wherever",
        "before",
        "after",
        "until",
        "till",
        "once",
        "since",
        "because",
        "although",
        "though",
        "if",
        "unless",
        "whether",
        "than",
        "now",
        "soon",
        "later",
        "afterward",
        "afterwards",
        "thereafter",
        "meanwhile",
        "also",
        "too",
        "opens",
        "closes",
        "widens",
        "narrows",
        "clamps",
        "pinches",
        "squeezes",
        "releases",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "may",
        "might",
        "must",
        "should",
    }
)
_SPATIAL_PP_OBJECT_NOUNS: frozenset[str] = frozenset(
    {"left", "right", "left-hand", "right-hand"}
)
_TEMPORAL_NON_OBJECT_HEADS: frozenset[str] = frozenset(
    {
        "pause",
        "moment",
        "moments",
        "second",
        "seconds",
        "millisecond",
        "milliseconds",
        "minute",
        "minutes",
        "instant",
        "delay",
        "wait",
        "interval",
        "while",
    }
)
_PREVERBAL_TIME_AND_FOCUS_ADVS: frozenset[str] = frozenset(
    {
        "now",
        "then",
        "first",
        "next",
        "soon",
        "later",
        "afterward",
        "afterwards",
        "thereafter",
        "meanwhile",
        "already",
        "still",
        "yet",
        "again",
        "once",
        "twice",
        "also",
        "too",
        "just",
        "only",
        "merely",
        "simply",
        "even",
        "almost",
        "nearly",
        "barely",
        "hardly",
        "scarcely",
        "ever",
        "always",
        "both",
        "all",
        "each",
        "together",
        "further",
        "farther",
    }
)
_PREVERBAL_FINITE_AUX_WORDS: frozenset[str] = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "having",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
    }
)
_PREVERBAL_MODAL_OR_DO_WORDS: frozenset[str] = frozenset(
    {
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
    }
)
_PREVERBAL_ASPECTUAL_VERBS: frozenset[str] = frozenset(
    {
        "start",
        "starts",
        "started",
        "starting",
        "begin",
        "begins",
        "began",
        "beginning",
        "continue",
        "continues",
        "continued",
        "continuing",
        "proceed",
        "proceeds",
        "proceeded",
        "proceeding",
        "try",
        "tries",
        "tried",
        "trying",
        "attempt",
        "attempts",
        "attempted",
        "attempting",
        "manage",
        "manages",
        "managed",
        "managing",
        "seem",
        "seems",
        "seemed",
        "appear",
        "appears",
        "appeared",
        "tend",
        "tends",
        "tended",
        "get",
        "gets",
        "got",
        "getting",
        "become",
        "becomes",
        "became",
        "becoming",
    }
)
_CLAUSE_INITIAL_TIME_ADVS: frozenset[str] = frozenset(
    {
        "then",
        "soon",
        "now",
        "next",
        "first",
        "later",
        "afterward",
        "afterwards",
        "thereafter",
        "meanwhile",
        "shortly",
        "momentarily",
        "immediately",
        "suddenly",
        "gradually",
        "eventually",
        "finally",
        "subsequently",
        "simultaneously",
        "also",
    }
)
_PREP_DEGREE_MOD_WORDS: frozenset[str] = frozenset(
    {
        "directly",
        "right",
        "just",
        "immediately",
        "slightly",
        "straight",
        "well",
        "far",
        "deep",
    }
)
_COPULA_BE_AUX_WORDS: frozenset[str] = frozenset(
    {"is", "are", "was", "were", "be", "been", "being"}
)


def _strip_leading_clause_time_adverbs(words: list[str]) -> list[str]:
    """Strip clause-initial temporal/discourse adverbs (`and soon the door closes`, `and now close`) without stripping NP determiners (`both`, `all`, `each`)."""
    idx = 0
    while idx < len(words):
        w = words[idx]
        if w in _CLAUSE_INITIAL_TIME_ADVS:
            idx += 1
            continue
        if (
            _is_adverbial_ly_word(w)
            and (idx + 1) < len(words)
            and (
                words[idx + 1]
                in (_JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"})
                or words[idx + 1] in _BARE_OPENABLE_OBJECT_NOUNS
                or words[idx + 1] in _CLAUSE_INITIAL_TIME_ADVS
            )
        ):
            idx += 1
            continue
        break
    return words[idx:]


_RESULTATIVE_STATE_PLACEHOLDERS: frozenset[str] = frozenset(
    {"[resultative_obj_state]", "[resultative_ing_state]"}
)
_SEMANTIC_VP_PLACEHOLDERS: frozenset[str] = _RESULTATIVE_STATE_PLACEHOLDERS | frozenset(
    {
        "[static_jaw]",
        "[negated_jaw]",
        "[external_obj_clause]",
    }
)


def _strip_preverbal_aux_and_adverbs(
    words: list[str],
) -> tuple[list[str], bool, bool, bool]:
    """Strip pre-verbal temporal/focus/manner adverbs, auxiliaries, and aspectual catenatives from the right of `words`, preserving semantic VP placeholders (`[resultative_obj_state]`) so relative-clause auxiliaries (`that are [resultative_obj_state] close`) never leak into the main clause."""
    out = [
        w
        for w in words
        if w
        in ({"[spatial_close]", "[spatial_landmark_arm]"} | _SEMANTIC_VP_PLACEHOLDERS)
        or not (w.startswith("[") and w.endswith("]"))
    ]
    has_aux_or_aspect = False
    licenses_bare_verb = False
    saw_to = False
    saw_copula_be = False
    while out:
        tail_w = out[-1]
        if tail_w in _SEMANTIC_VP_PLACEHOLDERS:
            break
        if tail_w == "to":
            licenses_bare_verb = True
            saw_to = True
            out.pop()
        elif tail_w in _PREVERBAL_FINITE_AUX_WORDS:
            has_aux_or_aspect = True
            if tail_w in _PREVERBAL_MODAL_OR_DO_WORDS:
                licenses_bare_verb = True
            if tail_w in _COPULA_BE_AUX_WORDS and not saw_to:
                saw_copula_be = True
            out.pop()
        elif tail_w in _PREVERBAL_ASPECTUAL_VERBS:
            has_aux_or_aspect = True
            out.pop()
        elif tail_w in _PREVERBAL_TIME_AND_FOCUS_ADVS or _is_adverbial_ly_word(tail_w):
            out.pop()
        else:
            break
    return out, has_aux_or_aspect, licenses_bare_verb, saw_copula_be


def _split_np_core_and_locative_pps(
    words: list[str],
    *,
    single_preps: frozenset[str],
    max_pps: int = 3,
) -> tuple[list[str], list[tuple[tuple[str, ...], list[str]]] | None]:
    """Split NP tokens into `core_words` + `0..max_pps` post-nominal locative PPs, supporting pre-prepositional modifiers (`directly below`), `[spatial_landmark_arm]`, and coordinated PPs (`above the tray and below the handle`)."""
    core_words: list[str] = []
    pp_segments: list[tuple[tuple[str, ...], list[str]]] = []
    cur_bucket = core_words
    i = 0
    while i < len(words):
        if words[i] == "[spatial_landmark_arm]":
            if pp_segments and len(cur_bucket) >= 2 and cur_bucket[-1] in {"and", "or"}:
                cur_bucket.pop()
            pp_segments.append((("above",), ["tray"]))
            if len(pp_segments) > max_pps:
                return [], None
            i += 1
            continue
        matched_prep: tuple[str, ...] | None = None
        prep_step = 0
        if cur_bucket:
            look_i = i
            has_prep_mod = False
            if words[i] in _PREP_DEGREE_MOD_WORDS and (i + 1) < len(words):
                look_i = i + 1
                has_prep_mod = True
            for cp in _EXTERNAL_OBJ_COMPOUND_PREPS:
                if tuple(words[look_i : look_i + len(cp)]) == cp:
                    matched_prep = cp
                    prep_step = (look_i - i) + len(cp)
                    break
            if matched_prep is None and words[look_i] in single_preps:
                matched_prep = (words[look_i],)
                prep_step = (look_i - i) + 1
            if matched_prep is None and has_prep_mod:
                prep_step = 0
        if matched_prep is not None:
            if pp_segments and len(cur_bucket) >= 2 and cur_bucket[-1] in {"and", "or"}:
                cur_bucket.pop()
            new_bucket: list[str] = []
            pp_segments.append((matched_prep, new_bucket))
            if len(pp_segments) > max_pps:
                return [], None
            cur_bucket = new_bucket
            i += prep_step
            continue
        cur_bucket.append(words[i])
        i += 1
    return core_words, pp_segments


def _parse_external_obj_np(
    det_low: str, raw_words: list[str]
) -> tuple[bool, str, bool]:
    """Parse an external-object NP body with optional post-nominal locative/partitive PPs (`the drawer on the left`, `the doors directly below the gripper`, `sliding doors`), returning `(is_valid, core_head, is_plural)`."""
    words = [
        w
        for w in raw_words
        if w == "[spatial_close]" or not (w.startswith("[") and w.endswith("]"))
    ]
    if (
        len(words) >= 2
        and words[0] == "of"
        and det_low
        in {
            "both",
            "all",
            "each",
            "either",
            "neither",
            "some",
            "any",
            "most",
            "half",
            "part",
            "rest",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "several",
            "many",
            "multiple",
        }
    ):
        words = words[1:]
        if words and words[0] in {"the", "its", "their", "these", "those"}:
            words = words[1:]
    if not words or len(words) > 18:
        return False, "", False

    core_words, pp_segments = _split_np_core_and_locative_pps(
        words, single_preps=_EXTERNAL_OBJ_LOCATIVE_SINGLE_PREPS, max_pps=3
    )
    if pp_segments is None:
        return False, "", False

    if not core_words or len(core_words) > 10:
        return False, "", False
    if any(w in _JAW_EFFECTOR_HEAD_NOUNS for w in core_words):
        return False, "", False
    if any(
        w in _FORBIDDEN_INSIDE_EXTERNAL_OBJ_NP
        and not (w in {"inside", "outside"} and idx_fw == 0 and bool(det_low))
        for idx_fw, w in enumerate(core_words)
    ):
        return False, "", False
    if _np_head_is_effector(det_low, core_words):
        return False, "", False
    core_head = core_words[-1]
    is_valid_clamp_noun = core_head == "clamps" or (
        bool(det_low) and core_head == "clamp"
    )
    if (
        (core_head in _FORBIDDEN_AS_EXTERNAL_OBJ_HEAD and not is_valid_clamp_noun)
        or core_head in _TEMPORAL_NON_OBJECT_HEADS
        or core_head in _JAW_DET_OR_QUANT_WORDS
        or _is_adverbial_ly_word(core_head)
    ):
        return False, "", False
    central_or_pre_dets = {
        "the",
        "a",
        "an",
        "its",
        "their",
        "his",
        "her",
        "this",
        "that",
        "these",
        "those",
        "each",
        "every",
        "either",
        "neither",
        "another",
        "some",
        "any",
        "all",
        "both",
    }
    post_det_quants = _CARDINAL_WORD_NUMS | {
        "several",
        "many",
        "multiple",
        "few",
        "couple",
        "half",
    }
    pre_quant_mods = (
        _PRE_NUMERAL_NP_ADJS
        | {
            "second",
            "third",
            "fourth",
            "final",
            "only",
            "same",
            "additional",
            "and",
            "or",
        }
        | central_or_pre_dets
    )
    non_participle_finite_verbs = {
        "approaches",
        "approach",
        "touches",
        "touch",
        "contacts",
        "grasps",
        "grips",
        "reaches",
        "pushes",
        "pulls",
        "presses",
        "taps",
        "nudges",
        "bumps",
        "clears",
        "enters",
        "exits",
        "holds",
        "hovers",
        "hover",
        "pauses",
        "rests",
        "waits",
        "stays",
        "stops",
        "settles",
        "aligns",
        "lingers",
        "adjusts",
        "shifts",
        "retracts",
        "withdraws",
        "withdrew",
        "advances",
        "extends",
        "moves",
        "move",
        "lifts",
        "lift",
        "lowers",
        "places",
        "turns",
        "rotates",
        "rotate",
        "tilts",
        "tilt",
    }
    participial_manip_forms = {
        "approached",
        "approaching",
        "touched",
        "touching",
        "contacted",
        "contacting",
        "grasped",
        "grasping",
        "gripped",
        "gripping",
        "reached",
        "reaching",
        "pushed",
        "pushing",
        "pulled",
        "pulling",
        "pressed",
        "pressing",
        "tapped",
        "tapping",
        "nudged",
        "nudging",
        "bumped",
        "bumping",
        "cleared",
        "clearing",
        "entered",
        "entering",
        "exited",
        "exiting",
        "held",
        "holding",
        "hovered",
        "hovering",
        "paused",
        "pausing",
        "rested",
        "resting",
        "waited",
        "waiting",
        "stayed",
        "staying",
        "stopped",
        "stopping",
        "settled",
        "settling",
        "aligned",
        "aligning",
        "lingered",
        "lingering",
        "adjusted",
        "adjusting",
        "shifted",
        "shifting",
        "retracted",
        "retracting",
        "withdrawing",
        "advanced",
        "advancing",
        "extended",
        "extending",
        "moved",
        "moving",
        "lifted",
        "lifting",
        "lowered",
        "lowering",
        "placed",
        "placing",
        "turned",
        "turning",
        "rotated",
        "rotating",
        "tilted",
        "tilting",
    }
    prenom_before_open_close = (
        _PRE_NUMERAL_NP_ADJS
        | _CARDINAL_WORD_NUMS
        | {
            "second",
            "third",
            "fourth",
            "final",
            "only",
            "same",
            "additional",
            "nearly",
            "almost",
            "already",
            "still",
            "very",
            "quite",
            "half",
            "part",
            "wide",
            "small",
            "large",
            "big",
            "tiny",
            "tall",
            "short",
            "long",
            "narrow",
            "broad",
            "front",
            "back",
            "rear",
            "side",
            "left",
            "right",
            "inner",
            "outer",
            "new",
            "old",
            "white",
            "black",
            "red",
            "blue",
            "green",
            "yellow",
            "gray",
            "grey",
            "silver",
            "brown",
            "clear",
            "wooden",
            "metal",
            "plastic",
            "glass",
            "and",
            "or",
        }
    )

    def _valid_internal_np_seq(seq_det: str, seq_words: list[str]) -> bool:
        if seq_det:
            if any(w in non_participle_finite_verbs for w in seq_words[:-1]):
                return False
        else:
            bare_head_is_openable = seq_words[-1] in _BARE_OPENABLE_OBJECT_NOUNS
            for idx_v, vw in enumerate(seq_words):
                if vw in non_participle_finite_verbs:
                    return False
                if vw in participial_manip_forms and not (
                    bare_head_is_openable and idx_v < len(seq_words) - 1
                ):
                    return False
        for idx_w, w in enumerate(seq_words):
            if w in central_or_pre_dets:
                allow_predet = idx_w == 0 and seq_det in {"all", "both", "half"}
                allow_coord_det = idx_w > 0 and seq_words[idx_w - 1] in {"and", "or"}
                if not (allow_predet or allow_coord_det):
                    return False
            elif w in post_det_quants or bool(_NUMERIC_TOKEN_RE.match(w)):
                allow_post_det = idx_w == 0 and bool(seq_det)
                allow_after_ord = idx_w > 0 and seq_words[idx_w - 1] in pre_quant_mods
                if not (allow_post_det or allow_after_ord):
                    return False
            elif (
                w in {"open", "close", "opened", "closed"}
                and idx_w < len(seq_words) - 1
            ):
                if w == "close":
                    if not (
                        idx_w == 0
                        or seq_words[idx_w - 1] in {"very", "quite", "too", "so"}
                    ):
                        return False
                elif idx_w > 0 and not (
                    _is_adverbial_ly_word(seq_words[idx_w - 1])
                    or seq_words[idx_w - 1] in prenom_before_open_close
                ):
                    return False
            if w in {"and", "or"}:
                if idx_w == 0 or idx_w == len(seq_words) - 1:
                    return False
                nxt = seq_words[idx_w + 1]
                if nxt in _FORBIDDEN_AS_EXTERNAL_OBJ_HEAD or (
                    _RESULTATIVE_MANIP_VERB_RE.fullmatch(nxt) is not None
                    and (idx_w + 2) < len(seq_words)
                    and seq_words[idx_w + 2]
                    in (
                        _JAW_DET_OR_QUANT_WORDS
                        | {"this", "that", "these", "those", "it", "them"}
                    )
                ):
                    return False
        return True

    if not _valid_internal_np_seq(det_low, core_words):
        return False, "", False

    with_state_deg_mods = {
        "partially",
        "partly",
        "slightly",
        "fully",
        "completely",
        "nearly",
        "almost",
        "already",
        "still",
        "half",
        "wide",
        "widely",
        "tight",
        "tightly",
        "loosely",
    }
    with_post_state_deg_mods = {
        "wide",
        "widely",
        "tight",
        "tightly",
        "fully",
        "completely",
        "partially",
        "partly",
        "slightly",
        "halfway",
        "partway",
        "midway",
        "loosely",
        "firmly",
    }
    pp_det_set = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}
    for prep_tup, pp_words in pp_segments:
        if not pp_words or len(pp_words) > 10:
            return False, "", False
        if any(w in _PP_FORBIDDEN_WORDS for w in pp_words):
            return False, "", False
        if prep_tup == ("of",) and any(w in _JAW_EFFECTOR_HEAD_NOUNS for w in pp_words):
            return False, "", False
        eff_pp_words = list(pp_words)
        if prep_tup in {("with",), ("without",)} and len(eff_pp_words) >= 3:
            probe = list(eff_pp_words)
            while len(probe) >= 3:
                if len(probe) >= 5 and tuple(probe[-3:]) == ("all", "the", "way"):
                    probe = probe[:-3]
                elif len(probe) >= 4 and tuple(probe[-2:]) in {
                    ("a", "little"),
                    ("a", "bit"),
                }:
                    probe = probe[:-2]
                elif (
                    (probe[-1] == "shut" and probe[-2] == "closed")
                    or probe[-1] in with_post_state_deg_mods
                    or _is_adverbial_ly_word(probe[-1])
                ):
                    probe.pop()
                else:
                    break
            if len(probe) >= 2 and probe[-1] in {"closed", "open", "shut", "opened"}:
                state_tok = probe.pop()
                while len(probe) >= 2 and (
                    probe[-1] in with_state_deg_mods or _is_adverbial_ly_word(probe[-1])
                ):
                    probe.pop()
                valid_with_subj = len(probe) >= 2 or (
                    len(probe) == 1 and probe[0] in _BARE_OPENABLE_OBJECT_NOUNS
                )
                if valid_with_subj and (
                    state_tok != "opened" or probe[-1] in _BARE_OPENABLE_OBJECT_NOUNS
                ):
                    eff_pp_words = probe
        pp_head = eff_pp_words[-1]
        if pp_head in _SPATIAL_PP_OBJECT_NOUNS:
            if not any(
                d in {"the", "its", "their", "his", "her"} for d in eff_pp_words[:-1]
            ):
                return False, "", False
        elif (
            pp_head in _FORBIDDEN_AS_EXTERNAL_OBJ_HEAD
            or pp_head in _JAW_DET_OR_QUANT_WORDS
            or _is_adverbial_ly_word(pp_head)
        ):
            return False, "", False
        if eff_pp_words[0] in pp_det_set or bool(
            _NUMERIC_TOKEN_RE.match(eff_pp_words[0])
        ):
            if len(eff_pp_words) < 2 or not _valid_internal_np_seq(
                eff_pp_words[0], eff_pp_words[1:]
            ):
                return False, "", False
        elif not _valid_internal_np_seq("", eff_pp_words):
            return False, "", False

    if (
        det_low
        in {
            "one",
            "each",
            "every",
            "either",
            "neither",
            "a",
            "an",
            "another",
            "this",
            "that",
        }
        and "and" not in core_words
    ):
        is_plural = False
    else:
        is_plural = (
            det_low
            in {
                "both",
                "all",
                "these",
                "those",
                "two",
                "three",
                "four",
                "five",
                "six",
                "several",
                "many",
                "multiple",
            }
            or (bool(_NUMERIC_TOKEN_RE.match(det_low)) and det_low not in {"0", "1"})
            or ("and" in core_words)
            or (
                len(core_head) >= 4
                and core_head.endswith("s")
                and not core_head.endswith(("ss", "us", "is"))
            )
        )
    return True, core_head, is_plural


def _is_valid_external_obj_np_body(det_low: str, raw_words: list[str]) -> bool:
    """Validate an external-object NP body allowing position-aware modifiers and post-nominal locative PPs (`narrow drawer`, `sliding door`, `drawer on the left`) while rejecting effector heads and coordinated verbs (`push the drawer and open`)."""
    ok, _head, _plural = _parse_external_obj_np(det_low, raw_words)
    return ok


def _strip_leading_result_or_jaw_degree_mods(toks: list[str]) -> list[str]:
    out = _strip_trailing_result_state_mods(list(toks))
    while out and (
        out[0]
        in {
            "wide",
            "widely",
            "tight",
            "tightly",
            "shut",
            "fully",
            "completely",
            "partially",
            "partly",
            "slightly",
            "halfway",
            "partway",
            "midway",
            "loosely",
            "firmly",
            "further",
            "farther",
            "wider",
            "tighter",
        }
        or _is_adverbial_ly_word(out[0])
    ):
        out.pop(0)
    return out


_COORD_RESULT_STATE_ADJS: frozenset[str] = frozenset(
    {
        "steady",
        "still",
        "level",
        "flat",
        "upright",
        "ajar",
        "stable",
        "stationary",
        "immobile",
        "motionless",
        "secure",
    }
)


def _mask_resultative_obj_states(text: str) -> str:
    """Mask `<manip_verb> <external_obj_NP> [degree]* (?:closed|open)` (`push the sliding door closed`, `that is above the tray holds the door open`, `, which keeps the lid open, moves forward`) without swallowing the main clause's own finite jaw predicate after an unclosed subject modifier (`The right jaws [that are rotating and] holding the metal rod open wide`, `holding the rod with the blue label open wide`)."""
    res_det_set = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}
    postverbal_manner_advs = {
        "clockwise",
        "counterclockwise",
        "anticlockwise",
        "counter-clockwise",
        "anti-clockwise",
        "nearby",
        "overhead",
        "aside",
        "apart",
        "together",
        "again",
        "once",
        "twice",
        "briefly",
    }

    def _consume_post_result_adjuncts(seq: list[str]) -> list[str]:
        cur_s = _strip_leading_result_or_jaw_degree_mods(list(seq))
        while cur_s and not _starts_with_main_clause_vp(cur_s):
            if cur_s[0] in postverbal_manner_advs or _is_adverbial_ly_word(cur_s[0]):
                cur_s = cur_s[1:]
                continue
            if len(cur_s) >= 2 and cur_s[0] in {"and", "or"}:
                q = 1
                while q < len(cur_s) and (
                    cur_s[q] in _RESULT_PRE_STATE_MOD_WORDS
                    or _is_adverbial_ly_word(cur_s[q])
                ):
                    q += 1
                if (
                    q < len(cur_s)
                    and cur_s[q] in _COORD_RESULT_STATE_ADJS
                    and not (
                        (q + 1) < len(cur_s)
                        and cur_s[q + 1] in (res_det_set | {"it", "them"})
                    )
                ):
                    cur_s = _strip_leading_result_or_jaw_degree_mods(cur_s[q + 1 :])
                    continue
            ps_adj = _match_locative_prep_step(cur_s, 0) or (
                1 if cur_s[0] in (_CLAUSE_PREPOSITIONS - {"to"}) else 0
            )
            if ps_adj > 0:
                end_adj = _consume_pp_end(cur_s, 0, prep_step=ps_adj)
                if end_adj > 0:
                    cur_s = cur_s[end_adj:]
                    continue
            break
        return cur_s

    def _has_main_vp_after_mod_continuation(
        after_res: list[str],
        post_comma_toks: list[str],
        *,
        rel_is_open: bool,
        in_unclosed_mod: bool,
    ) -> bool:
        if _starts_with_main_clause_vp(after_res):
            return True
        if (
            rel_is_open
            and post_comma_toks
            and _starts_with_main_clause_vp(post_comma_toks)
        ):
            return True
        if not in_unclosed_mod or not after_res:
            return False
        cur = _consume_post_result_adjuncts(after_res)
        if cur and _starts_with_main_clause_vp(cur):
            return True
        if not cur:
            return bool(
                post_comma_toks and _starts_with_main_clause_vp(post_comma_toks)
            )
        allowed_seps = (
            {"while", "and", "or", ","} if rel_is_open else {"while", "and", "or"}
        )
        for _step in range(4):
            if not cur or cur[0] not in allowed_seps:
                break
            sep_w = cur[0]
            p = 1
            if sep_w == "," and p < len(cur) and cur[p] in {"and", "or"}:
                sep_w = cur[p]
                p += 1
            while p < len(cur) and (
                cur[p] in _PREVERBAL_MAIN_VP_ADVS
                or _is_adverbial_ly_word(cur[p])
                or (
                    cur[p] == "no"
                    and (p + 1) < len(cur)
                    and cur[p + 1] in {"longer", "more"}
                )
                or (p > 0 and cur[p - 1] == "no" and cur[p] in {"longer", "more"})
            ):
                p += 1
            if p >= len(cur):
                break
            if _is_present_participle_ing_form(cur[p]):
                p += 1
            elif rel_is_open and sep_w in {"and", "or", ","}:
                while p < len(cur) and (
                    cur[p] in (_FINITE_MAIN_AUX_WORDS | {"be", "been", "being"})
                    or cur[p] in _PREVERBAL_ASPECTUAL_VERBS
                    or cur[p] in _PREVERBAL_MAIN_VP_ADVS
                    or _is_adverbial_ly_word(cur[p])
                    or cur[p] == "to"
                ):
                    p += 1
                if (
                    p < len(cur)
                    and _match_locative_prep_step(cur, p) == 0
                    and cur[p] not in _CLAUSE_PREPOSITIONS
                    and cur[p] not in _INTRANS_POSTVERBAL_STATE_ADJS
                    and not cur[p].startswith("[")
                    and _is_finite_main_vp_head(
                        cur[p],
                        has_direct_obj=_has_direct_object_before_boundary(cur, p),
                    )
                ):
                    p += 1
                else:
                    break
            else:
                break
            if (
                p < len(cur)
                and _is_present_participle_ing_form(cur[p])
                and not _starts_with_main_clause_vp(cur[p:])
            ):
                p += 1
            if p < len(cur) and cur[p] in _PHRASAL_OBJ_PARTICLES:
                p += 1
            while p < len(cur) and (
                cur[p] in _INTRANS_POSTVERBAL_STATE_ADJS
                or (
                    (cur[p] in postverbal_manner_advs or _is_adverbial_ly_word(cur[p]))
                    and not _starts_with_main_clause_vp(cur[p:])
                )
            ):
                p += 1
            if (
                p < len(cur)
                and _match_locative_prep_step(cur, p) == 0
                and cur[p] not in _CLAUSE_PREPOSITIONS
                and cur[p] not in {"and", "or", ",", "while"}
                and not _starts_with_main_clause_vp(cur[p:])
            ):
                if cur[p] in res_det_set:
                    p = _consume_pp_end(cur, p - 1, prep_step=1)
                elif cur[p] in {"it", "them", "one", "ones"}:
                    p += 1
            cur_rem = _consume_post_result_adjuncts(cur[p:])
            if cur_rem and _starts_with_main_clause_vp(cur_rem):
                return True
            if (
                not cur_rem
                and post_comma_toks
                and _starts_with_main_clause_vp(post_comma_toks)
            ):
                return True
            if not cur_rem or len(cur_rem) >= len(cur):
                break
            cur = cur_rem
        return False

    def _cand_is_main_clause_effector_predicate(
        tok_ms: list[re.Match[str]],
        res_idx: int,
        cl_end_idx: int,
        vm_end_pos: int,
    ) -> bool:
        cand_abs = vm_end_pos + tok_ms[res_idx].start()
        all_ms, cl_s, seen_mp, _fp, rel_is_open, inh_s = _scan_clause_state_before_pos(
            text, cand_abs
        )
        if seen_mp:
            return False
        raw_clause_toks = [
            all_ms[k].group(0).lower().replace("\u2010", "-").replace("\u2011", "-")
            for k in range(cl_s, len(all_ms))
        ]
        rel_has_leading_comma = False
        if rel_is_open:
            for r_i, r_w in enumerate(raw_clause_toks):
                if (
                    r_i > 0
                    and r_w in {"that", "which", "who", "whom", "whose"}
                    and raw_clause_toks[r_i - 1] == ","
                ):
                    rel_has_leading_comma = True
                    break
        subj_lows = [w for w in raw_clause_toks if w != ","]
        while subj_lows and subj_lows[0] in (
            {"and", "but", "or", "so"} | _HARD_SUBORD_CLAUSE_WORDS
        ):
            subj_lows.pop(0)
        subj_lows = _strip_leading_clause_time_adverbs(subj_lows)
        if (not subj_lows or subj_lows[0] in {"it", "they"}) and inh_s:
            subj_lows = list(inh_s)
        if not _is_valid_effector_subject_np(subj_lows):
            return False
        after_res = [
            tok_ms[k].group(0).lower().replace("\u2010", "-").replace("\u2011", "-")
            for k in range(res_idx + 1, cl_end_idx)
        ]
        after_res = _strip_leading_result_or_jaw_degree_mods(after_res)
        post_comma_toks: list[str] = []
        if (
            rel_is_open
            and rel_has_leading_comma
            and cl_end_idx < len(tok_ms)
            and tok_ms[cl_end_idx].group(0) == ","
        ):
            for pc_i in range(cl_end_idx + 1, len(tok_ms)):
                pc_tk = tok_ms[pc_i].group(0)
                if len(pc_tk) == 1 and pc_tk in ".,;!?()":
                    break
                post_comma_toks.append(
                    pc_tk.lower().replace("\u2010", "-").replace("\u2011", "-")
                )
        in_unclosed_mod = rel_is_open or any(
            _is_present_participle_ing_form(w) for w in subj_lows
        )
        return not _has_main_vp_after_mod_continuation(
            after_res,
            post_comma_toks,
            rel_is_open=rel_is_open,
            in_unclosed_mod=in_unclosed_mod,
        )

    spans: list[tuple[int, int, str]] = []
    min_pos = 0
    for vm in _RESULTATIVE_MANIP_VERB_RE.finditer(text):
        if vm.start() < min_pos:
            continue
        vm_placeholder = (
            " [resultative_ing_state] "
            if _is_present_participle_ing_form(vm.group(0).strip().lower())
            else " [resultative_obj_state] "
        )
        tail = text[vm.end() :]
        tok_matches = list(_JAW_POST_TOKEN_RE.finditer(tail[:180]))
        idx = 0
        while idx < len(tok_matches) and tok_matches[idx].group(0).startswith("["):
            idx += 1
        if idx >= len(tok_matches):
            continue
        first_low = tok_matches[idx].group(0).lower()
        if len(first_low) == 1 and first_low in ".,;!?()[]/":
            continue
        # Find clause end (`[.,;!?()]`)
        clause_end_idx = len(tok_matches)
        for ti in range(idx, len(tok_matches)):
            tk = tok_matches[ti].group(0)
            if len(tk) == 1 and tk in ".,;!?()":
                clause_end_idx = ti
                break
        if first_low in {"it", "them"}:
            for ri in range(idx + 1, clause_end_idx):
                cand = tok_matches[ri].group(0).lower()
                if cand in {"closed", "open"}:
                    if _cand_is_main_clause_effector_predicate(
                        tok_matches, ri, clause_end_idx, vm.end()
                    ):
                        continue
                    mid = [
                        tok_matches[k].group(0).lower()
                        for k in range(idx + 1, ri)
                        if not tok_matches[k].group(0).startswith("[")
                    ]
                    if not _strip_trailing_result_state_mods(mid):
                        spans.append(
                            (
                                vm.start(),
                                vm.end() + tok_matches[ri].end(),
                                vm_placeholder,
                            )
                        )
                        min_pos = vm.end() + tok_matches[ri].end()
                    break
            continue
        if not (
            first_low in _JAW_DET_OR_QUANT_WORDS
            or first_low in {"this", "that", "these", "those"}
            or first_low in _BARE_OPENABLE_OBJECT_NOUNS
            or first_low.endswith(("'s", "s'"))
            or bool(_NUMERIC_TOKEN_RE.match(first_low))
        ):
            continue
        start_body_idx = idx if first_low in _BARE_OPENABLE_OBJECT_NOUNS else (idx + 1)
        min_res_idx = start_body_idx + 1
        for ri in range(min_res_idx, clause_end_idx):
            cand = tok_matches[ri].group(0).lower()
            if cand not in {"closed", "open"}:
                continue
            if _cand_is_main_clause_effector_predicate(
                tok_matches, ri, clause_end_idx, vm.end()
            ):
                continue
            mid_raw = [
                tok_matches[k].group(0).lower() for k in range(start_body_idx, ri)
            ]
            np_body = _strip_trailing_result_state_mods(mid_raw)
            if _is_valid_external_obj_np_body(first_low, np_body):
                spans.append(
                    (vm.start(), vm.end() + tok_matches[ri].end(), vm_placeholder)
                )
                min_pos = vm.end() + tok_matches[ri].end()
                break
    if not spans:
        return text
    pieces: list[str] = []
    cur = 0
    for s_i, e_i, ph_tok in spans:
        pieces.append(text[cur:s_i])
        pieces.append(ph_tok)
        cur = e_i
    pieces.append(text[cur:])
    return "".join(pieces)


def _mask_inchoative_obj_clauses(text: str) -> str:
    """Mask `<clause_sep> <external_obj_NP> [to]? [adv]* (?:slides closed | pops open | opens | closes)` without masking effector subjects."""
    spans: list[tuple[int, int, str]] = []
    min_pos = 0
    for cm in _INCHOATIVE_CLAUSE_HEAD_RE.finditer(text):
        if cm.start() < min_pos:
            continue
        cm_sep_low = cm.group(0).strip().lower()
        is_list_or_coord_sep = cm_sep_low.startswith(",") or cm_sep_low in {
            "and",
            "or",
        }
        in_unclosed_eff_subj_mod = False
        if is_list_or_coord_sep:
            pre_ms, pre_cs, pre_seen_mp, _pfp, _pro, pre_inh = (
                _scan_clause_state_before_pos(text, cm.start())
            )
            if not pre_seen_mp:
                pre_subj = [
                    pre_ms[k]
                    .group(0)
                    .lower()
                    .replace("\u2010", "-")
                    .replace("\u2011", "-")
                    for k in range(pre_cs, len(pre_ms))
                    if pre_ms[k].group(0) != ","
                ]
                while pre_subj and pre_subj[0] in (
                    {"and", "but", "or", "so"} | _HARD_SUBORD_CLAUSE_WORDS
                ):
                    pre_subj.pop(0)
                pre_subj = _strip_leading_clause_time_adverbs(pre_subj)
                if (not pre_subj or pre_subj[0] in {"it", "they"}) and pre_inh:
                    pre_subj = list(pre_inh)
                in_unclosed_eff_subj_mod = _is_valid_effector_subject_np(pre_subj)
        tail = text[cm.end() :]
        tok_matches = list(_JAW_POST_TOKEN_RE.finditer(tail[:180]))
        idx = 0
        while idx < len(tok_matches) and (
            tok_matches[idx].group(0).startswith("[")
            or tok_matches[idx].group(0).lower() in _CLAUSE_INITIAL_TIME_ADVS
        ):
            idx += 1
        if idx >= len(tok_matches):
            continue
        clause_end_idx = len(tok_matches)
        for ti in range(idx, len(tok_matches)):
            tk = tok_matches[ti].group(0)
            if len(tk) == 1 and tk in ".,;!?()":
                clause_end_idx = ti
                break
        first_low = tok_matches[idx].group(0).lower()
        has_det = first_low in _JAW_DET_OR_QUANT_WORDS or first_low in {
            "this",
            "that",
            "these",
            "those",
        }
        has_bare_openable = first_low in _BARE_OPENABLE_OBJECT_NOUNS or any(
            tok_matches[k].group(0).lower() in _BARE_OPENABLE_OBJECT_NOUNS
            for k in range(idx + 1, min(clause_end_idx, idx + 5))
        )
        if not (has_det or has_bare_openable):
            continue
        start_sub_idx = (idx + 1) if has_det else idx
        eff_det_low = first_low if has_det else ""
        matched_end: int | None = None
        for vi in range(start_sub_idx + 1, clause_end_idx):
            v_low = tok_matches[vi].group(0).lower()
            # Case A: `<NP> [aux/adv/aspect]* <inchoative_verb> [mod]* (?:closed|open)`
            if v_low in _INCHOATIVE_OBJ_MOTION_VERBS:
                raw_pre_v = [
                    tok_matches[k].group(0).lower() for k in range(start_sub_idx, vi)
                ]
                pre_v, _has_aux, _lic_bare_a, _saw_be = (
                    _strip_preverbal_aux_and_adverbs(raw_pre_v)
                )
                ok_np_a, core_head_a, is_plural_a = _parse_external_obj_np(
                    eff_det_low, pre_v
                )
                if not ok_np_a:
                    continue
                if not has_det:
                    if core_head_a not in _BARE_OPENABLE_OBJECT_NOUNS:
                        continue
                    if (
                        is_plural_a
                        and not _lic_bare_a
                        and v_low.endswith("s")
                        and not v_low.endswith("ss")
                    ):
                        continue
                for ri in range(vi + 1, clause_end_idx):
                    r_low = tok_matches[ri].group(0).lower()
                    if r_low in {"closed", "open"}:
                        mid = [
                            tok_matches[k].group(0).lower()
                            for k in range(vi + 1, ri)
                            if not tok_matches[k].group(0).startswith("[")
                        ]
                        if not _strip_trailing_result_state_mods(mid):
                            matched_end = cm.end() + tok_matches[ri].end()
                        break
                if matched_end is not None:
                    break
            # Case B: `<NP> [aux/adv/aspect]* (?:opens|opened|opening|open|closes|closed|closing|close)`
            elif v_low in {
                "opens",
                "opened",
                "opening",
                "open",
                "closes",
                "closed",
                "closing",
                "close",
            }:
                raw_pre_v = [
                    tok_matches[k].group(0).lower() for k in range(start_sub_idx, vi)
                ]
                pre_v, has_aux_or_aspect, licenses_bare_verb, _saw_be = (
                    _strip_preverbal_aux_and_adverbs(raw_pre_v)
                )
                ok_np, core_head, is_plural_np = _parse_external_obj_np(
                    eff_det_low, pre_v
                )
                if not ok_np:
                    continue
                if not has_det:
                    if core_head not in _BARE_OPENABLE_OBJECT_NOUNS:
                        continue
                    if (
                        is_plural_np
                        and not licenses_bare_verb
                        and v_low in {"opens", "closes"}
                    ):
                        continue
                if v_low in {"open", "close"} and not (
                    is_plural_np or licenses_bare_verb
                ):
                    continue
                if v_low in {"opening", "closing"} and not has_aux_or_aspect:
                    continue
                v_end_abs = cm.end() + tok_matches[vi].end()
                after_v_toks = [
                    tok_matches[k].group(0).lower()
                    for k in range(vi + 1, min(clause_end_idx, vi + 5))
                ]
                if any(w in _JAW_EFFECTOR_HEAD_NOUNS for w in after_v_toks):
                    continue
                if in_unclosed_eff_subj_mod:
                    rem_after_v = [
                        tok_matches[k]
                        .group(0)
                        .lower()
                        .replace("\u2010", "-")
                        .replace("\u2011", "-")
                        for k in range(vi + 1, clause_end_idx)
                    ]
                    rem_after_v = _strip_leading_result_or_jaw_degree_mods(rem_after_v)
                    if not _starts_with_main_clause_vp(rem_after_v):
                        continue
                matched_end = v_end_abs
                break
        if matched_end is not None:
            spans.append((cm.start(), matched_end, cm.group(0)))
            min_pos = matched_end
    if not spans:
        return text
    pieces: list[str] = []
    cur = 0
    for s_i, e_i, sep_s in spans:
        pieces.append(text[cur:s_i])
        pieces.append(f"{sep_s} [external_obj_clause] ")
        cur = e_i
    pieces.append(text[cur:])
    return "".join(pieces)


def _mask_nominal_opening_nouns(text: str) -> str:
    """Mask container `opening(s)` nouns while preserving progressive/aspectual `are both opening` / `the door starts opening` verbs."""

    def _repl(m: re.Match[str]) -> str:
        head_low = (m.group("nom_head") or "").lower()
        det_low = (m.group("nom_det") or "").lower()
        if head_low == "opening":
            if det_low in {
                "both",
                "all",
                "each",
                "two",
                "three",
                "four",
                "these",
                "those",
            }:
                return m.group(0)
            inner_words = [t.lower() for t in ENGLISH_WORD_RE.findall(m.group(0))]
            if any(
                w
                in (
                    _PREVERBAL_ASPECTUAL_VERBS
                    | _PREVERBAL_FINITE_AUX_WORDS
                    | {"keeps", "kept", "keep"}
                )
                for w in inner_words[1:-1]
            ):
                return m.group(0)
            if _PROGRESSIVE_AUX_BEFORE_DET_RE.search(text[: m.start()]) and not text[
                m.end() :
            ].lstrip().lower().startswith("of "):
                return m.group(0)
        return " [nominal_opening] "

    # Keep the verb and side (e.g. "narrowing its right jaw opening").
    text = re.sub(
        r"(?i)\b((?:its|their|the|a|an)\s+(?:(?:left|right|narrow|wide|small|current|same)\s+){0,3}"
        r"(?:jaw|gripper)\s+)opening\b(?!\s+(?:the\s+)?(?:jaws|fingers)\b)",
        r"\1[aperture]", text,
    )
    return _NOMINAL_OPENING_NOUN_RE.sub(_repl, text)


def _is_unilateral_landmark_arm_np_words(ws: list[str]) -> bool:
    if len(ws) < 2 or len(ws) > 10 or "both" in ws:
        return False
    if not any(w in {"left", "right", "left-hand", "right-hand"} for w in ws):
        return False
    if not _is_valid_effector_subject_np(ws):
        return False
    if ws[-1] in (_JAW_EFFECTOR_HEAD_NOUNS | {"one", "ones"}):
        return True
    return len(ws) == 2 and ws[0] in {"the", "its"} and ws[1] in {"left", "right"}


def _is_valid_between_partner_np_words(ws: list[str]) -> bool:
    if not ws:
        return False
    if _is_unilateral_landmark_arm_np_words(ws):
        return True
    det_set = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}
    if ws[0] in det_set or bool(_NUMERIC_TOKEN_RE.match(ws[0])):
        return len(ws) >= 2 and _is_valid_external_obj_np_body(ws[0], ws[1:])
    return _is_valid_external_obj_np_body("", ws)


_PREVERBAL_MAIN_VP_ADVS: frozenset[str] = (
    _PREVERBAL_TIME_AND_FOCUS_ADVS
    | _CLAUSE_INITIAL_TIME_ADVS
    | frozenset(
        {
            "not",
            "never",
            "neither",
            "hardly",
            "barely",
            "scarcely",
            "fully",
            "completely",
            "partially",
            "partly",
            "slightly",
            "firmly",
            "tightly",
            "widely",
            "loosely",
            "halfway",
            "partway",
            "midway",
        }
    )
)
_FINITE_MAIN_AUX_WORDS: frozenset[str] = _PREVERBAL_FINITE_AUX_WORDS - frozenset(
    {"be", "been", "being", "having"}
)
_ING_BASE_VERBS: frozenset[str] = frozenset(
    {
        "spring",
        "swing",
        "bring",
        "cling",
        "fling",
        "ring",
        "sing",
        "sling",
        "sting",
        "string",
        "wring",
    }
)
_STRICT_PASSIVE_ONLY_PARTICIPLES: frozenset[str] = frozenset(
    {"positioned", "located", "situated", "parked", "stationed"}
)
_TRANSITIVE_REDUCED_PASSIVE_PARTICIPLES: frozenset[str] = (
    _STRICT_PASSIVE_ONLY_PARTICIPLES
    | frozenset(
        {
            "held",
            "placed",
            "kept",
            "put",
            "set",
            "centered",
            "poised",
            "suspended",
            "wedged",
            "tucked",
            "sandwiched",
            "pinned",
            "trapped",
            "anchored",
            "mounted",
            "fixed",
            "inserted",
            "oriented",
        }
    )
)
_AMBITRANSITIVE_PAST_OR_PASSIVE_WORDS: frozenset[str] = frozenset(
    {
        "aligned",
        "angled",
        "tilted",
        "rotated",
        "turned",
        "lowered",
        "raised",
        "lifted",
        "pressed",
        "pushed",
        "pulled",
        "clamped",
        "pinched",
    }
)
_CLAUSE_PREPOSITIONS: frozenset[str] = frozenset(
    {
        "in",
        "on",
        "at",
        "by",
        "with",
        "without",
        "from",
        "to",
        "into",
        "onto",
        "over",
        "under",
        "underneath",
        "above",
        "below",
        "near",
        "nearby",
        "beside",
        "besides",
        "around",
        "along",
        "alongside",
        "across",
        "through",
        "throughout",
        "within",
        "inside",
        "outside",
        "behind",
        "beneath",
        "beyond",
        "against",
        "toward",
        "towards",
        "past",
        "during",
        "despite",
        "via",
        "for",
        "of",
        "as",
        "upon",
        "amid",
        "among",
        "between",
    }
)
_PHRASAL_OBJ_PARTICLES: frozenset[str] = frozenset(
    {"up", "down", "back", "away", "aside", "out"}
)
_STRICT_TRANSITIVE_PLACEMENT_VERBS: frozenset[str] = (
    _STRICT_PASSIVE_ONLY_PARTICIPLES
    | frozenset(
        {
            "position",
            "positions",
            "locate",
            "locates",
            "situate",
            "situates",
            "place",
            "places",
            "put",
            "puts",
            "set",
            "sets",
            "insert",
            "inserts",
        }
    )
)
_INTRANS_POSTVERBAL_STATE_ADJS: frozenset[str] = frozenset(
    {
        "steady",
        "still",
        "firm",
        "tight",
        "loose",
        "open",
        "closed",
        "shut",
        "wide",
        "apart",
        "together",
        "flat",
        "level",
        "upright",
        "free",
        "clear",
        "forward",
        "forwards",
        "backward",
        "backwards",
        "upward",
        "upwards",
        "downward",
        "downwards",
        "inward",
        "inwards",
        "outward",
        "outwards",
    }
)
_UNCOUNTABLE_WORKSPACE_OBJ_NOUNS: frozenset[str] = frozenset(
    {
        "water",
        "tape",
        "cloth",
        "fabric",
        "paper",
        "foil",
        "foam",
        "wire",
        "cable",
        "cord",
        "rope",
        "food",
        "rice",
        "sand",
        "dough",
        "clay",
        "wood",
        "metal",
        "glass",
        "plastic",
        "cardboard",
        "sponge",
        "tissue",
        "gauze",
        "cotton",
        "bread",
        "cheese",
        "ice",
        "hardware",
        "equipment",
        "clutter",
    }
)
_COMMON_PRENOMINAL_NP_ADJS: frozenset[str] = frozenset(
    {
        "fixed",
        "locked",
        "unlocked",
        "clamped",
        "closed",
        "open",
        "opened",
        "tilted",
        "angled",
        "raised",
        "lowered",
        "lifted",
        "mounted",
        "centered",
        "parked",
        "stationed",
        "situated",
        "located",
        "positioned",
        "oriented",
        "aligned",
        "held",
        "placed",
        "kept",
        "inserted",
        "small",
        "large",
        "big",
        "tiny",
        "short",
        "long",
        "tall",
        "wide",
        "narrow",
        "broad",
        "thin",
        "thick",
        "flat",
        "round",
        "square",
        "wooden",
        "metal",
        "plastic",
        "glass",
        "rubber",
        "steel",
        "red",
        "blue",
        "green",
        "yellow",
        "black",
        "white",
        "gray",
        "grey",
        "brown",
        "orange",
        "pink",
        "purple",
        "silver",
        "gold",
        "clear",
        "upper",
        "lower",
        "top",
        "bottom",
        "front",
        "back",
        "rear",
        "side",
        "left",
        "right",
        "inner",
        "outer",
        "middle",
        "central",
        "main",
        "single",
        "double",
        "first",
        "second",
        "third",
        "last",
        "final",
        "initial",
        "current",
        "next",
        "prior",
        "previous",
        "other",
        "opposite",
        "remaining",
        "same",
        "new",
        "old",
        "full",
        "empty",
        "brief",
        "complete",
        "steady",
        "firm",
        "tight",
        "loose",
        "safe",
        "stable",
        "neutral",
        "vertical",
        "horizontal",
        "upright",
    }
)


def _is_present_participle_ing_form(low: str) -> bool:
    """Return True when `low` is a non-finite `-ing` participle (`hovering`, `moving`, `springing`, `swinging`), preserving finite base verbs whose root ends in `ing` (`spring`, `swing`, `bring`, `cling`, `wring`)."""
    return len(low) >= 5 and low.endswith("ing") and low not in _ING_BASE_VERBS


def _is_active_verb_participle_ing_form(low: str) -> bool:
    """Distinguish active robot/motion/posture/jaw `-ing` verb participles (`hovering`, `moving`, `opening`, `holding`) from physical `-ing` mass/artifact nouns (`tubing`, `clothing`, `packaging`, `wiring`, `padding`)."""
    if not _is_present_participle_ing_form(low):
        return False
    raw_stem = low[:-3]
    cands = {low, raw_stem, raw_stem + "e"}
    if len(raw_stem) >= 3 and raw_stem[-1] == raw_stem[-2]:
        cands.add(raw_stem[:-1])
    return any(
        st in _STRICT_TRANSITIVE_PLACEMENT_VERBS
        or st in _TRANSITIVE_REDUCED_PASSIVE_PARTICIPLES
        or st in _AMBITRANSITIVE_PAST_OR_PASSIVE_WORDS
        or st in _PREVERBAL_ASPECTUAL_VERBS
        or _CLAUSE_EARLIER_PREDICATE_HINT_RE.fullmatch(st) is not None
        or _JAW_INNER_VERB_HEAD_RE.fullmatch(st) is not None
        or _RESULTATIVE_MANIP_VERB_RE.fullmatch(st) is not None
        for st in cands
    )


_NON_OBJECT_BARE_POSTVERBAL_WORDS: frozenset[str] = frozenset(
    {
        "here",
        "there",
        "where",
        "when",
        "how",
        "why",
        "which",
        "that",
        "who",
        "whom",
        "whose",
        "away",
        "aside",
        "alone",
        "ahead",
        "back",
        "out",
        "up",
        "down",
        "off",
        "well",
        "fast",
        "faster",
        "slow",
        "slower",
        "quick",
        "quicker",
        "hard",
        "harder",
        "soft",
        "softer",
        "high",
        "higher",
        "low",
        "lower",
        "deep",
        "deeper",
        "far",
        "farther",
        "further",
        "near",
        "nearer",
        "close",
        "closer",
        "late",
        "later",
        "early",
        "earlier",
        "soon",
        "sooner",
        "often",
        "once",
        "twice",
        "long",
        "longer",
        "forever",
        "quiet",
        "silent",
        "motionless",
        "immobile",
        "stationary",
        "ready",
        "idle",
        "active",
        "rigid",
        "taut",
        "slack",
    }
)


def _is_bare_plural_or_mass_object_noun(word: str) -> bool:
    """Return True when `word` can head a bare (determinerless) direct-object NP (`cups`, `metal clamps`, `cutlery`, `fruit`, `soap`, `tableware`, `water`) rather than a closed-class function word, adverb, state adjective, or verb."""
    if (
        word in _BARE_OPENABLE_OBJECT_NOUNS
        or word in _UNCOUNTABLE_WORKSPACE_OBJ_NOUNS
        or word in {"it", "them", "one", "ones", "something", "anything", "everything"}
    ):
        return True
    if len(word) < 3 or not word.isalpha():
        return False
    det_set = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those", "no"}
    if (
        word in det_set
        or word in _CLAUSE_PREPOSITIONS
        or word in _FINITE_MAIN_AUX_WORDS
        or word in _PREVERBAL_ASPECTUAL_VERBS
        or word in _PREVERBAL_MAIN_VP_ADVS
        or word in _PREVERBAL_TIME_AND_FOCUS_ADVS
        or word in _CLAUSE_INITIAL_TIME_ADVS
        or word in _INTRANS_POSTVERBAL_STATE_ADJS
        or word in _HARD_SUBORD_CLAUSE_WORDS
        or word in _NON_OBJECT_BARE_POSTVERBAL_WORDS
        or word in _JAW_EFFECTOR_HEAD_NOUNS
        or _is_adverbial_ly_word(word)
        or _is_active_verb_participle_ing_form(word)
    ):
        return False
    is_plural_noun_shape = (
        len(word) >= 4
        and word.endswith("s")
        and not word.endswith(("ss", "us", "is", "ous"))
    )
    if is_plural_noun_shape:
        return True
    return not (
        word.endswith("ed")
        or word in _TRANSITIVE_REDUCED_PASSIVE_PARTICIPLES
        or word in _AMBITRANSITIVE_PAST_OR_PASSIVE_WORDS
        or word in _STRICT_TRANSITIVE_PLACEMENT_VERBS
        or _CLAUSE_EARLIER_PREDICATE_HINT_RE.fullmatch(word) is not None
        or _JAW_INNER_VERB_HEAD_RE.fullmatch(word) is not None
        or _RESULTATIVE_MANIP_VERB_RE.fullmatch(word) is not None
    )


def _has_direct_object_before_boundary(toks: Sequence[str], verb_idx: int) -> bool:
    """Return True when the verb at `toks[verb_idx]` takes an immediate direct object NP (`placed the cup`, `positioned cups`, `positioned red cups`, `put the cup`, `put down the cup`) without crossing any preposition (`by the operator`, `in a fixed position`)."""
    det_set = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}
    j = verb_idx + 1
    while j < len(toks):
        wj = toks[j]
        if wj in _PHRASAL_OBJ_PARTICLES or _is_adverbial_ly_word(wj):
            j += 1
            continue
        break
    if j >= len(toks) or toks[j] in _CLAUSE_PREPOSITIONS:
        return False
    comp_end = j
    while (
        comp_end < len(toks)
        and toks[comp_end] not in _CLAUSE_PREPOSITIONS
        and toks[comp_end] not in _HARD_SUBORD_CLAUSE_WORDS
        and toks[comp_end] not in {"and", "or", "but", "nor", "so", "yet"}
    ):
        comp_end += 1
    comp = toks[j:comp_end]
    if not comp:
        return False
    if comp[0] in det_set:
        return len(comp) >= 2
    if all(
        w in _INTRANS_POSTVERBAL_STATE_ADJS or _is_adverbial_ly_word(w) for w in comp
    ):
        return False
    return _is_bare_plural_or_mass_object_noun(comp[-1])


def _is_finite_main_vp_head(v0: str, *, has_direct_obj: bool = False) -> bool:
    """Return True when `v0` can head a finite main-clause VP (shared across pre-`between`, post-`NP2`, and post-comma checks, supporting base `spring`/`swing`/`spread` and transitive verbs with direct objects while rejecting `-ing` participles and objectless strictly transitive placement verbs)."""
    if v0 in {"[negated_jaw]", "[static_jaw]", "[resultative_obj_state]"}:
        return True
    if v0 == "[resultative_ing_state]":
        return False
    if v0 in _FINITE_MAIN_AUX_WORDS:
        return True
    if v0 in _PREVERBAL_ASPECTUAL_VERBS and not _is_present_participle_ing_form(v0):
        return True
    if _is_present_participle_ing_form(v0):
        return False
    if has_direct_obj and (
        v0 in _TRANSITIVE_REDUCED_PASSIVE_PARTICIPLES
        or v0 in _AMBITRANSITIVE_PAST_OR_PASSIVE_WORDS
        or v0 in _STRICT_TRANSITIVE_PLACEMENT_VERBS
    ):
        return True
    if v0 in _STRICT_TRANSITIVE_PLACEMENT_VERBS:
        return False
    if (
        _CLAUSE_EARLIER_PREDICATE_HINT_RE.fullmatch(v0) is not None
        or _JAW_INNER_VERB_HEAD_RE.fullmatch(v0) is not None
    ):
        return True
    return v0 not in {"with", "left"} and (
        _RESULTATIVE_MANIP_VERB_RE.fullmatch(v0) is not None
    )


def _is_prenominal_np_modifier_token(word: str) -> bool:
    return (
        word in _COMMON_PRENOMINAL_NP_ADJS
        or word in _CARDINAL_WORD_NUMS
        or bool(_NUMERIC_TOKEN_RE.match(word))
        or _is_active_verb_participle_ing_form(word)
        or (len(word) >= 4 and word.endswith("ed"))
    )


def _match_locative_prep_step(toks: Sequence[str], idx: int) -> int:
    """Return number of tokens (`>= 1`) matched by a single-word or compound locative preposition (`above`, `next to`, `directly in front of`, `[spatial_landmark_arm]`) at `idx`, else `0`."""
    if idx >= len(toks):
        return 0
    w0 = toks[idx]
    if w0 in {"[spatial_landmark_arm]", "[spatial_close]"}:
        return 1
    det_set = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}
    non_inf = _CLAUSE_PREPOSITIONS - {"to"}
    look_i = idx
    if w0 in _PREP_DEGREE_MOD_WORDS and (idx + 1) < len(toks):
        look_i = idx + 1
    for cp in _EXTERNAL_OBJ_COMPOUND_PREPS:
        if tuple(toks[look_i : look_i + len(cp)]) == cp:
            return (look_i - idx) + len(cp)
    if look_i < len(toks):
        wl = toks[look_i]
        if wl in non_inf:
            return (look_i - idx) + 1
        if (
            wl == "to"
            and (look_i + 1) < len(toks)
            and toks[look_i + 1] in (det_set | {"it", "them"})
        ):
            return (look_i - idx) + 1
    return 0


_PP_COORD_OR_CLAUSE_STOPS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "but",
        "nor",
        "so",
        "yet",
        ",",
        ";",
        "while",
        "whereas",
        "when",
        "then",
        "that",
        "which",
        "who",
        "whom",
        "whose",
    }
)


def _consume_pp_end(toks: Sequence[str], prep_idx: int, prep_step: int = 0) -> int:
    """Advance past a single complete single-word or multi-word prepositional phrase (`in place`, `next to the bowl`, `directly in front of the tray`, `[spatial_landmark_arm]`) inside a clause slice, stopping before coordination separators and any subsequent finite main-clause VP."""
    if prep_idx >= len(toks):
        return prep_idx
    if toks[prep_idx] in {"[spatial_landmark_arm]", "[spatial_close]"}:
        return prep_idx + 1
    step = (
        prep_step
        if prep_step > 0
        else max(1, _match_locative_prep_step(toks, prep_idx))
    )
    det_set = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}
    k = prep_idx + step
    if k >= len(toks):
        return k
    if toks[k] in det_set:
        k += 1
        saw_head_noun = False
        while k < len(toks):
            wk = toks[k]
            if (
                wk in _CLAUSE_PREPOSITIONS
                or wk in _FINITE_MAIN_AUX_WORDS
                or wk in _PP_COORD_OR_CLAUSE_STOPS
                or _match_locative_prep_step(toks, k) > 0
            ):
                break
            if not saw_head_noun:
                if (
                    not _is_prenominal_np_modifier_token(wk)
                    or (k + 1) >= len(toks)
                    or (
                        toks[k + 1] in _CLAUSE_PREPOSITIONS
                        or toks[k + 1] in _FINITE_MAIN_AUX_WORDS
                        or toks[k + 1] in _PP_COORD_OR_CLAUSE_STOPS
                        or _match_locative_prep_step(toks, k + 1) > 0
                    )
                ):
                    saw_head_noun = True
                k += 1
                continue
            if wk in _PREVERBAL_MAIN_VP_ADVS or _is_adverbial_ly_word(wk):
                break
            if (k + 1) < len(toks) and toks[k + 1] in (
                _PHRASAL_OBJ_PARTICLES | det_set
            ):
                break
            has_obj_k = _has_direct_object_before_boundary(toks, k)
            if _is_finite_main_vp_head(wk, has_direct_obj=has_obj_k):
                break
            k += 1
        return k
    if toks[k] in _PP_COORD_OR_CLAUSE_STOPS:
        return k
    while (
        (k + 1) < len(toks)
        and toks[k] not in _CLAUSE_PREPOSITIONS
        and toks[k] not in _FINITE_MAIN_AUX_WORDS
        and toks[k] not in _PP_COORD_OR_CLAUSE_STOPS
        and toks[k + 1] not in _PP_COORD_OR_CLAUSE_STOPS
        and _match_locative_prep_step(toks, k) == 0
        and (
            _is_prenominal_np_modifier_token(toks[k])
            or not _is_finite_main_vp_head(
                toks[k], has_direct_obj=_has_direct_object_before_boundary(toks, k)
            )
        )
    ):
        k += 1
    return min(len(toks), k + 1)


def _classify_prefix_verb_before_between(pre_toks: list[str]) -> str:
    """Classify `pre_toks` before `between` into `'finite'` (`hover between`, `are held between`, `placed/positioned/put the cup between`), `'ambiguous_ed'` (`aligned between`, `aligned with the slot between`), or `'none'` (`The right jaws`, `hovering between`, `held between`, `held in place between`, `placed by the operator between`)."""
    if not pre_toks:
        return "none"
    eff_indices = [i for i, w in enumerate(pre_toks) if w in _JAW_EFFECTOR_HEAD_NOUNS]
    det_set = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}
    if eff_indices:
        first_eff = eff_indices[0]
        for vi in range(first_eff):
            if any(pre_toks[di] in det_set for di in range(vi + 1, first_eff)) and (
                _is_finite_main_vp_head(pre_toks[vi], has_direct_obj=True)
            ):
                return "finite"
        after_eff = pre_toks[eff_indices[-1] + 1 :]
    else:
        after_eff = pre_toks
    saw_inf_to = False
    saw_ambig_ed = False
    idx_w = 0
    while idx_w < len(after_eff):
        w = after_eff[idx_w]
        if w == "to":
            if (idx_w + 1) < len(after_eff) and after_eff[idx_w + 1] in (
                det_set | {"it", "them"}
            ):
                idx_w = _consume_pp_end(after_eff, idx_w)
            else:
                saw_inf_to = True
                idx_w += 1
            continue
        if saw_inf_to:
            if w in _PREVERBAL_MAIN_VP_ADVS or _is_adverbial_ly_word(w):
                idx_w += 1
                continue
            saw_inf_to = False
            idx_w += 1
            continue
        if w in (_CLAUSE_PREPOSITIONS - {"to"}):
            idx_w = _consume_pp_end(after_eff, idx_w)
            continue
        has_direct_obj_after = _has_direct_object_before_boundary(after_eff, idx_w)
        if w in _TRANSITIVE_REDUCED_PASSIVE_PARTICIPLES:
            if has_direct_obj_after:
                return "finite"
            idx_w += 1
            continue
        if w in _AMBITRANSITIVE_PAST_OR_PASSIVE_WORDS:
            if has_direct_obj_after:
                return "finite"
            saw_ambig_ed = True
            idx_w += 1
            continue
        if _is_finite_main_vp_head(w, has_direct_obj=has_direct_obj_after):
            return "finite"
        idx_w += 1
    return "ambiguous_ed" if saw_ambig_ed else "none"


def _starts_with_main_clause_vp(rem_toks: list[str]) -> bool:
    """Return True only when `rem_toks` immediately begins the governing clause's own finite VP (optional pre-verbal adverbs + finite verb/auxiliary), rejecting predicates borrowed across `and`, `to`-infinitives, or prepositional adjuncts."""
    idx = 0
    while idx < len(rem_toks):
        w = rem_toks[idx]
        if w == "[spatial_landmark_arm]":
            idx += 1
            continue
        if w in _PREVERBAL_MAIN_VP_ADVS or _is_adverbial_ly_word(w):
            idx += 1
            continue
        if (
            idx > 0
            and w in {"and", "or"}
            and (idx + 1) < len(rem_toks)
            and (
                rem_toks[idx + 1] in _PREVERBAL_MAIN_VP_ADVS
                or _is_adverbial_ly_word(rem_toks[idx + 1])
            )
        ):
            idx += 1
            continue
        break
    if idx >= len(rem_toks):
        return False
    return _is_finite_main_vp_head(
        rem_toks[idx],
        has_direct_obj=_has_direct_object_before_boundary(rem_toks, idx),
    )


def _mask_between_landmark_arm_pps(text: str) -> str:
    """Symmetrically mask `between <arm_NP> and <obj_NP>` and `between <obj_NP> and <arm_NP>` using the explicit `between ... and ...` structural boundary and longest-valid entity NP verification while preserving the main clause's own finite VP."""
    post_and_hard_stop_words = (
        _HARD_SUBORD_CLAUSE_WORDS
        | _PREVERBAL_FINITE_AUX_WORDS
        | _PREVERBAL_ASPECTUAL_VERBS
        | {
            "and",
            "or",
            "but",
            "nor",
            "so",
            "yet",
            "now",
            "then",
            "soon",
            "later",
            "afterward",
            "afterwards",
            "thereafter",
            "meanwhile",
            "also",
            "too",
            "again",
            "once",
            "twice",
            "simultaneously",
            "immediately",
            "suddenly",
            "gradually",
            "eventually",
            "finally",
            "subsequently",
        }
    )
    spans: list[tuple[int, int]] = []
    min_pos = 0
    for bm in _BETWEEN_WORD_RE.finditer(text):
        if bm.start() < min_pos:
            continue
        tail = text[bm.end() :]
        tok_matches = list(_JAW_POST_TOKEN_RE.finditer(tail[:160]))
        clause_limit = len(tok_matches)
        for ti, tm in enumerate(tok_matches):
            tk = tm.group(0)
            low = tk.lower()
            if (
                (len(tk) == 1 and tk in ".,;!?()[]/")
                or (
                    tk.startswith("[")
                    and tk.endswith("]")
                    and low
                    not in (
                        {
                            "[spatial_close]",
                            "[negated_jaw]",
                            "[static_jaw]",
                        }
                        | _RESULTATIVE_STATE_PLACEHOLDERS
                    )
                )
                or low in _HARD_SUBORD_CLAUSE_WORDS
            ):
                clause_limit = ti
                break
        # Determine whether the local clause prefix before `between` introduces an arm/entity subject that STILL requires its own finite VP immediately after `NP2`.
        pre_clause_slice = re.split(
            r"[.;,!?—–]|\b(?:and|but|or|nor|so|yet|while|whereas|when|before|after|until|once|because|since)\b",
            text[: bm.start()],
            flags=re.IGNORECASE,
        )[-1]
        pre_toks = [
            m.group(0).lower() for m in _JAW_POST_TOKEN_RE.finditer(pre_clause_slice)
        ]
        pre_has_arm_subj = any(w in _JAW_EFFECTOR_HEAD_NOUNS for w in pre_toks)
        pre_verb_status = _classify_prefix_verb_before_between(pre_toks)
        pre_has_verb = pre_verb_status == "finite"
        stopped_at_comma = (
            clause_limit < len(tok_matches)
            and tok_matches[clause_limit].group(0) == ","
        )
        after_comma_toks: list[str] = []
        if stopped_at_comma:
            for ac_i in range(clause_limit + 1, len(tok_matches)):
                ac_tk = tok_matches[ac_i].group(0)
                ac_low = ac_tk.lower()
                if (
                    len(ac_tk) == 1 and ac_tk in ".,;!?()[]/"
                ) or ac_low in _HARD_SUBORD_CLAUSE_WORDS:
                    break
                after_comma_toks.append(ac_low)
        post_comma_is_orphan_subj_vp = (
            bool(after_comma_toks)
            and after_comma_toks[0]
            not in {
                "and",
                "or",
                "but",
                "nor",
                "so",
                "yet",
                "then",
                "later",
                "afterward",
                "afterwards",
                "thereafter",
                "subsequently",
                "meanwhile",
                "also",
            }
            and _starts_with_main_clause_vp(after_comma_toks)
        )
        comma_closes_complete_clause = (
            stopped_at_comma and not post_comma_is_orphan_subj_vp
        )
        needs_post_np2_pred = (
            pre_has_arm_subj
            and not pre_has_verb
            and (not stopped_at_comma or comma_closes_complete_clause)
        )
        allow_ambig_ed_fallback = (
            needs_post_np2_pred and pre_verb_status == "ambiguous_ed"
        )

        matched_end_abs: int | None = None
        vp_modes: tuple[bool, ...] = (
            (True, False) if allow_ambig_ed_fallback else (needs_post_np2_pred,)
        )
        for require_trailing_vp in vp_modes:
            for and_idx in range(1, min(clause_limit, 16)):
                if tok_matches[and_idx].group(0).lower() != "and":
                    continue
                np1 = [tok_matches[k].group(0).lower() for k in range(and_idx)]
                np1_is_arm = _is_unilateral_landmark_arm_np_words(np1)
                np1_is_obj = (not np1_is_arm) and _is_valid_between_partner_np_words(
                    np1
                )
                if not (np1_is_arm or np1_is_obj):
                    continue
                np2_start = and_idx + 1
                if np2_start >= clause_limit:
                    continue
                np2_end_ceil = np2_start
                while np2_end_ceil < min(clause_limit, np2_start + 15):
                    tk2 = tok_matches[np2_end_ceil].group(0)
                    low2 = tk2.lower()
                    if low2 in post_and_hard_stop_words or (
                        tk2.startswith("[")
                        and tk2.endswith("]")
                        and low2 != "[spatial_close]"
                    ):
                        break
                    np2_end_ceil += 1
                raw_np2 = [
                    tok_matches[k].group(0).lower()
                    for k in range(np2_start, np2_end_ceil)
                ]
                if (
                    require_trailing_vp
                    and allow_ambig_ed_fallback
                    and np1_is_arm
                    and np2_end_ceil == clause_limit
                    and "with" in raw_np2
                    and _is_valid_between_partner_np_words(raw_np2)
                ):
                    with_pos = len(raw_np2) - 1 - raw_np2[::-1].index("with")
                    if any(
                        w in _BARE_OPENABLE_OBJECT_NOUNS
                        for w in raw_np2[with_pos + 1 :]
                    ):
                        continue
                for k_len in range(len(raw_np2), 0, -1):
                    cand_np2 = raw_np2[:k_len]
                    if np1_is_obj:
                        ok_pair = _is_unilateral_landmark_arm_np_words(cand_np2)
                    else:
                        ok_pair = not _is_unilateral_landmark_arm_np_words(
                            cand_np2
                        ) and _is_valid_between_partner_np_words(cand_np2)
                    if not ok_pair:
                        continue
                    if require_trailing_vp:
                        rem_toks = [
                            tok_matches[r_i].group(0).lower()
                            for r_i in range(np2_start + k_len, clause_limit)
                        ]
                        if not _starts_with_main_clause_vp(rem_toks):
                            continue
                    matched_end_abs = (
                        bm.end() + tok_matches[np2_start + k_len - 1].end()
                    )
                    break
                if matched_end_abs is not None:
                    break
            if matched_end_abs is not None:
                break
        if matched_end_abs is not None:
            spans.append((bm.start(), matched_end_abs))
            min_pos = matched_end_abs
    if not spans:
        return text
    pieces: list[str] = []
    cur = 0
    for s_i, e_i in spans:
        pieces.append(text[cur:s_i])
        pieces.append(" [spatial_landmark_arm] ")
        cur = e_i
    pieces.append(text[cur:])
    return "".join(pieces)


def mask_nominal_jaw_objects(text: str) -> str:
    """Mask spatial 'close to <NP>', spatial-landmark effector PPs (`above and behind the left gripper`, `between the tray and the left gripper`), external-object resultatives/inchoatives, container 'opening' nouns, prior-state past participles, and attributive 'open/closed/narrow <noun>' modifiers before clause splitting."""
    out = _SPATIAL_CLOSE_PROXIMITY_RE.sub(
        " [spatial_close] ", normalize_apostrophes(text)
    )
    # Resolve only directly coordinated jaw pronouns, never e.g. doors.
    out = re.sub(
        r"(?i)\b((jaws|fingers)\s+(?:and\s+)?then\s+(?:\w+ly\s+)?"
        r"(?:clos(?:e|es|ed|ing)|open(?:s|ed|ing)?)\s+)them\b",
        r"\1the \2", out,
    )
    out = _PRIOR_PARTICIPLE_JAW_OBJ_RE.sub(" [prior_jaw_participle_obj] ", out)
    out = _NOMINAL_NARROW_PART_RE.sub(" [nominal_narrow_part] ", out)
    out = _mask_between_landmark_arm_pps(out)
    out = _SPATIAL_LANDMARK_ARM_PP_RE.sub(" [spatial_landmark_arm] ", out)
    out = _mask_resultative_obj_states(out)
    out = _mask_inchoative_obj_clauses(out)
    out = _mask_nominal_opening_nouns(out)
    return _mask_attributive_jaw_adj(out)


def strip_negated_jaw_claims(text: str) -> str:
    """Mask negated jaw actions, spatial proximity, spatial-landmark effector PPs, external-object resultatives/inchoatives, container 'opening' nouns, prior-state past participles, and static/attributive aperture states."""
    out = re.sub(
        r"\b(?:rather than (?:clamp|pinch|close|open)|(?:placement and )?release (?:is|are) not established|"
        r"(?:the|a) released (?=[a-z])|no (?:shelf )?(?:contact|placement|insertion) or release)\b",
        " [negated_jaw] ", normalize_apostrophes(text), flags=re.IGNORECASE,
    )
    out = _NEGATED_JAW_CLAIM_RE.sub(" [negated_jaw] ", out)
    out = _PRIOR_PARTICIPLE_JAW_OBJ_RE.sub(" [prior_jaw_participle_obj] ", out)
    out = _NOMINAL_NARROW_PART_RE.sub(" [nominal_narrow_part] ", out)
    out = _SPATIAL_CLOSE_PROXIMITY_RE.sub(" [spatial_close] ", out)
    out = _mask_between_landmark_arm_pps(out)
    out = _SPATIAL_LANDMARK_ARM_PP_RE.sub(" [spatial_landmark_arm] ", out)
    out = _mask_resultative_obj_states(out)
    out = _mask_inchoative_obj_clauses(out)
    out = _mask_nominal_opening_nouns(out)
    out = _mask_attributive_jaw_adj(out)
    return _STATIC_JAW_STATE_RE.sub(" [static_jaw] ", out)


def _collect_jaw_np_words(
    tokens: list[str], start_idx: int
) -> tuple[list[str], str | None, int]:
    """Collect NP tokens from `start_idx` up to punctuation, `_JAW_NP_STOP_WORDS`, or a new NP determiner/numeral boundary (e.g. `the drawer` before `a little` / `all the way`)."""
    words: list[str] = []
    stop_tok: str | None = None
    idx = start_idx
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.startswith("[") and tok.endswith("]"):
            idx += 1
            continue
        if len(tok) == 1 and tok in ".,;!?()[]/":
            stop_tok = tok
            break
        low = tok.lower()
        if low in _JAW_NP_STOP_WORDS:
            stop_tok = low
            break
        if words:
            if low in _NEW_NP_BOUNDARY_DETS:
                stop_tok = low
                break
            if (
                low in _CARDINAL_WORD_NUMS or bool(_NUMERIC_TOKEN_RE.match(low))
            ) and words[-1] not in _PRE_NUMERAL_NP_ADJS:
                stop_tok = low
                break
        words.append(low)
        idx += 1
    while (
        words
        and words[-1].endswith("ly")
        and len(words[-1]) >= 4
        and words[-1] not in _NON_ADVERB_LY_NOUNS
    ):
        words.pop()
    return words, stop_tok, idx


def _is_post_head_degree_word(low: str) -> bool:
    return low in (
        _POST_MEASURE_DEGREE_TAIL_WORDS | {"even", "still", "way"}
    ) or _is_adverbial_ly_word(low)


def _is_measure_or_degree_np(first_low: str, np_words: list[str]) -> bool:
    if not np_words:
        return False
    if np_words[-1] in _JAW_MEASURE_HEAD_NOUNS:
        return True
    if first_low in {"some", "any", "much"} and all(
        _is_post_head_degree_word(w) for w in np_words
    ):
        return True
    core_indices = [i for i, w in enumerate(np_words) if w in _JAW_MEASURE_HEAD_NOUNS]
    if core_indices:
        tail_after_core = np_words[core_indices[-1] + 1 :]
        if tail_after_core and all(
            _is_post_head_degree_word(w) for w in tail_after_core
        ):
            return True
    return False


def _np_head_is_effector(det_tok: str, np_words: list[str]) -> bool:
    if not np_words:
        return False
    trimmed = list(np_words)
    while (
        len(trimmed) >= 2
        and _is_post_head_degree_word(trimmed[-1])
        and any(
            w in (_JAW_EFFECTOR_HEAD_NOUNS | {"one", "ones", "left", "right"})
            for w in trimmed[:-1]
        )
    ):
        trimmed.pop()
    head = trimmed[-1]
    if head in _JAW_EFFECTOR_HEAD_NOUNS:
        return True
    if head in {"left", "right"} and len(trimmed) == 1 and det_tok in {"the", "its"}:
        return True
    return head in {"one", "ones"} and any(
        w in {"left", "right", "left-hand", "right-hand", "other", "opposite", "both"}
        for w in (det_tok, *trimmed[:-1])
    )


def _is_external_jaw_direct_object(
    text: str, verb_end: int, *, is_open_verb: bool
) -> bool:
    """Return True when `open*` / `close*` takes a non-effector external direct object (`the drawer`, `a little bag`, `it`) rather than an intransitive/degree complement (`a tiny bit`, `a little`, `a lot`, `the entire way`) or effector object (`the right gripper`)."""
    tail = text[verb_end:].lstrip()
    if not tail or tail[0] in ".,;!?):]/":
        return False
    tokens = [m.group(0) for m in _JAW_POST_TOKEN_RE.finditer(tail[:120])]
    idx = 0
    while (
        idx < len(tokens) and tokens[idx].startswith("[") and tokens[idx].endswith("]")
    ):
        idx += 1
    if idx >= len(tokens):
        return False
    first_low = tokens[idx].lower()
    particles = {"up", "wide"} if is_open_verb else {"up", "shut", "tight"}
    if first_low in particles:
        idx += 1
        while (
            idx < len(tokens)
            and tokens[idx].startswith("[")
            and tokens[idx].endswith("]")
        ):
            idx += 1
        if idx >= len(tokens):
            return False
        first_low = tokens[idx].lower()
    if (
        first_low in {"just", "only", "merely", "even"}
        and (idx + 1) < len(tokens)
        and (
            tokens[idx + 1].lower()
            in (
                _JAW_DET_OR_QUANT_WORDS
                | {"this", "that", "these", "those", "it", "them"}
            )
            or tokens[idx + 1].lower() in _BARE_OPENABLE_OBJECT_NOUNS
        )
    ):
        idx += 1
        first_low = tokens[idx].lower()
    if len(first_low) == 1 and first_low in ".,;!?()[]/":
        return False
    if first_low in {"it", "them"}:
        return True
    next_low = tokens[idx + 1].lower() if (idx + 1) < len(tokens) else ""
    if (first_low, next_low) in {("each", "other"), ("one", "another")}:
        return False
    if first_low in _BARE_OPENABLE_OBJECT_NOUNS:
        return True
    if first_low in {"this", "that", "these", "those"}:
        np_words, _stop, _end_i = _collect_jaw_np_words(tokens, idx + 1)
        if (
            first_low in {"this", "that"}
            and np_words
            and np_words[-1] in {"far", "much", "wide", "tight", "way"}
        ):
            return False
        if not np_words:
            # Check if followed immediately by a `-ly` degree/manner adverb (`open this slowly`) vs pronoun (`open that.`)
            return not (
                next_low.endswith("ly") and next_low not in _NON_ADVERB_LY_NOUNS
            )
        return not _np_head_is_effector(first_low, np_words)
    if (
        first_low in _JAW_DET_OR_QUANT_WORDS
        or bool(_NUMERIC_TOKEN_RE.match(first_low))
        or first_low.endswith(("'s", "s'"))
    ):
        np_words, stop_tok, next_idx = _collect_jaw_np_words(tokens, idx + 1)
        if not np_words:
            if first_low in {
                "all",
                "some",
                "any",
                "much",
                "half",
                "part",
                "most",
                "both",
            } and stop_tok in {
                "at",
                "more",
                "further",
                "farther",
                "wider",
                "narrower",
                "closer",
                "tighter",
                "looser",
                "less",
                "together",
                "once",
                "over",
                "through",
                "up",
                "down",
                "out",
                "apart",
            }:
                return False
            if (
                first_low
                in {
                    "rest",
                    "part",
                    "half",
                    "most",
                    "all",
                    "both",
                    "some",
                    "any",
                    "each",
                    "either",
                    "neither",
                    "one",
                    "two",
                    "three",
                    "four",
                }
                and stop_tok == "of"
            ):
                np2_words, _st2, _i2 = _collect_jaw_np_words(tokens, next_idx + 1)
                if not np2_words:
                    return False
                if np2_words[-1] in _JAW_MEASURE_HEAD_NOUNS:
                    return False
                det2 = np2_words[0] if len(np2_words) > 1 else first_low
                return not _np_head_is_effector(det2, np2_words)
            return False
        head = np_words[-1]
        if stop_tok == "of" and head in {
            "lot",
            "deal",
            "couple",
            "pair",
            "few",
            "bit",
            "little",
            "fraction",
            "quarter",
            "third",
            "part",
            "half",
            "rest",
        }:
            np2_words, _st2, _i2 = _collect_jaw_np_words(tokens, next_idx + 1)
            if np2_words:
                if _is_measure_or_degree_np(first_low, np2_words):
                    return False
                det2 = np2_words[0] if len(np2_words) > 1 else first_low
                return not _np_head_is_effector(det2, np2_words)
        if _is_measure_or_degree_np(first_low, np_words):
            return False
        return not _np_head_is_effector(first_low, np_words)
    return False


_SIMPLE_EN_OPEN_VERB_RE = re.compile(r"\bopen(?:s|ed|ing)?\b", re.IGNORECASE)
_SIMPLE_EN_CLOSE_VERB_RE = re.compile(r"\bclos(?:e|es|ed|ing)\b", re.IGNORECASE)
_HARD_SUBORD_CLAUSE_WORDS: frozenset[str] = frozenset(
    {
        "while",
        "whereas",
        "as",
        "when",
        "whenever",
        "where",
        "wherever",
        "once",
        "until",
        "till",
        "after",
        "before",
        "because",
        "since",
        "although",
        "though",
        "causing",
        "letting",
        "making",
        "allowing",
    }
)
_CLAUSE_EARLIER_PREDICATE_HINT_RE = re.compile(
    r"(?:\[(?:negated_jaw|static_jaw|resultative_obj_state|resultative_ing_state|external_obj_clause)\]"
    r"|\b(?:open(?:s|ed|ing)?|clos(?:e|es|ed|ing)|releas(?:e|es|ed|ing)|clamp(?:s|ed|ing)?|"
    r"pinch(?:es|ed|ing)?|squeez(?:e|es|ed|ing)|narrow(?:s|ed|ing)?|widen(?:s|ed|ing)?|"
    r"push(?:es|ed|ing)?|pull(?:s|ed|ing)?|slid(?:e|es|ing)?|press(?:es|ed|ing)?|"
    r"forc(?:e|es|ed|ing)|slam(?:s|med|ming)?|snap(?:s|ped|ping)?|flip(?:s|ped|ping)?|"
    r"fold(?:s|ed|ing)?|twist(?:s|ed|ing)?|driv(?:e|es|en|ing)|drove|swing(?:s|ing)?|swung|"
    r"pr(?:y|ies|ied|ying)|pop(?:s|ped|ping)?|cut(?:s|ting)?|tear(?:s|ing)?|tore|"
    r"keep(?:s|ing)?|kept|leav(?:e|es|ing)|"
    r"mov(?:e|es|ed|ing)|shifts?|shifted|shifting|lifts?|lifted|lifting|lowers?|lowered|lowering|"
    r"raises?|raised|raising|rises?|rose|rising|descends?|descended|descending|"
    r"reaches?|reached|reaching|grasps?|grasped|grasping|grips?|gripped|gripping|"
    r"picks?|picked|picking|carr(?:y|ies|ied|ying)|brings?|brought|bringing|takes?|took|taken|taking|"
    r"supports?|supported|supporting|secures?|secured|securing|transfers?|transferred|transferring|"
    r"approaches|approached|approaching|approach|touches|touched|touching|touch|"
    r"contacts?|contacted|contacting|taps?|tapped|tapping|nudg(?:e|es|ed|ing)|bumps?|bumped|bumping|"
    r"clears?|cleared|clearing|enters?|entered|entering|exits?|exited|exiting|"
    r"holds?|held|holding|hovers?|hovered|hovering|"
    r"rotat(?:e|es|ed|ing)|turns?|turned|turning|tilts?|tilted|tilting|places?|placed|placing|"
    r"positions?|positioned|positioning|puts?|putting|sets?|setting|"
    r"locat(?:e|es|ed|ing)|situat(?:e|es|ed|ing)|park(?:s|ed|ing)?|station(?:s|ed|ing)?|"
    r"inserts?|inserted|inserting|centers?|centered|centering|mounts?|mounted|mounting|"
    r"com(?:e|es|ing)|came|go(?:es|ing)?|went|gone|return(?:s|ed|ing)?|arriv(?:e|es|ed|ing)|"
    r"paus(?:e|es|ed|ing)|stops?|stopped|stopping|waits?|waited|waiting|rests?|rested|resting|"
    r"stays?|stayed|staying|remains?|remained|remaining|settles?|settled|settling|"
    r"drops?|dropped|dropping|"
    r"bounces?|bounced|bouncing|wobbles?|wobbled|wobbling|hesitates?|hesitated|hesitating|"
    r"revers(?:e|es|ed|ing)|chang(?:e|es|ed|ing)|pivots?|pivoted|pivoting|swivels?|swiveled|swiveling|"
    r"glides?|glided|gliding|latches?|latched|latching|unlatches?|unlatched|unlatching|"
    r"locks?|locked|locking|unlocks?|unlocked|unlocking|clicks?|clicked|clicking|"
    + _DYNAMIC_JAW_OPEN_VERB_ALT_PAT
    + r"|"
    r"retracts?|retracted|retracting|extends?|extended|extending|advances?|advanced|advancing|"
    r"withdraws?|withdrew|withdrawn|withdrawing|retreats?|retreated|retreating|"
    r"aligns?|aligned|aligning|lingers?|lingered|lingering|adjusts?|adjusted|adjusting)\b)",
    re.IGNORECASE,
)


def _clean_clause_subject_slice(slice_toks: list[str]) -> list[str]:
    lows = [t.lower() for t in slice_toks if t != ","]
    while lows and lows[0] in ({"and", "but", "or", "so"} | _HARD_SUBORD_CLAUSE_WORDS):
        lows.pop(0)
    lows = _strip_leading_clause_time_adverbs(lows)
    subj, _a, _b, _c = _strip_preverbal_aux_and_adverbs(lows)
    return subj


def _is_non_effector_entity_subject_np(np_toks: list[str]) -> bool:
    """Return True when `np_toks` forms an explicit non-effector external-object entity subject NP (`the door`, `the doors directly below the gripper`, `doors`)."""
    if not np_toks:
        return False
    if _is_valid_effector_subject_np(np_toks):
        return False
    det_set = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}
    if np_toks[-1] in det_set or np_toks[-1] in _TEMPORAL_NON_OBJECT_HEADS:
        return False
    body_toks = list(np_toks[1:]) if np_toks[0] in det_set else list(np_toks)
    for rel_i in range(1, len(body_toks)):
        if body_toks[rel_i] in {"that", "which"} and len(body_toks[rel_i + 1 :]) >= 2:
            body_toks = body_toks[:rel_i]
            break
    core_only, pp_list = _split_np_core_and_locative_pps(
        body_toks, single_preps=_EXTERNAL_OBJ_LOCATIVE_SINGLE_PREPS, max_pps=3
    )
    head_check_words = list(core_only) if pp_list is not None else list(body_toks)
    if pp_list is not None:
        for p_tup, p_ws in pp_list:
            if p_tup == ("of",):
                head_check_words.extend(p_ws)
    if any(w in (_JAW_EFFECTOR_HEAD_NOUNS | {"robot"}) for w in head_check_words):
        return False
    first_w = np_toks[0]
    return first_w in (det_set | _BARE_OPENABLE_OBJECT_NOUNS) or any(
        w in _BARE_OPENABLE_OBJECT_NOUNS for w in head_check_words
    )


def _advance_inherited_subject(
    clause_slice: list[str],
    first_pred_rel_idx: int | None,
    inherited_subject: list[str],
) -> list[str]:
    """Advance `inherited_subject` only when `clause_slice` introduces a verified effector or external-object entity NP, preserving antecedent identity across omitted subjects (`comes to rest`) and pronouns (`it comes to rest`)."""
    if "[external_obj_clause]" in clause_slice:
        return ["the", "object"]
    subj_end = (
        first_pred_rel_idx if first_pred_rel_idx is not None else len(clause_slice)
    )
    cand_subj = _clean_clause_subject_slice(clause_slice[:subj_end])
    if not cand_subj or cand_subj[0] in {"it", "they"}:
        return inherited_subject
    if _is_valid_effector_subject_np(cand_subj):
        return cand_subj
    det_set = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}
    if cand_subj[0] in det_set and len(cand_subj) >= 2:
        if _is_valid_external_obj_np_body(cand_subj[0], cand_subj[1:]):
            return cand_subj
        for k in range(len(cand_subj) - 1, 1, -1):
            pref = cand_subj[:k]
            if _is_valid_effector_subject_np(pref) or _is_valid_external_obj_np_body(
                pref[0], pref[1:]
            ):
                return pref
        return inherited_subject
    if _is_non_effector_entity_subject_np(cand_subj):
        return cand_subj
    return inherited_subject


def _scan_clause_state_before_pos(
    jc_pos: str, limit_pos: int
) -> tuple[list[re.Match[str]], int, bool, int | None, bool, list[str]]:
    """Single shared left-to-right clause & relative-clause scope scanner up to `limit_pos`, returning `(tok_matches, clause_start_idx, seen_main_pred, first_pred_idx, rel_open, inherited_subject)`."""
    raw_matches = list(_JAW_POST_TOKEN_RE.finditer(jc_pos[:limit_pos]))
    raw_toks = [m.group(0) for m in raw_matches]
    clause_start = 0
    between_open = False
    rel_open = False
    rel_had_leading_comma = False
    rel_seen_verb = False
    rel_aux_awaiting_lex = False
    rel_after_coord = False
    subj_end_before_rel: int | None = None
    seen_pred = False
    first_pred_idx: int | None = None
    inherited_subject: list[str] = []
    det_or_pron_starts = (
        _JAW_DET_OR_QUANT_WORDS
        | {"this", "that", "these", "those", "it", "they"}
        | _BARE_OPENABLE_OBJECT_NOUNS
        | _JAW_EFFECTOR_HEAD_NOUNS
        | {"left", "right", "left-hand", "right-hand", "robot"}
    )

    def _resolve_clause_predicate(end_i: int) -> tuple[bool, int | None]:
        if seen_pred:
            rel_i = (
                (first_pred_idx - clause_start) if first_pred_idx is not None else None
            )
            return True, rel_i
        seg_slice = raw_toks[clause_start:end_i]
        if "[external_obj_clause]" in seg_slice:
            return True, 0
        indexed_lows = [
            (rel_k, tok.lower()) for rel_k, tok in enumerate(seg_slice) if tok != ","
        ]
        while indexed_lows and indexed_lows[0][1] in (
            {"and", "but", "or", "so"}
            | _HARD_SUBORD_CLAUSE_WORDS
            | _CLAUSE_INITIAL_TIME_ADVS
        ):
            indexed_lows.pop(0)
        if not indexed_lows:
            return False, None
        if indexed_lows[0][1] in {"it", "they"} and len(indexed_lows) >= 2:
            tail_content = [
                (rk, w)
                for rk, w in indexed_lows[1:]
                if w not in (_PREVERBAL_TIME_AND_FOCUS_ADVS | _CLAUSE_INITIAL_TIME_ADVS)
                and not _is_adverbial_ly_word(w)
            ]
            if tail_content:
                return True, tail_content[0][0]
        if inherited_subject and indexed_lows[0][1] not in det_or_pron_starts:
            return True, 0
        return False, None

    for i, tk in enumerate(raw_toks):
        low = tk.lower().replace("\u2010", "-").replace("\u2011", "-")
        if (len(tk) == 1 and tk in ".;!?()/") or "—" in jc_pos[
            (raw_matches[i - 1].end() if i > 0 else 0) : raw_matches[i].start()
        ]:
            clause_start = i + 1 if (len(tk) == 1 and tk in ".;!?()/") else i
            between_open = False
            rel_open = False
            rel_had_leading_comma = False
            rel_seen_verb = False
            rel_aux_awaiting_lex = False
            rel_after_coord = False
            subj_end_before_rel = None
            seen_pred = False
            first_pred_idx = None
            inherited_subject = []
            if len(tk) == 1 and tk in ".;!?()/":
                continue
        if tk == ",":
            if rel_open and not rel_had_leading_comma:
                rel_after_coord = True
                continue
            rel_open = False
            rel_had_leading_comma = False
            rel_seen_verb = False
            rel_aux_awaiting_lex = False
            rel_after_coord = False
            first_cl_low = raw_toks[clause_start].lower() if clause_start < i else ""
            has_p, rel_pred = _resolve_clause_predicate(i)
            if has_p:
                inherited_subject = _advance_inherited_subject(
                    raw_toks[clause_start:i], rel_pred, inherited_subject
                )
                clause_start = i + 1
                between_open = False
                subj_end_before_rel = None
                seen_pred = False
                first_pred_idx = None
            elif (
                first_cl_low in (_JAW_NP_STOP_WORDS | _HARD_SUBORD_CLAUSE_WORDS)
                or _is_present_participle_ing_form(first_cl_low)
                or first_cl_low in _TRANSITIVE_REDUCED_PASSIVE_PARTICIPLES
            ):
                clause_start = i + 1
                between_open = False
                subj_end_before_rel = None
                seen_pred = False
                first_pred_idx = None
            continue
        if (
            not seen_pred
            and not rel_open
            and i > clause_start
            and low in {"that", "which", "who", "whom", "whose"}
            and raw_toks[i - 1].lower()
            not in (
                _JAW_DET_OR_QUANT_WORDS
                | {"this", "that", "these", "those", "and", "or", "but", "so"}
                | _CLAUSE_PREPOSITIONS
                | _FINITE_MAIN_AUX_WORDS
            )
        ):
            rel_open = True
            rel_had_leading_comma = raw_toks[i - 1] == ","
            rel_seen_verb = False
            rel_aux_awaiting_lex = False
            rel_after_coord = False
            subj_end_before_rel = i - 1 if rel_had_leading_comma else i
            continue
        if low == "between":
            between_open = True
            continue
        if low in _HARD_SUBORD_CLAUSE_WORDS:
            has_unclosed_subj_part = not seen_pred and any(
                _is_present_participle_ing_form(raw_toks[k].lower())
                or raw_toks[k].lower() == "[resultative_ing_state]"
                for k in range(clause_start, i)
            )
            if (rel_open or has_unclosed_subj_part) and low in {
                "while",
                "when",
                "as",
                "before",
                "after",
                "until",
                "once",
                "without",
            }:
                sub_probe = i + 1
                while sub_probe < len(raw_toks) and (
                    raw_toks[sub_probe].lower() in _PREVERBAL_MAIN_VP_ADVS
                    or _is_adverbial_ly_word(raw_toks[sub_probe].lower())
                    or (
                        raw_toks[sub_probe].lower() == "no"
                        and (sub_probe + 1) < len(raw_toks)
                        and raw_toks[sub_probe + 1].lower() in {"longer", "more"}
                    )
                    or (
                        sub_probe > 0
                        and raw_toks[sub_probe - 1].lower() == "no"
                        and raw_toks[sub_probe].lower() in {"longer", "more"}
                    )
                ):
                    sub_probe += 1
                if sub_probe < len(raw_toks) and (
                    _is_present_participle_ing_form(raw_toks[sub_probe].lower())
                    or raw_toks[sub_probe].lower() in _SEMANTIC_VP_PLACEHOLDERS
                ):
                    if rel_open:
                        rel_after_coord = True
                    continue
            has_p, rel_pred = _resolve_clause_predicate(i)
            if has_p:
                inherited_subject = _advance_inherited_subject(
                    raw_toks[clause_start:i], rel_pred, inherited_subject
                )
            clause_start = i + 1
            between_open = False
            rel_open = False
            rel_had_leading_comma = False
            rel_seen_verb = False
            rel_aux_awaiting_lex = False
            rel_after_coord = False
            subj_end_before_rel = None
            seen_pred = False
            first_pred_idx = None
            continue
        if low == "then" and i > clause_start and not rel_open:
            has_p, rel_pred = _resolve_clause_predicate(i)
            if has_p:
                inherited_subject = _advance_inherited_subject(
                    raw_toks[clause_start:i], rel_pred, inherited_subject
                )
                clause_start = i + 1
                between_open = False
                subj_end_before_rel = None
                seen_pred = False
                first_pred_idx = None
                continue
        if low in {"and", "but", "or", "so", "nor", "yet"}:
            if between_open and low == "and":
                between_open = False
                continue
            if rel_open and low in {"and", "or"}:
                rel_after_coord = True
                continue
            has_p, rel_pred = _resolve_clause_predicate(i)
            is_empty_after_comma = (
                bool(inherited_subject)
                and i > 0
                and raw_toks[i - 1] == ","
                and clause_start >= i
            )
            if has_p or is_empty_after_comma or low in {"but", "so", "nor", "yet"}:
                if has_p:
                    inherited_subject = _advance_inherited_subject(
                        raw_toks[clause_start:i], rel_pred, inherited_subject
                    )
                clause_start = i + 1
                between_open = False
                rel_open = False
                rel_had_leading_comma = False
                rel_seen_verb = False
                rel_aux_awaiting_lex = False
                rel_after_coord = False
                subj_end_before_rel = None
                seen_pred = False
                first_pred_idx = None
                continue
        if rel_open and low in (_FINITE_MAIN_AUX_WORDS | {"be", "been"}):
            if not rel_seen_verb or rel_after_coord or rel_aux_awaiting_lex:
                rel_seen_verb = True
                rel_aux_awaiting_lex = True
                rel_after_coord = False
                continue
            rel_open = False
            rel_had_leading_comma = False
            rel_seen_verb = False
            rel_aux_awaiting_lex = False
            rel_after_coord = False
        is_past_verb_left = (
            low == "left"
            and i > clause_start
            and (
                (i + 1) < len(raw_toks)
                and raw_toks[i + 1].lower()
                in (
                    _JAW_DET_OR_QUANT_WORDS
                    | {"this", "that", "these", "those", "it", "them"}
                )
            )
        )
        if (
            _CLAUSE_EARLIER_PREDICATE_HINT_RE.fullmatch(tk) is not None
            or is_past_verb_left
        ):
            prev_low = raw_toks[i - 1].lower() if i > clause_start else ""
            raw_lows_from_i = [t.lower() for t in raw_toks[i:]]
            has_prior_finite_aux = any(
                raw_toks[k].lower() in _FINITE_MAIN_AUX_WORDS
                or (
                    raw_toks[k].lower() in _PREVERBAL_ASPECTUAL_VERBS
                    and not _is_present_participle_ing_form(raw_toks[k].lower())
                )
                for k in range(clause_start, i)
            )
            has_direct_obj_next = _has_direct_object_before_boundary(raw_lows_from_i, 0)
            is_nonfinite_mod = not has_prior_finite_aux and (
                _is_present_participle_ing_form(low)
                or low == "[resultative_ing_state]"
                or (
                    low in _TRANSITIVE_REDUCED_PASSIVE_PARTICIPLES
                    and not has_direct_obj_next
                )
            )
            prev_is_det = prev_low in (
                _JAW_DET_OR_QUANT_WORDS
                | {"this", "these", "those"}
                | (_CLAUSE_PREPOSITIONS - {"to"})
            ) or (prev_low == "that" and not (rel_open and not rel_seen_verb))
            if is_nonfinite_mod and rel_open and rel_after_coord and not prev_is_det:
                rel_seen_verb = True
                rel_aux_awaiting_lex = False
                rel_after_coord = False
                continue
            if not is_nonfinite_mod and not prev_is_det:
                if rel_open:
                    if (
                        not rel_seen_verb
                        or rel_aux_awaiting_lex
                        or rel_after_coord
                        or _is_present_participle_ing_form(low)
                        or low == "[resultative_ing_state]"
                    ):
                        rel_seen_verb = True
                        rel_aux_awaiting_lex = False
                        rel_after_coord = False
                        continue
                    rel_open = False
                    rel_had_leading_comma = False
                    rel_seen_verb = False
                    rel_aux_awaiting_lex = False
                    rel_after_coord = False
                if not seen_pred:
                    first_pred_idx = (
                        subj_end_before_rel if subj_end_before_rel is not None else i
                    )
                seen_pred = True
            continue
        is_no_longer_adv = (
            low == "no"
            and (i + 1) < len(raw_toks)
            and raw_toks[i + 1].lower() in {"longer", "more"}
        ) or (i > 0 and raw_toks[i - 1].lower() == "no" and low in {"longer", "more"})
        if (
            rel_open
            and low not in _PREVERBAL_MAIN_VP_ADVS
            and not is_no_longer_adv
            and not _is_adverbial_ly_word(low)
        ):
            rel_aux_awaiting_lex = False
            rel_after_coord = False
    return (
        raw_matches,
        clause_start,
        seen_pred,
        first_pred_idx,
        rel_open,
        inherited_subject,
    )


def _extract_local_subject_tokens_before_verb(
    jc_pos: str, verb_start: int
) -> tuple[list[str], bool, bool, bool]:
    """Extract the governing clause subject NP tokens for the verb at `verb_start`, sharing `_scan_clause_state_before_pos`."""
    raw_matches, clause_start, _seen_p, _first_p, _rel_o, inherited_subject = (
        _scan_clause_state_before_pos(jc_pos, verb_start)
    )
    local_lows = [
        raw_matches[k].group(0).lower().replace("\u2010", "-").replace("\u2011", "-")
        for k in range(clause_start, len(raw_matches))
        if raw_matches[k].group(0) != ","
    ]
    while local_lows and local_lows[0] in (
        {"and", "but", "or", "so", "nor", "yet"} | _HARD_SUBORD_CLAUSE_WORDS
    ):
        local_lows.pop(0)
    local_lows = _strip_leading_clause_time_adverbs(local_lows)
    np_toks, has_aux, lic_bare, saw_copula_be = _strip_preverbal_aux_and_adverbs(
        local_lows
    )
    if (not np_toks or np_toks[0] in {"it", "they"}) and inherited_subject:
        np_toks = list(inherited_subject)
    return np_toks, has_aux, lic_bare, saw_copula_be


def _is_valid_effector_subject_np(np_toks: list[str]) -> bool:
    """Return True when `np_toks` forms an explicit effector/arm subject NP with optional (coordinated) post-nominal locative PPs (`the left jaws above the tray and below the handle`)."""
    words = [
        w
        for w in np_toks
        if w
        in ({"[spatial_close]", "[spatial_landmark_arm]"} | _SEMANTIC_VP_PLACEHOLDERS)
        or not (w.startswith("[") and w.endswith("]"))
    ]
    if not words or len(words) > 26:
        return False
    det_low = ""
    if words[0] in (_JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}):
        det_low = words[0]
        words = words[1:]
        if (
            len(words) >= 2
            and words[0] == "of"
            and det_low in {"both", "all", "each", "either", "neither", "one", "two"}
        ):
            words = words[1:]
            if words and words[0] in {"the", "its", "their", "these", "those"}:
                words = words[1:]
    if not words:
        return False

    for rel_i in range(1, len(words)):
        rw = words[rel_i]
        if rw in _SEMANTIC_VP_PLACEHOLDERS:
            words = words[:rel_i]
            break
        if rw in {"that", "which", "who", "whom", "whose"} and (
            len(words[rel_i + 1 :]) >= 2
            or any(t in _SEMANTIC_VP_PLACEHOLDERS for t in words[rel_i + 1 :])
        ):
            words = words[:rel_i]
            break
        if (
            _is_active_verb_participle_ing_form(rw)
            and (rel_i + 1) < len(words)
            and words[rel_i + 1] not in _JAW_EFFECTOR_HEAD_NOUNS
        ):
            words = words[:rel_i]
            break
        if (
            rw
            in (
                _TRANSITIVE_REDUCED_PASSIVE_PARTICIPLES
                | _AMBITRANSITIVE_PAST_OR_PASSIVE_WORDS
            )
            and (rel_i + 1) < len(words)
            and (
                words[rel_i + 1] in _CLAUSE_PREPOSITIONS
                or _match_locative_prep_step(words, rel_i + 1) > 0
                or words[rel_i + 1] in _INTRANS_POSTVERBAL_STATE_ADJS
            )
        ):
            words = words[:rel_i]
            break
    words = [w for w in words if w not in _SEMANTIC_VP_PLACEHOLDERS]
    if not words:
        return False

    eff_single_preps = _EXTERNAL_OBJ_LOCATIVE_SINGLE_PREPS | {
        "with",
        "without",
        "by",
        "for",
        "against",
        "across",
        "along",
        "through",
        "past",
    }
    core_words, pp_segments = _split_np_core_and_locative_pps(
        words, single_preps=eff_single_preps, max_pps=4
    )
    if pp_segments is None:
        return False

    if not core_words or len(core_words) > 8:
        return False
    if any(w in _FORBIDDEN_INSIDE_EXTERNAL_OBJ_NP for w in core_words):
        return False
    is_core_eff = any(
        w in (_JAW_EFFECTOR_HEAD_NOUNS | {"robot"}) for w in core_words
    ) or _np_head_is_effector(det_low, core_words)
    if not is_core_eff:
        return False

    pp_det_words = _JAW_DET_OR_QUANT_WORDS | {"this", "that", "these", "those"}
    for _prep_tup, pp_words in pp_segments:
        if not pp_words or len(pp_words) > 8:
            return False
        if any(w in _PP_FORBIDDEN_WORDS for w in pp_words):
            return False
        pp_head = pp_words[-1]
        is_det_clamp_pp = pp_head == "clamps" or (
            pp_head == "clamp" and any(d in pp_det_words for d in pp_words[:-1])
        )
        if pp_head in _SPATIAL_PP_OBJECT_NOUNS:
            if not any(
                d in {"the", "its", "their", "his", "her"} for d in pp_words[:-1]
            ):
                return False
        elif (
            (pp_head in _FORBIDDEN_AS_EXTERNAL_OBJ_HEAD and not is_det_clamp_pp)
            or pp_head in _JAW_DET_OR_QUANT_WORDS
            or _is_adverbial_ly_word(pp_head)
        ):
            return False
        if pp_words[0] in {"and", "or"} or pp_words[-1] in {"and", "or"}:
            return False
    return True


_JAW_INNER_VERB_HEAD_RE = re.compile(
    r"\b(?:open(?:s|ed|ing)?|clos(?:e|es|ed|ing)|releas(?:e|es|ed|ing)|widen(?:s|ed|ing)?|"
    r"clamp(?:s|ed|ing)?|pinch(?:es|ed|ing)?|squeez(?:e|es|ed|ing)|narrow(?:s|ed|ing)?|"
    + _DYNAMIC_JAW_OPEN_VERB_ALT_PAT
    + r")\b",
    re.IGNORECASE,
)
_PASSIVE_BY_EFFECTOR_AGENT_RE = re.compile(
    r"^\s+by\s+(?:the\s+|its\s+|both\s+)?(?:(?:left|right)(?:[- ]hand)?\s+)?(?:grippers?|jaws?|fingers?|hands?|arms?|claws?|pincers?|robot)\b",
    re.IGNORECASE,
)


def _is_non_effector_clause_subject_predicate(
    jc_pos: str, match_start: int, match_text: str = ""
) -> bool:
    """Return True when the jaw predicate at `match_start` is governed by an explicit non-effector clause subject (`and soon the door closes`, `and the doors directly below the gripper then close`)."""
    verb_start = match_start
    if match_text:
        inner_vm = _JAW_INNER_VERB_HEAD_RE.search(match_text)
        if inner_vm is not None:
            verb_start = match_start + inner_vm.start()
    np_toks, _has_aux, _lic_bare, _saw_be = _extract_local_subject_tokens_before_verb(
        jc_pos, verb_start
    )
    return _is_non_effector_entity_subject_np(np_toks)


def _find_effector_clause_jaw_matches(
    jc_pos: str, *, is_open: bool
) -> list[re.Match[str]]:
    """Match `<effector_subject_NP (+ optional coordinated locative PPs)> [aux/time_adv/aspect]* <open|close>` (including inherited subjects across `move forward and now close` / `open and soon close`, while excluding static copular `were both open`)."""
    rx = _SIMPLE_EN_OPEN_VERB_RE if is_open else _SIMPLE_EN_CLOSE_VERB_RE
    found: list[re.Match[str]] = []
    for vm in rx.finditer(jc_pos):
        v_low = vm.group(0).lower()
        np_toks, has_aux_or_aspect, _lic_bare, saw_copula_be = (
            _extract_local_subject_tokens_before_verb(jc_pos, vm.start())
        )
        if saw_copula_be and v_low not in {"opening", "closing"}:
            continue
        if v_low in {"opening", "closing"} and not has_aux_or_aspect:
            continue
        if not _is_valid_effector_subject_np(np_toks):
            continue
        if _is_external_jaw_direct_object(jc_pos, vm.end(), is_open_verb=is_open):
            continue
        found.append(vm)
    return found


_JAW_NOMINAL_HOMOGRAPH_ROOTS: frozenset[str] = frozenset(
    {
        "clamp",
        "clamps",
        "clamped",
        "clamping",
        "pinch",
        "pinches",
        "pinched",
        "pinching",
        "squeeze",
        "squeezes",
        "squeezed",
        "squeezing",
        "narrow",
        "narrows",
        "release",
        "releases",
    }
)
_JAW_NOMINAL_BARE_NOUN_FORMS: frozenset[str] = frozenset(
    {
        "clamp",
        "clamps",
        "pinch",
        "pinches",
        "squeeze",
        "squeezes",
        "release",
        "releases",
    }
)


def _is_nominal_jaw_verb_homograph(
    jc_pos: str, match_start: int, match_text: str
) -> bool:
    """Determine via full clause structure whether a noun/verb homograph (`the clamp`, `a metal clamp`, `moves metal clamps`, `rotates a bench clamp`, `by clamps`, `a latch release`) sits inside an object/PP noun phrase rather than acting as the clause's jaw predicate (`above the tray clamp tight`, `holding the cup clamp tight`)."""
    tok_low = match_text.strip().lower()
    if tok_low not in _JAW_NOMINAL_HOMOGRAPH_ROOTS:
        return False
    clause_split_re = r"[.;,!?—–()/]|\b(?:and|but|or|nor|so|yet|while|whereas|when|before|after|until|once|because|since)\b"
    pre_ms_all, cl_s_idx, _seen_mp, _fp_idx, _ro_flag, inh_subj_all = (
        _scan_clause_state_before_pos(jc_pos, match_start)
    )
    dash_cut_pos = max(
        jc_pos.rfind("—", 0, match_start),
        jc_pos.rfind("–", 0, match_start),
    )
    pre_toks = [
        pre_ms_all[k].group(0).lower().replace("\u2010", "-").replace("\u2011", "-")
        for k in range(cl_s_idx, len(pre_ms_all))
        if pre_ms_all[k].start() > dash_cut_pos
    ]
    while pre_toks and pre_toks[0] in {"and", "or", "but", "nor", "so", "yet", ","}:
        pre_toks.pop(0)
    if not pre_toks:
        return False
    clause_post = re.split(
        clause_split_re,
        jc_pos[match_start + len(match_text) :],
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    post_toks = [
        m.group(0).lower().replace("\u2010", "-").replace("\u2011", "-")
        for m in _JAW_POST_TOKEN_RE.finditer(clause_post)
    ]
    det_no_that = _JAW_DET_OR_QUANT_WORDS | {"this", "these", "those", "no"}
    det_set = det_no_that | {"that"}
    non_inf_preps = _CLAUSE_PREPOSITIONS - {"to"}
    rel_words = {"that", "which", "who", "whom", "whose"}
    post_has_main_vp = _starts_with_main_clause_vp(post_toks)
    unconditional_close_comp = (
        bool(post_toks)
        and post_toks[0] in {"tight", "tightly", "shut", "closed"}
        and not post_has_main_vp
    )
    post_is_bare_together = (
        bool(post_toks)
        and post_toks[0] == "together"
        and post_toks[1:2] != ["with"]
        and not post_has_main_vp
    )

    def _is_np_det_at(di: int) -> bool:
        w = pre_toks[di]
        if w in det_no_that:
            return True
        if w != "that":
            return False
        if di == 0 or pre_toks[di - 1] in (
            _CLAUSE_PREPOSITIONS | _PHRASAL_OBJ_PARTICLES
        ):
            return True
        # `"that"` after an already-determined subject/PP noun (`the left jaws that`, `above the tray that`) is a relative pronoun, not a determiner.
        for back_i in range(di - 1, -1, -1):
            bw = pre_toks[back_i]
            if bw in det_no_that:
                return False
            if bw in _CLAUSE_PREPOSITIONS or bw in _FINITE_MAIN_AUX_WORDS:
                break
        return True

    def _is_hyphenated_compound_mod(w: str) -> bool:
        if len(w) >= 2 and w.endswith("-") and w[:-1].replace("-", "").isalnum():
            return all(
                seg not in (_JAW_EFFECTOR_HEAD_NOUNS | {"robot"})
                for seg in w[:-1].split("-")
                if seg
            )
        if "-" in w:
            parts = w.split("-")
            return (
                len(parts) >= 2
                and all(p.isalnum() for p in parts)
                and any(any(ch.isalpha() for ch in p) for p in parts)
                and all(p not in (_JAW_EFFECTOR_HEAD_NOUNS | {"robot"}) for p in parts)
            )
        return False

    def _is_strict_prenominal_token(w: str) -> bool:
        return (
            w not in _JAW_EFFECTOR_HEAD_NOUNS
            and w not in {"robot", "one", "ones", "it", "they", "them"}
            and w not in _FINITE_MAIN_AUX_WORDS
            and w not in _PREVERBAL_ASPECTUAL_VERBS
            and w not in _CLAUSE_PREPOSITIONS
            and (_is_prenominal_np_modifier_token(w) or _is_hyphenated_compound_mod(w))
        )

    def _is_open_noun_adjunct_token(w: str) -> bool:
        if _is_hyphenated_compound_mod(w):
            return True
        return (
            len(w) >= 3
            and w.isalpha()
            and w not in det_set
            and w not in _JAW_EFFECTOR_HEAD_NOUNS
            and w not in {"robot", "one", "ones", "it", "they", "them"}
            and w not in _FINITE_MAIN_AUX_WORDS
            and w not in _PREVERBAL_ASPECTUAL_VERBS
            and w not in _CLAUSE_PREPOSITIONS
            and w not in _INTRANS_POSTVERBAL_STATE_ADJS
            and w not in _NON_OBJECT_BARE_POSTVERBAL_WORDS
            and w not in _HARD_SUBORD_CLAUSE_WORDS
            and not _is_adverbial_ly_word(w)
        )

    def _valid_open_np_tail(seg: Sequence[str], *, allow_adjunct: bool) -> bool:
        is_plural_compound_mod = (
            bool(seg)
            and seg[-1].endswith("-")
            and _is_hyphenated_compound_mod(seg[-1])
            and bool(post_toks)
            and _is_bare_plural_or_mass_object_noun(post_toks[0])
        )
        is_bare_plural_ok = (
            tok_low in _JAW_NOMINAL_BARE_NOUN_FORMS and tok_low.endswith("s")
        ) or is_plural_compound_mod
        if not seg:
            return is_bare_plural_ok
        has_det = seg[0] in det_set
        idx_s = 1 if has_det else 0
        if not has_det and not is_bare_plural_ok:
            return False
        mods = seg[idx_s:]
        if allow_adjunct and len(mods) > 3:
            return False
        return all(
            _is_strict_prenominal_token(w)
            or (allow_adjunct and _is_open_noun_adjunct_token(w))
            for w in mods
        )

    if unconditional_close_comp:
        return False

    # 1. Unclosed determiner phrase immediately preceding homograph (`moves the clamp`, `rotates a metal clamp`, `moves a C-clamp`, `held by a clamp`):
    last_det_i = -1
    for di in range(len(pre_toks)):
        if _is_np_det_at(di):
            last_det_i = di
    if (
        not post_is_bare_together
        and last_det_i >= 0
        and all(_is_strict_prenominal_token(w) for w in pre_toks[last_det_i + 1 :])
    ):
        return True

    if tok_low not in _JAW_NOMINAL_BARE_NOUN_FORMS:
        return False

    # 2. Prepositional object (`by clamps`, `past metal clamps`, `held by a spring clamp have sprung open`, `moves toward a bench clamp`):
    last_prep_i = -1
    for idx_p, pw in enumerate(pre_toks):
        if (
            pw in non_inf_preps
            or pw == "[spatial_close]"
            or (pw == "to" and (idx_p + 1) < len(pre_toks) and _is_np_det_at(idx_p + 1))
        ):
            last_prep_i = idx_p
    if last_prep_i >= 0 and "to" not in pre_toks[last_prep_i + 1 :]:
        p_seg = pre_toks[last_prep_i + 1 :]
        pre_before_p = pre_toks[:last_prep_i]
        prep_has_ext_vp = post_has_main_vp or (
            not any(w in rel_words for w in pre_before_p)
            and _classify_prefix_verb_before_between(pre_before_p) == "finite"
        )
        if (not post_is_bare_together or prep_has_ext_vp) and _valid_open_np_tail(
            p_seg, allow_adjunct=prep_has_ext_vp
        ):
            return True

    # 3. Direct object of an already-established main-clause finite lexical verb (sharing one subject-modifier boundary across direct clauses and coordinated VPs):
    aspectual_chain_verbs = _PREVERBAL_ASPECTUAL_VERBS | {
        "keep",
        "keeps",
        "kept",
        "stop",
        "stops",
        "stopped",
        "finish",
        "finishes",
        "finished",
        "resume",
        "resumes",
        "resumed",
        "cease",
        "ceases",
        "ceased",
        "avoid",
        "avoids",
        "avoided",
        "try",
        "tries",
        "tried",
        "attempt",
        "attempts",
        "attempted",
    }
    postverbal_mod_advs = {
        "clockwise",
        "counterclockwise",
        "anticlockwise",
        "counter-clockwise",
        "anti-clockwise",
        "nearby",
        "overhead",
        "aside",
        "apart",
        "together",
        "again",
        "once",
        "twice",
        "briefly",
    }

    def _is_preverbal_mod_adv(seq: Sequence[str], pos: int) -> bool:
        w_p = seq[pos]
        if w_p in _PREVERBAL_MAIN_VP_ADVS or _is_adverbial_ly_word(w_p):
            return True
        if w_p == "no" and (pos + 1) < len(seq) and seq[pos + 1] in {"longer", "more"}:
            return True
        return pos > 0 and seq[pos - 1] == "no" and w_p in {"longer", "more"}

    def _consume_modifier_vp_args(
        toks_seq: Sequence[str],
        after_v_idx: int,
        *,
        tail_probe: Sequence[str] = (),
        in_rel_clause: bool = False,
        allow_consume_all: bool = False,
    ) -> int:
        def _rem_starts_main_vp(pos: int) -> bool:
            if allow_consume_all:
                return pos == len(toks_seq) and _starts_with_main_clause_vp(
                    list(tail_probe)
                )
            return _starts_with_main_clause_vp([*toks_seq[pos:], *tail_probe])

        j = after_v_idx
        saw_resultative_state = (
            after_v_idx > 0
            and toks_seq[after_v_idx - 1] in _RESULTATIVE_STATE_PLACEHOLDERS
        )
        while True:
            if (
                j < len(toks_seq)
                and (
                    _is_present_participle_ing_form(toks_seq[j])
                    or toks_seq[j] == "[resultative_ing_state]"
                )
                and not _rem_starts_main_vp(j)
            ):
                if toks_seq[j] in _RESULTATIVE_STATE_PLACEHOLDERS:
                    saw_resultative_state = True
                j += 1
            if j < len(toks_seq) and toks_seq[j] in _PHRASAL_OBJ_PARTICLES:
                j += 1
            while j < len(toks_seq) and (
                toks_seq[j] in _INTRANS_POSTVERBAL_STATE_ADJS
                or toks_seq[j] in ({"[static_jaw]"} | _RESULTATIVE_STATE_PLACEHOLDERS)
                or (
                    (
                        toks_seq[j] in postverbal_mod_advs
                        or _is_adverbial_ly_word(toks_seq[j])
                    )
                    and not _rem_starts_main_vp(j)
                )
            ):
                if toks_seq[j] in _RESULTATIVE_STATE_PLACEHOLDERS:
                    saw_resultative_state = True
                j += 1
            if (
                j < len(toks_seq)
                and _match_locative_prep_step(toks_seq, j) == 0
                and toks_seq[j] not in _CLAUSE_PREPOSITIONS
                and toks_seq[j] not in {"and", "or", ",", "while"}
                and not _rem_starts_main_vp(j)
            ):
                if toks_seq[j] in det_no_that or (
                    toks_seq[j] == "that"
                    and (j == 0 or toks_seq[j - 1] not in _JAW_EFFECTOR_HEAD_NOUNS)
                ):
                    j = _consume_pp_end(toks_seq, j - 1, prep_step=1)
                elif toks_seq[j] in {"it", "them", "one", "ones"}:
                    j += 1
                else:
                    while (
                        j < len(toks_seq)
                        and _match_locative_prep_step(toks_seq, j) == 0
                        and toks_seq[j] not in _CLAUSE_PREPOSITIONS
                        and toks_seq[j] not in {"and", "or", ",", "while"}
                        and not _rem_starts_main_vp(j)
                    ):
                        j += 1
            while j < len(toks_seq):
                p_step_j = _match_locative_prep_step(toks_seq, j) or (
                    1 if toks_seq[j] in (_CLAUSE_PREPOSITIONS - {"to"}) else 0
                )
                if p_step_j <= 0:
                    break
                j = _consume_pp_end(toks_seq, j, prep_step=p_step_j)
            while (
                j < len(toks_seq)
                and (
                    toks_seq[j] in ({"[static_jaw]"} | _RESULTATIVE_STATE_PLACEHOLDERS)
                    or toks_seq[j] in postverbal_mod_advs
                    or _is_adverbial_ly_word(toks_seq[j])
                )
                and not _rem_starts_main_vp(j)
            ):
                if toks_seq[j] in _RESULTATIVE_STATE_PLACEHOLDERS:
                    saw_resultative_state = True
                j += 1
            if (
                j < len(toks_seq)
                and toks_seq[j] in {",", "and", "or", "while"}
                and (j + 1) < len(toks_seq)
            ):
                sep_tok = toks_seq[j]
                sep_next = j + 1
                if (
                    sep_tok == ","
                    and sep_next < len(toks_seq)
                    and toks_seq[sep_next] in {"and", "or"}
                ):
                    sep_next += 1
                if sep_next < len(toks_seq):
                    nxt = toks_seq[sep_next]
                    if sep_tok != "while" and (
                        nxt in det_no_that
                        or _match_locative_prep_step(toks_seq, sep_next) > 0
                    ):
                        j = sep_next
                        continue
                    if saw_resultative_state and sep_tok != "while":
                        adj_p = sep_next
                        while adj_p < len(toks_seq) and (
                            toks_seq[adj_p] in _RESULT_PRE_STATE_MOD_WORDS
                            or _is_adverbial_ly_word(toks_seq[adj_p])
                        ):
                            adj_p += 1
                        if (
                            adj_p < len(toks_seq)
                            and toks_seq[adj_p] in _COORD_RESULT_STATE_ADJS
                            and not (
                                (adj_p + 1) < len(toks_seq)
                                and toks_seq[adj_p + 1] in (det_set | {"it", "them"})
                            )
                        ):
                            j = adj_p + 1
                            continue
                    v_probe = sep_next
                    while v_probe < len(toks_seq) and _is_preverbal_mod_adv(
                        toks_seq, v_probe
                    ):
                        v_probe += 1
                    if v_probe < len(toks_seq):
                        vp_tok = toks_seq[v_probe]
                        if _is_present_participle_ing_form(vp_tok) or vp_tok in (
                            {"[static_jaw]"} | _RESULTATIVE_STATE_PLACEHOLDERS
                        ):
                            if vp_tok in _RESULTATIVE_STATE_PLACEHOLDERS:
                                saw_resultative_state = True
                            j = v_probe + 1
                            continue
                        if in_rel_clause and sep_tok != "while":
                            rv = v_probe
                            saw_rv = False
                            while rv < len(toks_seq) and (
                                toks_seq[rv]
                                in (_FINITE_MAIN_AUX_WORDS | {"be", "been", "being"})
                                or toks_seq[rv] in aspectual_chain_verbs
                                or _is_preverbal_mod_adv(toks_seq, rv)
                                or toks_seq[rv] == "to"
                            ):
                                if (
                                    toks_seq[rv]
                                    in (
                                        _FINITE_MAIN_AUX_WORDS | {"be", "been", "being"}
                                    )
                                    or toks_seq[rv] in aspectual_chain_verbs
                                ):
                                    saw_rv = True
                                rv += 1
                            if rv < len(toks_seq) and (
                                toks_seq[rv]
                                in ({"[static_jaw]"} | _RESULTATIVE_STATE_PLACEHOLDERS)
                                or (
                                    _match_locative_prep_step(toks_seq, rv) == 0
                                    and toks_seq[rv] not in _CLAUSE_PREPOSITIONS
                                    and toks_seq[rv]
                                    not in _INTRANS_POSTVERBAL_STATE_ADJS
                                    and not toks_seq[rv].startswith("[")
                                    and _is_finite_main_vp_head(
                                        toks_seq[rv],
                                        has_direct_obj=_has_direct_object_before_boundary(
                                            list(toks_seq), rv
                                        ),
                                    )
                                )
                            ):
                                rv += 1
                                saw_rv = True
                            if saw_rv:
                                cand_end = _consume_modifier_vp_args(
                                    toks_seq,
                                    rv,
                                    tail_probe=tail_probe,
                                    in_rel_clause=True,
                                    allow_consume_all=allow_consume_all,
                                )
                                if (
                                    cand_end < len(toks_seq)
                                    or (allow_consume_all and cand_end == len(toks_seq))
                                ) and _starts_with_main_clause_vp(
                                    [*toks_seq[cand_end:], *tail_probe]
                                ):
                                    return cand_end
            break
        return j

    def _skip_completed_subj_modifiers(
        toks_seq: Sequence[str],
        start_idx: int,
        *,
        tail_probe: Sequence[str] = (),
        allow_consume_all: bool = False,
    ) -> int:
        idx_m = start_idx
        while idx_m < len(toks_seq):
            wm = toks_seq[idx_m]
            if wm == "," and (idx_m + 2) < len(toks_seq):
                matched_close: int | None = None
                for close_c in range(idx_m + 2, len(toks_seq) - 1):
                    if toks_seq[close_c] != ",":
                        continue
                    after_c_probe = [*toks_seq[close_c + 1 :], *tail_probe]
                    if not _starts_with_main_clause_vp(after_c_probe):
                        continue
                    sub_slice = toks_seq[idx_m + 1 : close_c]
                    if sub_slice and _skip_completed_subj_modifiers(
                        sub_slice,
                        0,
                        tail_probe=after_c_probe,
                        allow_consume_all=True,
                    ) == len(sub_slice):
                        matched_close = close_c
                        break
                if matched_close is not None:
                    idx_m = matched_close + 1
                    continue
                break
            if wm in {"[spatial_landmark_arm]", "[spatial_close]"}:
                idx_m += 1
                continue
            if wm in _RESULTATIVE_STATE_PLACEHOLDERS:
                end_res = _consume_modifier_vp_args(
                    toks_seq,
                    idx_m + 1,
                    tail_probe=tail_probe,
                    in_rel_clause=False,
                    allow_consume_all=allow_consume_all,
                )
                if (
                    end_res < len(toks_seq)
                    or (allow_consume_all and end_res == len(toks_seq))
                ) and _starts_with_main_clause_vp([*toks_seq[end_res:], *tail_probe]):
                    idx_m = end_res
                    continue
                break
            p_step_m = _match_locative_prep_step(toks_seq, idx_m)
            if p_step_m > 0:
                idx_m = _consume_pp_end(toks_seq, idx_m, prep_step=p_step_m)
                if (
                    idx_m < len(toks_seq)
                    and toks_seq[idx_m] in {"and", "or", ","}
                    and (idx_m + 1) < len(toks_seq)
                ):
                    nxt_pp = idx_m + 1
                    if (
                        toks_seq[idx_m] == ","
                        and nxt_pp < len(toks_seq)
                        and toks_seq[nxt_pp] in {"and", "or"}
                    ):
                        nxt_pp += 1
                    if _match_locative_prep_step(toks_seq, nxt_pp) > 0:
                        idx_m = nxt_pp
                continue
            p_m = idx_m
            while p_m < len(toks_seq) and _is_adverbial_ly_word(toks_seq[p_m]):
                p_m += 1
            if (
                p_m < len(toks_seq)
                and toks_seq[p_m]
                in (
                    _TRANSITIVE_REDUCED_PASSIVE_PARTICIPLES
                    | _AMBITRANSITIVE_PAST_OR_PASSIVE_WORDS
                )
                and (p_m + 1) < len(toks_seq)
                and (
                    toks_seq[p_m + 1] in _CLAUSE_PREPOSITIONS
                    or _match_locative_prep_step(toks_seq, p_m + 1) > 0
                    or toks_seq[p_m + 1] in _INTRANS_POSTVERBAL_STATE_ADJS
                )
            ):
                idx_m = p_m + 1
                if (
                    idx_m < len(toks_seq)
                    and toks_seq[idx_m] in _INTRANS_POSTVERBAL_STATE_ADJS
                ):
                    idx_m += 1
                while idx_m < len(toks_seq):
                    ps_sub = _match_locative_prep_step(toks_seq, idx_m)
                    if ps_sub <= 0:
                        break
                    idx_m = _consume_pp_end(toks_seq, idx_m, prep_step=ps_sub)
                continue
            if _is_present_participle_ing_form(wm):
                end_ing = _consume_modifier_vp_args(
                    toks_seq,
                    idx_m + 1,
                    tail_probe=tail_probe,
                    in_rel_clause=False,
                    allow_consume_all=allow_consume_all,
                )
                if (
                    end_ing < len(toks_seq)
                    or (allow_consume_all and end_ing == len(toks_seq))
                ) and _starts_with_main_clause_vp([*toks_seq[end_ing:], *tail_probe]):
                    idx_m = end_ing
                    continue
                break
            if wm in rel_words:
                r_j = idx_m + 1
                saw_rel_aux_or_verb = False
                while r_j < len(toks_seq) and (
                    toks_seq[r_j] in (_FINITE_MAIN_AUX_WORDS | {"be", "been", "being"})
                    or toks_seq[r_j] in aspectual_chain_verbs
                    or _is_preverbal_mod_adv(toks_seq, r_j)
                    or toks_seq[r_j] == "to"
                ):
                    if (
                        toks_seq[r_j]
                        in (_FINITE_MAIN_AUX_WORDS | {"be", "been", "being"})
                        or toks_seq[r_j] in aspectual_chain_verbs
                    ):
                        saw_rel_aux_or_verb = True
                    r_j += 1
                if r_j < len(toks_seq) and (
                    toks_seq[r_j]
                    in ({"[static_jaw]"} | _RESULTATIVE_STATE_PLACEHOLDERS)
                    or (
                        _match_locative_prep_step(toks_seq, r_j) == 0
                        and toks_seq[r_j] not in _CLAUSE_PREPOSITIONS
                        and toks_seq[r_j] not in _INTRANS_POSTVERBAL_STATE_ADJS
                        and not toks_seq[r_j].startswith("[")
                    )
                ):
                    r_j += 1
                    saw_rel_aux_or_verb = True
                if saw_rel_aux_or_verb:
                    end_rel = _consume_modifier_vp_args(
                        toks_seq,
                        r_j,
                        tail_probe=tail_probe,
                        in_rel_clause=True,
                        allow_consume_all=allow_consume_all,
                    )
                    if (
                        end_rel < len(toks_seq)
                        or (allow_consume_all and end_rel == len(toks_seq))
                    ) and _starts_with_main_clause_vp(
                        [*toks_seq[end_rel:], *tail_probe]
                    ):
                        idx_m = end_rel
                        continue
                break
            break
        return idx_m

    inherited_ing_licensed = False
    eff_positions = [
        i for i, w in enumerate(pre_toks) if w in (_JAW_EFFECTOR_HEAD_NOUNS | {"robot"})
    ]
    if eff_positions:
        k = _skip_completed_subj_modifiers(
            pre_toks, eff_positions[0] + 1, tail_probe=(tok_low,)
        )
    elif pre_toks[0] in {"it", "they"}:
        k = 1
    elif _is_valid_effector_subject_np(inh_subj_all):
        k = 0
        coord_pos = (
            pre_ms_all[cl_s_idx].start() if cl_s_idx < len(pre_ms_all) else match_start
        )
        sent_before_coord = re.split(r"[.;!?()/]", jc_pos[:coord_pos])[-1]
        sent_toks = [
            m.group(0).lower().replace("\u2010", "-").replace("\u2011", "-")
            for m in _JAW_POST_TOKEN_RE.finditer(sent_before_coord)
        ]
        last_eff_idxs = [
            idx_t
            for idx_t, wt in enumerate(sent_toks)
            if wt in (_JAW_EFFECTOR_HEAD_NOUNS | {"robot"})
        ]
        if last_eff_idxs:
            raw_vp_chain = sent_toks[last_eff_idxs[-1] + 1 :]
            vp_start = _skip_completed_subj_modifiers(raw_vp_chain, 0)
            vp_chain = raw_vp_chain[vp_start:]
            lic_positions = [
                idx_v
                for idx_v, wv in enumerate(vp_chain)
                if wv in (_COPULA_BE_AUX_WORDS | {"be", "been"})
                or (
                    wv in aspectual_chain_verbs
                    and not _is_present_participle_ing_form(wv)
                )
            ]
            if lic_positions:
                first_lic = lic_positions[0]
                if not any(wr in rel_words for wr in vp_chain[:first_lic]) and any(
                    _is_present_participle_ing_form(wi)
                    for wi in vp_chain[first_lic + 1 :]
                ):
                    inherited_ing_licensed = True
    elif not post_is_bare_together and _is_present_participle_ing_form(pre_toks[0]):
        return _valid_open_np_tail(pre_toks[1:], allow_adjunct=False)
    else:
        return False

    while k < len(pre_toks):
        wk = pre_toks[k]
        if wk in _PREVERBAL_MAIN_VP_ADVS or _is_adverbial_ly_word(wk):
            k += 1
            continue
        if wk in rel_words:
            if not post_has_main_vp:
                return False
            k += 1
            continue
        ps_k = _match_locative_prep_step(pre_toks, k)
        if ps_k > 0:
            k = _consume_pp_end(pre_toks, k, prep_step=ps_k)
            continue
        if _is_present_participle_ing_form(wk) and not inherited_ing_licensed:
            return post_has_main_vp and _valid_open_np_tail(
                pre_toks[k + 1 :], allow_adjunct=False
            )
        if (
            wk
            in (
                _TRANSITIVE_REDUCED_PASSIVE_PARTICIPLES
                | _AMBITRANSITIVE_PAST_OR_PASSIVE_WORDS
            )
            and (k + 1) < len(pre_toks)
            and (
                pre_toks[k + 1] in _CLAUSE_PREPOSITIONS
                or pre_toks[k + 1] in _INTRANS_POSTVERBAL_STATE_ADJS
            )
        ):
            k += 1
            if k < len(pre_toks) and pre_toks[k] in _INTRANS_POSTVERBAL_STATE_ADJS:
                k += 1
            continue
        saw_aux = inherited_ing_licensed
        while k < len(pre_toks) and (
            pre_toks[k] in (_FINITE_MAIN_AUX_WORDS | {"be", "been", "being"})
            or pre_toks[k] in _PREVERBAL_MAIN_VP_ADVS
            or _is_adverbial_ly_word(pre_toks[k])
        ):
            if pre_toks[k] in (_FINITE_MAIN_AUX_WORDS | {"be", "been", "being"}):
                saw_aux = True
            k += 1
        if k >= len(pre_toks):
            return False
        v_cand = pre_toks[k]
        if v_cand in aspectual_chain_verbs:
            m_k = k + 1
            while m_k < len(pre_toks) and (
                pre_toks[m_k] in _PREVERBAL_MAIN_VP_ADVS
                or _is_adverbial_ly_word(pre_toks[m_k])
            ):
                m_k += 1
            if m_k < len(pre_toks) and _is_present_participle_ing_form(pre_toks[m_k]):
                k = m_k
                v_cand = pre_toks[k]
                saw_aux = True
            elif m_k < len(pre_toks) and pre_toks[m_k] == "to":
                inf_k = m_k + 1
                while inf_k < len(pre_toks) and (
                    pre_toks[inf_k] in _PREVERBAL_MAIN_VP_ADVS
                    or _is_adverbial_ly_word(pre_toks[inf_k])
                ):
                    inf_k += 1
                if inf_k < len(pre_toks) and pre_toks[inf_k].isalpha():
                    k = inf_k
                    v_cand = pre_toks[k]
                    saw_aux = True
        is_lex_verb = (
            len(v_cand) >= 3
            and v_cand.isalpha()
            and not _is_np_det_at(k)
            and v_cand not in _CLAUSE_PREPOSITIONS
            and v_cand not in _HARD_SUBORD_CLAUSE_WORDS
            and v_cand not in _INTRANS_POSTVERBAL_STATE_ADJS
            and v_cand not in _NON_OBJECT_BARE_POSTVERBAL_WORDS
            and (saw_aux or not _is_present_participle_ing_form(v_cand))
        )
        if not is_lex_verb:
            return False
        obj_start = (
            k + 2
            if (k + 1) < len(pre_toks) and pre_toks[k + 1] in _PHRASAL_OBJ_PARTICLES
            else k + 1
        )
        return _valid_open_np_tail(pre_toks[obj_start:], allow_adjunct=True)
    return False


def find_valid_jaw_close_matches(jc_pos: str) -> list[re.Match[str]]:
    out: list[re.Match[str]] = []
    covered_ends: set[int] = set()
    for m in _JAW_CLOSE_TEXT_RE.finditer(jc_pos):
        if _is_nominal_jaw_verb_homograph(jc_pos, m.start(), m.group(0)):
            continue
        if m.group("en_close") is not None and _is_external_jaw_direct_object(
            jc_pos, m.end(), is_open_verb=False
        ):
            continue
        if (
            m.group("eff_vc") is None
            and _JAW_INNER_VERB_HEAD_RE.search(m.group(0)) is not None
            and not _PASSIVE_BY_EFFECTOR_AGENT_RE.match(jc_pos[m.end() :])
            and _is_non_effector_clause_subject_predicate(jc_pos, m.start(), m.group(0))
        ):
            continue
        out.append(m)
        covered_ends.add(m.end())
    for em in _find_effector_clause_jaw_matches(jc_pos, is_open=False):
        if em.end() not in covered_ends:
            out.append(em)
            covered_ends.add(em.end())
    out.sort(key=lambda mt: mt.start())
    return out


def find_valid_jaw_open_matches(jc_pos: str) -> list[re.Match[str]]:
    out: list[re.Match[str]] = []
    covered_ends: set[int] = set()
    for m in _JAW_OPEN_TEXT_RE.finditer(jc_pos):
        if _is_nominal_jaw_verb_homograph(jc_pos, m.start(), m.group(0)):
            continue
        if m.group("en_open") is not None and _is_external_jaw_direct_object(
            jc_pos, m.end(), is_open_verb=True
        ):
            continue
        if (
            m.group("eff_vo") is None
            and _JAW_INNER_VERB_HEAD_RE.search(m.group(0)) is not None
            and not _PASSIVE_BY_EFFECTOR_AGENT_RE.match(jc_pos[m.end() :])
            and _is_non_effector_clause_subject_predicate(jc_pos, m.start(), m.group(0))
        ):
            continue
        out.append(m)
        covered_ends.add(m.end())
    for em in _find_effector_clause_jaw_matches(jc_pos, is_open=True):
        if em.end() not in covered_ends:
            out.append(em)
            covered_ends.add(em.end())
    out.sort(key=lambda mt: mt.start())
    return out


_VO_VERB_BEFORE_ARM_RE = re.compile(
    r"(?:(?:[a-z]{2,14}ly|fully|partly|partially)\s+)?"
    r"(?:open(?:s|ed|ing)?|clos(?:e|es|ed|ing)|releas(?:e|es|ed|ing)|clamp(?:s|ed|ing)?|"
    r"pinch(?:es|ed|ing)?|squeez(?:e|es|ed|ing)|narrow(?:s|ed|ing)?|widen(?:s|ed|ing)?|"
    r"lifts?|lifted|lifting|lowers?|lowered|lowering|raises?|raised|raising|"
    r"rises?|rose|rising|descends?|descended|descending|moves?|moved|moving)\s*$|"
    r"(?:缓慢|逐渐|慢慢|轻轻|快速|完全|稍微)?(?:张开|松开|打开|放开|闭合|收拢|夹紧|合拢|抬升|抬起|下降|下压)\s*$",
    re.IGNORECASE,
)


def split_into_arm_clauses(text: str) -> list[str]:
    """Split prose into local single-arm predicate spans across punctuation, conjunctions, SVO, and VO imperative clauses, preserving unclosed restrictive relative clauses (`that are rotating while holding the rod`)."""
    prelim: list[str] = []
    cur_pos = 0
    for sm in _CLAUSE_SPLIT_RE.finditer(text):
        if sm.group(0).strip().lower() in {"while", "whereas"}:
            ms_w, cs_w, seen_mp_w, _fp_w, rel_o_w, _inh_w = (
                _scan_clause_state_before_pos(text, sm.start())
            )
            if rel_o_w:
                continue
            if not seen_mp_w and any(
                _is_present_participle_ing_form(m.group(0).lower())
                or m.group(0).lower() == "[resultative_ing_state]"
                for m in ms_w[cs_w:]
            ):
                after_w = [
                    m.group(0).lower()
                    for m in list(
                        _JAW_POST_TOKEN_RE.finditer(text[sm.end() : sm.end() + 80])
                    )[:4]
                ]
                while after_w and (
                    after_w[0] in _PREVERBAL_MAIN_VP_ADVS
                    or _is_adverbial_ly_word(after_w[0])
                ):
                    after_w.pop(0)
                if after_w and (
                    _is_present_participle_ing_form(after_w[0])
                    or after_w[0] == "[resultative_ing_state]"
                ):
                    continue
        piece0 = text[cur_pos : sm.start()].strip()
        if piece0:
            prelim.append(piece0)
        cur_pos = sm.end()
    tail0 = text[cur_pos:].strip()
    if tail0:
        prelim.append(tail0)
    out: list[str] = []
    for chunk in prelim:
        if (
            LEFT_ARM_SUBJECT_RE.search(chunk)
            and RIGHT_ARM_SUBJECT_RE.search(chunk)
            and not BOTH_ARMS_SUBJECT_RE.search(chunk)
        ):
            arm_matches = list(_SECOND_ARM_NP_RE.finditer(chunk))
            if len(arm_matches) >= 2:
                cursor = 0
                prev_end = arm_matches[0].end()
                for am in arm_matches[1:]:
                    between = chunk[prev_end : am.start()]
                    vo_m = _VO_VERB_BEFORE_ARM_RE.search(between)
                    if vo_m is not None:
                        split_at = prev_end + vo_m.start()
                        piece = chunk[cursor:split_at].strip(" ,;/")
                        if piece:
                            out.append(piece)
                        cursor = split_at
                    elif (
                        _JAW_CLOSE_TEXT_RE.search(between)
                        or _JAW_OPEN_TEXT_RE.search(between)
                        or Z_UP_TEXT_RE.search(between)
                        or Z_DOWN_TEXT_RE.search(between)
                    ):
                        piece = chunk[cursor : am.start()].strip(" ,;/")
                        if piece:
                            out.append(piece)
                        cursor = am.start()
                    prev_end = am.end()
                tail = chunk[cursor:].strip()
                if tail:
                    out.append(tail)
                continue
        out.append(chunk)
    return out


def has_non_effector_motion_subject(text: str) -> bool:
    """Return True if `text` contains a relative clause, ambiguous object-pronoun antecedent, or any motion/vertical predicate with a non-effector subject."""
    norm = normalize_apostrophes(text)
    if RELATIVE_PRONOUN_GUARD_RE.search(norm):
        return True
    v_txt = _PREP_NOMINAL_MOTION_RE.sub(" [prep_nominal] ", vertical_motion_text(norm))
    for m in _VERTICAL_ACTION_VERB_RE.finditer(v_txt):
        prefix = v_txt[: m.start()]
        parts = _CLAUSE_PREFIX_BOUNDARY_RE.split(prefix)
        subj = parts[-1].strip() if parts else prefix.strip()
        subj = _SUBJECT_TRAILING_MOD_RE.sub("", subj).strip()
        if not subj:
            continue
        if subj.lower() in ("it", "they"):
            if _NON_EFFECTOR_DETERMINER_NP_RE.search(prefix):
                return True
            continue
        if _EFFECTOR_HEAD_NOUN_RE.search(subj):
            continue
        return True
    return False


def vertical_motion_text(text: str) -> str:
    """Remove spatial noun phrases ('the lower shelf') before testing for vertical motion verb claims."""
    return _SPATIAL_VERTICAL_NOUN_RE.sub(" ", text)
