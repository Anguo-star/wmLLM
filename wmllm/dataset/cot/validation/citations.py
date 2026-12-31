"""Parse Chinese and English frame citations, lists, ranges and source spans."""

from __future__ import annotations

import re
from collections.abc import Sequence

_SHARED_ARROW_AND_DASH_RANGE_PAT = r"(?:->|=>|—>|–>|\.\.+|…|[-–—‒―−－→⟶⇢↔]+)"
_SHARED_TILDE_RANGE_PAT = r"[~～〜]+"
_SHARED_WORD_RANGE_PAT = r"(?:\b(?:(?:all\s+the\s+way\s+)?(?:up\s+(?:to|until|through|thru)|(?:through|thru)\s+to)|to|through|thru|until)\b)"
_ZH_RANGE_START_SUFFIX_PAT = r"(?:(?:(?:左右|前后|附近|上下)\s*)?(?:(?:开始|起)(?:之?后|以?后)?\s*))?(?:(?:并|且|并且|然后|而后|随后|接着|继而|之后|此后)\s*)?(?:一直\s*)?"
_SHARED_ZH_CORE_RANGE_PAT = (
    r"(?:(?:持续|延续|延伸|截止|截至)(?:到|至)了?"
    r"|(?:直至|直到|截止|截至|止于)了?"
    r"|至(?![今此极少于])|到(?![达位底处手来])了?)"
)
_SHARED_ZH_RANGE_PAT = _ZH_RANGE_START_SUFFIX_PAT + _SHARED_ZH_CORE_RANGE_PAT
_SHARED_RANGE_OP_PAT = (
    r"(?:"
    + _SHARED_ARROW_AND_DASH_RANGE_PAT
    + r"|"
    + _SHARED_TILDE_RANGE_PAT
    + r"|"
    + _SHARED_ZH_RANGE_PAT
    + r"|"
    + _SHARED_WORD_RANGE_PAT
    + r")"
)
_FRAME_DASH_SEP = _SHARED_RANGE_OP_PAT
_EN_TEMPORAL_FRAME_MOD_WORD_PAT = (
    r"(?:video|clip|trajectory|episode|action|window|segment|sliding|"
    r"temporal|time|observation|release|contact|confirmed|confirmation|"
    r"key|target|candidate|trigger|sample|sampling|boundary|motion|"
    r"wrist|camera|overhead|start|starting|end|ending|initial|final|first|last|"
    r"original|recorded|captured|decoded|extracted|indexed|selected|cropped|resized|"
    r"raw|rgb|depth|ir|thermal|stereo|synced|unsynced|"
    r"(?:high|low|full|half|multi|single|wide|narrow|raw|pre|post|sub|re|down|up|time|frame|auto|self|real|slow|fast|motion|color|gray|grey|rgb|ir)(?:[-\u2010\u2011][a-z0-9]{1,})+|"
    r"(?!(?:[a-z0-9]+[-\u2010\u2011])*(?:fix|mount|attach|weld|bolt|paint|curv|angl|tilt|rotat|clos|open)ed\b)[a-z]{2,}(?:[-\u2010\u2011][a-z]{2,})*ed)"
)
_EN_TEMPORAL_FRAME_ADJ_PAT = r"(?:" + _EN_TEMPORAL_FRAME_MOD_WORD_PAT + r"\s+)*"
_EN_EXPLICIT_VIDEO_FRAME_HEAD_PAT = (
    r"(?:(?:video|clip|trajectory|episode|action|window|segment|temporal|time|"
    r"observation|release|contact|confirmed|confirmation|motion|camera|wrist|"
    r"overhead|rgb|depth|ir|thermal|stereo|sample|sampling)\s+frames?|keyframes?)\b"
)
_EN_OPEN_PRE_VIDEO_MOD_WORD_PAT = (
    r"(?!(?:and|or|but|nor|so|yet|in|on|at|by|for|from|to|into|onto|through|thru|"
    r"until|till|with|without|within|whose|which|that|where|when|while|whereas|"
    r"is|are|was|were|be|been|being|has|have|had|do|does|did|"
    r"door|picture|photo|bed|bike|bicycle|eyeglasses?|spectacles?|glasses|mirror|"
    r"portal|cabinet|drawer|shelf|rack|table|desk|chair|chassis|coordinate|reference|"
    r"world|base|tool|ee|tcp|spatial|tf|pose)\b)"
    r"(?:[a-z][a-z0-9\u2010\u2011-]{0,24}|\d{1,5}[a-z][a-z0-9\u2010\u2011-]{0,12})"
)
_EN_ORDINAL_FRAME_NOUN_PHRASE_PAT = (
    r"(?:"
    + _EN_TEMPORAL_FRAME_ADJ_PAT
    + r"(?:key)?frames?\b|(?:"
    + _EN_OPEN_PRE_VIDEO_MOD_WORD_PAT
    + r"\s+){1,5}"
    + _EN_EXPLICIT_VIDEO_FRAME_HEAD_PAT
    + r")"
)
_EN_ORDINAL_FRAME_TAIL_PAT = r"(?:st|nd|rd|th)\s+" + _EN_ORDINAL_FRAME_NOUN_PHRASE_PAT
_DEC_OR_LEAD_DOT_NUM_PAT = r"(?:\d+(?:\.\d+)?|\.\d+)"
_PHYSICAL_UNIT_SUFFIX_PAT = (
    r"(?:(?:mm|millimet(?:er|re)s?|cm|centimet(?:er|re)s?|dm|um|micromet(?:er|re)s?|microns?|nm|km|kilomet(?:er|re)s?|"
    r"[µμ](?:m|s|g|l|mol)|"
    r"inch(?:es)?|ft|feet|deg|degrees?|rad|radians?|"
    r"ms|milliseconds?|us|microseconds?|ns|nanoseconds?|"
    r"sec|seconds?|s|min|minutes?|hr|hrs|hours?|"
    r"hz|khz|mhz|fps|rpm|kg|kilograms?|g|grams?|mg|milligrams?|lb|lbs|oz|"
    r"newtons?|kn|mn|n·m|pa|kpa|mpa|bar|mbar|psi|joules?|volts?|mv|kv|amps?|amperes?|ma|watts?|mw|kw|ohms?|"
    r"ml|millilit(?:er|re)s?|px|pixels?|pct|percent)(?![A-Za-z])"
    r"|(?-i:[NVWJ])(?![A-Za-z./])"
    r"|%|％|°|℃|℉|°[CFcf]|毫米|厘米|分米|微米|纳米|千米|公里|英寸|英尺|米(?!袋|粒|粉|饭|色|黄|白|兰|字)"
    r"|毫秒|微秒|纳秒|秒钟|秒(?!杀)|分钟|小时|弧度|角度|摄氏度|华氏度|度(?!过)"
    r"|牛顿|千牛|帕斯卡|千帕|兆帕|焦耳|伏特|安培|瓦特"
    r"|赫兹|千赫|兆赫|千克|公斤|毫克|微克|克(?!服)|毫升|像素|百分比|百分点)"
)
_PHYSICAL_VALUE_WITH_UNIT_AHEAD_PAT = (
    r"(?:\s*"
    + _PHYSICAL_UNIT_SUFFIX_PAT
    + r"|\s*"
    + _DEC_OR_LEAD_DOT_NUM_PAT
    + r"(?:[-\u2010\u2011]\s*|\s*)"
    + _PHYSICAL_UNIT_SUFFIX_PAT
    + r")"
)
_TOLERANCE_VALUE_WITH_UNIT_TAIL_PAT = (
    r"\s*(?:±|\+/-|＋/－)\s*"
    + _DEC_OR_LEAD_DOT_NUM_PAT
    + r"(?:[-\u2010\u2011]\s*|\s*)"
    + _PHYSICAL_UNIT_SUFFIX_PAT
)
_SHARED_UNIT_NUMERIC_RANGE_TAIL_PAT = (
    r"(?:\s*(?:[-–‒―−－\u2010\u2011~～〜±]+|\+/-|＋/－|\.\.+|\bto\b|到|至)\s*|—)"
    + _DEC_OR_LEAD_DOT_NUM_PAT
    + r"(?:[-\u2010\u2011]\s*|\s*)"
    + _PHYSICAL_UNIT_SUFFIX_PAT
)
_FRAME_INT_TOKEN = (
    r"(?<!\d)(?<!\d\.)\d+(?!\d|\.\d|(?:[-\u2010\u2011]\s*|\s*)"
    + _PHYSICAL_UNIT_SUFFIX_PAT
    + r"|"
    + _TOLERANCE_VALUE_WITH_UNIT_TAIL_PAT
    + r"|\s*(?:(?:st|nd|rd|th)(?![A-Za-z]|\s+"
    + _EN_ORDINAL_FRAME_NOUN_PHRASE_PAT
    + r")|"
    r"帧\s*(?:率|/|／|每秒|per(?![A-Za-z]))|"
    r"号(?!\s*帧)))"
)
_QUOTED_FRAME_TOKEN_BODY_PAT = (
    r"(?:(?:(?:key)?frames?|no\.?|num(?:ber)?s?\.?|idx\.?|indices|index|ids?|approx\.?|about|around|第)\s*[:=#]?\s*)*"
    r"#?\s*(?:[fF]0*\d{2,6}|\d+(?:st|nd|rd|th)?|"
    r"unknown|tbd|tbc|pending|unclear|missing|n/a|none|[?？\ufffd]|"
    r"未知|待核实|待确认|需核实|需确认|未核实|未确认|未确定|不确定|待定|不详|未明|不明|暂缺|缺失|省略)"
    r"(?:\s*(?:帧|(?:key)?frames?))?"
)
_QUOTED_FRAME_SPAN_BODY_PAT = (
    _QUOTED_FRAME_TOKEN_BODY_PAT
    + r"(?:\s*(?:,\s*(?:and|or)\b|[,，、;；/&~～〜\-–—‒―−－→⟶]+|->|=>|\.\.+|…|\b(?:to|through|thru|until|and|or)\b|至|到|和|及|与|或|以及|或者)\s*"
    + _QUOTED_FRAME_TOKEN_BODY_PAT
    + r")*"
)
_QUOTED_FRAME_TOKEN_RE = re.compile(
    r'(?:"\s*(?:'
    + _QUOTED_FRAME_SPAN_BODY_PAT
    + r')\s*"'
    + r"|'\s*(?:"
    + _QUOTED_FRAME_SPAN_BODY_PAT
    + r")\s*'"
    + r"|`\s*(?:"
    + _QUOTED_FRAME_SPAN_BODY_PAT
    + r")\s*`"
    + r"|“\s*(?:"
    + _QUOTED_FRAME_SPAN_BODY_PAT
    + r")\s*”"
    + r"|‘\s*(?:"
    + _QUOTED_FRAME_SPAN_BODY_PAT
    + r")\s*’"
    + r"|「\s*(?:"
    + _QUOTED_FRAME_SPAN_BODY_PAT
    + r")\s*」"
    + r"|『\s*(?:"
    + _QUOTED_FRAME_SPAN_BODY_PAT
    + r")\s*』)",
    re.IGNORECASE,
)
_CONT_FRAME_INT_TOKEN = (
    r"(?!"
    + _DEC_OR_LEAD_DOT_NUM_PAT
    + _SHARED_UNIT_NUMERIC_RANGE_TAIL_PAT
    + r")"
    + _FRAME_INT_TOKEN
)
_FRAME_INT_TOKEN_RE = re.compile(_FRAME_INT_TOKEN, re.IGNORECASE)
_PLACEHOLDER_QUESTION_SLOT_RE = re.compile(
    r"(?:[:=#：,，、;；/&\[（(【{\-–—‒―−－~～〜≈→⟶]|->|=>|\.\.+|…"
    r"|(?<![A-Za-z])(?:key)?frames?\b"
    r"|\b(?:no\.?|num(?:ber(?:ed|s)?|s)?\.?|idx\.?|indices|index|ids?)(?:\b|(?=\s*[?？]))"
    r"|\b(?:and|or|of|to|through|thru|until|from|between|is|are|was|were|be|been|as|approx\.?|about|around|roughly)\b"
    r"|或者|以及|直至|直到|至|到|和|及|与|或|为|是|在|于|从|自|约|第)\s*[?？]",
    re.IGNORECASE,
)
_SENT_END_NO_DECIMAL_RE = re.compile(
    r"[。！？!?\n]|(?<!\.)(?<!\bno)(?<!\bid)(?<!\bvs)(?<!\bfig)(?<!\bapprox)\.(?![.\d])",
    re.IGNORECASE,
)
_INLINE_NOTE_HAS_EXPLICIT_FRAME_RE = re.compile(
    r"(?:帧|(?<![A-Za-z])(?:key)?frames?(?:\b|(?=#?\d))|(?<![A-Za-z0-9_])f0*\d{2,6}(?![A-Za-z0-9]))",
    re.IGNORECASE,
)
_OUTER_NONFRAME_ORDINAL_OR_CLOCK_RE = re.compile(
    r"(?:第\s*\d+\s*(?:项|次|处|轮|步|阶段|回|遍|个|只|条|件|块|片|根)"
    r"|\b\d{1,2}:\d{2}:\d{2}(?:\.\d+)?\b"
    r"|\d+\s*号(?!\s*帧))",
    re.IGNORECASE,
)
_NO_ABBREV_RHS_VALUE_PAT = (
    r"(?:[#\[\(（【［{｛\d?？\ufffd~≈～〜]"
    r"|\b(?:approx\.?|approximately|about|around|roughly|nearly|circa)\b"
    r"|\b(?:tbd|tbc|unknown|pending|unclear|missing|n/a|none)\b)"
)
_EN_SINGLE_NUM_WORD_CORE_PAT = (
    r"(?:no\.|no\b|(?:num(?:ber(?:ed|s)?|s)?|idx|indices|index|ids?)(?:\.|\b))"
)
_NO_ABBREV_RHS_GUARD_PAT = (
    r"(?=\s*(?:(?:[:=#_]|as\b)\s*)?(?:"
    + _NO_ABBREV_RHS_VALUE_PAT
    + r"|"
    + _EN_SINGLE_NUM_WORD_CORE_PAT
    + r"\s*(?:(?:[:=#_]|as\b)\s*)?"
    + _NO_ABBREV_RHS_VALUE_PAT
    + r"))"
)
_EN_SINGLE_FRAME_NUM_WORD_PAT = (
    r"(?:no\."
    + _NO_ABBREV_RHS_GUARD_PAT
    + r"|no\b"
    + _NO_ABBREV_RHS_GUARD_PAT
    + r"|(?:num(?:ber(?:ed|s)?|s)?|idx|indices|index|ids?)(?:\.|\b))"
)
_EN_FRAME_NUM_WORD_PAT = (
    _EN_SINGLE_FRAME_NUM_WORD_PAT
    + r"(?:(?:\s*(?:[:=#_]|as\b)\s*|\s+)"
    + _EN_SINGLE_FRAME_NUM_WORD_PAT
    + r")?"
)
_EN_FRAME_NUM_LOOKAHEAD_PAT = (
    r"(?:" + _EN_SINGLE_NUM_WORD_CORE_PAT + _NO_ABBREV_RHS_GUARD_PAT + r")"
)
_EN_FRAME_AUX_ADVERB_UNIT_PAT = (
    r"(?:(?:is|are|was|were|be|been|being|has|have|had)\b"
    r"|(?:now|already|still|also|then|first|here|later|earlier|prior|once|ever|just|even|only|[a-z]{3,}ly)\b)"
)
_EN_FRAME_AUX_CHAIN_PAT = r"(?:\s+" + _EN_FRAME_AUX_ADVERB_UNIT_PAT + r")+"
_EN_BRIDGE_TEMPORAL_ADJ_PAT = (
    r"(?:(?:" + _EN_TEMPORAL_FRAME_MOD_WORD_PAT + r"|(?:key)?frames?)\s+)*"
)
_EN_HAS_OR_WITH_ID_HEAD_PAT = (
    r"(?:with|having|(?:(?:which|that)\s+)?(?:"
    + _EN_FRAME_AUX_ADVERB_UNIT_PAT
    + r"\s+)*?(?:has|have|had|having))\s+(?:(?:the|its|their|a|an)\s+)?"
)
_EN_WHOSE_ONLY_NUM_BRIDGE_PAT = (
    r"(?:\s*(?:[,，]|[-–—]+)\s*|\s+)(?:whose\s+"
    + _EN_BRIDGE_TEMPORAL_ADJ_PAT
    + r"(?:num(?:ber(?:s)?|s)?|idx|indices|index|ids?)\b"
    r"|"
    + _EN_HAS_OR_WITH_ID_HEAD_PAT
    + _EN_BRIDGE_TEMPORAL_ADJ_PAT
    + r"(?:num(?:ber(?:ed|s)?|s)?|idx|indices|index|ids?)\b)"
    r"(?:\s+" + _EN_FRAME_AUX_ADVERB_UNIT_PAT + r")*"
    r"(?:\s*(?:[:=#_]|as\b|of\b))?\s*"
)
_EN_WHOSE_NUM_BRIDGE_PAT = _EN_WHOSE_ONLY_NUM_BRIDGE_PAT
_EN_FRAME_APPOS_NUM_BRIDGE_PAT = (
    r"(?:"
    + _EN_WHOSE_NUM_BRIDGE_PAT
    + r"|(?:\s*(?:[,，]|[-–—]+)\s*(?:(?:which|that)\b\s*)?|\s+(?:which|that)\b\s+)(?:"
    + _EN_FRAME_AUX_ADVERB_UNIT_PAT
    + r"\s*)*(?:(?:[:=#_]|as\b)\s*)?(?=(?:(?:approximately|approx\.?|about|around|roughly|nearly|circa|[≈~～〜])\s*)*(?:"
    + _EN_FRAME_NUM_LOOKAHEAD_PAT
    + r"|#\s*\d)))"
)
_EXPLICIT_MULTI_FRAME_DECL_RE = re.compile(
    r"(?:(?P<zh_multi>(?<![\d\]\)）】］}｝])(?<!每)(?:(?:起始|结束|确认|关键|触发|接触|释放|目标|采样|候选|边界)\s*)?帧\s*(?:号|序号|索引|编号|id)?(?:\s*的)?\s*(?:范围|区间|列表|序列|集合|分\s*别|依\s*次|包\s*括|包\s*含)(?:\s*(?:大约|大致|约))?(?:\s*(?:为|是|在|于))?(?:\s*[:=#：])?)"
    r"|(?<![\d\]\)）】］}｝])(?<!每)(?:(?:起始|结束|确认|关键|触发|接触|释放|目标|采样|候选|边界)\s*)?帧\s*(?:号|序号|索引|编号|id)(?:\s*(?:大约|大致|约))?(?:\s*(?:为|是|在|于))?(?:\s*[:=#：])?\s*(?=[#\[\(（【［{｛\d~≈～〜\ufffd]|约|大|近|第|[fF]0*\d{2,6}\b|"
    + _EN_FRAME_NUM_LOOKAHEAD_PAT
    + r"|unknown\b|tbd\b|tbc\b|pending\b|unclear\b|missing\b|n/a\b|none\b|待|需|未|不|暂|缺|省|[?？])"
    r"|(?<![\d\]\)）】］}｝])(?<!每)(?:(?:起始|结束|确认|关键|触发|接触|释放|目标|采样|候选|边界)\s*)?帧(?:\s*(?:大约|大致|约))?(?:\s*(?:为|是|在|于))?(?:\s*[:=#：])?\s*(?:(?:大约|大致|约|[~≈～〜])\s*)?(?=[\[\(（【［{｛])"
    r"|(?P<en_multi>(?<![A-Za-z])(?:key)?frames\s*(?:"
    + _EN_FRAME_NUM_WORD_PAT
    + r")?\s*(?:are|were|include|includes|span|spans|range|ranges|between)\b(?:\s*[:=#_])?"
    r"|(?<![A-Za-z])(?:key)?frames?\s+(?:range|span|interval|list|sequence|set)\b(?:\s*[:=#_])?)"
    r"|(?<![A-Za-z])(?:key)?frames?\s*(?:"
    + _EN_FRAME_NUM_WORD_PAT
    + r")?(?:"
    + _EN_FRAME_AUX_CHAIN_PAT
    + r"(?:\s*(?:[:=#_]|as\b|of\b))?\s*|"
    + _EN_FRAME_APPOS_NUM_BRIDGE_PAT
    + r"|\s*(?:[:=#_]|of\b)\s*|\s+|\s*(?=[\[\(（【［{｛]))(?=[#\[\(（【［{｛\d~≈～〜\ufffd]|approx|about|around|roughly|nearly|circa|"
    + _EN_FRAME_NUM_LOOKAHEAD_PAT
    + r"|[fF]0*\d{2,6}\b|from\b|between\b|unknown\b|tbd\b|tbc\b|pending\b|unclear\b|missing\b|n/a\b|none\b|[?？]))",
    re.IGNORECASE,
)
_SHARED_CONJ_OP_PAT = r"(?:以及|或者|和|及|与|或(?!许)|\band\b|\bor\b)"
_SHARED_CONJ_OP_RE = re.compile(r"^" + _SHARED_CONJ_OP_PAT + r"$", re.IGNORECASE)
_STRICT_RANGE_SLOT_OP_RE = re.compile(
    r"^" + _SHARED_RANGE_OP_PAT + r"$",
    re.IGNORECASE,
)
_POST_ENDPOINT_LEFT_GUARD_PAT = (
    r"(?:(?<=\d)|(?<=[\]\)）】］}｝])|(?<=帧)|(?<=frames)|(?<=frame)"
    r"|(?<=keyframes)|(?<=keyframe)|(?<=开始)|(?<=起)|(?<=左右)|(?<=前后)|(?<=附近)|(?<=上下))"
)
_TIGHT_MULTI_FRAME_SLOT_SPLIT_RE = re.compile(
    r"(?:,\s*(?:and|or)\b|，\s*(?:以及|或者|和|及|与|或(?!许))"
    r"|(?<=\S)\s*(?:"
    + _SHARED_ARROW_AND_DASH_RANGE_PAT
    + r"|[\u2010\u2011]+)(?!"
    + _PHYSICAL_VALUE_WITH_UNIT_AHEAD_PAT
    + r")\s*"
    r"|"
    + _POST_ENDPOINT_LEFT_GUARD_PAT
    + r"\s*(?:"
    + _SHARED_TILDE_RANGE_PAT
    + r"|[/&])(?!"
    + _PHYSICAL_VALUE_WITH_UNIT_AHEAD_PAT
    + r")\s*"
    r"|(?:(?:"
    + _POST_ENDPOINT_LEFT_GUARD_PAT
    + r"|\s)\s*"
    + _SHARED_ZH_RANGE_PAT
    + r"|^\s*"
    + _SHARED_ZH_RANGE_PAT
    + r")(?!"
    + _PHYSICAL_VALUE_WITH_UNIT_AHEAD_PAT
    + r")"
    r"|"
    + _SHARED_CONJ_OP_PAT
    + r"|、|;(?=\s*\d)|；(?=\s*\d)|"
    + _SHARED_WORD_RANGE_PAT
    + r"(?!"
    + _PHYSICAL_VALUE_WITH_UNIT_AHEAD_PAT
    + r"))",
    re.IGNORECASE,
)
_BRACKET_CONTAINER_SLOT_SPLIT_RE = re.compile(
    r"(?:,\s*(?:and|or)\b|，\s*(?:以及|或者|和|及|与|或(?!许))|[,，、;；]"
    r"|(?<=\S)\s*(?:"
    + _SHARED_ARROW_AND_DASH_RANGE_PAT
    + r"|[\u2010\u2011]+)(?!"
    + _PHYSICAL_VALUE_WITH_UNIT_AHEAD_PAT
    + r")\s*"
    r"|"
    + _POST_ENDPOINT_LEFT_GUARD_PAT
    + r"\s*(?:"
    + _SHARED_TILDE_RANGE_PAT
    + r"|[/&])(?!"
    + _PHYSICAL_VALUE_WITH_UNIT_AHEAD_PAT
    + r")\s*"
    r"|(?:(?:"
    + _POST_ENDPOINT_LEFT_GUARD_PAT
    + r"|\s)\s*"
    + _SHARED_ZH_RANGE_PAT
    + r"|^\s*"
    + _SHARED_ZH_RANGE_PAT
    + r")(?!"
    + _PHYSICAL_VALUE_WITH_UNIT_AHEAD_PAT
    + r")"
    r"|"
    + _SHARED_CONJ_OP_PAT
    + r"|"
    + _SHARED_WORD_RANGE_PAT
    + r"(?!"
    + _PHYSICAL_VALUE_WITH_UNIT_AHEAD_PAT
    + r"))",
    re.IGNORECASE,
)
_UNRESOLVED_ENDPOINT_WORD_RE = re.compile(
    r"(?:未知|待核实|待确认|需核实|需确认|未核实|未确认|未确定|不确定|待定|不详|未明|不明|暂缺|缺失|省略|unknown|tbd|tbc|pending|unclear|missing|n/a|none|[?？\ufffd])",
    re.IGNORECASE,
)
_DIRECT_EXPLICIT_FRAME_RE = re.compile(
    r"(?:(?:(?<!每)帧\s*(?:号|序号|索引|编号|id)"
    r"|(?:起始|结束|确认|关键|触发|接触|释放|目标|采样|候选|边界)\s*帧(?:\s*(?:号|序号|索引|编号|id))?)"
    r"\s*(?:(?:大约|大致|约)\s*)?(?:(?:为|是|在|于)\s*)?(?:(?:大约|大致|约)\s*)?[:=#：]?\s*[\[\(（【{]?\s*#?\s*"
    r"(?<!\d)(?<!\d\.)(\d+)(?!\d|\.\d)"
    r"|(?<![\d.])(\d+)" + _EN_ORDINAL_FRAME_TAIL_PAT + r")",
    re.IGNORECASE,
)
_FRAME_ITEM_NOTE_RE = (
    r"(?:\s*(?:左右|前后|附近|上下))?"
    r"(?:\s*(?:\([^()\d\n]{1,24}\)|（[^（）\d\n]{1,24}）|\[[^\[\]\d\n]{1,24}\]|【[^【】\d\n]{1,24}】))?"
)
_EN_APPROX_WORD_TAIL = r"(?:\s+|(?=$|[^A-Za-z0-9_]))"
_EN_APPROX_FRAME_MOD_RE = (
    r"(?:[≈~～〜]\s*|(?:(?:the\s+)?(?:last|final|third|second|fourth)(?:\s+one|\s+(?:key)?frame)?\s+(?:is|was)"
    r"|approximately|approx\.|approx|about|around|roughly|nearly|circa"
    r"|finally|last(?:ly)?)" + _EN_APPROX_WORD_TAIL + r")"
)
_FRAME_NUM_PREFIX = (
    r"(?:"
    + _EN_APPROX_FRAME_MOD_RE
    + r"?(?<![A-Za-z])(?:key)?frames?(?:\s+"
    + _EN_FRAME_NUM_WORD_PAT
    + r")?(?:\s*[:=#_]\s*|\s+)"
    + _EN_APPROX_FRAME_MOD_RE
    + r"?|"
    + _EN_APPROX_FRAME_MOD_RE
    + r"?(?:"
    + _EN_FRAME_NUM_WORD_PAT
    + r"\s*)?"
    + r"|[#:]\s*|第\s*)"
)
_FRAME_LIST_SEP = (
    _FRAME_ITEM_NOTE_RE
    + r"(?:\s*[\]\)）】}])?"
    + r"(?:\s*(?:,\s*(?:and|or)\b|,\s*&|,|;|/|、|&|\band\b|\bor\b|和|及|与|以及)\s*"
    r"(?:[\[\(（【{]\s*)?(?:" + _FRAME_NUM_PREFIX + r")?(?:[\[\(（【{]\s*)?)"
)
_FRAME_SPAN_EN_RE = re.compile(
    r"(?<![A-Za-z])(?:key)?frames?(?:\s+(?:"
    + _EN_FRAME_NUM_WORD_PAT
    + r"|range|span|interval|list|sequence|set))?"
    r"(?:"
    + _EN_FRAME_AUX_CHAIN_PAT
    + r"|\s+(?:include|includes|span|spans|range|ranges)"
    + r"|"
    + _EN_FRAME_APPOS_NUM_BRIDGE_PAT
    + r")?"
    r"(?:\s+(?:from|between|at|in|around|approximately|approx\.?|about|as))?"
    r"(?:\s*[:=#_]\s*|\s+|\s*[\[\(\{]\s*)?(?:[\[\(\{]\s*)?(?:"
    + _EN_APPROX_FRAME_MOD_RE
    + r")?(?:(?:"
    + _EN_FRAME_NUM_WORD_PAT
    + r")\s*(?:(?:[:=#_]|as\b)\s*)?)?#?\s*"
    r"("
    + _FRAME_INT_TOKEN
    + r"(?:"
    + _FRAME_ITEM_NOTE_RE
    + r"\s*"
    + _FRAME_DASH_SEP
    + r"\s*(?:"
    + _EN_APPROX_FRAME_MOD_RE
    + r")?(?:(?:"
    + _EN_FRAME_NUM_WORD_PAT
    + r")\s*(?:(?:[:=#_]|as\b)\s*)?)?#?\s*"
    + _CONT_FRAME_INT_TOKEN
    + r"|"
    + _FRAME_LIST_SEP
    + _CONT_FRAME_INT_TOKEN
    + r")*)",
    re.IGNORECASE,
)
_FRAME_CODE_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9_])f0*(\d{2,6})(?![A-Za-z0-9])(?:\s*"
    + _FRAME_DASH_SEP
    + r"\s*f?0*(\d{1,6})(?![A-Za-z0-9]))?",
    re.IGNORECASE,
)
_ZH_APPROX_PREFIXES: tuple[str, ...] = ("约", "大约", "大致", "近", "达")
_ZH_DURATION_PREDICATE_PREFIX_RE = re.compile(
    r"(?:(?:持续|连续|维持|保持|停顿|停留|静止|等待|间隔|相隔|每隔|共计|总共|长达|历时|耗时|跨越|超过|不足|不到|至少|最多|共|满)"
    r"(?:了|着|过)?(?:有|为|是|达|长达)?(?:大约|大致|约|近|达)?(?:为|是|有)?"
    r"|(?:持续时间|持续时长|总时长|时长|总帧数|帧数|帧跨度)"
    r"(?:大约|大致|约|近|达)?(?:为|是|有|:|：|=)?(?:大约|大致|约|近|达)?"
    r"|(?:前后|左右))$"
)
_ZH_POINT_TIME_BASE_PREPS: tuple[str, ...] = (
    "在",
    "于",
    "至",
    "到",
    "从",
    "自",
    "截止",
    "截至",
    "直至",
    "直到",
    "第",
    "和",
    "及",
    "与",
    "或",
    "、",
    "帧号为",
    "帧号是",
    "帧范围为",
    "帧范围是",
    "帧号范围为",
    "帧号范围是",
    "帧区间为",
    "帧区间是",
    "帧号区间为",
    "帧号区间是",
    "范围为",
    "范围是",
    "区间为",
    "区间是",
    "关键帧为",
    "关键帧是",
    "起始帧为",
    "起始帧是",
    "结束帧为",
    "结束帧是",
    "确认帧为",
    "确认帧是",
    "时刻为",
    "时刻是",
    "位置为",
    "位置是",
)
_ZH_POINT_TIME_PREPOSITIONS: tuple[str, ...] = tuple(
    p + a for p in _ZH_POINT_TIME_BASE_PREPS for a in _ZH_APPROX_PREFIXES
)
_ZH_POINT_TIME_POSTFIXES: tuple[str, ...] = (
    "时",
    "处",
    "起",
    "开始",
    "之间",
    "期间",
    "附近",
)
_ZH_APPROX_TOKEN_RE = r"(?:[≈~～〜]|大\s*约\s*为|大\s*约\s*是|大\s*约\s*在|大\s*致\s*为|大\s*致\s*是|大\s*致\s*在|约\s*为|约\s*是|约\s*在|大\s*约|大\s*致|大\s*概|约|近|达)"
_ZH_EXPLICIT_FRAME_LABEL_PREFIX_RE = (
    r"(?:(?<!每)帧\s*(?:号|序号|索引|编号|id)?(?:\s*(?:范围|区间|列表|序列|集合|位置|时刻|段|点|值))?"
    r"|(?:起始|结束|确认|关键|触发|接触|释放|目标|采样|候选|边界)\s*帧(?:\s*(?:号|序号|索引|编号|id))?)"
    r"(?:\s*(?:"
    + _ZH_APPROX_TOKEN_RE
    + r"|分\s*别|依\s*次|各\s*自|先\s*后|包\s*括|包\s*含|涵\s*盖|涉\s*及|对\s*应|有|取"
    r"|为|是|在|于|从|自|位\s*于|处\s*于|落\s*在|介\s*于|[:=#：]))*"
)
_EXPLICIT_ZH_FRAME_CLAUSE_HEAD_RE = re.compile(
    r"(?:(?<!每)帧\s*(?:号|序号|索引|编号|id|范围|区间|列表|序列|集合)"
    r"|(?:起始|结束|确认|关键|触发|接触|释放|目标|采样|候选|边界)\s*帧(?:\s*(?:号|序号|索引|编号|id))?)",
    re.IGNORECASE,
)
_ZH_RANGE_OR_LIST_OP_RE = (
    r"(?:"
    + _SHARED_ARROW_AND_DASH_RANGE_PAT
    + r"|"
    + _SHARED_TILDE_RANGE_PAT
    + r"|"
    + _SHARED_ZH_RANGE_PAT
    + r"|、|/|&|和|及|与|以及|或)"
)
_ZH_RANGE_OR_LIST_COMPILED_RE = re.compile(_ZH_RANGE_OR_LIST_OP_RE)
_ZH_POST_NUM_TAIL_RE = (
    r"(?:\s*帧)?(?:\s*(?:左右|前后|附近|上下|起|开始|结束|为止|止|时|处))?"
    r"(?:\s*(?:\([^()\d\n]{1,32}\)|（[^（）\d\n]{1,32}）|\[[^\[\]\d\n]{1,32}\]|【[^【】\d\n]{1,32}】))?"
    r"(?:\s*[\]\)）】}])?"
)
_ZH_COMMA_FRAME_LIST_CONT_RE = re.compile(
    r"^\s*(?:(?:和|及|与|以及|或|或者|还有|接着|随后|然后|最后|最终)\s*)?(?:"
    + _ZH_APPROX_TOKEN_RE
    + r"\s*)?(?:[\[\(（【{]\s*)?(?:第\s*)?#?\s*("
    + _FRAME_INT_TOKEN
    + r")"
    + _ZH_POST_NUM_TAIL_RE
    + r"(?:\s*"
    + _ZH_RANGE_OR_LIST_OP_RE
    + r"\s*(?:"
    + _ZH_APPROX_TOKEN_RE
    + r"\s*)?(?:第\s*)?#?\s*"
    + _FRAME_INT_TOKEN
    + _ZH_POST_NUM_TAIL_RE
    + r")*(?=\s*(?:$|[，,、；;。！？.!?\n]|结束|为止|止))"
)
_ZH_COMMA_FRAME_BOUND_CONT_RE = re.compile(
    r"^\s*(?:(?:"
    r"(?:并|且|并且|一直|随后|然后|最终|最后)?\s*(?:到|至|直到|直至|截止|截至|止于|终于|始于|开始于|结束于|终止于|延伸到|延伸至|持续到|持续至|延续到|延续至)"
    r"|(?:并|且|并且|最终|最后|随后|然后)?\s*(?:在|于)\s*(?:"
    + _ZH_APPROX_TOKEN_RE
    + r"\s*)?#?\s*"
    + _FRAME_INT_TOKEN
    + r"\s*(?:帧)?\s*(?:结束|终止|截止|为止|止)"
    r"|(?:其中|而|且|并且)?\s*(?:上限|上界|下限|下界|起点|终点|起始(?:点|值|帧)?|结束(?:点|值|帧)?|确认帧|关键帧|终止(?:点|值|帧)?|首端|末端|最大(?:值)?|最小(?:值)?|最高(?:值)?|最低(?:值)?|最晚|最早|后者|(?:最后|最终|最末|其余|另外|第二|第三|第四|末)(?:一)?(?:个|项|处|帧|点)?)"
    r"))",
    re.IGNORECASE,
)
_FRAME_ZH_CONN = (
    r"(?:\s*帧?"
    + _FRAME_ITEM_NOTE_RE
    + r"(?:\s*[\]\)）】}])?"
    + r"\s*(?:"
    + _ZH_RANGE_OR_LIST_OP_RE
    + r"|,|，)"
    r"\s*(?:[\[\(（【{]\s*)?(?:"
    + _ZH_APPROX_TOKEN_RE
    + r"\s*)?(?:第|帧(?:号|序号|索引|编号|id)?)?\s*(?:"
    + _ZH_APPROX_TOKEN_RE
    + r"\s*)?(?:[\[\(（【{]\s*)?#?\s*)"
)


# Bare `<N>[帧]` ranges/lists (`160—约187帧`, `160帧—约187帧`, `持续180帧到200帧`) allow optional `帧` on early endpoints
# while excluding clause commas `,` / `，` so duration clauses (`持续约10帧，第187帧`) never swallow subsequent citations.
_FRAME_ZH_BARE_CONN = (
    r"(?:\s*帧?\s*"
    + _ZH_RANGE_OR_LIST_OP_RE
    + r"\s*(?:"
    + _ZH_APPROX_TOKEN_RE
    + r"\s*)?(?:第\s*(?:"
    + _ZH_APPROX_TOKEN_RE
    + r"\s*)?)?#?\s*)"
)


_ZH_ORDINAL_IN_BARE_RE = re.compile(
    r"第\s*(?:" + _ZH_APPROX_TOKEN_RE + r"\s*)?#?\s*(\d+)"
)
_FRAME_SPAN_ZH_RE = re.compile(
    r"(?:第\s*(?:"
    + _ZH_APPROX_TOKEN_RE
    + r"\s*)?[\(（\[【{]?\s*#?\s*("
    + _FRAME_INT_TOKEN
    + r"(?:"
    + _FRAME_ZH_CONN
    + _FRAME_INT_TOKEN
    + r")*)\s*[\)）\]】}]?\s*帧"
    r"|[\(（\[【{]?\s*("
    + _FRAME_INT_TOKEN
    + r"(?:"
    + _FRAME_ZH_BARE_CONN
    + _FRAME_INT_TOKEN
    + r")*)\s*[\)）\]】}]?\s*帧(?!\s*(?:率|/|／|每秒|per(?![A-Za-z])))"
    r"|"
    + _ZH_EXPLICIT_FRAME_LABEL_PREFIX_RE
    + r"\s*[\(（\[【{]?\s*#?\s*("
    + _FRAME_INT_TOKEN
    + r"(?:"
    + _FRAME_ZH_CONN
    + _FRAME_INT_TOKEN
    + r")*))",
    re.IGNORECASE,
)
_COORD_SIGN_PAT = r"[+\-−–—‒＋－]"
_COORD_SCALAR_PAT = (
    r"(?:"
    + _COORD_SIGN_PAT
    + r"\s*)?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE]\s*"
    + _COORD_SIGN_PAT
    + r"?\s*\d+)?"
)
_RAW_COORD_ARRAY_RE = re.compile(
    r"[\[\(（【［{｛]\s*"
    + _COORD_SCALAR_PAT
    + r"\s*[,，]\s*"
    + _COORD_SCALAR_PAT
    + r"\s*[,，]\s*"
    + _COORD_SCALAR_PAT
    + r"(?:\s*[,，]\s*"
    + _COORD_SCALAR_PAT
    + r")*\s*[\]\)）】］}｝]"
)
_SNAKE_IDENTIFIER_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
_BRACKET_OPEN_TO_CLOSE: dict[str, str] = {
    "(": ")",
    "（": "）",
    "[": "]",
    "【": "】",
    "［": "］",
    "{": "}",
    "｛": "｝",
}
_APPROX_CONTAINER_MOD_PAT = (
    r"(?:" + _ZH_APPROX_TOKEN_RE + r"\s*|" + _EN_APPROX_FRAME_MOD_RE + r")*"
)
_POST_FRAME_NOTE_ANCHOR_RE = re.compile(
    r"(?:\d(?:\s*[\]\)）】］}｝])?(?:\s*帧)?(?:\s*[\]\)）】］}｝])?(?:\s*(?:左右|前后|附近|上下))?"
    r"|\d\s*" + _EN_ORDINAL_FRAME_TAIL_PAT + r")\s*$",
    re.IGNORECASE,
)
_FRAME_CONTEXT_CUE_RE = re.compile(
    r"(?:(?<!每)帧\s*(?:号|序号|索引|编号|id)?"
    r"|(?<![A-Za-z])(?:key)?frames?(?:\s+" + _EN_FRAME_NUM_WORD_PAT + r")?(?![A-Za-z])"
    r"|(?<![A-Za-z0-9_])f0*\d{2,6}(?![A-Za-z0-9]))",
    re.IGNORECASE,
)
_OUTER_FRAME_LIST_CONTAINER_PREFIX_RE = re.compile(
    r"(?:(?<![\d\]\)）】］}｝])(?<!每)(?:(?:起始|结束|确认|关键|触发|接触|释放|目标|采样|候选|边界)\s*)?帧\s*(?:号|序号|索引|编号|id)?"
    r"(?:\s*(?:的|(?:与|和|及)(?:起始|结束|确认|关键|触发|接触|释放|目标|采样|候选|边界)?\s*帧\s*(?:号|序号|索引|编号|id)?))?"
    r"(?:\s*(?:分\s*别|依\s*次|包\s*括|包\s*含|列\s*表|序\s*列|集\s*合|范\s*围|区\s*间))*(?:\s*(?:大约|大致|约))?(?:\s*(?:为|是|在|于))?(?:\s*[:=#：])?"
    r"|(?<![A-Za-z])(?:key)?frames?(?:\s+(?:"
    + _EN_FRAME_NUM_WORD_PAT
    + r"|range|span|interval|list|sequence|set))?"
    r"(?:"
    + _EN_WHOSE_NUM_BRIDGE_PAT
    + r"|(?:(?:\s*(?:[,，]|[-–—]+)\s*(?:(?:which|that)\b\s*)?|\s+(?:which|that)\b\s+)|(?:\s+))?(?:(?:"
    + _EN_FRAME_AUX_ADVERB_UNIT_PAT
    + r"|(?:include|includes|span|spans|range|ranges|between|from)\b)\s*)*)?"
    r"(?:\s*(?:[:=#_]|as\b|of\b))?\s*(?:"
    + _APPROX_CONTAINER_MOD_PAT
    + r")*(?:"
    + _EN_FRAME_NUM_WORD_PAT
    + r"(?:\s*(?:[:=#_]|as\b))?)?"
    r")\s*" + _APPROX_CONTAINER_MOD_PAT + r"\s*[\[\(（【［{｛]$",
    re.IGNORECASE,
)
_PHASE_CONTAINER_PREFIX_RE = re.compile(
    r"^(?:(?:" + _SHARED_CONJ_OP_PAT + r")\s*)?"
    r"(?P<ph_lbl>[A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff_ -]{0,32}?)\s*"
    r"(?:(?<=帧)(?:大约|大致|约)?(?:为|是))?(?:\s*[:=：])\s*"
    + _APPROX_CONTAINER_MOD_PAT
    + r"\s*$",
    re.IGNORECASE,
)
_EMPTY_PHASE_LABEL_SLOT_RE = re.compile(
    r"^(?:(?:" + _SHARED_CONJ_OP_PAT + r")\s*)?"
    r"(?P<e_lbl>[A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff_ -]{0,32}?)\s*"
    r"(?:[:=：]|(?<=帧)(?:大约|大致|约)?(?:为|是))\s*"
    + _APPROX_CONTAINER_MOD_PAT
    + r"\s*$",
    re.IGNORECASE,
)
_PHASE_BRACKET_CONTAINER_SLOT_RE = re.compile(
    r"^(?:(?:" + _SHARED_CONJ_OP_PAT + r")\s*)?"
    r"(?P<p_lbl>[A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff_ -]{0,32}?)\s*"
    r"(?:[:=：]|(?<=帧)(?:大约|大致|约)?(?:为|是)\s*[:=：]?)\s*"
    + _APPROX_CONTAINER_MOD_PAT
    + r"(?P<p_bopen>[\[\(（【［{｛])",
    re.IGNORECASE,
)
_BARE_APPROX_BRACKET_SLOT_RE = re.compile(
    r"^"
    + _APPROX_CONTAINER_MOD_PAT
    + r"(?:第\s*|"
    + _EN_FRAME_NUM_WORD_PAT
    + r"\s*(?:(?:[:=#_]|as\b)\s*)?)?"
    + _APPROX_CONTAINER_MOD_PAT
    + r"(?P<b_open>[\[\(（【［{｛])",
    re.IGNORECASE,
)
_LEADING_CLAUSE_CONJ_RE = re.compile(
    r"^(?P<l_conj>"
    + _SHARED_CONJ_OP_PAT
    + r")(?:\s+|$|(?=[#\[\(（【［{｛\d\ufffdA-Za-z\u4e00-\u9fff]))",
    re.IGNORECASE,
)
_FRAME_OF_REFERENCE_RE = re.compile(
    r"\bframes?\s+of\s+reference\b",
    re.IGNORECASE,
)
_AMBIGUOUS_PHYSICAL_OBJ_FRAME_RE = re.compile(
    r"\b(?P<obj_mod>door|window|picture|photo|eyeglass|glasses|spectacle|wooden|metal|steel|aluminum|plastic|wire|cabinet|shelf|rack)\s+(?P<f_word>frames?)\b",
    re.IGNORECASE,
)
_SINGULAR_EN_FRAME_WORD_RE = re.compile(
    r"(?<![A-Za-z])frame(?![A-Za-z])", re.IGNORECASE
)
_EXPLICIT_WINDOW_TEMPORAL_MOD_RE = re.compile(
    r"\b(?:video|clip|trajectory|episode|action|segment|sliding|temporal|time|history|context|observation|release|contact|confirmed|confirmation|key|target|candidate|trigger|sample|sampling|boundary|motion)\s+$",
    re.IGNORECASE,
)
_EXPLICIT_TEMPORAL_MOD_BEFORE_FRAME_RE = re.compile(
    r"\b(?:video|clip|trajectory|episode|action|window|segment|sliding|temporal|time|history|context|observation|first|second|third|fourth|last|final|next|previous|prior|initial|current|start|starting|end|ending|release|contact|confirmed|confirmation|key|target|candidate|trigger|sample|sampling|boundary|motion)\s+$",
    re.IGNORECASE,
)
_TEMPORAL_COPULA_OR_COLON_PAT = (
    r"(?:(?:[:=#_]|as\b|which\b|that\b|" + _EN_FRAME_AUX_ADVERB_UNIT_PAT + r")\s*)*"
)
_TEMPORAL_FRAME_NUMBER_AHEAD_RE = re.compile(
    r"^(?:"
    + _EN_WHOSE_ONLY_NUM_BRIDGE_PAT
    + r"|(?:\s*(?:[,，]|[-–—]+)\s*(?:(?:which|that)\b\s*)?|\s+(?:which|that)\b\s+)(?:"
    + _EN_FRAME_AUX_ADVERB_UNIT_PAT
    + r"\s*)*(?:(?:[:=#_]|as\b)\s*)?"
    + r"|\s*"
    + _TEMPORAL_COPULA_OR_COLON_PAT
    + r")(?:#\s*\d"
    r"|(?:"
    + _APPROX_CONTAINER_MOD_PAT
    + r")*(?:"
    + _EN_FRAME_NUM_LOOKAHEAD_PAT
    + r"|(?:range|span|interval|list|sequence|set)\b)"
    r"|(?:"
    + _APPROX_CONTAINER_MOD_PAT
    + r")?#?\s*\d+(?!\s*(?:\.\d|[eE]\s*"
    + _COORD_SIGN_PAT
    + r"?\s*\d|[,，]\s*"
    + _COORD_SCALAR_PAT
    + r"\s*[,，]))"
    r")",
    re.IGNORECASE,
)
_TEMPORAL_BRACKET_AHEAD_RE = re.compile(
    r"^\s*(?:[:=]\s*)?(?:" + _APPROX_CONTAINER_MOD_PAT + r")?[\[\(（【［{｛]\s*#?\s*\d",
    re.IGNORECASE,
)
_COORD_TUPLE_AFTER_FRAME_RE = re.compile(
    r"^\s*(?:[\)\]）］]\s*)?(?:(?:[:=]|is\b|are\b|was\b|were\b)\s*)?[\[\(（【［{｛]\s*"
    + _COORD_SCALAR_PAT
    + r"\s*[,，]\s*"
    + _COORD_SCALAR_PAT
    + r"\s*[,，]\s*"
    + _COORD_SCALAR_PAT,
    re.IGNORECASE,
)
_FINITE_TEMPORAL_EVENT_VERB_IN_SPAN_RE = re.compile(
    r"\b(?:changes?|changed|changing|shifts?|shifted|shifting|moves?|moved|moving|occurs?|occurred|happens?|happened|starts?|started|begins?|began|ends?|ended|falls?|fell|drops?|dropped|settles?|settled|reaches?|reached|contacts?|contacted|releases?|released|opens?|opened|closes?|closed|rises?|rose|lowers?|lowered|lifts?|lifted|descends?|descended)\b",
    re.IGNORECASE,
)
_SPATIAL_QTY_NOUN_RE = re.compile(
    r"\b(?:xyz|rgb|hsv|bbox|pose|poses|position|positions|pos|coord|coords|coordinates?|translation|rotation|orientation|offset|quaternion|quat|euler|rpy|vector|matrix|transform|point|points|force|torque|wrench|velocity|twist)\b",
    re.IGNORECASE,
)
_SPATIAL_QTY_BEFORE_IN_FRAME_RE = re.compile(
    r"\b(?:xyz|rgb|hsv|bbox|pose|poses|position|positions|pos|coord|coords|coordinates?|translation|rotation|orientation|offset|quaternion|quat|euler|rpy|vector|matrix|transform|point|points|force|torque|wrench|velocity|twist)\b"
    r"(?P<qty_mid>[^.;,，、；\n]{0,48}?)\b(?:in|into|within|under|wrt|of|expressed\s+in|measured\s+in|defined\s+in|relative\s+to)\b"
    r"(?P<prep_mid>[^.;,，、；\n]{0,40}?)$",
    re.IGNORECASE,
)
_PREP_NON_TEMPORAL_MOD_BEFORE_FRAME_RE = re.compile(
    r"\b(?:in|into|within|under|wrt)\s+(?:(?:the|a|an|its|their|this|that)\s+)?"
    r"(?:(?!(?:video|clip|trajectory|episode|action|window|segment|first|second|third|fourth|last|final|next|previous|prior|initial|current|same|each|every|single|start|starting|end|ending|release|contact|confirmed|confirmation|key|target|candidate|trigger|sample|sampling|boundary|motion)\b)[a-z][a-z0-9_'-]*\s+){1,4}$",
    re.IGNORECASE,
)
_NON_TEMPORAL_HOST_MOD_BEFORE_FRAME_RE = re.compile(
    r"\b(?!(?:video|clip|trajectory|episode|action|window|segment|first|second|third|fourth|last|final|next|previous|prior|initial|current|same|each|every|single|start|starting|end|ending|release|contact|confirmed|confirmation|key|target|candidate|trigger|sample|sampling|boundary|motion|see|in|at|on|from|to|by|until|before|after|during|within|is|are|was|were|the|a|an|this|that)\b)[a-z][a-z0-9_'-]*\s+$",
    re.IGNORECASE,
)
_EXPLICIT_COORD_MOD_BEFORE_FRAME_RE = re.compile(
    r"\b(?:base|world|robot(?:'s)?|spatial|coord(?:inate)?|ref(?:erence)?|optical|cartesian|inertial|homogeneous|se3|so3|tcp|ee|end[- ]effector(?:'s)?|tool(?:'s)?|link|joint|body|local|global)\s+$",
    re.IGNORECASE,
)
_EXPLICIT_COORD_FRAMES_SPAN_RE = re.compile(
    r"(?<!\bvideo\s)(?<!\bclip\s)(?<!\btemporal\s)(?<!\btime\s)(?<!\bkey\s)\b(?:base|world|robot(?:'s)?|spatial|coord(?:inate)?|ref(?:erence)?|optical|cartesian|inertial|homogeneous|se3|so3|tcp|ee|end[- ]effector(?:'s)?|tool(?:'s)?|link|joint|body|local|global)\s+frames?\b",
    re.IGNORECASE,
)
_POST_CONTAINER_CONT_SEP_RE = re.compile(
    r"^(?:[，,、;；]\s*"
    r"|(?:"
    + _SHARED_ARROW_AND_DASH_RANGE_PAT
    + r"|"
    + _SHARED_TILDE_RANGE_PAT
    + r"|[/&]+)\s*"
    r"|(?:"
    + _SHARED_CONJ_OP_PAT
    + r"|"
    + _SHARED_ZH_RANGE_PAT
    + r"|"
    + _SHARED_WORD_RANGE_PAT
    + r")(?:\s+|$|(?=[#\[\(（【［{｛\d\ufffd~≈～〜A-Za-z\u4e00-\u9fff])))",
    re.IGNORECASE,
)
_TRAILING_CONT_SEP_BEFORE_CONTAINER_RE = re.compile(
    r"(?P<sep_tail>(?:[，,、;；]\s*)?(?:"
    + _SHARED_ARROW_AND_DASH_RANGE_PAT
    + r"|"
    + _SHARED_TILDE_RANGE_PAT
    + r"|[/&]+|"
    + _SHARED_CONJ_OP_PAT
    + r"|"
    + _SHARED_ZH_RANGE_PAT
    + r"|"
    + _SHARED_WORD_RANGE_PAT
    + r")|[，,、;；])\s*"
    + _APPROX_CONTAINER_MOD_PAT
    + r"\s*$",
    re.IGNORECASE,
)
_DECL_TAIL_LEAD_STRIP_RE = re.compile(
    r"^(?:分\s*别|依\s*次|包\s*括|包\s*含|为|是|在|于|从|自"
    r"|\bwhich\b|\bthat\b|\bas\b|"
    + _EN_FRAME_AUX_ADVERB_UNIT_PAT
    + r"|\binclude\b|\bincludes\b|\brange\b|\branges\b|\bfrom\b|\bbetween\b|"
    + _EN_FRAME_NUM_WORD_PAT
    + r"\s*(?:(?:[:=#_]|as\b)\s*)?(?="
    + _APPROX_CONTAINER_MOD_PAT
    + r"[\[\(（【［{｛])|"
    + _ZH_APPROX_TOKEN_RE
    + r"|"
    + _EN_APPROX_FRAME_MOD_RE
    + r"|[:=#：,，]|\s)+",
    re.IGNORECASE,
)
_NONNEG_INT_TUPLE_RE = re.compile(
    r"^[\[\(（【［{｛]\s*\d+(?:\s*[,，]\s*\d+){2,}\s*[\]\)）】］}｝]$"
)
_LEADING_CANDIDATE_PREFIX_RE = re.compile(
    r"^\s*(?P<cand_op>" + _SHARED_CONJ_OP_PAT + r"|" + _SHARED_RANGE_OP_PAT + r"|≈)\s*",
    re.IGNORECASE,
)
_EXPLICIT_FRAME_PHASE_LABEL_RE = re.compile(
    r"(?:(?<!每)帧(?!\s*(?:数|率|/|／|每秒))|(?<![A-Za-z])(?:key)?frames?(?![A-Za-z]|[_\s-]*(?:rate|count)))",
    re.IGNORECASE,
)
_NONVIDEO_LABEL_GUARD_RE = re.compile(
    r"(?:坐标|位置|位姿|姿态|平移|旋转|偏移|四元数|欧拉角|压力|压强|握持力|扭矩|力矩|速度|帧率|帧数|每帧"
    r"|\b(?:in|into|within|under|wrt|xyz|rgb|hsv|bbox|pose|poses|position|pos|coord|coordinates?|translation|rotation|orientation|offset|quat|quaternion|euler|rpy|vector|matrix|transform|force|pressure|torque|vel|velocity|speed|fps|rate|count|base|world|robot|tool|tcp|ee|workspace|spatial|reference|ref|optical|inertial|cartesian|homogeneous|se3|so3|link|joint)\b)",
    re.IGNORECASE,
)
_EXPLICIT_FRAME_HEAD_LABEL_RE = re.compile(
    r"^(?:[A-Za-z0-9\u4e00-\u9fff_ -]{0,28}?)?"
    r"(?:(?<!每)帧(?:\s*(?:号|序号|索引|编号|id|列表|范围|区间|序列|集合|点|值|[1-9一二三四]))?"
    r"|(?<![A-Za-z])(?:frames?|keyframes?)(?:[\s_-]*(?:"
    + _EN_FRAME_NUM_WORD_PAT
    + r"|list|range|span|interval|sequence|set|[1-9]))?)\s*$",
    re.IGNORECASE,
)
_CONFIRMED_ACTION_PHASE_LABEL_RE = re.compile(
    r"^(?:(?:"
    r"(?:(?:首次|初次|再次|最终|最后|最晚|最早|左|右|双|左臂|右臂|双臂|左爪|右爪|双爪|左夹爪|右夹爪|左右夹爪|夹爪)\s*)?"
    r"(?:起始|开始|起点|初态|首端|上限|上界|下限|下界|最大值|最小值|最高值|最低值|结束|终止|终点|末态|末端|完成|截止|收尾|尾端|最早|最晚|后者"
    r"|接近|靠近|对准|对齐|到位|到达|进入|插入|触碰|接触|贴合|碰撞|闭合|收拢|合拢|夹紧|抓取|握持|抓稳|夹持|锁定"
    r"|抬起|提起|抬升|上升|举起|搬运|下降|下压|下放|落座|放置|放下|松开|张开|打开|放开|释放|脱离|分离|撤离|回撤|退回|抬离|归位|复位"
    r"|静止|稳定|停顿|停留|保持|等待|沉降|回落|确认|核实|验证|复核|触发|切换|交接|过渡|转折|关键|边界|采样|中间|中点|峰值|时刻|时间点)"
    r"(?:\s*(?:时|时刻|时间点|点|阶段|处))?"
    r"|(?:最后|最终|最末|其余|另外|第一|第二|第三|第四|末)(?:一)?(?:个|项|处|点|阶段)?"
    r")"
    r"|(?:"
    r"(?:(?:the|first|initial|second|third|fourth|final|last|left|right|bimanual|dual|left[- ]arm|right[- ]arm|left[- ]gripper|right[- ]gripper|gripper)\s+)*"
    r"(?:start|starting|begin|beginning|onset|initial|min|minimum|lower[\s_-]+bound|upper[\s_-]+bound|max|maximum|end|ending|finish|finishing|final|last|completion|cutoff"
    r"|approach|approaching|align|alignment|reach|reaching|arrival|entry|insert|insertion|touch|touching|contact|impact"
    r"|close|closing|closure|clamp|clamping|pinch|pinching|squeeze|squeezing|grasp|grasping|grip|gripping|hold|holding|lock|locking"
    r"|lift|lifting|lift[- ]off|liftoff|raise|raising|lower|lowering|descent|drop|dropping|place|placing|placement|seat|seating"
    r"|open|opening|release|releasing|ungrasp|detach|detachment|separate|separation|retract|retraction|withdraw|withdrawal|retreat|return"
    r"|settle|settling|settled|rest|resting|stable|stabilize|stabilization|pause|wait|waiting"
    r"|confirm|confirmed|confirmation|verify|verified|verification|check|trigger|triggered|switch|handoff|hand[- ]off|transition|key|boundary|sample|sampling|midpoint|peak)"
    r"(?:[\s_-]+(?:point|time|moment|instant|event|phase|step|one|item))?"
    r"|(?:the\s+)?(?:first|second|third|fourth|last|final)(?:\s+(?:one|item|point|step|phase))?"
    r"|numbered"
    r"))\s*$",
    re.IGNORECASE,
)
_ATTR_CLAUSE_HEAD_RE = re.compile(
    r"^(?:(?:以及|或者|和|及|与|或|且|并且|而|其中|\band\b|\bor\b|\bwith\b)\s*)?"
    r"(?!(?:约|大约|大致|近|第)\s*\d|\d)"
    r"(?P<attr_lbl>[A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff_ -]{0,32}?)\s*(?:分\s*别|依\s*次)?\s*(?:为(?!止)|是|有|[:=：])",
    re.IGNORECASE,
)
_EXPLICIT_ENDPOINT_NUM_PREFIX_PAT = (
    r"(?:第|(?<![A-Za-z])(?:key)?frames?(?:\s+"
    + _EN_FRAME_NUM_WORD_PAT
    + r")?(?:\s*(?:[:=#_]|as\b))?|"
    + _EN_FRAME_NUM_WORD_PAT
    + r"(?:\s*(?:[:=#_]|as\b))?)"
)
_SHARED_ENDPOINT_PREFIX_PAT = (
    r"(?:"
    + _APPROX_CONTAINER_MOD_PAT
    + r")*(?:"
    + _EXPLICIT_ENDPOINT_NUM_PREFIX_PAT
    + r"\s*)?(?:"
    + _APPROX_CONTAINER_MOD_PAT
    + r")*(?:the\s+(?=\d+(?:st|nd|rd|th)\b))?"
)
_SHARED_UNRESOLVED_ENDPOINT_PAT = (
    _SHARED_ENDPOINT_PREFIX_PAT + r"#?\s*" + _UNRESOLVED_ENDPOINT_WORD_RE.pattern
)
_STRICT_PLACEHOLDER_UNRES_WORD_PAT = (
    r"(?:待核实|待确认|需核实|需确认|未核实|待定|暂缺|tbd|tbc|n/a|[?？\ufffd])"
)
_UNRES_REASON_TAIL_PAT = (
    r"(?:\s*(?:帧|(?:key)?frames?))?(?:\s*为止)?"
    r"(?:\s*$"
    r"|\s+(?:due(?:\s+to)?|because(?:\s+of)?|owing(?:\s+to)?|on\s+account\s+of|from\s+occlusion|under\s+occlusion)\b.*"
    r"|\s*(?:因|由于).*)"
)
_UNRESOLVED_COMMA_SLOT_RE = re.compile(
    r"^\s*(?:(?:以及|或者|和|及|与|或|还有|接着|随后|然后|最后|最终|\band\b|\bor\b)\s*)?"
    r"(?:"
    r"(?P<u_lbl>[A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff_ -]{0,32}?)\s*(?:[:=：]|(?:帧|点|值|限|界|项|处)\s*(?:大约|大致|约)?\s*(?:为|是)?)\s*"
    + _SHARED_UNRESOLVED_ENDPOINT_PAT
    + r"(?:\b|(?=\s|$|[\u4e00-\u9fff]))"
    r"|(?:"
    + _APPROX_CONTAINER_MOD_PAT
    + r")*"
    + _EXPLICIT_ENDPOINT_NUM_PREFIX_PAT
    + r"\s*(?:"
    + _APPROX_CONTAINER_MOD_PAT
    + r")*#?\s*"
    + _UNRESOLVED_ENDPOINT_WORD_RE.pattern
    + r"(?:\b|(?=\s|$|[\u4e00-\u9fff]))"
    r"|(?:"
    + _APPROX_CONTAINER_MOD_PAT
    + r")*#?\s*"
    + _STRICT_PLACEHOLDER_UNRES_WORD_PAT
    + r"(?:\b|(?=\s|$|[\u4e00-\u9fff]))"
    r"|(?:"
    + _APPROX_CONTAINER_MOD_PAT
    + r")*#?\s*"
    + _UNRESOLVED_ENDPOINT_WORD_RE.pattern
    + _UNRES_REASON_TAIL_PAT
    + r")",
    re.IGNORECASE,
)
_SHARED_ENDPOINT_VALUE_PAT = (
    _SHARED_ENDPOINT_PREFIX_PAT
    + r"(?:(?<![A-Za-z0-9_])[fF]0*(?P<ep_fcode>\d{2,6})(?![A-Za-z0-9])|#?\s*(?P<ep_int>"
    + _FRAME_INT_TOKEN
    + r"))(?!\s*(?:个|次|倍|只|条|件|块|片|根|瓶|杯|盒|袋|箱|种|类|组|批))"
)
_SLOT_DIRECT_ENDPOINT_RE = re.compile(
    r"^(?:(?:其中|而|且|并且|并|一直|还有|接着|随后|然后|最后|最终|以及|或者|和|及|与|或|\band\b|\bor\b)\s*)?"
    r"(?:(?:"
    r"(?:上限|上界|下限|下界|起点|终点|起始(?:点|值|帧)?|结束(?:点|值|帧)?|确认帧|关键帧|终止(?:点|值|帧)?|首端|末端|最大(?:值)?|最小(?:值)?|最高(?:值)?|最低(?:值)?|最晚|最早|后者|(?:最后|最终|最末|其余|另外|第二|第三|第四|末)(?:一)?(?:个|项|处|帧|点)?)\s*(?:为|是|在|于|[:=#：])?"
    r"|(?:the\s+)?(?:last|final|first|second|third|fourth|start|end|initial|ending)(?:\s+one|\s+(?:key)?frame)?\s*(?:is|was|[:=#])?"
    r"|(?:(?:延伸|持续|延续|截止|截至)?(?:到|至)了?|(?:直到|直至|截止|截至|止于)了?|从|自|终于|始于|开始于|结束于|终止于|在|于|(?:\b(?:from|to|until|at|through|thru)\b\s*)?(?:\bthe\b)?)"
    r"|(?:(?<![A-Za-z])(?:key)?frames?(?:\s+"
    + _EN_FRAME_NUM_WORD_PAT
    + r")?\s*(?:is\b|are\b|was\b|were\b|[:=#_])?)"
    r"|(?:" + _EN_FRAME_NUM_WORD_PAT + r"\s*[:=#_]?)"
    r"|第"
    r")\s*)?"
    r"(?:"
    + _APPROX_CONTAINER_MOD_PAT
    + r")*(?:(?:为|是|在|于|[:=#：])\s*)?"
    + _SHARED_ENDPOINT_VALUE_PAT,
    re.IGNORECASE,
)
_SLOT_PHASE_LABELED_ENDPOINT_RE = re.compile(
    r"^(?:(?:其中|而|且|并且|并|一直|还有|接着|随后|然后|最后|最终|以及|或者|和|及|与|或|\band\b|\bor\b)\s*)?"
    r"(?P<phase_lbl>[A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff_ -]{0,32}?)\s*"
    r"(?:[:=：]|(?<=帧)(?:大约|大致|约)?(?:为|是))\s*" + _SHARED_ENDPOINT_VALUE_PAT,
    re.IGNORECASE,
)
_ENDPOINT_UNIT_TAIL_CORE_PAT = (
    r"(?:"
    + _EN_ORDINAL_FRAME_TAIL_PAT
    + r"|(?:st|nd|rd|th)?(?:\s*(?:帧|(?:key)?frames?))?)"
    r"(?:\s*(?:左右|前后|附近|上下))?(?:\s*(?:(?:开始|起)(?:之?后|以?后)?|为止))?"
)
_PURE_ENDPOINT_TAIL_RE = re.compile(
    r"^" + _ENDPOINT_UNIT_TAIL_CORE_PAT + r"\s*$",
    re.IGNORECASE,
)


def _is_valid_frame_phase_label(lbl_s: str) -> bool:
    """Require positive semantic evidence for a temporal video frame/phase label, rejecting general attributes (`gripper XYZ`, `pressure`, `夹爪压力`) and spatial reference frames (`base frame`, `world frame`, `robot frame`)."""
    clean = lbl_s.strip()
    if not clean or _NONVIDEO_LABEL_GUARD_RE.search(clean) is not None:
        return False
    if _EXPLICIT_FRAME_HEAD_LABEL_RE.match(clean) is not None:
        return True
    return _CONFIRMED_ACTION_PHASE_LABEL_RE.match(clean) is not None


_BARE_FRAME_ID_ATTR_LBL_RE = re.compile(
    r"^(?:ids?|no\.?|num(?:ber)?s?\.?|idx\.?|indices|index|序号|编号|索引)$",
    re.IGNORECASE,
)


def _starts_with_non_frame_attr_clause(chunk: str) -> bool:
    """Return True when `chunk` opens an explicit non-frame attribute clause (`物体编号为2和3`, `object_id=2 or 200`, `pressure: 200`, `夹爪XYZ：[1,2,3]`), preventing multi-value attribute splitting while allowing bare frame-ID labels (`ID: 191`) inside confirmed frame slots/containers."""
    m = _ATTR_CLAUSE_HEAD_RE.match(chunk.strip())
    if m is None:
        return False
    lbl = (m.group("attr_lbl") or "").strip()
    if _BARE_FRAME_ID_ATTR_LBL_RE.fullmatch(lbl) is not None:
        return False
    return not _is_valid_frame_phase_label(lbl)


_ATTACHED_NONVIDEO_FRAME_ID_TAIL_RE = re.compile(
    r"^\s*(?:(?:[,，]\s*)?(?:whose\s+(?:(?:the|its|their|a|an)\s+)?|"
    + _EN_HAS_OR_WITH_ID_HEAD_PAT
    + r")(?P<inner_f>frames?)\s+(?:num(?:ber(?:ed|s)?|s)?|idx|indices|index|ids?)\b"
    r"|[\(\[（【]\s*(?:(?:whose\s+(?:(?:the|its|their|a|an)\s+)?|"
    + _EN_HAS_OR_WITH_ID_HEAD_PAT
    + r"))?(?P<paren_f>frames?)\s*(?:(?:num(?:ber(?:ed|s)?|s)?|no\.?|idx|indices|index|ids?)\b|[:=#]))",
    re.IGNORECASE,
)


def _mask_attached_nonvideo_frame_id_word(
    chars_buf: list[str], src_s: str, end_pos: int
) -> None:
    """When a non-video physical/coordinate `frame(s)` at `end_pos` carries an attached `with a frame ID of ...` / `whose frame ID is ...` / `(frame ID: ...)` bridge, mask only the inner `frame(s)` word so later real video frame citations remain intact."""
    tm = _ATTACHED_NONVIDEO_FRAME_ID_TAIL_RE.match(src_s[end_pos:])
    if tm is not None:
        grp_name = "inner_f" if tm.group("inner_f") is not None else "paren_f"
        fs = end_pos + tm.start(grp_name)
        fe = end_pos + tm.end(grp_name)
        for idx_k in range(fs, fe):
            chars_buf[idx_k] = " "


def _mask_spatial_or_object_nonvideo_frames(text: str) -> str:
    """Contextually mask physical-structure `frame` (`door frame`, `eyeglass frame`) and spatial reference/coordinate `frame` (`Gripper XYZ in the camera optical frame: [1,2,3]`, `coordinate frame with ID 210`, `position in the robot's frame: [1,2,3]`, `base frame: [1,2,3]`) to equal-length spaces while preserving temporal video `frame(s)` (`Video window frame #187`, `The gripper position changes in video frame 187`, `In wrist camera frame #187`, `Wrist camera frames [160,170,175]`)."""
    chars0 = list(text)
    for m0 in _FRAME_OF_REFERENCE_RE.finditer(text):
        for k in range(m0.start(), m0.end()):
            chars0[k] = " "
        _mask_attached_nonvideo_frame_id_word(chars0, text, m0.end())
    out = "".join(chars0)
    chars1 = list(out)
    for m1 in _EXPLICIT_COORD_FRAMES_SPAN_RE.finditer(out):
        for k in range(m1.start(), m1.end()):
            chars1[k] = " "
        _mask_attached_nonvideo_frame_id_word(chars1, out, m1.end())
    out = "".join(chars1)
    chars = list(out)
    for pm in _AMBIGUOUS_PHYSICAL_OBJ_FRAME_RE.finditer(out):
        after_pm = out[pm.end() :]
        before_pm_sent = _SENT_END_NO_DECIMAL_RE.split(out[: pm.start()])[-1]
        obj_mod_low = (pm.group("obj_mod") or "").lower()
        is_temporal_obj_frame = obj_mod_low == "window" and (
            _EXPLICIT_WINDOW_TEMPORAL_MOD_RE.search(before_pm_sent) is not None
            or _TEMPORAL_FRAME_NUMBER_AHEAD_RE.match(after_pm) is not None
            or (
                _TEMPORAL_BRACKET_AHEAD_RE.match(after_pm) is not None
                and (
                    _COORD_TUPLE_AFTER_FRAME_RE.match(after_pm) is None
                    or (
                        (pm.group("f_word") or "").lower() == "frames"
                        and _SPATIAL_QTY_NOUN_RE.search(before_pm_sent) is None
                    )
                )
            )
        )
        if not is_temporal_obj_frame:
            for k in range(pm.start(), pm.end()):
                chars[k] = " "
            _mask_attached_nonvideo_frame_id_word(chars, out, pm.end())
    out = "".join(chars)
    chars = list(out)
    for fm in _SINGULAR_EN_FRAME_WORD_RE.finditer(out):
        f_start, f_end = fm.start(), fm.end()
        after_f = out[f_end:]
        sent_pre = _SENT_END_NO_DECIMAL_RE.split(out[:f_start])[-1]
        clause_pre = re.split(r"[.;,，、；!?\n]", out[:f_start])[-1]
        if _EXPLICIT_COORD_MOD_BEFORE_FRAME_RE.search(clause_pre) is not None:
            for k in range(f_start, f_end):
                chars[k] = " "
            _mask_attached_nonvideo_frame_id_word(chars, out, f_end)
            continue
        if (
            _EXPLICIT_TEMPORAL_MOD_BEFORE_FRAME_RE.search(sent_pre) is not None
            or _TEMPORAL_FRAME_NUMBER_AHEAD_RE.match(after_f) is not None
        ):
            continue
        has_coord_tuple = _COORD_TUPLE_AFTER_FRAME_RE.match(after_f) is not None
        m_qty_in = _SPATIAL_QTY_BEFORE_IN_FRAME_RE.search(clause_pre)
        prep_mid_s = m_qty_in.group("prep_mid") or "" if m_qty_in is not None else ""
        has_tight_qty_in = bool(
            m_qty_in is not None
            and _NON_TEMPORAL_HOST_MOD_BEFORE_FRAME_RE.search(prep_mid_s) is not None
            and _FINITE_TEMPORAL_EVENT_VERB_IN_SPAN_RE.search(
                (m_qty_in.group("qty_mid") or "") + " " + prep_mid_s
            )
            is None
        )
        qty_matches = list(_SPATIAL_QTY_NOUN_RE.finditer(sent_pre))
        has_sent_qty_appos = bool(
            qty_matches
            and _FINITE_TEMPORAL_EVENT_VERB_IN_SPAN_RE.search(
                sent_pre[qty_matches[-1].end() :]
            )
            is None
        )
        is_spatial = (
            _EXPLICIT_COORD_MOD_BEFORE_FRAME_RE.search(clause_pre) is not None
            or has_tight_qty_in
            or (
                has_coord_tuple
                and (
                    has_sent_qty_appos
                    or _PREP_NON_TEMPORAL_MOD_BEFORE_FRAME_RE.search(clause_pre)
                    is not None
                    or _NON_TEMPORAL_HOST_MOD_BEFORE_FRAME_RE.search(clause_pre)
                    is not None
                )
            )
        )
        if is_spatial:
            for k in range(f_start, f_end):
                chars[k] = " "
            _mask_attached_nonvideo_frame_id_word(chars, out, f_end)
    return "".join(chars)


def _is_pure_slot_endpoint(slot_txt: str) -> bool:
    """Return True when `slot_txt` consists solely of a frame endpoint without trailing narrative prose (`160`, `160帧`, `释放：160`)."""
    s_clean = slot_txt.strip().strip("[]()（）【】［］{}｛｝")
    if not s_clean:
        return False
    m_dir = _SLOT_DIRECT_ENDPOINT_RE.match(s_clean)
    if m_dir is not None and _PURE_ENDPOINT_TAIL_RE.match(s_clean[m_dir.end() :]):
        return True
    m_lbl = _SLOT_PHASE_LABELED_ENDPOINT_RE.match(s_clean)
    return bool(
        m_lbl is not None
        and _is_valid_frame_phase_label(m_lbl.group("phase_lbl") or "")
        and _PURE_ENDPOINT_TAIL_RE.match(s_clean[m_lbl.end() :])
    )


def has_non_frame_raw_coord_array(
    text: str,
    confirmed_frame_containers: Sequence[tuple[int, int]] | None = None,
) -> bool:
    """Return True when `text` contains a 3+ numeric coordinate tuple/array that is NOT an exact confirmed explicit frame container span."""
    span_set = set(
        confirmed_frame_containers
        if confirmed_frame_containers is not None
        else _analyze_frame_citations_with_spans(text)[2]
    )
    for m in _RAW_COORD_ARRAY_RE.finditer(text):
        span_txt = m.group(0)
        is_confirmed_frame_span = (
            _NONNEG_INT_TUPLE_RE.fullmatch(span_txt) is not None
            and (m.start(), m.end()) in span_set
        )
        if not is_confirmed_frame_span:
            return True
    return False


_SHARED_UNIT_RANGE_TAIL_RE = re.compile(
    r"^" + _SHARED_UNIT_NUMERIC_RANGE_TAIL_PAT, re.IGNORECASE
)


def _extract_slot_endpoint_ints_with_end(
    slot_txt: str, *, is_followup_slot: bool = False
) -> tuple[list[int], int]:
    """Strictly extract frame endpoint integer and its exact consumed character length inside `slot_txt` (excluding any trailing non-frame narrative prose and shared-unit physical measurement ranges in continuation slots)."""
    lead_trim = len(slot_txt) - len(slot_txt.lstrip(" \t[]()（）【】［］{}｛｝"))
    s_clean = slot_txt.strip().strip("[]()（）【】［］{}｛｝")
    if not s_clean or _starts_with_non_frame_attr_clause(s_clean):
        return [], 0
    for m_ep, req_lbl in (
        (_SLOT_DIRECT_ENDPOINT_RE.match(s_clean), False),
        (_SLOT_PHASE_LABELED_ENDPOINT_RE.match(s_clean), True),
    ):
        if m_ep is None:
            continue
        if req_lbl and not _is_valid_frame_phase_label(m_ep.group("phase_lbl") or ""):
            continue
        raw_v = m_ep.group("ep_fcode") or m_ep.group("ep_int")
        if raw_v is None:
            continue
        tail_after = s_clean[m_ep.end() :]
        if (
            is_followup_slot
            and m_ep.group("ep_fcode") is None
            and not req_lbl
            and _INLINE_NOTE_HAS_EXPLICIT_FRAME_RE.search(
                s_clean[: m_ep.start("ep_int")]
            )
            is None
            and _SHARED_UNIT_RANGE_TAIL_RE.match(tail_after) is not None
        ):
            return [], 0
        m_tail = re.match(
            r"^" + _ENDPOINT_UNIT_TAIL_CORE_PAT,
            tail_after,
            re.IGNORECASE,
        )
        tail_len = m_tail.end() if m_tail is not None else 0
        consumed_len = (
            len(slot_txt)
            if _PURE_ENDPOINT_TAIL_RE.match(tail_after) is not None
            else min(len(slot_txt), lead_trim + m_ep.end() + tail_len)
        )
        return [int(raw_v)], consumed_len
    return [], 0


def _extract_slot_endpoint_ints(slot_txt: str) -> list[int]:
    """Strictly extract frame endpoint integer from a single declared range/list slot (`160`, `171帧`, `第171帧`, `F0171`, `frame No. 171`, `释放：第171帧`, `目标帧为175`), rejecting non-frame attributes (`物体编号为200`, `object_id=200`, `pressure: 200`)."""
    return _extract_slot_endpoint_ints_with_end(slot_txt)[0]


def _split_top_level_clauses(tail_txt: str) -> list[tuple[str, int]]:
    """Split `tail_txt` on `[，,;；]` only at bracket depth 0, returning `(raw_slice, rel_start_offset)` pairs."""
    out_slices: list[tuple[str, int]] = []
    depth_stack: list[str] = []
    seg_start = 0
    for idx_c, ch in enumerate(tail_txt):
        if depth_stack and ch == depth_stack[-1]:
            depth_stack.pop()
        elif ch in _BRACKET_OPEN_TO_CLOSE:
            depth_stack.append(_BRACKET_OPEN_TO_CLOSE[ch])
        elif not depth_stack and ch in "，,;；":
            out_slices.append((tail_txt[seg_start:idx_c], seg_start))
            seg_start = idx_c + 1
    out_slices.append((tail_txt[seg_start:], seg_start))
    return out_slices


def _split_top_level_tight_slots(
    work_chunk: str,
) -> list[tuple[str, int, str]]:
    """Split `work_chunk` by `_TIGHT_MULTI_FRAME_SLOT_SPLIT_RE` ONLY at bracket depth 0, preserving EVERY slot (including empty slots `""`) and its preceding tight operator in original left-to-right sequence."""
    depth_at: list[int] = [0] * (len(work_chunk) + 1)
    d_stack: list[str] = []
    for idx_c, ch in enumerate(work_chunk):
        depth_at[idx_c] = len(d_stack)
        if d_stack and ch == d_stack[-1]:
            d_stack.pop()
        elif ch in _BRACKET_OPEN_TO_CLOSE:
            d_stack.append(_BRACKET_OPEN_TO_CLOSE[ch])
    depth_at[len(work_chunk)] = len(d_stack)

    top_matches = [
        m
        for m in _TIGHT_MULTI_FRAME_SLOT_SPLIT_RE.finditer(work_chunk)
        if depth_at[m.start()] == 0 and depth_at[m.end()] == 0
    ]
    if not top_matches:
        s_clean = work_chunk.strip()
        if not s_clean:
            return []
        lead_ws = len(work_chunk) - len(work_chunk.lstrip())
        return [(s_clean, lead_ws, "")]

    ordered_entries: list[tuple[str, int, str]] = []
    cur_pos = 0
    prev_op = ""
    for tm in top_matches:
        p_raw = work_chunk[cur_pos : tm.start()]
        p_clean = p_raw.strip()
        p_lead = len(p_raw) - len(p_raw.lstrip()) if p_clean else 0
        ordered_entries.append((p_clean, cur_pos + p_lead, prev_op))
        prev_op = tm.group(0).strip()
        cur_pos = tm.end()
    last_raw = work_chunk[cur_pos:]
    last_clean = last_raw.strip()
    last_lead = len(last_raw) - len(last_raw.lstrip()) if last_clean else 0
    ordered_entries.append((last_clean, cur_pos + last_lead, prev_op))
    return ordered_entries


def _extract_trailing_phase_container_label(sent_pre: str) -> str | None:
    """Reuse depth-0 clause & tight-slot splitting to extract and semantically validate a trailing phase label before `[` across commas, dunhao, closing brackets, approximate modifiers, and arbitrary multi-endpoint conjunctions."""
    top_clauses = _split_top_level_clauses(sent_pre)
    local_clause = top_clauses[-1][0].strip() if top_clauses else ""
    if not local_clause:
        return None
    m_ph_direct = _PHASE_CONTAINER_PREFIX_RE.match(local_clause)
    if m_ph_direct is not None:
        lbl_direct = m_ph_direct.group("ph_lbl") or ""
        if _is_valid_frame_phase_label(lbl_direct):
            return lbl_direct
    cand_clause = local_clause
    m_decl = _EXPLICIT_MULTI_FRAME_DECL_RE.match(cand_clause)
    if m_decl is not None:
        rem = cand_clause[m_decl.end() :]
        m_ld = _DECL_TAIL_LEAD_STRIP_RE.match(rem)
        cand_clause = rem[m_ld.end() if m_ld is not None else 0 :].strip()
    m_lc = _LEADING_CLAUSE_CONJ_RE.match(cand_clause)
    if m_lc is not None and cand_clause[m_lc.end() :].strip():
        cand_clause = cand_clause[m_lc.end() :].strip()
    m_ph_cand = _PHASE_CONTAINER_PREFIX_RE.match(cand_clause)
    if m_ph_cand is not None:
        lbl_cand = m_ph_cand.group("ph_lbl") or ""
        if _is_valid_frame_phase_label(lbl_cand):
            return lbl_cand
    ordered_subs = [
        sl for sl, _off, _op in _split_top_level_tight_slots(cand_clause) if sl
    ]
    if ordered_subs:
        last_sub = ordered_subs[-1].strip()
        m_ph_sub = _PHASE_CONTAINER_PREFIX_RE.match(last_sub)
        if m_ph_sub is not None:
            lbl_sub = m_ph_sub.group("ph_lbl") or ""
            if _is_valid_frame_phase_label(lbl_sub):
                return lbl_sub
    return None


def _is_pure_outer_frame_container_slot(slot_txt: str) -> bool:
    s = slot_txt.strip()
    if not s:
        return False
    m_bare = _BARE_APPROX_BRACKET_SLOT_RE.match(s)
    if m_bare is not None:
        b_open = m_bare.start("b_open")
        close_ch = _BRACKET_OPEN_TO_CLOSE[s[b_open]]
        end_i = s.rfind(close_ch)
        return end_i != -1 and _PURE_ENDPOINT_TAIL_RE.match(s[end_i + 1 :]) is not None
    m_pb = _PHASE_BRACKET_CONTAINER_SLOT_RE.match(s)
    if m_pb is not None and _is_valid_frame_phase_label(m_pb.group("p_lbl") or ""):
        b_open = m_pb.start("p_bopen")
        close_ch = _BRACKET_OPEN_TO_CLOSE[s[b_open]]
        end_i = s.rfind(close_ch)
        return end_i != -1 and _PURE_ENDPOINT_TAIL_RE.match(s[end_i + 1 :]) is not None
    return False


def _is_frame_attached_inline_note(masked_prefix: str) -> bool:
    """Return True only when the inline bracket immediately following `masked_prefix` attaches to an active frame endpoint or frame container (`帧号为[160,170]（或187）`, `whose numbers are 191 and [210]`, `with IDs [191] and [210]`) rather than a non-frame attribute (`物体编号为2（或200）`)."""
    sent_before = _SENT_END_NO_DECIMAL_RE.split(masked_prefix)[-1]
    if _POST_FRAME_NOTE_ANCHOR_RE.search(sent_before) is None:
        return False
    decl_ms = list(_EXPLICIT_MULTI_FRAME_DECL_RE.finditer(sent_before))
    cues = list(_FRAME_CONTEXT_CUE_RE.finditer(sent_before))
    if not decl_ms and not cues:
        return False
    if decl_ms and (not cues or decl_ms[-1].end() >= cues[-1].start()):
        last_d = decl_ms[-1]
        d_txt = last_d.group(0)
        raw_off = (
            last_d.end() - 1
            if (d_txt and d_txt[-1] in _BRACKET_OPEN_TO_CLOSE)
            else last_d.end()
        )
        raw_after = sent_before[raw_off:]
        m_ld = _DECL_TAIL_LEAD_STRIP_RE.match(raw_after)
        cleaned_after = raw_after[m_ld.end() if m_ld is not None else 0 :]
        if not cleaned_after.strip():
            return True
    else:
        after_cue = sent_before[cues[-1].end() :]
        if not after_cue.strip():
            return True
        cleaned_after = re.sub(
            r"^\s*(?:分\s*别|依\s*次|包\s*括|包\s*含|列\s*表|序\s*列|集\s*合|范\s*围|区\s*间|为|是|在|于|[:=#：])+\s*",
            "",
            after_cue,
        )
    in_frame_slot = True
    for c_idx, (raw_cl, _off) in enumerate(_split_top_level_clauses(cleaned_after)):
        cl = raw_cl.strip()
        if not cl:
            continue
        if c_idx > 0:
            m_lc = _LEADING_CLAUSE_CONJ_RE.match(cl)
            if m_lc is not None:
                cl = cl[m_lc.end() :].strip()
                if not cl:
                    continue
        for sl_i, (sl, _sl_off, _prev_op) in enumerate(
            _split_top_level_tight_slots(cl)
        ):
            if not sl:
                continue
            if _starts_with_non_frame_attr_clause(sl):
                in_frame_slot = False
            elif _is_explicit_phase_frame_chunk(sl):
                in_frame_slot = _is_pure_slot_endpoint(
                    sl
                ) or _is_pure_outer_frame_container_slot(sl)
            elif (in_frame_slot or (c_idx == 0 and sl_i == 0)) and (
                _is_pure_slot_endpoint(sl) or _is_pure_outer_frame_container_slot(sl)
            ):
                in_frame_slot = True
            else:
                in_frame_slot = False
    return in_frame_slot


def _looks_like_frame_container_body(inner_body: str) -> bool:
    """Return True when a parenthesized `(...)` / `（...）` body in continuation position is a frame container (`(172,175)`, `(187)`, `(约172,待核实)`, `()`) rather than a candidate note (`(or 175)`, `（或187）`) or prose parenthetical (`(confirmed by wrist cam)`)."""
    s = inner_body.strip()
    if not s:
        return True
    if _LEADING_CANDIDATE_PREFIX_RE.match(s) is not None:
        return False
    raw_slots = [sl.strip() for sl in _BRACKET_CONTAINER_SLOT_SPLIT_RE.split(s)]
    non_empty = [sl for sl in raw_slots if sl]
    if not non_empty:
        return True
    return all(
        bool(_extract_slot_endpoint_ints(sl))
        or _UNRESOLVED_ENDPOINT_WORD_RE.search(sl) is not None
        for sl in non_empty
    )


def _prefix_awaits_continuation_frame_container(sent_pre: str) -> bool:
    """Return True when `sent_pre` ends with a continuation/range separator (+ optional approximate modifier) immediately following an active frame endpoint or frame container (`释放：171、[173,187]`, `release: 171 and [172,187]`, `Frames [160,170] thru [171,175]`, `接触从第191帧开始，一直持续到[210]为止`)."""
    m_sep = _TRAILING_CONT_SEP_BEFORE_CONTAINER_RE.search(sent_pre)
    if m_sep is None:
        return False
    before_sep = sent_pre[: m_sep.start()].rstrip()
    sep_tok = re.sub(r"^[，,、;；]\s*", "", (m_sep.group("sep_tail") or "").strip())
    if _STRICT_RANGE_SLOT_OP_RE.fullmatch(sep_tok) is not None:
        before_sep = re.sub(
            r"(?:\s*(?:左右|前后|附近|上下))?(?:\s*(?:(?:开始|起|发生|出现)(?:之?后|以?后)?|(?:之?后|以?后)))?(?:\s*[，,]\s*(?:and\b|or\b)?)?\s*$",
            "",
            before_sep,
            flags=re.IGNORECASE,
        ).rstrip()
    return bool(before_sep) and _is_frame_attached_inline_note(before_sep)


def _mask_inline_nonframe_notes_with_inner(
    text: str,
) -> tuple[
    str,
    list[tuple[str, bool, int]],
    set[int],
    list[tuple[int, int, int]],
    dict[int, int],
]:
    r"""Contextually mask spatial reference frames (`Gripper XYZ in the camera optical frame: [1,2,3]`) while preserving temporal video frames (`In wrist camera frame #187`, `Wrist camera frames [160,170,175]`), then build the full bracket pairing tree."""
    clean_text = _mask_spatial_or_object_nonvideo_frames(text)
    pairs: list[tuple[int, int, int | None]] = []
    stack: list[tuple[str, int, int]] = []  # (expected_close, open_pos, pair_idx)
    for idx_ch, ch in enumerate(clean_text):
        if stack and ch == stack[-1][0]:
            _exp, o_pos, p_idx = stack.pop()
            parent_idx = stack[-1][2] if stack else None
            pairs[p_idx] = (o_pos, idx_ch + 1, parent_idx)
        elif ch in _BRACKET_OPEN_TO_CLOSE:
            p_idx = len(pairs)
            pairs.append((idx_ch, idx_ch + 1, None))
            stack.append((_BRACKET_OPEN_TO_CLOSE[ch], idx_ch, p_idx))
    valid_pairs = [
        (p_i, o_p, c_p, par_i)
        for p_i, (o_p, c_p, par_i) in enumerate(pairs)
        if c_p >= (o_p + 2)
        and clean_text[c_p - 1] == _BRACKET_OPEN_TO_CLOSE.get(clean_text[o_p], "")
    ]
    is_outer_map: dict[int, bool] = {}
    postfixed_zhen_indices: set[int] = set()
    postfixed_containers: list[tuple[int, int, int]] = []
    for p_i, o_p, c_p, par_i in valid_pairs:
        if par_i is not None:
            continue
        m_post = re.match(r"^(\s*帧)(?!\s*(?:率|数|/|／|每秒))", clean_text[c_p:])
        if m_post is not None:
            is_outer_map[p_i] = True
            zhen_end = c_p + len(m_post.group(1))
            postfixed_zhen_indices.add(zhen_end - 1)
            postfixed_containers.append((o_p, c_p, zhen_end))

    chars = list(clean_text)
    inner_notes: list[tuple[str, bool, int]] = []
    masked_until = 0
    for p_i, o_p, c_p, par_i in valid_pairs:
        if o_p < masked_until:
            continue
        cur_prefix = "".join(chars[:o_p])
        is_outer = is_outer_map.get(p_i, False)
        if not is_outer and par_i is None:
            m_pref = _OUTER_FRAME_LIST_CONTAINER_PREFIX_RE.search(
                cur_prefix + clean_text[o_p]
            )
            if m_pref is not None:
                has_reused_post_zhen = any(
                    (m_pref.start() + rel_z) in postfixed_zhen_indices
                    for rel_z, cz in enumerate(m_pref.group(0))
                    if cz == "帧"
                )
                if not has_reused_post_zhen:
                    is_outer = True
            if not is_outer:
                sent_pre = _SENT_END_NO_DECIMAL_RE.split(cur_prefix)[-1]
                if _FRAME_CONTEXT_CUE_RE.search(sent_pre) is not None:
                    ph_lbl = _extract_trailing_phase_container_label(sent_pre)
                    if (ph_lbl is not None and _is_valid_frame_phase_label(ph_lbl)) or (
                        (
                            clean_text[o_p] in "[【［{｛"
                            or _looks_like_frame_container_body(
                                clean_text[o_p + 1 : c_p - 1]
                            )
                        )
                        and _prefix_awaits_continuation_frame_container(sent_pre)
                    ):
                        is_outer = True
            if is_outer:
                is_outer_map[p_i] = True
        if not is_outer:
            enclosing_outer = par_i is not None and is_outer_map.get(par_i, False)
            if enclosing_outer and par_i is not None:
                par_open = pairs[par_i][0]
                slot_pre = "".join(chars[par_open + 1 : o_p])
                local_slot = re.split(r"[，,、;；]", slot_pre)[-1]
                is_frame_ctx = _POST_FRAME_NOTE_ANCHOR_RE.search(
                    local_slot
                ) is not None and not _starts_with_non_frame_attr_clause(local_slot)
            else:
                is_frame_ctx = _is_frame_attached_inline_note(cur_prefix)
            inner_notes.append((clean_text[o_p + 1 : c_p - 1], is_frame_ctx, o_p + 1))
            for k in range(o_p, c_p):
                chars[k] = " "
            masked_until = c_p
    outer_pair_close_by_open: dict[int, int] = {
        o_p: c_p
        for p_i, o_p, c_p, _par_i in valid_pairs
        if is_outer_map.get(p_i, False)
    }
    masked_s = "".join(chars)
    masked_s = _OUTER_NONFRAME_ORDINAL_OR_CLOCK_RE.sub(
        lambda m: " " * len(m.group(0)), masked_s
    )
    return (
        masked_s,
        inner_notes,
        postfixed_zhen_indices,
        postfixed_containers,
        outer_pair_close_by_open,
    )


def _parse_bracket_container_body(
    container_body: str, *, requires_multi: bool
) -> tuple[list[int], bool]:
    """Parse all slots inside a confirmed explicit frame bracket container (`[160,170,175]`, `[160,170,待核实]`, `第[160,187,170]帧`, `第[]帧`)."""
    b_ints: list[int] = []
    b_inc = False
    has_b_sep = _BRACKET_CONTAINER_SLOT_SPLIT_RE.search(container_body) is not None
    raw_slots = [
        s.strip() for s in _BRACKET_CONTAINER_SLOT_SPLIT_RE.split(container_body)
    ]
    if not has_b_sep:
        raw_slots = [s for s in raw_slots if s]
    if not raw_slots:
        return [], True
    resolved_b = 0
    for sl in raw_slots:
        if not sl or _UNRESOLVED_ENDPOINT_WORD_RE.search(sl) is not None:
            b_inc = True
            continue
        slot_ints = _extract_slot_endpoint_ints(sl)
        if not slot_ints:
            b_inc = True
        else:
            resolved_b += 1
            for sv in slot_ints:
                if sv not in b_ints:
                    b_ints.append(sv)
    if (has_b_sep or requires_multi) and resolved_b < 2:
        b_inc = True
    return b_ints, b_inc


def _sub_slot_is_phase_container(sl: str) -> bool:
    m_pb = _PHASE_BRACKET_CONTAINER_SLOT_RE.match(sl.strip())
    return bool(
        m_pb is not None and _is_valid_frame_phase_label(m_pb.group("p_lbl") or "")
    )


def _sub_slot_is_empty_phase_label(sl: str) -> bool:
    m_ep = _EMPTY_PHASE_LABEL_SLOT_RE.match(sl.strip())
    return bool(
        m_ep is not None and _is_valid_frame_phase_label(m_ep.group("e_lbl") or "")
    )


def _is_explicit_phase_frame_chunk(chunk_txt: str) -> bool:
    """Return True when `chunk_txt` carries an explicit valid frame/phase label (`释放：187`, `确认：待核实`, `释放：[175,187]`, `release:`)."""
    s = chunk_txt.strip()
    if not s:
        return False
    m_lc = _LEADING_CLAUSE_CONJ_RE.match(s)
    if m_lc is not None and s[m_lc.end() :].strip():
        s = s[m_lc.end() :].strip()
    if _starts_with_non_frame_attr_clause(s):
        return False
    if _sub_slot_is_phase_container(s) or _sub_slot_is_empty_phase_label(s):
        return True
    m_pl = _SLOT_PHASE_LABELED_ENDPOINT_RE.match(s)
    if m_pl is not None and _is_valid_frame_phase_label(m_pl.group("phase_lbl") or ""):
        return True
    m_un = _UNRESOLVED_COMMA_SLOT_RE.match(s)
    if (
        m_un is not None
        and (m_un.group("u_lbl") or "").strip()
        and _is_valid_frame_phase_label(m_un.group("u_lbl") or "")
    ):
        return True
    first_head = re.split(r"[:=：\s]", s, maxsplit=1)[0]
    return _EXPLICIT_FRAME_HEAD_LABEL_RE.match(first_head) is not None


_TEMPORAL_AFTER_TO_CORE_PAT = (
    r"(?:#?\s*(?!\d+(?:\.\d+)?"
    + _SHARED_UNIT_NUMERIC_RANGE_TAIL_PAT
    + r")"
    + _FRAME_INT_TOKEN
    + r"|[\[\(（【［{｛\ufffd?？]|[≈~～〜]\s*$"
    r"|(?:" + _EN_FRAME_NUM_LOOKAHEAD_PAT + r")"
    r"|(?:the\s+)?\d+"
    + _EN_ORDINAL_FRAME_TAIL_PAT
    + r"|第\s*(?:[#\d\[\(（【［{｛\ufffd?？~≈～〜]|"
    + _ZH_APPROX_TOKEN_RE
    + r"|"
    + _UNRESOLVED_ENDPOINT_WORD_RE.pattern
    + r")"
    r"|(?:起始|结束|确认|关键|触发|接触|释放|目标|采样|候选|边界)?\s*帧"
    r"|(?<![A-Za-z])(?:key)?frames?\b|(?<![A-Za-z0-9_])[fF]0*\d{2,6}\b"
    r"|(?:the\s+)?" + _UNRESOLVED_ENDPOINT_WORD_RE.pattern + r"\s+(?:key)?frames?\b"
    r"|"
    + _UNRESOLVED_ENDPOINT_WORD_RE.pattern
    + r"(?:\b|$|(?=(?:为止|[\s帧，,。；;）\]】}]))))"
)
_TEMPORAL_AFTER_TO_HEAD_RE = re.compile(
    r"^(?:[≈~～〜]\s*|"
    + _ZH_APPROX_TOKEN_RE
    + r"\s*|"
    + _EN_APPROX_FRAME_MOD_RE
    + r")*"
    + _TEMPORAL_AFTER_TO_CORE_PAT,
    re.IGNORECASE,
)
_TEMPORAL_STRICT_RANGE_UNRES_START_RE = re.compile(
    r"^\s*(?:(?:并|且|并且|一直|随后|然后|最终|最后)\s*)?"
    r"(?:"
    + _SHARED_ZH_RANGE_PAT
    + r"|始于|开始于|结束于|终止于"
    + r"|"
    + _SHARED_WORD_RANGE_PAT
    + r")\s*"
    + _SHARED_UNRESOLVED_ENDPOINT_PAT,
    re.IGNORECASE,
)
_TEMPORAL_LOC_PREP_UNRES_SLOT_RE = re.compile(
    r"^\s*(?:(?:并|且|并且|随后|然后|最终|最后)\s*)?"
    r"(?:(?P<zh_ord>第)|(?:在|于|从|自|\b(?:in|at|from|by)\b))\s*"
    r"(?:(?:the|a|an)\s+)?"
    + _SHARED_UNRESOLVED_ENDPOINT_PAT
    + r"(?:\s*(?P<t_noun>帧|时刻|时间点|时间|(?<![A-Za-z])(?:key)?frames?\b|\b(?:time|timestamp|instant|moment)\b)|(?P<eos>\s*$))",
    re.IGNORECASE,
)


def _is_temporal_unresolved_slot(
    sl: str, *, has_explicit_phase_unres: bool, has_bare_unres: bool
) -> bool:
    """Return True when `sl` represents an unresolved frame/phase endpoint (`释放：待核实`, `No. TBD`, `直至待核实`, `结束帧待定`, `在未知帧滑落`, `in an unknown frame`) rather than ordinary narrative uncertainty (`在未确认抓稳的情况下夹爪松开`, `in an unknown orientation`, `物体因未知原因滑落`)."""
    if has_explicit_phase_unres or has_bare_unres or "\ufffd" in sl:
        return True
    if _UNRESOLVED_ENDPOINT_WORD_RE.search(sl) is None:
        return False
    return (
        _ZH_COMMA_FRAME_BOUND_CONT_RE.match(sl) is not None
        or _EXPLICIT_FRAME_PHASE_LABEL_RE.search(sl) is not None
        or _TEMPORAL_STRICT_RANGE_UNRES_START_RE.match(sl) is not None
        or _TEMPORAL_LOC_PREP_UNRES_SLOT_RE.match(sl) is not None
    )


_ZH_BOUNDARY_GUARDED_RANGE_OP_RE = re.compile(
    r"^" + _SHARED_ZH_RANGE_PAT + r"$",
    re.IGNORECASE,
)
_WORD_RANGE_OP_FULL_RE = re.compile(
    r"^" + _SHARED_WORD_RANGE_PAT + r"$",
    re.IGNORECASE,
)


def _op_requires_rhs_temporal_guard(op_tok: str) -> bool:
    clean = op_tok.strip()
    if _WORD_RANGE_OP_FULL_RE.fullmatch(clean) is not None:
        return True
    return _ZH_BOUNDARY_GUARDED_RANGE_OP_RE.fullmatch(clean) is not None


def _is_effective_strict_range_op(op_tok: str, rhs_txt: str) -> bool:
    """Return True when `op_tok` acts as a temporal range operator before `rhs_txt`, uniformly treating English `to`/`until` and Chinese `至`/`直至`/`到`/`直到` before non-temporal clauses (`to note the gripper position`, `until no motion is visible`, `直到物体静止`) as a narrative boundary."""
    clean_op = op_tok.strip()
    if not clean_op or _STRICT_RANGE_SLOT_OP_RE.match(clean_op) is None:
        return False
    if not _op_requires_rhs_temporal_guard(clean_op):
        return True
    rhs_clean = rhs_txt.strip()
    if not rhs_clean:
        return True
    return _TEMPORAL_AFTER_TO_HEAD_RE.match(rhs_clean) is not None


def _add_consumed_range(
    ranges: list[tuple[int, int]] | None, start: int, end: int
) -> None:
    """Record an actually consumed `[start, end)` span, merging only overlapping or adjacent spans while preserving unconsumed intermediate gaps."""
    if ranges is None or end <= start:
        return
    merged: list[tuple[int, int]] = []
    ns, ne = start, end
    inserted = False
    for rs, re_ in sorted(ranges):
        if re_ < ns:
            merged.append((rs, re_))
        elif ne < rs:
            if not inserted:
                merged.append((ns, ne))
                inserted = True
            merged.append((rs, re_))
        else:
            ns = min(ns, rs)
            ne = max(ne, re_)
    if not inserted:
        merged.append((ns, ne))
    ranges[:] = merged


def _slot_opens_confirmed_outer_container(
    sl: str,
    sl_abs_off: int,
    outer_pair_close_by_open: dict[int, int] | None,
) -> bool:
    if not outer_pair_close_by_open:
        return False
    m_bare_b = _BARE_APPROX_BRACKET_SLOT_RE.match(sl)
    if m_bare_b is None:
        return False
    return (sl_abs_off + m_bare_b.start("b_open")) in outer_pair_close_by_open


def _consume_declared_frame_clauses(
    tail_txt: str,
    *,
    requires_multi: bool,
    allow_bare_single_trailing_hedging: bool = False,
    prior_resolved_slots: int = 0,
    base_abs_offset: int = 0,
    confirmed_containers: list[tuple[int, int]] | None = None,
    outer_pair_close_by_open: dict[int, int] | None = None,
    initial_bare_list_closed: bool = False,
    leading_range_op: bool = False,
    consumed_ranges: list[tuple[int, int]] | None = None,
    leading_consumed_start: int | None = None,
) -> tuple[list[int], bool]:
    """Unified flat depth-0 slot consumer: all state transitions (`bare_list_closed` close on attributes/narrative and reopen on explicit phase labels) execute per depth-0 sub-slot so `,`, `、`, and tight conjunctions (`and`, `以及`) behave identically, recording exact disjoint consumed intervals."""
    out_ints: list[int] = []
    inc = False
    clauses = _split_top_level_clauses(tail_txt)
    resolved_slots = prior_resolved_slots
    saw_multi_slot = requires_multi or leading_range_op
    bare_list_closed = initial_bare_list_closed
    pending_range_op = leading_range_op

    def _mark_consumed(start_pos: int, end_pos: int) -> None:
        _add_consumed_range(consumed_ranges, start_pos, end_pos)

    for c_idx, (raw_slice, slice_rel_off) in enumerate(clauses):
        lead_ws = len(raw_slice) - len(raw_slice.lstrip())
        chunk = raw_slice.strip()
        chunk_abs_off = base_abs_offset + slice_rel_off + lead_ws
        is_followup_clause = c_idx > 0 or prior_resolved_slots > 0
        if not chunk:
            if (
                is_followup_clause
                and not bare_list_closed
                and resolved_slots >= 1
                and len(clauses) > 1
            ) or pending_range_op:
                inc = True
                saw_multi_slot = True
            elif requires_multi and len(clauses) == 1:
                inc = True
            pending_range_op = False
            continue

        work_chunk = chunk
        work_abs_off = chunk_abs_off
        if is_followup_clause and not bare_list_closed:
            m_lconj = _LEADING_CLAUSE_CONJ_RE.match(work_chunk)
            if m_lconj is not None:
                after_conj = work_chunk[m_lconj.end() :].strip()
                if not after_conj:
                    inc = True
                    saw_multi_slot = True
                    pending_range_op = False
                    continue
                conj_shift = len(work_chunk) - len(work_chunk[m_lconj.end() :].lstrip())
                work_chunk = after_conj
                work_abs_off += conj_shift

        ordered_slots = _split_top_level_tight_slots(work_chunk)
        has_chunk_tight = len(ordered_slots) > 1
        if not ordered_slots:
            if not bare_list_closed or pending_range_op:
                inc = True
                saw_multi_slot = True
            pending_range_op = False
            continue

        for sl_i, (sl, sl_rel_off, tight_prev_op) in enumerate(ordered_slots):
            is_followup_slot = is_followup_clause or sl_i > 0
            prev_slot_txt = ordered_slots[sl_i - 1][0] if sl_i > 0 else ""
            if sl_i == 0 and not sl and len(ordered_slots) > 1 and ordered_slots[1][2]:
                continue
            prev_was_pure = (
                (resolved_slots >= 1)
                if (sl_i == 1 and not prev_slot_txt)
                else (
                    (
                        _is_pure_slot_endpoint(prev_slot_txt)
                        or _is_pure_outer_frame_container_slot(prev_slot_txt)
                    )
                    if sl_i > 0
                    else (pending_range_op and resolved_slots >= 1)
                )
            )
            prev_op_is_range = (
                _is_effective_strict_range_op(tight_prev_op, sl)
                if sl_i > 0
                else pending_range_op
            )
            pending_range_op = False
            slot_abs_start = (
                leading_consumed_start
                if (
                    c_idx == 0
                    and sl_i == 0
                    and leading_consumed_start is not None
                    and leading_consumed_start <= (work_abs_off + sl_rel_off)
                )
                else (chunk_abs_off if sl_i == 0 else (work_abs_off + sl_rel_off))
            )
            slot_abs_end = work_abs_off + sl_rel_off + len(sl)

            if not sl:
                if not bare_list_closed or prev_op_is_range:
                    inc = True
                    saw_multi_slot = True
                    _mark_consumed(slot_abs_start, slot_abs_end)
                continue

            if (
                sl_i > 0
                and _op_requires_rhs_temporal_guard(tight_prev_op)
                and not prev_op_is_range
            ):
                if requires_multi and resolved_slots < 2:
                    inc = True
                bare_list_closed = True
                continue

            if not prev_op_is_range and _starts_with_non_frame_attr_clause(sl):
                if requires_multi and resolved_slots < 2:
                    inc = True
                bare_list_closed = True
                continue

            if bare_list_closed:
                if not (
                    prev_op_is_range
                    or _is_explicit_phase_frame_chunk(sl)
                    or _slot_opens_confirmed_outer_container(
                        sl, work_abs_off + sl_rel_off, outer_pair_close_by_open
                    )
                ):
                    continue
                bare_list_closed = False

            if _sub_slot_is_empty_phase_label(sl):
                inc = True
                saw_multi_slot = True
                _mark_consumed(slot_abs_start, slot_abs_end)
                continue

            # Unified bracket container handler: both labeled phase containers (`释放：约[171,175]`) and bare/approx frame containers (`[171,187]`, `约[171,187]`, `approximately [171,175]`, `[]`)
            b_rel_open: int | None = None
            m_ph_b = _PHASE_BRACKET_CONTAINER_SLOT_RE.match(sl)
            if m_ph_b is not None and _is_valid_frame_phase_label(
                m_ph_b.group("p_lbl") or ""
            ):
                b_rel_open = m_ph_b.start("p_bopen")
            else:
                m_bare_b = _BARE_APPROX_BRACKET_SLOT_RE.match(sl)
                if m_bare_b is not None:
                    b_rel_open = m_bare_b.start("b_open")

            if b_rel_open is not None:
                abs_b_open = work_abs_off + sl_rel_off + b_rel_open
                paired_abs_close = (
                    outer_pair_close_by_open.get(abs_b_open)
                    if outer_pair_close_by_open is not None
                    else None
                )
                if paired_abs_close is not None and (
                    paired_abs_close - (work_abs_off + sl_rel_off)
                ) <= len(sl):
                    end_rel_b = paired_abs_close - (work_abs_off + sl_rel_off) - 1
                else:
                    open_ch = sl[b_rel_open]
                    close_ch = _BRACKET_OPEN_TO_CLOSE[open_ch]
                    end_rel_b = sl.rfind(close_ch)
                if end_rel_b == -1 or end_rel_b < (b_rel_open + 1):
                    inc = True
                    pb_body = sl[b_rel_open + 1 :]
                    after_pb = ""
                else:
                    pb_body = sl[b_rel_open + 1 : end_rel_b]
                    after_pb = sl[end_rel_b + 1 :]
                    if confirmed_containers is not None:
                        span_pair = (
                            abs_b_open,
                            work_abs_off + sl_rel_off + end_rel_b + 1,
                        )
                        if span_pair not in confirmed_containers:
                            confirmed_containers.append(span_pair)
                pb_ints, pb_inc = _parse_bracket_container_body(
                    pb_body, requires_multi=False
                )
                for pv in pb_ints:
                    if pv not in out_ints:
                        out_ints.append(pv)
                resolved_slots += len(pb_ints)
                if is_followup_slot or len(pb_ints) >= 2 or pb_inc:
                    saw_multi_slot = True
                if pb_inc:
                    inc = True
                container_cons_end = (
                    slot_abs_end
                    if (not after_pb.strip() or _PURE_ENDPOINT_TAIL_RE.match(after_pb))
                    else (
                        work_abs_off
                        + sl_rel_off
                        + (end_rel_b + 1 if end_rel_b >= 0 else len(sl))
                    )
                )
                _mark_consumed(slot_abs_start, container_cons_end)
                if after_pb.strip() and not _PURE_ENDPOINT_TAIL_RE.match(after_pb):
                    if _UNRESOLVED_ENDPOINT_WORD_RE.fullmatch(after_pb.strip()):
                        inc = True
                        _mark_consumed(slot_abs_start, slot_abs_end)
                    else:
                        bare_list_closed = True
                continue

            m_unres_sl = _UNRESOLVED_COMMA_SLOT_RE.match(sl)
            has_explicit_phase_unres = bool(
                m_unres_sl is not None
                and m_unres_sl.group("u_lbl")
                and _is_valid_frame_phase_label(m_unres_sl.group("u_lbl") or "")
            )
            has_bare_unres = bool(
                m_unres_sl is not None and not (m_unres_sl.group("u_lbl") or "").strip()
            )
            if (
                allow_bare_single_trailing_hedging
                and c_idx > 0
                and sl_i == 0
                and not has_chunk_tight
                and has_bare_unres
                and "\ufffd" not in sl
                and resolved_slots < 2
            ):
                bare_list_closed = True
                continue

            slot_ints, ep_cons_len = _extract_slot_endpoint_ints_with_end(
                sl, is_followup_slot=is_followup_slot
            )
            if slot_ints:
                resolved_slots += 1
                _mark_consumed(
                    slot_abs_start,
                    work_abs_off + sl_rel_off + max(1, ep_cons_len),
                )
                for sv in slot_ints:
                    if sv not in out_ints:
                        out_ints.append(sv)
                if is_followup_slot:
                    saw_multi_slot = True
                if not _is_pure_slot_endpoint(sl):
                    bare_list_closed = True
            else:
                sl_has_unres = _is_temporal_unresolved_slot(
                    sl,
                    has_explicit_phase_unres=has_explicit_phase_unres,
                    has_bare_unres=has_bare_unres,
                )
                if (
                    sl_has_unres
                    or (prev_was_pure and prev_op_is_range)
                    or (requires_multi and resolved_slots < 2)
                ):
                    inc = True
                    saw_multi_slot = True
                    _mark_consumed(slot_abs_start, slot_abs_end)
                else:
                    bare_list_closed = True
    if saw_multi_slot and resolved_slots < 2:
        inc = True
    return out_ints, inc


def _consume_post_container_tail(
    after_txt: str,
    *,
    after_abs_offset: int,
    prior_resolved_slots: int,
    confirmed_containers: list[tuple[int, int]],
    outer_pair_close_by_open: dict[int, int] | None = None,
    consumed_ranges: list[tuple[int, int]] | None = None,
) -> tuple[list[int], bool]:
    """Unified post-container and post-span continuation consumer shared by prefixed (`帧号为[160,170]...`, `Frames [160,170] through 187.`), bracket-postfixed (`第[160,170]帧...`), and plain-postfixed (`第160、170帧，释放：约[171,187]。`) frame citations."""
    lead_ws = len(after_txt) - len(after_txt.lstrip())
    stripped = after_txt.lstrip()
    if not stripped:
        return [], False
    m_sep = _POST_CONTAINER_CONT_SEP_RE.match(stripped)
    if m_sep is None:
        return _consume_declared_frame_clauses(
            stripped,
            requires_multi=False,
            prior_resolved_slots=max(1, prior_resolved_slots),
            base_abs_offset=after_abs_offset + lead_ws,
            confirmed_containers=confirmed_containers,
            outer_pair_close_by_open=outer_pair_close_by_open,
            initial_bare_list_closed=True,
            consumed_ranges=consumed_ranges,
        )
    sep_tok = m_sep.group(0).strip()
    rest_raw = stripped[m_sep.end() :]
    rest_ws = len(rest_raw) - len(rest_raw.lstrip())
    rest_clean = rest_raw.strip()
    if not rest_clean:
        _add_consumed_range(
            consumed_ranges,
            after_abs_offset,
            after_abs_offset + lead_ws + m_sep.end(),
        )
        return [], True
    is_strict_range = _is_effective_strict_range_op(sep_tok, rest_clean)
    start_closed = _op_requires_rhs_temporal_guard(sep_tok) and not is_strict_range
    return _consume_declared_frame_clauses(
        rest_clean,
        requires_multi=False,
        prior_resolved_slots=max(1, prior_resolved_slots),
        base_abs_offset=after_abs_offset + lead_ws + m_sep.end() + rest_ws,
        confirmed_containers=confirmed_containers,
        outer_pair_close_by_open=outer_pair_close_by_open,
        initial_bare_list_closed=start_closed,
        leading_range_op=is_strict_range,
        consumed_ranges=consumed_ranges,
        leading_consumed_start=after_abs_offset if is_strict_range else None,
    )


def _parse_candidate_frame_note(
    note: str,
    *,
    note_abs_offset: int = 0,
    confirmed_containers: list[tuple[int, int]] | None = None,
) -> tuple[list[int], bool]:
    """Parse candidate frame notes (`或170`, `或约[171,187]`, `or approximately [171,173,175]`, `through 187`, `to 175`, `或[]`, `或`) via the unified container & slot consumer, inheriting the outer start endpoint for range continuations."""
    m_pref = _LEADING_CANDIDATE_PREFIX_RE.match(note)
    if m_pref is None:
        if not _is_explicit_phase_frame_chunk(note):
            return [], False
        cand_op = ""
        rest_raw = note
        pref_end = 0
    else:
        cand_op = (m_pref.group("cand_op") or "").strip()
        rest_raw = note[m_pref.end() :]
        pref_end = m_pref.end()
    rest_ws = len(rest_raw) - len(rest_raw.lstrip())
    rest = rest_raw.strip()
    if not rest:
        return [], True
    if _op_requires_rhs_temporal_guard(cand_op) and not _is_effective_strict_range_op(
        cand_op, rest
    ):
        return [], False
    is_range_op = bool(cand_op) and _is_effective_strict_range_op(cand_op, rest)
    rest_abs_off = note_abs_offset + pref_end + rest_ws

    clean_rest = _mask_spatial_or_object_nonvideo_frames(rest)
    r_pairs: list[tuple[int, int, int | None]] = []
    r_stack: list[tuple[str, int, int]] = []
    for idx_ch, ch in enumerate(clean_rest):
        if r_stack and ch == r_stack[-1][0]:
            _exp, o_pos, p_idx = r_stack.pop()
            par_idx = r_stack[-1][2] if r_stack else None
            r_pairs[p_idx] = (o_pos, idx_ch + 1, par_idx)
        elif ch in _BRACKET_OPEN_TO_CLOSE:
            p_idx = len(r_pairs)
            r_pairs.append((idx_ch, idx_ch + 1, None))
            r_stack.append((_BRACKET_OPEN_TO_CLOSE[ch], idx_ch, p_idx))
    r_valid = [
        (p_i, o_p, c_p, par_i)
        for p_i, (o_p, c_p, par_i) in enumerate(r_pairs)
        if c_p >= (o_p + 2)
        and clean_rest[c_p - 1] == _BRACKET_OPEN_TO_CLOSE.get(clean_rest[o_p], "")
    ]
    r_outer_map: dict[int, bool] = {}
    r_chars = list(clean_rest)
    r_inner_notes: list[tuple[str, bool, int]] = []
    r_masked_until = 0
    approx_only_re = re.compile(
        r"^\s*" + _APPROX_CONTAINER_MOD_PAT + r"\s*$", re.IGNORECASE
    )
    for p_i, o_p, c_p, par_i in r_valid:
        if o_p < r_masked_until:
            continue
        r_pre = "".join(r_chars[:o_p])
        is_r_outer = False
        if par_i is None:
            if (
                approx_only_re.match(r_pre) is not None
                or (
                    (
                        clean_rest[o_p] in "[【［{｛"
                        or _looks_like_frame_container_body(
                            clean_rest[o_p + 1 : c_p - 1]
                        )
                    )
                    and _TRAILING_CONT_SEP_BEFORE_CONTAINER_RE.search(r_pre) is not None
                )
                or re.match(r"^\s*帧(?!\s*(?:率|数|/|／|每秒))", clean_rest[c_p:])
                is not None
                or _OUTER_FRAME_LIST_CONTAINER_PREFIX_RE.search(r_pre + clean_rest[o_p])
                is not None
            ):
                is_r_outer = True
            else:
                ph_lbl_r = _extract_trailing_phase_container_label(r_pre)
                if ph_lbl_r is not None and _is_valid_frame_phase_label(ph_lbl_r):
                    is_r_outer = True
        if is_r_outer:
            r_outer_map[p_i] = True
        else:
            enc_outer = par_i is not None and r_outer_map.get(par_i, False)
            if enc_outer and par_i is not None:
                p_open = r_pairs[par_i][0]
                s_pre = "".join(r_chars[p_open + 1 : o_p])
                loc_sl = re.split(r"[，,、;；]", s_pre)[-1]
                sub_ctx = _POST_FRAME_NOTE_ANCHOR_RE.search(
                    loc_sl
                ) is not None and not _starts_with_non_frame_attr_clause(loc_sl)
            else:
                sub_ctx = _POST_FRAME_NOTE_ANCHOR_RE.search(
                    r_pre
                ) is not None and not _starts_with_non_frame_attr_clause(
                    re.split(r"[，,、;；]", r_pre)[-1]
                )
            r_inner_notes.append(
                (clean_rest[o_p + 1 : c_p - 1], sub_ctx, rest_abs_off + o_p + 1)
            )
            for k in range(o_p, c_p):
                r_chars[k] = " "
            r_masked_until = c_p

    r_outer_close_by_open: dict[int, int] = {
        rest_abs_off + o_p: rest_abs_off + c_p
        for p_i, o_p, c_p, _par in r_valid
        if r_outer_map.get(p_i, False)
    }
    masked_rest = "".join(r_chars)
    c_ints, c_inc = _consume_declared_frame_clauses(
        masked_rest,
        requires_multi=False,
        allow_bare_single_trailing_hedging=not is_range_op,
        prior_resolved_slots=1 if is_range_op else 0,
        base_abs_offset=rest_abs_off,
        confirmed_containers=confirmed_containers,
        outer_pair_close_by_open=r_outer_close_by_open,
        leading_range_op=is_range_op,
    )
    for sub_note, sub_is_fctx, sub_off in r_inner_notes:
        if sub_is_fctx:
            sn_ints, sn_inc = _parse_candidate_frame_note(
                sub_note,
                note_abs_offset=sub_off,
                confirmed_containers=confirmed_containers,
            )
            for sv in sn_ints:
                if sv not in c_ints:
                    c_ints.append(sv)
            if sn_inc:
                c_inc = True
        if _INLINE_NOTE_HAS_EXPLICIT_FRAME_RE.search(sub_note) is not None:
            nf, ni, nsp = _analyze_frame_citations_with_spans(sub_note)
            for sv in nf:
                if sv not in c_ints:
                    c_ints.append(sv)
            if ni:
                c_inc = True
            if confirmed_containers is not None:
                for ns, ne in nsp:
                    confirmed_containers.append((sub_off + ns, sub_off + ne))
    return c_ints, c_inc


def _analyze_frame_citations_with_spans(
    text: str,
) -> tuple[list[int], bool, list[tuple[int, int]]]:
    """Unified single-pass frame citation, completeness, and confirmed explicit frame container span analyzer."""
    s_trim = text.strip()
    if (
        "_" in s_trim
        and " " not in s_trim
        and _SNAKE_IDENTIFIER_TOKEN_RE.fullmatch(s_trim) is not None
    ):
        text = s_trim.replace("_", " ")
    unquoted = _QUOTED_FRAME_TOKEN_RE.sub(lambda m: " " + m.group(0)[1:-1] + " ", text)
    pre_q = _PLACEHOLDER_QUESTION_SLOT_RE.sub(
        lambda m: m.group(0)[:-1] + "\ufffd", unquoted
    )
    (
        masked,
        inner_notes,
        postfixed_zhen_indices,
        postfixed_containers,
        outer_pair_close_by_open,
    ) = _mask_inline_nonframe_notes_with_inner(pre_q)
    out: list[int] = []
    incomplete = False
    confirmed_containers: list[tuple[int, int]] = []
    handled_decl_ranges: list[tuple[int, int]] = []
    for o_p, c_p, post_end in postfixed_containers:
        confirmed_containers.append((o_p, c_p))
        pm_ints, pm_inc = _parse_bracket_container_body(
            masked[o_p + 1 : c_p - 1], requires_multi=False
        )
        for pv in pm_ints:
            if pv not in out:
                out.append(pv)
        if pm_inc:
            incomplete = True
        pm_sent_raw = _SENT_END_NO_DECIMAL_RE.split(masked[post_end:], maxsplit=1)[0]
        _add_consumed_range(handled_decl_ranges, o_p, post_end)
        post_ints, post_inc = _consume_post_container_tail(
            pm_sent_raw,
            after_abs_offset=post_end,
            prior_resolved_slots=max(1, len(pm_ints)),
            confirmed_containers=confirmed_containers,
            outer_pair_close_by_open=outer_pair_close_by_open,
            consumed_ranges=handled_decl_ranges,
        )
        for pv in post_ints:
            if pv not in out:
                out.append(pv)
        if post_inc:
            incomplete = True

    post_span_tails: list[tuple[int, int, int]] = []
    for rx in (_FRAME_SPAN_EN_RE, _FRAME_CODE_SPAN_RE):
        for m in rx.finditer(masked):
            span_count = 0
            for g in m.groups():
                if g is not None:
                    for num_m in _FRAME_INT_TOKEN_RE.finditer(g):
                        val = int(num_m.group(0))
                        span_count += 1
                        if val not in out:
                            out.append(val)
            if span_count > 0:
                post_span_tails.append((m.start(), m.end(), span_count))
    for dm in _DIRECT_EXPLICIT_FRAME_RE.finditer(masked):
        val = int(dm.group(1) or dm.group(2))
        if val not in out:
            out.append(val)
        if dm.group(2) is not None:
            post_span_tails.append((dm.start(), dm.end(), 1))
    duration_spans: list[tuple[int, int]] = []
    for m in _FRAME_SPAN_ZH_RE.finditer(masked):
        g1, g2, g3 = m.groups()
        if g2 is not None:
            pre_compact = re.sub(r"\s+", "", masked[: m.start()])
            post_compact = re.sub(r"\s+", "", masked[m.end() :])
            has_multi_endpoint = _ZH_RANGE_OR_LIST_COMPILED_RE.search(g2) is not None
            is_duration = (
                _ZH_DURATION_PREDICATE_PREFIX_RE.search(pre_compact) is not None
            ) or (
                not has_multi_endpoint
                and pre_compact.endswith(_ZH_APPROX_PREFIXES)
                and not (
                    pre_compact.endswith(_ZH_POINT_TIME_PREPOSITIONS)
                    or post_compact.startswith(_ZH_POINT_TIME_POSTFIXES)
                )
            )
            if is_duration:
                duration_spans.append((m.start(), m.end()))
                for ord_m in _ZH_ORDINAL_IN_BARE_RE.finditer(g2):
                    ord_v = int(ord_m.group(1))
                    if ord_v not in out:
                        out.append(ord_v)
                continue
        zh_span_count = 0
        for g in (g1, g2, g3):
            if g is not None:
                for num_m in _FRAME_INT_TOKEN_RE.finditer(g):
                    val = int(num_m.group(0))
                    zh_span_count += 1
                    if val not in out:
                        out.append(val)
        if zh_span_count > 0:
            post_span_tails.append((m.start(), m.end(), zh_span_count))

    # Single-pass explicit frame declaration slot extraction + confirmed container span recording
    for decl_m in _EXPLICIT_MULTI_FRAME_DECL_RE.finditer(masked):
        if any(hs <= decl_m.start() < he for hs, he in handled_decl_ranges) or any(
            (decl_m.start() + rel_z) in postfixed_zhen_indices
            for rel_z, cz in enumerate(decl_m.group(0))
            if cz == "帧"
        ):
            continue
        requires_multi = (decl_m.group("zh_multi") is not None) or (
            decl_m.group("en_multi") is not None
        )
        sent_start = decl_m.start()
        sent_sub = _SENT_END_NO_DECIMAL_RE.split(masked[sent_start:], maxsplit=1)[0]
        matched_decl = decl_m.group(0)
        raw_tail_off = (
            (decl_m.end() - sent_start - 1)
            if (matched_decl and matched_decl[-1] in _BRACKET_OPEN_TO_CLOSE)
            else (decl_m.end() - sent_start)
        )
        raw_tail = sent_sub[raw_tail_off:]
        lead_m = _DECL_TAIL_LEAD_STRIP_RE.match(raw_tail)
        lead_len = lead_m.end() if lead_m is not None else 0
        tail = raw_tail[lead_len:].strip()
        tail_abs_start = (
            sent_start
            + raw_tail_off
            + lead_len
            + (len(raw_tail[lead_len:]) - len(raw_tail[lead_len:].lstrip()))
        )
        _add_consumed_range(
            handled_decl_ranges, sent_start, max(decl_m.end(), tail_abs_start)
        )
        if not tail:
            if requires_multi:
                incomplete = True
            continue
        if tail[0] in _BRACKET_OPEN_TO_CLOSE:
            paired_close_abs = outer_pair_close_by_open.get(tail_abs_start)
            if paired_close_abs is not None and (
                paired_close_abs - tail_abs_start
            ) <= len(tail):
                end_b = paired_close_abs - tail_abs_start - 1
            else:
                close_ch = _BRACKET_OPEN_TO_CLOSE[tail[0]]
                end_b = tail.find(close_ch)
            if end_b == -1:
                incomplete = True
                container_body = tail[1:]
                after_b_raw = ""
                after_b_abs = tail_abs_start + len(tail)
            else:
                container_body = tail[1:end_b]
                after_b_raw = tail[end_b + 1 :]
                after_b_abs = tail_abs_start + end_b + 1
                if (tail_abs_start, after_b_abs) not in confirmed_containers:
                    confirmed_containers.append((tail_abs_start, after_b_abs))
            _add_consumed_range(handled_decl_ranges, sent_start, after_b_abs)
            b_ints, b_inc = _parse_bracket_container_body(
                container_body, requires_multi=requires_multi
            )
            for sv in b_ints:
                if sv not in out:
                    out.append(sv)
            if b_inc:
                incomplete = True
            if after_b_raw:
                cont_ints, cont_inc = _consume_post_container_tail(
                    after_b_raw,
                    after_abs_offset=after_b_abs,
                    prior_resolved_slots=max(1, len(b_ints)),
                    confirmed_containers=confirmed_containers,
                    outer_pair_close_by_open=outer_pair_close_by_open,
                    consumed_ranges=handled_decl_ranges,
                )
                for cv in cont_ints:
                    if cv not in out:
                        out.append(cv)
                if cont_inc:
                    incomplete = True
            continue

        decl_ints, decl_inc = _consume_declared_frame_clauses(
            tail,
            requires_multi=requires_multi,
            allow_bare_single_trailing_hedging=False,
            base_abs_offset=tail_abs_start,
            confirmed_containers=confirmed_containers,
            outer_pair_close_by_open=outer_pair_close_by_open,
            consumed_ranges=handled_decl_ranges,
            leading_consumed_start=sent_start,
        )
        for dv in decl_ints:
            if dv not in out:
                out.append(dv)
        if decl_inc:
            incomplete = True

    # Unified post-span continuation consumption for plain postfixed Chinese (`第160、170帧，释放：约[171,187]。`) and code/keyframe spans outside already-consumed declarations
    for sp_start, sp_end, sp_count in sorted(post_span_tails, key=lambda item: item[0]):
        if any(hs <= sp_start < he for hs, he in handled_decl_ranges):
            continue
        sp_sent_raw = _SENT_END_NO_DECIMAL_RE.split(masked[sp_end:], maxsplit=1)[0]
        top_clause_starts_abs = {
            sp_end + rel_off + (len(raw_sl) - len(raw_sl.lstrip()))
            for cl_i, (raw_sl, rel_off) in enumerate(
                _split_top_level_clauses(sp_sent_raw)
            )
            if cl_i > 0 and raw_sl.strip()
        }
        clause_boundary_decl_starts = [
            hs for hs, _he in handled_decl_ranges if hs in top_clause_starts_abs
        ]
        if clause_boundary_decl_starts:
            cut_rel = min(clause_boundary_decl_starts) - sp_end
            sp_sent_raw = sp_sent_raw[:cut_rel].rstrip(" ，,;；")
        _add_consumed_range(handled_decl_ranges, sp_start, sp_end)
        if sp_sent_raw:
            sp_ints, sp_inc = _consume_post_container_tail(
                sp_sent_raw,
                after_abs_offset=sp_end,
                prior_resolved_slots=max(1, sp_count),
                confirmed_containers=confirmed_containers,
                outer_pair_close_by_open=outer_pair_close_by_open,
                consumed_ranges=handled_decl_ranges,
            )
            for sv in sp_ints:
                if sv not in out:
                    out.append(sv)
            if sp_inc:
                incomplete = True

    # Conservative explicit-frame-label clause scan ONLY for bound forms outside handled declarations, respecting non-frame attribute boundaries
    for lbl_m in _EXPLICIT_ZH_FRAME_CLAUSE_HEAD_RE.finditer(masked):
        if any(hs <= lbl_m.start() < he for hs, he in handled_decl_ranges) or any(
            (lbl_m.start() + rel_z) in postfixed_zhen_indices
            for rel_z, cz in enumerate(lbl_m.group(0))
            if cz == "帧"
        ):
            continue
        sent_full = _SENT_END_NO_DECIMAL_RE.split(masked[lbl_m.start() :], maxsplit=1)[
            0
        ]
        is_multi_decl = _EXPLICIT_MULTI_FRAME_DECL_RE.search(sent_full) is not None
        sent_tail = sent_full[lbl_m.end() - lbl_m.start() :]
        comma_parts = re.split(r"([，,；;])", sent_tail)
        cur_off = lbl_m.end()
        for p_idx in range(0, len(comma_parts), 2):
            seg_txt = comma_parts[p_idx]
            if _starts_with_non_frame_attr_clause(seg_txt):
                break
            if p_idx > 0:
                list_m = _ZH_COMMA_FRAME_LIST_CONT_RE.match(seg_txt)
                bound_m = _ZH_COMMA_FRAME_BOUND_CONT_RE.match(seg_txt)
                bare_multi_item = is_multi_decl and bool(
                    re.match(
                        r"^\s*#?\s*"
                        + _FRAME_INT_TOKEN
                        + r"(?!\s*(?:个|次|倍|只|条|件|块|片|根|瓶|杯|盒|袋|箱|种|类|组|批))",
                        seg_txt,
                    )
                )
                if list_m is None and bound_m is None and not bare_multi_item:
                    break
            sub_off = cur_off
            for sub_m in re.finditer(
                r"[^和及与或]+|(?:以及|或者|和|及|与|或)", seg_txt
            ):
                sub_piece = sub_m.group(0)
                if _starts_with_non_frame_attr_clause(sub_piece):
                    break
                for num_m in _FRAME_INT_TOKEN_RE.finditer(sub_piece):
                    abs_pos = sub_off + sub_m.start() + num_m.start()
                    if any(ds <= abs_pos < de for ds, de in duration_spans):
                        continue
                    val = int(num_m.group(0))
                    if val not in out:
                        out.append(val)
            cur_off += len(seg_txt)
            if (p_idx + 1) < len(comma_parts):
                cur_off += len(comma_parts[p_idx + 1])

    # Independently check BOTH frame-context candidate slots (`或170`, `或者187`, `或[171,187]`, `或[172,173,174]`) AND full nested explicit-frame recursion
    for note, is_frame_ctx, note_off in inner_notes:
        if is_frame_ctx:
            cand_frames, cand_inc = _parse_candidate_frame_note(
                note,
                note_abs_offset=note_off,
                confirmed_containers=confirmed_containers,
            )
            for dv in cand_frames:
                if dv not in out:
                    out.append(dv)
            if cand_inc:
                incomplete = True
        if _INLINE_NOTE_HAS_EXPLICIT_FRAME_RE.search(note) is not None:
            note_frames, note_inc, note_spans = _analyze_frame_citations_with_spans(
                note
            )
            for nv in note_frames:
                if nv not in out:
                    out.append(nv)
            if note_inc:
                incomplete = True
            for ns, ne in note_spans:
                confirmed_containers.append((note_off + ns, note_off + ne))
    return out, incomplete, confirmed_containers


analyze_frame_citations_with_spans = _analyze_frame_citations_with_spans


def analyze_frame_citations(text: str) -> tuple[list[int], bool]:
    """Unified single-pass frame citation & multi-endpoint completeness analyzer shared across current-record checks, prior-memory checks, window_handoff checks, and episode compilation."""
    cited, inc, _spans = _analyze_frame_citations_with_spans(text)
    return cited, inc


def has_incomplete_explicit_frame_list_or_range(text: str) -> bool:
    """Return True when any outer or nested explicit multi-frame declaration has an unresolved endpoint."""
    return analyze_frame_citations(text)[1]


def cited_frames(text: str) -> list[int]:
    """Extract all cited frame numbers across outer prose and nested explicit frame notes."""
    return analyze_frame_citations(text)[0]
