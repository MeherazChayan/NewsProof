"""Tie model quotes to offsets in the original passage and compare quantities in context."""
import re
import unicodedata

EXCERPT_BREAK = "\n[\u2026]\n"
_SAME = {**dict.fromkeys("\u2018\u2019\u201a\u201b\u2032`\u00b4", "'"), **dict.fromkeys("\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb", '"'),
         **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")}
_INVISIBLE = set("\u200b\u200c\u200d\u2060\ufeff\u00ad")


def _folded(text):
    """Return comparison text plus, for each of its characters, the source index."""
    out, index = [], []
    for i, raw in enumerate(text):
        if raw in _INVISIBLE:
            continue
        for c in unicodedata.normalize("NFKD", _SAME.get(raw, raw)).casefold():
            c = _SAME.get(c, c)
            if c.isspace():
                if not out or out[-1] == " ":
                    continue
                c = " "
            out.append(c)
            index.append(i)
    joined = "".join(out)
    # "20 th" is "20th", and a space before punctuation carries no meaning.
    drop = {m.start(1) for m in re.finditer(r"(?<=\d)( )(?=(?:st|nd|rd|th)\b)|( )(?=[,.;:!?%\u0964])", joined)}
    drop |= {m.start() for m in re.finditer(r" (?=[,.;:!?%\u0964])", joined)}
    keep = [i for i in range(len(out)) if i not in drop]
    return "".join(out[i] for i in keep), [index[i] for i in keep]


def plain(text):
    return _folded(text)[0].strip(" .,;:!?'\"\u0964")


def _cuts(text, start, end):
    """True when a match would begin or stop inside a word or a number."""
    before, after = text[:start], text[end:]
    if start < end and (text[start].isalnum() and re.search(r"\w$|\d[.,]$", before)
                        and (before[-1] not in ".," or text[start].isdigit())):
        return True
    return bool(text[end-1].isalnum() and re.match(r"\w", after)
                or text[end-1].isdigit() and re.match(r"[.,]\d", after)
                or after and unicodedata.combining(after[0]))


def locate(passage, quote):
    """Return (start, end) in the untouched passage, or None if the wording differs."""
    needle = plain(quote)
    if not needle:
        return None
    folded, index = _folded(passage)
    at = folded.find(needle)
    while at >= 0:
        stop = at + len(needle)
        if not _cuts(folded, at, stop):
            start, end = index[at], index[stop-1] + 1
            if EXCERPT_BREAK.strip() not in passage[start:end]:
                return start, end
        at = folded.find(needle, at + 1)
    return None


def sentence(passage, start, end):
    """The sentence or sentences containing a span, within one excerpt."""
    left = 0
    for m in re.finditer(r"(?<=[.!?\u0964])[\"'\u201d\u2019]?\s+(?=\S)|\n", passage):
        if m.end() <= start:
            left = m.end()
        elif m.start() >= end:
            return passage[left:m.start()].strip()
    return passage[left:].strip()


# --- quantities --------------------------------------------------------------
_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
_SCALE = dict(hundred=100, thousand=1e3, million=1e6, mn=1e6, billion=1e9, bn=1e9, trillion=1e12, lakh=1e5, crore=1e7)
_SCALE.update({"হাজার": 1e3, "লাখ": 1e5, "লক্ষ": 1e5, "কোটি": 1e7, "মিলিয়ন": 1e6, "বিলিয়ন": 1e9})
_SCALE = {plain(k): v for k, v in _SCALE.items()}
_MONTHS = {}
for _i, _names in enumerate(("january jan জানুয়ারি", "february feb ফেব্রুয়ারি", "march mar মার্চ", "april apr এপ্রিল", "may মে",
                             "june jun জুন", "july jul জুলাই", "august aug আগস্ট", "september sept sep সেপ্টেম্বর",
                             "october oct অক্টোবর", "november nov নভেম্বর", "december dec ডিসেম্বর"), 1):
    _MONTHS.update({plain(n): _i for n in _names.split()})
_END = r"(?![\w\u0980-\u09ff])"
_PERCENT = "%|percent" + _END + "|per cent" + _END + "|" + plain("শতাংশ")
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?|(?:" + "|".join(_WORDS) + r")\b)[ -]?(?:(" +
                     "|".join(sorted(_SCALE, key=len, reverse=True)) + r")" + _END + r")?(?: ?(" + _PERCENT + r"))?")
_MONTH = re.compile(r"(?:(\d)(?:st|nd|rd|th)?(?: of)? )?(?<![\w\u0980-\u09ff])(" +
                    "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")" + _END + r"\.?(?:,? (\d))?")


def _digits(text):
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in _folded(text)[0])
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def values(text, words=True):
    """Set of numbers, ('%', n) percentages and ('month', n) dates stated in text."""
    text, found = _digits(text), set()
    for m in re.finditer(r"\b(\d{4})-(\d\d)-(\d\d)(?!\d)", text):
        found |= {float(m[1]), float(m[3]), ("month", int(m[2]))}
    for m in re.finditer(r"(\d+)-(?=\d)", text):
        found.add(float(m[1]))
    for m in _NUMBER.finditer(text):
        if m[1] in _WORDS and (not words or m[1] in ("zero", "one") and not (m[2] or m[3])):
            continue
        n = round(float(_WORDS.get(m[1], m[1])) * _SCALE.get(m[2], 1), 6)
        found.add(n)
        if m[3]:
            found.add(("%", n))
    for m in re.finditer(r"(?<=[$\u20ac\u00a3\u09f3])(\d+(?:\.\d+)?)(k|m|b)\b", text):
        found.add(round(float(m[1]) * dict(k=1e3, m=1e6, b=1e9)[m[2]], 6))
    for m in re.finditer(r"(?<=\d)(?:st|nd|rd|th)\b", text):
        found.add(float(re.search(r"\d+$", text[:m.start()])[0]))
    for m in _MONTH.finditer(text):
        # "may", "march" and "mar" are ordinary words unless a number sits beside them.
        if m[1] or m[3] or m[2] not in ("may", "march", "mar", plain("মে"), "dec", "sep"):
            found.add(("month", _MONTHS[m[2]]))
    return found


def missing_values(component, text):
    return values(component) - values(text)


def years(text):
    return {n for n in values(text, words=False) if isinstance(n, float) and 1900 <= n < 2100 and n.is_integer()}


_NEGATION = re.compile(r"\b(?:not|no|never|none|neither|nor|without|false|untrue|denied|denies|cannot|\w+n't)\b")
_NEGATION_BN = re.compile(r"(?<![\u0980-\u09ff])(?:না|নয়|নেই|নাই|মিথ্যা|ভুয়া)(?![\u0980-\u09ff])|নি(?![\u0980-\u09ff])".translate(
    {0x09df: "\u09af\u09bc"}))


def negated(text):
    text = _folded(text)[0]
    return bool(_NEGATION.search(text) or _NEGATION_BN.search(text))


def approximate(text):
    return bool(re.search(r"\b(?:about|around|nearly|almost|roughly|approximately|some|over|more than|less than|up to)\b[^.]{0,12}\d"
                          r"|" + plain("প্রায়"), _digits(text)))
