"""English text frontend for NeuTTS Mini 1 (Phase 1b-lite).

Port of runtime/src/runtime/text/src/english/ (normalise.cpp pipeline +
resources) + base number engine, targeting dictation-realistic prose.
Verified against the native engine via `neutts_normalise` oracle
(see verify_frontend.py). NOT a bit-exact ICU emulation — coverage is
measured and reported; exotic rules (full ICU context sensitivity,
9-language parity) are out of scope for this slice.

Pipeline (mirrors EnglishNormaliser::NormalizeNumbers + ExpandSymbols +
base Normaliser cleanup):
  quotes/abbrev-year -> written forms -> context -> abbreviations ->
  codes/ZIP/FY/IP -> fractions -> money -> dates -> roman -> phone ->
  time ranges -> ranges -> units -> URLs -> times -> ratios ->
  decimals/ordinals -> decades/months -> numbers ->
  symbols -> cleanup (transliterate accents, strip, collapse space)
"""

import re
import unicodedata

DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_SMALL = [
    "",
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
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_POWERS = [
    "",
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
    "sextillion",
    "septillion",
]


def _append(out, sep, word):
    if word:
        out = out + sep + word if out else word
    return out


def _below_thousand(n):
    out = ""
    if n >= 100:
        out = _SMALL[n // 100] + " hundred"
    n %= 100
    if n < 20:
        out = _append(out, " and ", _SMALL[n])
    else:
        out = _append(out, " and ", _TENS[n // 10])
        out = _append(out, "-", _SMALL[n % 10])
    return out


def english_cardinal(digits):
    """Mirror of number_words::EnglishCardinal (hyphens kept)."""
    digits = re.sub(r"^0+(?=\d)", "", str(digits))
    groups = []
    s = digits
    while s:
        groups.append(int(s[-3:]))
        s = s[:-3]
    if not groups:
        return "zero"
    out = ""
    for i in range(len(groups) - 1, -1, -1):
        out = _append(
            out, " and " if (i == 0 and groups[i] < 100) else ", ", _below_thousand(groups[i])
        )
        if groups[i] != 0 and i < len(_POWERS):
            out = _append(out, " ", _POWERS[i])
    return out or "zero"


_IRREG_ORD = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def _ordinal_word(word):
    if word in _IRREG_ORD:
        return _IRREG_ORD[word]
    if word.endswith("y"):
        return word[:-1] + "ieth"
    return word + "th"


def english_ordinal(digits):
    cardinal = english_cardinal(digits)
    m = re.search(r"[ -]([^ -]+)$", cardinal)
    if not m and " " not in cardinal and "-" not in cardinal:
        return _ordinal_word(cardinal)
    last = m.start() + 1
    return cardinal[:last] + _ordinal_word(cardinal[last:])


def spellout_cardinal(n):
    """SpelloutCardinal('en'): cardinal with hyphens -> spaces."""
    return english_cardinal(str(n)).replace("-", " ")


def spellout_ordinal(n):
    return english_ordinal(str(n)).replace("-", " ")


def raw_ordinal_words(n):
    """Mirror of RawOrdinalWords in normalise.cpp."""
    n = int(n)
    if n < 100:
        return spellout_ordinal(n)
    if n >= 1000:
        return english_ordinal(str(n)).replace("-", " ")
    hundreds, rest = divmod(n, 100)
    if rest == 0:
        if hundreds == 1:
            return "hundredth"
        return spellout_cardinal(hundreds) + " hundredth"
    return spellout_cardinal(hundreds) + " hundred and " + spellout_ordinal(rest)


def expand_number_raw(digits):
    """ExpandNumberRawAndKept: cardinal (digit-spelled if >27 digits)."""
    digits = str(digits)
    if len(digits.lstrip("-")) <= 27:
        sign = ""
        d = digits
        if d.startswith("-"):
            sign, d = "minus ", d[1:]
        return sign + english_cardinal(d).replace("-", " ")
    return " ".join(DIGIT_WORDS[int(c)] for c in digits if c.isdigit())


def digit_spell(digits):
    return " ".join(DIGIT_WORDS[int(c)] for c in str(digits) if c.isdigit())


def whitespace_units(text):
    """Mirror of minitts::whitespace_units (Unicode whitespace split)."""
    return text.split()


def is_nonspeech(unit):
    """Mirror of minitts::is_nonspeech: True if no letter/digit codepoint."""
    return not any(ch.isalpha() or ch.isdigit() for ch in unit)


# ------------------------------------------------------------- number utils
# Mirror of EnglishUtils (utils.cpp): ExpandNumberMatch year-style rules etc.


def _strip_leading_zeros(digits):
    return re.sub(r"^0+(?=\d)", "", str(digits)) or "0"


def expand_large_number(digits):
    """ExpandLargeNumber: cardinal, hyphens stripped, comma rules by length."""
    digits = _strip_leading_zeros(str(digits))
    s = english_cardinal(digits).replace("-", " ")
    length = len(digits)
    units_group = int(digits[-3:]) if len(digits) >= 3 else int(digits)
    if length >= 8:
        s = re.sub(r"(million), ", r"\1 ", s)
        s = re.sub(r"(thousand, \w+ hundred) and ", r"\1 ", s)
        return s
    if units_group == 0 and length >= 7:
        return re.sub(r"(million), ", r"\1 ", s)
    return s.replace("hundred and ", "hundred ")


def _and_stripped_comma_kept(digits):
    s = english_cardinal(digits).replace("-", " ")
    return s.replace("hundred and ", "hundred ")


def expand_number_match_text(s):
    """One bare integer token through ExpandNumberMatch rules."""
    if len(s) > 1 and s[0] == "0" and s.isdigit():
        return " ".join(DIGIT_WORDS[int(c)] for c in s)
    digits = _strip_leading_zeros(s)
    if len(digits) > 4:
        return _and_stripped_comma_kept(digits)
    num = int(digits)
    if 1000 < num < 3000:
        if num == 2000:
            return "two thousand"
        if 2000 < num < 2010:
            return "two thousand " + spellout_cardinal(num % 100)
        if num % 100 == 0:
            return spellout_cardinal(num // 100) + " hundred"
        high, low = divmod(num, 100)
        high_word = spellout_cardinal(high)
        if low == 0:
            return high_word + " hundred"
        low_word = ("oh " + spellout_cardinal(low)) if low < 10 else spellout_cardinal(low)
        return high_word + " " + low_word
    return _and_stripped_comma_kept(digits)


_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+|\d+")


def expand_number_plain(text):
    """ExpandNumberPlain: numbers via match rules.

    NOTE: C++ replaces ' and ' with ' ' *inside ExpandNumberPlain's result* —
    but its number_re_ only matches digit runs, and the replacement happens
    on the whole string in C++ too... except C++ ExpandNumber is typically
    applied to number-only substrings by callers. Applying globally here
    ate conjunctions ('nine and five' -> 'nine five'). Scope the strip to
    the substituted token only.
    """

    def repl(m):
        s = m.group(0)
        digits = s.replace(",", "") if "," in s else s
        return expand_number_match_text(digits).replace(" and ", " ")

    return _NUMBER_RE.sub(repl, text)


def expand_number(text):
    """ExpandNumber: bare integers in context (used by most expanders)."""
    return expand_number_plain(text)


def expand_decimal_match(text):
    """ExpandDecimalPointMatch for one decimal token."""
    if "." not in text:
        return text
    whole, dec = text.split(".", 1)
    whole_nonempty = bool(whole)
    whole_num = _strip_leading_zeros(whole) if whole_nonempty else "0"
    if whole_nonempty and whole_num != "0":
        dec = dec.rstrip("0") or "0"
    dec_words = " ".join(DIGIT_WORDS[int(c)] for c in dec if c.isdigit())
    if whole_nonempty:
        return english_cardinal(whole_num).replace("-", " ") + " point " + dec_words
    return " point " + dec_words


def expand_decimal(text):
    return re.sub(r"[0-9]*\.[0-9]+", lambda m: expand_decimal_match(m.group(0)), text)


def expand_ordinal(text):
    """ExpandOrdinal: '<digits><st|nd|rd|th>' -> ordinal words."""

    def repl(m):
        return raw_ordinal_words(int(_strip_leading_zeros(m.group(1))))

    return re.sub(r"(\d+)(?:st|nd|rd|th)\b", repl, text, flags=re.IGNORECASE)


def expand_large_comma_numbers(text):
    def repl(m):
        start = m.start()
        if start > 0 and text[start - 1] in "$£€¥₹":
            return m.group(0)
        return expand_large_number(m.group(1).replace(",", ""))

    return re.sub(r"\b(\d{1,3}(?:,\d{3})+)\b", repl, text)


def remove_commas_in_numbers(text):
    return re.sub(r"(?<=\d),(?=\d)", "", text)


# ------------------------------------------------------------------- money


def _money_amount(raw):
    stripped = raw.replace(",", "")
    if stripped.isdigit():
        return expand_large_number(_strip_leading_zeros(stripped))
    return expand_number_plain(stripped)


def _split_money(amount, unit_singular, unit_plural, cent_singular, cent_plural, use_large=True):
    parts = amount.replace(",", "").split(".")
    dollars = _strip_leading_zeros(parts[0]) if parts and parts[0] else "0"
    cents = _strip_leading_zeros(parts[1]) if len(parts) > 1 and parts[1] else "0"

    def words(v):
        return expand_large_number(v) if use_large else expand_number_plain(v)

    if dollars != "0" and cents != "0":
        du = unit_singular if dollars == "1" else unit_plural
        cu = cent_singular if cents == "1" else cent_plural
        return f"{words(dollars)} {du}, and {expand_number_plain(cents)} {cu}"
    if dollars != "0":
        du = unit_singular if dollars == "1" else unit_plural
        return f"{words(dollars)} {du}"
    if cents != "0":
        cu = cent_singular if cents == "1" else cent_plural
        return f"{expand_number_plain(cents)} {cu}"
    return f"zero {unit_plural}"


_MONEY_UNITS = {
    "k": "thousand",
    "mil": "million",
    "m": "million",
    "bil": "billion",
    "b": "billion",
    "K": "thousand",
    "M": "million",
    "B": "billion",
    "thousand": "thousand",
    "million": "million",
    "billion": "billion",
    "trillion": "trillion",
}


def expand_currency(text, locale="en"):
    negative = "minus " if locale.lower().replace("_", "-") == "en-gb" else "negative "
    text = re.sub(
        r"-\$([0-9\.,]*[0-9]+)",
        lambda m: negative + _split_money(m.group(1), "dollar", "dollars", "cent", "cents"),
        text,
    )
    text = re.sub(r"(?<![\w.,])[-−](?=[€£][0-9])", negative, text)
    text = re.sub(
        r"\bUSD\s+([0-9\.,]*[0-9]+)\b", lambda m: _money_amount(m.group(1)) + " U S dollars", text
    )
    text = re.sub(r"¥([0-9\.,]*[0-9]+)", lambda m: _money_amount(m.group(1)) + " yen", text)
    text = re.sub(r"₹([0-9\.,]*[0-9]+)", lambda m: _money_amount(m.group(1)) + " rupees", text)

    def money_units(m):
        number = expand_number_plain(expand_decimal(m.group(1)))
        unit_word = _MONEY_UNITS.get(m.group(2), m.group(2))
        whole = m.group(0)
        currency = "dollars" if "$" in whole else ("pounds" if "£" in whole else "euros")
        return f"{number} {unit_word} {currency}"

    text = re.sub(
        r"[£$€]([0-9\.,]*[0-9]+)[ \-]*"
        r"(thousand|trillion|million|billion|mil|bil|k|m|b|K|M|B)\b\.*",
        money_units,
        text,
    )
    text = re.sub(
        r"£([0-9\.,]*[0-9]+)",
        lambda m: _split_money(m.group(1), "pound", "pounds", "penny", "pence"),
        text,
    )
    text = re.sub(
        r"\$([0-9\.,]*[0-9]+)",
        lambda m: _split_money(m.group(1), "dollar", "dollars", "cent", "cents"),
        text,
    )
    text = re.sub(
        r"€([0-9\.,]*[0-9]+)",
        lambda m: _split_money(m.group(1), "euro", "euros", "cent", "cents", use_large=False),
        text,
    )

    def kroner(m):
        parts = m.group(1).split(".")
        if len(parts) > 2:
            return m.group(1) + " kroner"
        return _split_money(m.group(1), "krone", "kroner", "ore", "ore", use_large=False)

    text = re.sub(r"([0-9\.,]*[0-9]+)[ ]{0,1}kr[\.]{0,1}", kroner, text)
    return text


# -------------------------------------------------------------------- date

_MONTH_NUM = {
    "1": "january",
    "01": "january",
    "2": "february",
    "02": "february",
    "3": "march",
    "03": "march",
    "4": "april",
    "04": "april",
    "5": "may",
    "05": "may",
    "6": "june",
    "06": "june",
    "7": "july",
    "07": "july",
    "8": "august",
    "08": "august",
    "9": "september",
    "09": "september",
    "10": "october",
    "11": "november",
    "12": "december",
}
_MONTH_NAME = {
    "jan": "january",
    "feb": "february",
    "mar": "march",
    "apr": "april",
    "may": "may",
    "jun": "june",
    "jul": "july",
    "aug": "august",
    "sep": "september",
    "sept": "september",
    "oct": "october",
    "nov": "november",
    "dec": "december",
    "january": "january",
    "february": "february",
    "march": "march",
    "april": "april",
    "june": "june",
    "july": "july",
    "august": "august",
    "september": "september",
    "october": "october",
    "november": "november",
    "december": "december",
}
_MONTHS_ALL = (
    r"Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept|Oct|Nov|Dec|"
    r"jan|feb|mar|apr|may|jun|jul|aug|sept|oct|nov|dec|"
    r"January|February|March|April|May|June|July|August|September|October|"
    r"November|December|january|february|march|april|may|june|july|august|"
    r"september|october|november|december"
)
_DECADE_WORDS = {
    0: "zeroth",
    10: "tenth",
    20: "twentieth",
    30: "thirtieth",
    40: "fortieth",
    50: "fiftieth",
    60: "sixtieth",
    70: "seventieth",
    80: "eightieth",
    90: "ninetieth",
}


def _month_word(raw):
    word = _MONTH_NAME.get(raw.lower(), raw.lower())
    return word[:1].upper() + word[1:]


def _ordinal_day(day):
    return raw_ordinal_words(int(_strip_leading_zeros(day)))


def _date_parts(day, month_raw, year, gb=False, month_first=True):
    if month_raw in _MONTH_NUM:
        month_word = _MONTH_NUM[month_raw].capitalize()
    else:
        month_word = _month_word(month_raw)
    year_word = expand_number_plain(year) if year else ""
    day_word = _ordinal_day(day)
    if month_first:
        if not year:
            return f"{month_word} {day_word}"
        return f"{month_word} {day_word}, {year_word}"
    return f"{day_word} of {month_word}, {year_word}" if year else f"{day_word} of {month_word}"


def expand_dates(text, locale="en"):
    gb = locale.lower().replace("_", "-") == "en-gb"

    # Month-day ranges "January 3-5"
    def month_day_range(m):
        return f"{_month_word(m.group(1))} {_ordinal_day(m.group(2))} to {_ordinal_day(m.group(3))}"

    text = re.sub(
        r"\b(January|February|March|April|May|June|July|August|September|October|"
        r"November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.? "
        r"(\d{1,2})(?:st|nd|rd|th)?\s*[-\u2013\u2014]\s*(\d{1,2})(?:st|nd|rd|th)?\b"
        r"(?!\s*(?:am|pm|AM|PM)\b|:|[-/.]\d)",
        month_day_range,
        text,
    )
    _MONTH = (
        r"January|February|March|April|May|June|July|August|September|October|"
        r"November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec"
    )
    text = re.sub(
        r"\b((?:" + _MONTH + r")\.? \d{1,2}(?:st|nd|rd|th)?)"
        r"\s*[-\u2013\u2014]\s*((?:" + _MONTH + r")\.? \d{1,2})\b",
        lambda m: f"{m.group(1)} to {m.group(2)}",
        text,
    )

    def mdy(m):
        return _date_parts(m.group(2), m.group(1), m.group(3), month_first=True)

    def dmy(m):
        return _date_parts(m.group(1), m.group(2), m.group(3), month_first=False)

    def ymd(m):
        return _date_parts(m.group(3), m.group(2), m.group(1), month_first=not gb)

    text = re.sub(rf"\b({_MONTHS_ALL}) (\d{{1,2}})(?:[\s\-/])(\d{{4}}|\d{{2}}|\d{{0}})", mdy, text)
    text = re.sub(rf"\b(\d{{1,2}}) ({_MONTHS_ALL})(?:[\s\-/])(\d{{4}}|\d{{2}}|\d{{0}})", dmy, text)
    text = re.sub(rf"\b(\d{{1,4}})(?:[\s\-/])({_MONTHS_ALL})(?:[\s\-/])(\d{{1,2}})", ymd, text)
    text = re.sub(r"\b([0-9]{4})[\.\-/]([0-9]{1,2})[\.\-/]([0-9]{1,2})", ymd, text)

    def valid(day):
        return 1 <= int(day) <= 31

    def mdy_num(m):
        return mdy(m) if valid(m.group(2)) else m.group(0)

    def dmy_num(m):
        return dmy(m) if valid(m.group(1)) else m.group(0)

    def dotted(m):
        if not valid(m.group(1)) or "." not in m.group(0):
            return m.group(0)
        return dmy(m)

    num_m = (
        r"\b(1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12)"
        r"[\.\-/]([0-9]{1,2})[\.\-/]([0-9]{4}|[0-9]{2})"
    )
    num_d = (
        r"\b([0-9]{1,2})[\.\-/](1|01|2|02|3|03|4|04|5|05|6|06|7|07|8|08|9|09|10|11|12)"
        r"[\.\-/]([0-9]{4}|[0-9]{2})"
    )
    if gb:
        text = re.sub(num_d, dmy_num, text)
        text = re.sub(num_m, mdy_num, text)
    else:
        text = re.sub(num_d, dotted, text)
        text = re.sub(num_m, mdy_num, text)
        text = re.sub(num_d, dmy_num, text)
    return text


def expand_months(text, locale="en"):
    gb = locale.lower().replace("_", "-") == "en-gb"

    def dm(m):
        if gb:
            return f"{_ordinal_day(m.group(1))} of {_month_word(m.group(2))}"
        return f"{_month_word(m.group(2))} {_ordinal_day(m.group(1))}"

    text = re.sub(rf"(?<![0-9])(\d{{1,2}}) ({_MONTHS_ALL})(\b|\.|,|$)", dm, text)
    text = re.sub(
        rf"\b({_MONTHS_ALL}) (\d{{1,2}})" r"(?!\d)",
        lambda m: f"{_month_word(m.group(1))} {_ordinal_day(m.group(2))}",
        text,
    )
    return text


def expand_decade(text):
    def repl(m):
        century = m.group(2)
        century_word = ""
        if century:
            century_word = spellout_cardinal(int(century)) + " "
        decade_word = _DECADE_WORDS[int(m.group(3)) * 10]
        if decade_word.endswith("tieth"):
            decade_word = decade_word[:-5] + "ties"
        elif decade_word.endswith("tenth"):
            decade_word = "tens"
        return century_word + decade_word

    text = re.sub(r"(')?(\d{2})?(\d)0('?s)\b", repl, text)
    return re.sub(r"\s+", " ", text).strip()


# -------------------------------------------------------------------- time

_AMPM = r"A\.M\.|P\.M\.|am|pm|a\.m\.|p\.m\.|AM|PM"


def _time_phrase(raw):
    if raw in ("A.M.", "a.m.", "am", "AM"):
        return "A M"
    if raw in ("P.M.", "p.m.", "pm", "PM"):
        return "P M"
    return ""


def _expand_minutes(mins):
    if mins == 0:
        return ""
    if mins < 10:
        return "oh " + expand_number_plain(str(mins))
    return expand_number_plain(str(mins))


def _clock24(hour, minute):
    h12 = 12 if hour % 12 == 0 else hour % 12
    minute_words = _expand_minutes(minute)
    words = expand_number_plain(str(h12)) + ((" " + minute_words) if minute_words else "")
    return words + (" A M" if hour < 12 else " P M")


def expand_time_ranges(text, locale="en"):
    clock12 = locale.lower().replace("_", "-") != "en-gb"
    verse_re = (
        r"\b((?:[1-3] )?(?:Genesis|Exodus|Leviticus|Numbers|Deuteronomy|Joshua|Judges|Ruth|"
        r"Samuel|Kings|Chronicles|Ezra|Nehemiah|Esther|Job|Psalms?|Proverbs|Ecclesiastes|"
        r"Isaiah|Jeremiah|Lamentations|Ezekiel|Daniel|Hosea|Joel|Amos|Obadiah|Jonah|Micah|"
        r" event|Nahum|Habakkuk|Zephaniah|Haggai|Zechariah|Malachi|Matthew|Mark|Luke|John|"
        r"Acts|Romans|Corinthians|Galatians|Ephesians|Philippians|Colossians|Thessalonians|"
        r"Timothy|Titus|Philemon|Hebrews|James|Peter|Jude|Revelations?))\s+(\d{1,3}):(\d{1,3})"
        r"(?:\s*[-–]\s*(\d{1,3}))?(?![\d:])"
    )

    def verse(m):
        out = f"{m.group(1)} {expand_number_plain(m.group(2))} {expand_number_plain(m.group(3))}"
        if m.group(4):
            out += " to " + expand_number_plain(m.group(4))
        return out

    text = re.sub(verse_re, verse, text, flags=re.IGNORECASE)
    range_re = (
        r"(?<![\d:.])(\d{1,2})(?::(\d{2}))?(?:\s*(" + _AMPM + r"))?\s*"
        r"(?:[-\u2013\u2014]|\bto\b)\s*(\d{1,2})(?::(\d{2}))?(?:\s*(" + _AMPM + r"))?(?![\d:])"
    )

    def rng(m):
        h1, m1, p1, h2, m2, p2 = (
            m.group(1),
            m.group(2),
            m.group(3),
            m.group(4),
            m.group(5),
            m.group(6),
        )
        if not ((m1 or p1) and (m2 or p2)):
            return m.group(0)
        ih1, ih2 = int(h1), int(h2)
        if ih1 > 23 or ih2 > 23:
            return m.group(0)
        if (
            clock12
            and m1
            and m2
            and (ih1 >= 13 or ih2 >= 13 or (h1.startswith("0") and h2.startswith("0")))
        ):
            return _clock24(ih1, int(m1)) + " to " + _clock24(ih2, int(m2))

        def undotted(p):
            return (p or "").replace(".", "")

        out = h1 + ((f":{m1}") if m1 else "") + undotted(p1)
        out += " to "
        out += h2 + ((f":{m2}") if m2 else "") + undotted(p2)
        return out

    return re.sub(range_re, rng, text)


def normalise_times(text, locale="en"):
    clock12 = locale.lower().replace("_", "-") != "en-gb"
    text = expand_time_ranges(text, locale)
    text = re.sub(r"\b00:00\b", "midnight", text)

    def with_seconds(m):
        hour_word = expand_number_plain(m.group(1).lstrip("0") or "0")
        minute = _expand_minutes(int(m.group(2)))
        secs = expand_number_plain(m.group(3).lstrip("0") or "0")
        if minute:
            return f"{hour_word} {minute} and {secs} seconds"
        return f"{hour_word} and {secs} seconds"

    text = re.sub(r"([0-9]{1,2}):([0-9]{2}):([0-9]{2})\b", with_seconds, text)

    def time_match(m):
        hour = int(m.group(1))
        minute = _expand_minutes(int(m.group(2)))
        phrase = _time_phrase(m.group(3))
        hour_word = expand_number_plain(str(hour))
        if phrase and minute:
            return f"{hour_word} {minute} {phrase}"
        if phrase:
            return f"{hour_word} {phrase}"
        if minute:
            return f"{hour_word} {minute}"
        return hour_word

    text = re.sub(
        r"([0-9]{1,2}):([0-9]{2})[ ]{0,}(" + _AMPM + r")(\b|\.|,|$)",
        lambda m: time_match(m) + m.group(4),
        text,
    )

    def no_minutes(m):
        return f"{expand_number_plain(str(int(m.group(1))))} {_time_phrase(m.group(2))}"

    text = re.sub(
        r"([0-9]{1,2})[ ]{0,}(" + _AMPM + r")(\b|\.|,|$)",
        lambda m: no_minutes(m) + m.group(3),
        text,
    )

    def no_phrase(m):
        hour = int(m.group(1))
        tail = m.group(3)
        if clock12 and 13 <= hour <= 23:
            return _clock24(hour, int(m.group(2))) + tail
        hour_word = expand_number_plain(str(hour))
        minute = _expand_minutes(int(m.group(2)))
        return (hour_word if not minute else f"{hour_word} {minute}") + tail

    text = re.sub(r"([0-9]{1,2}):([0-9]{2})(\b|\.|,|$)", no_phrase, text)
    return text


# ------------------------------------------------------------------- phone

_PHONE_BODY = (
    r"\([0-9]+\)[ ][0-9]{3,}(?:[\.\- ][0-9]+)*"
    r"|[0-9]{2,}(?:[\.\- ][0-9]{2,}){2,}"
    r"|[0-9]{4,}[\.\- ][0-9]{4,}"
    r"|[0-9]{3,}[\.\- ][0-9]{2,}[\.\- ][0-9]{3,}"
    r"|[0-9]{10,}"
)
_PHONE_RE = re.compile(r"([\+]{0,1}[0-9]{1,3}[\.\- \/]){0,1}(" + _PHONE_BODY + r")")
_BRACKET_CC_RE = re.compile(r"(\(\+[0-9]{1,3}\))[ ](" + _PHONE_BODY + r")")
_WORD_PHONE_RE = re.compile(
    r"([A-Za-z]) ((?:[\+]{0,1}[0-9]{1,3}[\.\- \/]){0,1}(?:" + _PHONE_BODY + r"))"
)
_TOLL_FREE_RE = re.compile(r"^(\s*)(one, )?eight zero zero(?=,)")


def _digit_words(s):
    out = []
    for c in s:
        if "0" <= c <= "9":
            out.append(DIGIT_WORDS[int(c)])
        else:
            out.append(expand_number_plain(c))
    return " ".join(out)


def _split_phone_groups(number):
    groups = []
    current = ""
    for c in number:
        if c in " .-":
            if current:
                groups.append(_digit_words(current))
                current = ""
        elif c in "()":
            continue
        else:
            current += c
    if current:
        groups.append(_digit_words(current))
    return groups


def _expand_phone_number(country_raw, number, whole):
    groups = []
    if country_raw:
        prefix = ""
        cc = country_raw
        if "+" in cc:
            prefix = "plus "
            cc = cc.replace("+", "")
        cc_digits = "".join(c for c in cc if c not in ". -")
        groups.append(prefix + _digit_words(cc_digits))
    groups.extend(_split_phone_groups(number.lstrip()))
    out = (" " if whole[:1] == " " else "") + ", ".join(groups)

    def toll(m):
        return m.group(1) + ("one " if m.group(2) else "") + "eight hundred"

    return _TOLL_FREE_RE.sub(toll, out)


def expand_phone(text):
    def bracket(m):
        cc = m.group(1)
        digits = re.sub(r"\D", "", cc)
        groups = ["plus " + _digit_words(digits)]
        pm = _PHONE_RE.match(m.group(2))
        if pm:
            groups.extend(_split_phone_groups(pm.group(2).lstrip()))
        else:
            groups.append(_digit_words(re.sub(r"\D", "", m.group(2))))
        return ", ".join(groups)

    text = _BRACKET_CC_RE.sub(bracket, text)

    def word_phone(m):
        letter, phone_str = m.group(1), m.group(2)
        pm = _PHONE_RE.match(phone_str)
        if not pm:
            return m.group(0)
        whole = phone_str[: pm.end()]
        expanded = _expand_phone_number(pm.group(1) or "", pm.group(2), whole).lstrip()
        plus = phone_str.lstrip().startswith("+")
        return letter + (" " if plus else ", ") + expanded

    text = _WORD_PHONE_RE.sub(word_phone, text)

    def phone_sub(m):
        lead = ""
        if m.start() > 0 and text[m.start() - 1].isascii() and text[m.start() - 1].isalpha():
            lead = " "
        return lead + _expand_phone_number(m.group(1) or "", m.group(2), m.group(0))

    return _PHONE_RE.sub(phone_sub, text)


# ------------------------------------------------------------------- units


def _singular_words(words, irregular, no_plural):
    out = []
    for w in words.split(" "):
        if w in irregular:
            w = irregular[w]
        elif w.endswith("s") and w not in no_plural:
            w = w[:-1]
        out.append(w)
    return " ".join(out)


def expand_units(
    text,
    units_dict,
    singular_units,
    irregular,
    no_plural,
    units_pattern,
    feet_sym,
    feet_word,
    fraction_unit_re,
):
    text = re.sub(
        feet_sym,
        lambda m: f"{expand_number_plain(m.group(1))} feet "
        f"{expand_number_plain(m.group(2))} inches",
        text,
    )
    text = re.sub(
        feet_word,
        lambda m: f"{expand_number_plain(m.group(1))} feet "
        f"{expand_number_plain(m.group(2))} inches",
        text,
    )

    def unit_match(m):
        number, unit, boundary = m.group(1), m.group(2), m.group(3)
        if unit == "in" and m.start(2) > m.end(1):
            after = text[m.end() :]
            size_word = re.match(r"\s*(?:$|[,;:)]|x\b|by\b|long|wide|tall|deep|high|thick)", after)
            if not size_word and boundary != ".":
                return m.group(0)
        words = units_dict.get(unit, unit)
        if number == "1":
            words = _singular_words(words, irregular, no_plural)
        num = expand_number_plain(expand_decimal(number))
        tail = ""
        if boundary == ".":
            # KeepDot: '.' stays if next non-space isn't a lowercase continuation
            rest = text[m.end() :]
            tail = "." if rest[:1] not in (" ",) or True else ""
            # C++ KeepDot keeps the dot except before lowercase continuations;
            # simplified: always keep (matches sentence-final behaviour).
            tail = "."
        elif boundary == ",":
            tail = ","
        return f"{num} {words}{tail}"

    text = re.sub(units_pattern, unit_match, text)

    def frac(m):
        found = singular_units.get(m.group(2))
        if found is None:
            return m.group(0)
        return f"{m.group(1)} of a {found}"

    return re.sub(fraction_unit_re, frac, text)


# -------------------------------------------------------------- abbreviations

_STARTERS = {
    "The",
    "A",
    "An",
    "He",
    "She",
    "It",
    "I",
    "We",
    "They",
    "You",
    "This",
    "That",
    "These",
    "Those",
    "There",
    "Then",
    "His",
    "Her",
    "Their",
    "Our",
    "My",
    "Your",
    "In",
    "On",
    "At",
    "But",
    "And",
    "So",
    "After",
    "Before",
    "When",
    "While",
    "If",
    "As",
    "Its",
    "Today",
    "Yesterday",
    "Tomorrow",
}


def _keep_dot(text, end):
    return _keep_dot_context(text, end)


def _keep_dot_context(text, end):
    """KeepDot(true, text, end) simplified: keep '.' unless next word continues
    a lowercase abbreviation context handled by caller rules. The C++ version
    checks following-word capitalization for titles; core cases keep the dot."""
    return "."


def expand_abbreviations(text, abbreviations, shortenings):
    for pattern, replacement, kind in abbreviations:
        if kind == 2:
            title = replacement in ("junior", "senior")

            def repl(m, replacement=replacement, title=title, src=text):
                dot = _keep_dot(src, m.end())
                if title and dot:
                    rest = src[m.end() :]
                    mm = re.match(r"\s*([A-Za-z]+)", rest)
                    nxt = mm.group(1) if mm else ""
                    if nxt and nxt not in _STARTERS:
                        dot = ""
                return replacement + dot

            text = re.sub(pattern, repl, text)
        else:
            text = re.sub(pattern, replacement.replace("\\", "\\\\"), text)
    for pattern, replacement, _kind in shortenings:
        text = re.sub(pattern, replacement.replace("\\", "\\\\"), text)
    return text


# ------------------------------------------------------- numbers pipeline bits

_FRACTIONS = {
    "1/2": "one half",
    "1/3": "one third",
    "2/3": "two thirds",
    "1/4": "one quarter",
    "3/4": "three quarters",
    "1/5": "one fifth",
    "2/5": "two fifths",
    "3/5": "three fifths",
    "4/5": "four fifths",
    "1/6": "one sixth",
    "1/8": "one eighth",
    "3/8": "three eighths",
}

_ROMAN_TABLE = [
    ("M", 1000),
    ("CM", 900),
    ("D", 500),
    ("CD", 400),
    ("C", 100),
    ("XC", 90),
    ("L", 50),
    ("XL", 40),
    ("X", 10),
    ("IX", 9),
    ("V", 5),
    ("IV", 4),
    ("I", 1),
]
_ROMAN_DENYLIST = {
    "CD",
    "DVD",
    "MIX",
    "ML",
    "MC",
    "MD",
    "DI",
    "LI",
    "DC",
    "CIV",
    "DID",
    "DIM",
    "MID",
    "MIL",
    "LID",
    "CILL",
    "MILL",
    "DILL",
}
_ORDINAL_ROMAN_PRECEDING = {
    "louis",
    "henry",
    "charles",
    "edward",
    "james",
    "george",
    "richard",
    "william",
    "john",
    "peter",
    "paul",
    "mark",
    "philip",
    "michael",
    "alexander",
    "ivan",
    "nicholas",
    "pius",
    "benedict",
    "clement",
    "leo",
    "gregory",
    "napoleon",
    "victor",
    "albert",
    "leopold",
    "otto",
    "karl",
    "ferdinand",
    "margaret",
    "mary",
    "elizabeth",
    "anne",
    "catherine",
}


def _try_roman(upper):
    if not re.fullmatch(r"M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})", upper):
        return None
    total, remaining = 0, upper
    for frag, value in _ROMAN_TABLE:
        while remaining.startswith(frag):
            total += value
            remaining = remaining[len(frag) :]
    if remaining or total <= 0:
        return None
    return total


def expand_roman(text):
    pattern = re.compile(r"(?<!\S)([MDCLXVI]{2,})(?=[\s.,!?;:()\[\]]|$)")

    def repl(m):
        roman = m.group(1)
        upper = roman.upper()
        if upper in _ROMAN_DENYLIST:
            return roman
        n = _try_roman(upper)
        if n is None:
            return roman
        before = text[: m.start(1)]
        wm = re.search(r"(\S+)\s*$", before)
        preceding = wm.group(1).lower().rstrip(".,!?;:") if wm else ""
        after = text[m.end(1) :]
        followed_cap = bool(re.match(r"\s+[A-Z][a-zA-Z]", after))
        if followed_cap and preceding not in _ORDINAL_ROMAN_PRECEDING:
            return roman
        if preceding in _ORDINAL_ROMAN_PRECEDING:
            return "the " + raw_ordinal_words(n)
        return expand_number_raw(str(n))

    return pattern.sub(repl, text)


def expand_fractions(text):
    def mixed(m):
        whole, frac = m.group(1), f"{m.group(2)}/{m.group(3)}"
        word = _FRACTIONS.get(frac, frac)
        word = word.replace("one", "a") if "one" in word else word
        return f"{expand_number_raw(whole)} and {word}"

    text = re.sub(r"\b(\d+)\s+(\d+)/(\d+)\b", mixed, text)
    return re.sub(
        r"\b(1/2|1/3|2/3|1/4|3/4|1/5|2/5|3/5|4/5|1/6|1/8|3/8)\b",
        lambda m: _FRACTIONS[m.group(1)],
        text,
    )


def expand_zip(text):
    def repl(m):
        digits = m.group(1)
        out = "ZIP"
        for c in digits:
            out += " " + ("oh" if c == "0" else DIGIT_WORDS[int(c)])
        return out

    return re.sub(r"\bZIP\s+(\d{4,9})\b", repl, text)


def expand_fy(text):
    return re.sub(
        r"\bFY(\d{4})\b", lambda m: "financial year " + expand_number_plain(m.group(1)), text
    )


def _octet_words(digits):
    return " ".join(DIGIT_WORDS[int(c)] for c in digits)


def expand_ipv4(text):
    def repl(m):
        return " dot ".join(_octet_words(g) for g in m.groups())

    return re.sub(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b", repl, text)


def expand_abbrev_year(text):
    def repl(m):
        g = m.group(1)
        if g[0] == "0":
            return "oh " + DIGIT_WORDS[int(g[1])]
        return expand_number_raw(g)

    return re.sub(r"(?<![a-zA-Z0-9])['\u2018\u2019](\d{2})(?!\d|s\b)", repl, text)


def expand_hashtag_numbers(text):
    return re.sub(r"#(\d+)", lambda m: "number " + expand_number_plain(m.group(1)), text)


def expand_version_numbers(text):
    """Version numbers only in version contexts (mirrors kWfVersionRe/kWfVRe):
    'version 2.0.1', 'v2.0', 'python 3.11' etc. Bare decimals (3.5) must NOT
    match here — they fall through to the decimal expander."""

    def repl(m):
        prefix = (m.group(1) or "").strip()
        version = m.group(2)
        suffix = m.group(3) or ""
        parts = []
        for chunk in re.split(r"[.\-]", version + suffix):
            if chunk:
                parts.append(expand_number_plain(chunk))
        body = " point ".join(parts)
        if prefix:
            return f"{prefix} {body}"
        return "version " + body

    pattern = (
        r"\b((?:versions?|firmware|kernel|python|ios|ipados|macos|watchos|"
        r"android|ubuntu|(?:release|build|driver)(?=\s+v?[0-9]+\.[0-9]+\.))"
        r"(?:\s+(?:version|is|number))*\s+v?)"
        r"(\d{1,4}(?:\.\d{1,4})+)(-[0-9]+)?(?![\w%]|\.\d)"
    )
    text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    # 'v2.0' shorthand (kWfVRe)
    text = re.sub(r"(?<![\w.-])[vV](?=\d+(?:\.\d+)+(?![\w.]*[A-Za-z]))", "version ", text)
    return text


def expand_ranges(text):
    # Numeric ranges "3-5" -> "three to five" (units/book/range rules simplified:
    # only plain integer ranges, matching kWf* range behaviour for common cases).
    def repl(m):
        return f"{expand_number_plain(m.group(1))} to " f"{expand_number_plain(m.group(2))}"

    return re.sub(
        r"(?<![\w.,:/$£€#\-])(\d{1,4})\s?[-\u2013\u2014]\s?(\d{1,4})(?![\w/-]|[.,]\d)", repl, text
    )


def expand_math(text):
    text = re.sub(r"\^3\b", " cubed", text)
    text = re.sub(r"\^2\b", " squared", text)
    text = re.sub(r"\^(\d+)\b", r" to the power of \1", text)
    if re.search(r"=\s*\d", text):

        def op(m):
            sym = m.group(1)
            return {"+": " plus ", "-": " minus ", "/": " divided by ", "=": " equals "}.get(
                sym, f" {sym} "
            )

        text = re.sub(r"\s*([\+\-\/=])\s*(?=\d)", op, text)
        text = re.sub(r"\s+", " ", text)
    return text


def expand_codes(text):
    """Alphanumeric codes (ExpandCodeMatch simplified): spell digits/letters."""
    code_re = re.compile(
        r"(?<![\w-])(?<!\d[.,])(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)"
        r"[A-Z0-9]+(?:-[A-Z0-9]+)*(?![\w-])(?![.,]\d)"
    )
    suffix_re = re.compile(r"^\d+(?:[A-Z]{1,3})?$")
    dimension_re = re.compile(r"^\d+X\d+$")
    fy_re = re.compile(r"^FY\d{4}$")
    year_re = re.compile(r"^(?:19|20)\d\d$")

    def repl(m):
        code = m.group(0)
        parts = code.split("-")
        if all(suffix_re.match(p) for p in parts):
            return code
        if dimension_re.match(code) or fy_re.match(code):
            return code
        runs = []
        i = 0
        while i < len(code):
            c = code[i]
            if not (c.isalpha() and c.isascii() and c.isupper()) and not c.isdigit():
                i += 1
                continue
            is_alpha = c.isalpha()
            j = i + 1
            while j < len(code) and (code[j].isupper() if is_alpha else code[j].isdigit()):
                j += 1
            runs.append(code[i:j])
            i = j
        if len(runs) == 2 and runs[0][0].isupper() and len(runs[1]) <= 2 and runs[0].isalpha():
            return code
        years = {p for p in parts if year_re.match(p)}
        words = []
        for run in runs:
            if run in years:
                words.append(run)
            elif run[0].isdigit():
                words.extend(DIGIT_WORDS[int(ch)] for ch in run)
            else:
                words.extend(list(run))
        n_chars = sum(1 for ch in code if ch != "-")
        sep = ", " if (n_chars >= 5 and not years) else " "
        return sep.join(words)

    return code_re.sub(repl, text)


# ------------------------------------------------------------------ symbols


def expand_symbols(text):
    t = text
    t = t.replace("×", " times ")
    t = t.replace("÷", " divided by ")
    t = re.sub(r"={2,}", " ", t)
    t = re.sub(r"\s*≈\s*", " approximately ", t)
    t = t.replace("=", " equals ")
    t = t.replace("<", " less than ").replace(">", " greater than ")
    t = t.replace("±", "plus or minus ")
    t = t.replace("π", "pi").replace("∞", "infinity").replace("©", "copyright ")
    t = t.replace("^", " to the power of ")
    t = t.replace("°", " degrees")
    # brackets -> comma (BracketsToComma simplified)
    t = re.sub(r"[\(\[\{]", ", ", t)
    t = re.sub(r"[\)\]\}]", ", ", t)
    t = t.replace("+", " plus ")
    t = t.replace("/", " slash ")
    t = t.replace("%", " percent ")
    t = t.replace("&", " and ")
    t = re.sub(r"\s*[–—]\s*", ", ", t)
    t = t.replace(";", ",").replace(":", ",")
    t = t.replace("  ", " ")
    t = t.replace("... ", "...").replace("...", ", ")
    return t


def transliterate(text):
    """NFKD strip combining marks (matches TransliterateForeignAccents core)."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def remove_symbols(text):
    t = transliterate(text)
    # Hyphen between alphanumerics becomes a space (Covid-19 -> Covid nineteen);
    # sentence-internal em/en dashes already became ", " in symbol expansion.
    # Must run BEFORE the strip below, which would otherwise delete '-'.
    t = re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", " ", t)
    t = re.sub(r"[^a-zA-Z0-9'\"\\,.?:;!\s]+", "", t)
    t = re.sub(r"[—–]", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


def brackets_to_comma(text):
    t = re.sub(r"[\(\[\{]", ", ", text)
    t = re.sub(r"[\)\]\}]", ", ", t)
    return t


_ACRONYM_WORDS = {}


def _load_acronyms():
    global _ACRONYM_WORDS
    if _ACRONYM_WORDS:
        return _ACRONYM_WORDS
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    for rel in (
        os.path.join(
            "..", "runtime", "src", "runtime", "text", "resources", "base", "acronyms.txt"
        ),
        os.path.join(
            "..", "runtime", "src", "runtime", "text", "resources", "english", "acronyms.txt"
        ),
    ):
        path = os.path.normpath(os.path.join(here, rel))
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                parts = line.split()
                if len(parts) >= 2:
                    _ACRONYM_WORDS[parts[0]] = parts[1]
    return _ACRONYM_WORDS


def expand_acronyms(text):
    acronyms = _load_acronyms()
    if not acronyms:
        return text

    # Dotted caps: U.S.A. -> spaced letters (acronym_pattern (?:[a-zA-Z]\.){2,})
    def dotted(m):
        letters = [c for c in m.group(0) if c.isalpha()]
        return " ".join(c.upper() for c in letters)

    text = re.sub(r"(?:[a-zA-Z]\.){2,}", dotted, text)

    def repl(m):
        return acronyms.get(m.group(0), m.group(0))

    pattern = (
        r"\b(" + "|".join(re.escape(k) for k in sorted(acronyms, key=len, reverse=True)) + r")\b"
    )
    text = re.sub(pattern, repl, text)

    # Unknown all-caps words (>=2 letters) get letter-spaced (base pipeline
    # caps handling): SSN -> S S N, URL -> U R L, MATH -> math (dict has math?
    # no - native lowercases known-readable caps; approximate: words in the
    # acronyms dict keep their mapped form, others space-letter if len<=5
    # and not a common English word shape... Lite rule: space-letter all-caps
    # tokens of length 2-5 that are not in the dict and not sentence-initial
    # common words. This matches SSN/IP/URL cases in the corpus.)
    def caps_repl(m):
        word = m.group(0)
        if word in acronyms:
            return acronyms[word]
        if 2 <= len(word) <= 5:
            return " ".join(word)
        return word

    text = re.sub(r"\b[A-Z]{2,}\b", caps_repl, text)
    return text


def normalise_quotes(text):
    text = expand_abbrev_year(text)
    return text


_BOOK_DICT = {
    "ch.": "chapter",
    "ch": "chapter",
    "chapter": "chapter",
    "vol": "volume",
    "vol.": "volume",
    "volume": "volume",
    "pg.": "page",
    "pg": "page",
    "page": "page",
    "ed": "edition",
    "ed.": "edition",
    "edition": "edition",
}


def expand_book(text):
    """EnglishBook::ExpandBook: ch/vol/pg/ed + number -> lowercase unit + words."""

    def repl(m):
        unit = _BOOK_DICT[m.group(1).lower()]
        number = m.group(2)
        if number.isdigit():
            words = expand_number_plain(expand_decimal(number))
        else:  # roman
            n = _try_roman(number.upper())
            words = expand_number_plain(str(n)) if n else number
        return f"{unit} {words}"

    return re.sub(
        r"\b(ch|chapter|Chapter|vol|volume|Volume|pg|page|Page|ed|edition|Edition)"
        r"(?:\.[ ]?|[ ]+)([0-9]+|[MDCLXVI]+)\b",
        repl,
        text,
    )


_DR_GREETINGS = {
    "hello",
    "hi",
    "hey",
    "dear",
    "thanks",
    "thank",
    "you",
    "goodbye",
    "bye",
    "welcome",
    "morning",
    "evening",
    "afternoon",
    "night",
    "sorry",
    "yes",
    "ok",
    "okay",
    "please",
    "congratulations",
    "congrats",
    "cheers",
    "howdy",
    "greetings",
    "pardon",
}
_TITLES = {
    "mr",
    "mrs",
    "miss",
    "ms",
    "dr",
    "professor",
    "prof",
    "sir",
    "madam",
    "madame",
    "lord",
    "lady",
    "king",
    "queen",
    "prince",
    "princess",
    "president",
    "senator",
    "governor",
    "captain",
    "major",
    "colonel",
    "general",
    "reverend",
    "rabbi",
    "pope",
    "bishop",
    "judge",
    "justice",
    "officer",
    "detective",
    "inspector",
    "coach",
    "nurse",
}


def _prev_token(text, start):
    before = text[:start].rstrip()
    if not before:
        return ""
    m = re.search(r"(\S+)\s*$", before)
    return m.group(1) if m else ""


def _next_token(text, end):
    rest = text[end:].lstrip()
    m = re.match(r"([A-Za-z]+)", rest)
    return m.group(1) if m else ""


def expand_dr_st(text):
    """EnglishContext::DrSt (core cases): Dr/St -> Doctor/Drive or Saint/Street."""
    pattern = re.compile(r"\b(Dr|dr|St|st)(\.)?(?=\s|$)")

    def repl(m):
        word = m.group(1)
        is_dr = word.lower() == "dr"
        title = "Doctor" if is_dr else "Saint"
        place = "Drive" if is_dr else "Street"
        dot = "." if m.group(2) else ""
        prev = _prev_token(text, m.start())
        bare = prev.lower().rstrip(".,")
        nxt = _next_token(text, m.end())
        has_next = bool(nxt)
        at_end = m.end() >= len(text.strip())
        # greeting/start contexts -> title
        if is_dr and (not prev or bare in _DR_GREETINGS):
            return title
        # compass after St -> Street
        if not is_dr and re.match(
            r"\s+(?:[NSEW]|NE|NW|SE|SW|North|South|East|West|"
            r"Northeast|Northwest|Southeast|Southwest)\.?(?!\w)",
            text[m.end() :],
        ):
            return place
        if not is_dr and bare in _TITLES and not prev.endswith(","):
            return title
        # street-number before -> place
        if prev and re.fullmatch(r"\d+(st|nd|rd|th)?", prev.lower()):
            return place + dot
        if nxt and nxt[:1].isupper() and not at_end:
            return title
        if bare in ("the", "a", "an") or prev.endswith(","):
            return title.lower() if is_dr and word.islower() else title
        if at_end or not has_next:
            return place + dot
        return title if is_dr else place

    return pattern.sub(repl, text)


_CODE_CUES = (
    "ending in",
    "ends in",
    "ending with",
    "last four",
    "last 4 digits",
    "pass code",
    "access code",
    "verification code",
    "security code",
    "confirmation code",
    "promo code",
    "area code",
    "zip code",
    "postal code",
    "code",
    "pin",
    "otp",
    "zip",
    "ext",
    "extension",
    "order",
    "account",
    "acct",
    "ticket",
    "confirmation",
    "reference",
    "ref",
    "invoice",
    "policy",
    "claim",
    "case",
    "tracking",
    "member",
    "membership",
    "routing",
    "serial",
    "booking",
    "reservation",
    "transaction",
    "customer",
    "patient",
    "employee",
    "student",
    "id",
)


def expand_code_cues(text):
    """Digit-spell numbers after code/order/id cues (kCtxIdRe lite)."""
    cue_alt = "|".join(re.escape(c) for c in sorted(_CODE_CUES, key=len, reverse=True))
    pattern = re.compile(
        rf"\b({cue_alt})(?=[\s:#])((?:\s+(?:number|no\.|num\.|id|is|was|code)|\s*[:#])*)"
        r"\s*(\d+(?:[- ]\d{2,})*)(?![\d.,]\d|\w)",
        re.IGNORECASE,
    )

    def repl(m):
        digits = re.sub(r"\D", "", m.group(3))
        return m.group(1) + (m.group(2) or "") + " " + digit_spell(digits)

    return pattern.sub(repl, text)


def expand_letter_digit(text):
    """Split glued letter/digit runs in prose: Q3 -> Q three (handled by number
    expansion after split), B12 -> B twelve, 4K -> four K. Native context rules
    do this via code/alpha-numeric expansion; lite version splits at the
    alpha<->digit boundary for short runs (1-3 letters / 1-10 digits)."""
    # Letter(s) followed by digits: Q3, B12
    text = re.sub(r"\b([A-Za-z]{1,3})(\d{1,10})\b", lambda m: f"{m.group(1)} {m.group(2)}", text)
    # Digits followed by letter(s): 4K, 500ml (units handle known ones first;
    # this runs after units, so leftovers like 4K split here)
    text = re.sub(r"\b(\d+)([A-Za-z]{1,3})\b", lambda m: f"{m.group(1)} {m.group(2)}", text)
    return text


def expand_numbers_pipeline(text, tables, locale="en"):
    """Mirror of EnglishNormaliser::NormalizeNumbers order (lite)."""
    from ._onnx_tables import (
        UNITS_DICT,
        SINGULAR_UNITS,
        UNITS_IRREGULAR,
        UNITS_NO_PLURAL,
        kUnitsPattern,
        kFeetInchesSymRe,
        kFeetInchesWordRe,
        kFractionUnitRe,
    )

    t = re.sub(r"\b(\d+\.\d+)\s?s\b", r"\1 seconds", text)
    t = expand_codes(t)
    t = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", " by ", t)
    t = expand_math(t)
    t = t.replace("\n", " ")
    t = expand_hashtag_numbers(t)
    t = expand_version_numbers(t)
    t = expand_fy(t)
    t = expand_zip(t)
    t = expand_abbrev_year(t)
    # Negative numbers: '-5' -> 'minus five' (ExpandSigns in base pipeline).
    t = re.sub(r"(?<![\w.,])[-−](?=\d)", "minus ", t)
    t = expand_ipv4(t)
    t = remove_commas_in_numbers(expand_large_comma_numbers(t))
    t = expand_fractions(t)
    t = expand_currency(t, locale)
    t = expand_dates(t, locale)
    t = expand_book(t)
    t = expand_roman(t)
    t = expand_phone(t)
    t = expand_code_cues(t)
    t = expand_dr_st(t)
    t = normalise_times(t, locale)
    t = expand_ranges(t)
    units_dict = dict(UNITS_DICT)
    singular = dict(SINGULAR_UNITS)
    irregular = dict(UNITS_IRREGULAR)
    t = expand_units(
        t,
        units_dict,
        singular,
        irregular,
        set(UNITS_NO_PLURAL),
        kUnitsPattern,
        kFeetInchesSymRe[0],
        kFeetInchesWordRe[0],
        kFractionUnitRe[0],
    )
    t = re.sub(r"(?<!\d)(\d+):(\d+)(?!\d)", r"\1 to \2", t)
    t = expand_decimal(t)
    t = expand_ordinal(t)
    t = expand_decade(t)
    t = expand_months(t, locale)
    # Letter/digit splits run BEFORE final number expansion (Q3 -> Q three,
    # 4K -> four K); after units so known unit suffixes are already consumed.
    t = expand_letter_digit(t)
    t = expand_number_plain(t)
    return t


def normalise_english(text, tables=None, locale="en"):
    """Full English normalise entry (mirrors EnglishNormaliser::operator())."""
    from . import _onnx_tables as ft

    t = text or ""
    t = re.sub(r"neuphonic", "new phonic", t)
    t = re.sub(r"Neuphonic", "new phonic", t)
    # mixed glyph fraction spacing: digit followed by fraction glyph -> space
    t = re.sub(r"(?<=[0-9])(?=[½⅓⅔¼¾⅕⅖⅗⅘⅙⅛⅜⅝⅞])", " ", t)
    # abbreviations stage (written-forms/context approximated: spoken-form fixes
    # already covered by symbols/numbers for dictation text)
    t = expand_abbreviations(t, ft.ABBREVIATIONS, ft.SHORTENINGS)
    # ext. -> extension + digit-spelled number (context code cue; lite rule —
    # native also handles bare 'ext' via codes, we cover the dotted form).
    t = re.sub(
        r"\bext\.\s*(\d+)(\.\d+)?",
        lambda m: "extension " + digit_spell(m.group(1)) + ("." if m.group(2) else ""),
        t,
        flags=re.IGNORECASE,
    )
    # Month abbreviations keep no trailing dot before a year (Jan. 2020 ->
    # January 2020): the month expander emits 'January.' from 'Jan.' input.
    t = re.sub(
        r"(January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\.\s+(?=\d)",
        r"\1 ",
        t,
    )
    t = expand_numbers_pipeline(t, ft, locale)
    t = expand_symbols(t)
    t = remove_symbols(t)
    t = expand_acronyms(t)
    # Base pipeline ensures a sentence-final period (sentence_final_ = "."):
    # several expanders (money units etc.) consume a trailing dot.
    t = re.sub(r"\s+", " ", t).strip()
    if t and t[-1] not in ".!?":
        t += "."
    return t
