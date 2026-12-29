"""Generate Python tables from english_tables.inc (upstream C++ data).

Parses AbbreviationSpec / StringPair / PatternSpec entries and emits
frontend_tables.py. Run after upstream table changes:
    python gen_tables.py --inc <english_tables.inc> --out frontend_tables.py
"""

import argparse
import re


def _unescape_u16(s):
    """Decode a C++ u"..." body (handles \\uXXXX, \\n, \\\", \\\\ etc.)."""

    def repl(m):
        esc = m.group(1)
        if esc.startswith("u"):
            return chr(int(esc[1:], 16))
        if esc == "n":
            return "\n"
        if esc == "t":
            return "\t"
        if esc == "r":
            return "\r"
        return esc

    return re.sub(r"\\(u[0-9a-fA-F]{4}|.)", repl, s)


_STR_RE = re.compile(r'u"((?:[^"\\]|\\.)*)"')


def _strings_in(text):
    return [_unescape_u16(m.group(1)) for m in _STR_RE.finditer(text)]


def _split_top_level_commas(text):
    """Split on commas not inside () [] {} or strings."""
    parts = []
    depth = 0
    cur = []
    in_str = False
    esc = False
    for ch in text:
        if in_str:
            cur.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            cur.append(ch)
        elif ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return [p.strip() for p in parts if p.strip()]


def _extract_block(text, decl_name):
    """Return the brace body of `decl_name[] = { ... }`."""
    idx = text.rfind(decl_name)
    if idx < 0:
        return ""
    brace = text.index("{", idx)
    depth = 0
    in_str = False
    esc = False
    for i in range(brace, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1 : i]
    return ""


def _parse_abbrev_specs(block):
    """{u"pat", flags, u"repl", kind} entries -> (pattern, replacement, kind)."""
    out = []
    for entry in _split_top_level_commas(block):
        if not entry.startswith("{"):
            continue
        fields = _split_top_level_commas(entry.strip("{}"))
        strs = _strings_in(entry)
        if len(strs) < 2:
            continue
        kind = 0
        # kind is the last integer field after the replacement string.
        for tok in reversed(fields):
            tok = tok.strip()
            if re.fullmatch(r"\d+", tok):
                kind = int(tok)
                break
        out.append((strs[0], strs[1], kind))
    return out


def _parse_string_pairs(block):
    out = []
    for entry in _split_top_level_commas(block):
        if not entry.startswith("{"):
            continue
        strs = _strings_in(entry)
        if len(strs) >= 2:
            out.append((strs[0], strs[1]))
    return out


def _parse_str_arrays(block):
    return _strings_in(block)


def _parse_pattern_specs(text, name):
    """PatternSpec kName = {u"regex", flags}; -> (regex, flags_str)."""
    m = re.search(re.escape(name) + r"\s*=\s*\{", text)
    if not m:
        return None
    brace = text.index("{", m.start())
    depth = 0
    in_str = False
    esc = False
    for i in range(brace, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                body = text[brace + 1 : i]
                strs = _strings_in(body)
                flags_m = re.search(r",\s*([^,{}]+)\s*$", body)
                flags = flags_m.group(1).strip() if flags_m else "0"
                return (strs[0] if strs else "", flags)
    return None


def _parse_const_str(text, name):
    m = re.search(re.escape(name) + r"\s*=\s*u", text)
    if not m:
        return None
    # find the string literal starting at m's u"
    start = text.index('u"', m.start())
    body = _STR_RE.match(text, start)
    return _unescape_u16(body.group(1)) if body else None


def _wrap_literal(s, width=84):
    """Split a string value into implicit-concat chunks (escape-aware)."""
    if len(s) <= width:
        return repr(s)
    chunks = []
    cur = ""
    i = 0
    while i < len(s):
        cur += s[i]
        i += 1
        if len(cur) >= width:
            for back in range(min(len(cur), 12)):
                cut = len(cur) - back
                bs = 0
                j = cut - 1
                while j >= 0 and cur[j] == "\\":
                    bs += 1
                    j -= 1
                if bs % 2 == 0:
                    chunks.append(cur[:cut])
                    cur = cur[cut:]
                    break
            else:
                chunks.append(cur)
                cur = ""
    if cur:
        chunks.append(cur)
    return "(" + " ".join(repr(c) for c in chunks) + ")"


def _emit(name, val):
    """Emit `NAME = <value>` with long strings wrapped (flake8 E501-safe)."""
    if isinstance(val, str):
        return f"{name} = {_wrap_literal(val)}"
    if isinstance(val, tuple) and val and all(isinstance(v, str) for v in val):
        inner = ", ".join(_wrap_literal(v) if len(v) > 92 else repr(v) for v in val)
        return f"{name} = ({inner})"
    return f"{name} = {val!r}"


def generate(inc_path):
    text = open(inc_path, encoding="utf-8").read()

    tables = {}
    tables["ABBREVIATIONS"] = _parse_abbrev_specs(_extract_block(text, "kAbbreviations[]"))
    tables["SHORTENINGS"] = _parse_abbrev_specs(_extract_block(text, "kShortenings[]"))
    tables["UNITS_DICT"] = _parse_string_pairs(_extract_block(text, "kUnitsDict[]"))
    tables["SINGULAR_UNITS"] = _parse_string_pairs(_extract_block(text, "kSingularUnits[]"))
    tables["UNITS_IRREGULAR"] = _parse_string_pairs(_extract_block(text, "kUnitsIrregular[]"))
    tables["UNITS_NO_PLURAL"] = _parse_str_arrays(_extract_block(text, "kUnitsNoPlural[]"))
    tables["CTX_WEEKDAYS"] = _parse_string_pairs(_extract_block(text, "kCtxWeekdays[]"))
    tables["CTX_FULL_WEEKDAYS"] = _parse_str_arrays(_extract_block(text, "kCtxFullWeekdays[]"))
    tables["CTX_MONTHS"] = _parse_str_arrays(_extract_block(text, "kCtxMonths[]"))
    tables["CTX_MONTH_NAMES"] = _parse_str_arrays(_extract_block(text, "kCtxMonthNames[]"))
    tables["CTX_ORDINALS"] = _parse_str_arrays(_extract_block(text, "kCtxOrdinals[]"))
    tables["CTX_DATE_CUES"] = _parse_str_arrays(_extract_block(text, "kCtxDateCues[]"))
    tables["CTX_RATIO_CUES"] = _parse_str_arrays(_extract_block(text, "kCtxRatioCues[]"))
    tables["CTX_ALWAYS"] = _parse_string_pairs(_extract_block(text, "kCtxAlways[]"))
    tables["CTX_KEYS"] = _parse_string_pairs(_extract_block(text, "kCtxKeys[]"))
    tables["WF_DOLLARS"] = _parse_string_pairs(_extract_block(text, "kWfDollars[]"))
    tables["WF_SHORT_UNIT"] = _parse_string_pairs(_extract_block(text, "kWfShortUnit[]"))
    tables["WF_EXT_WORDS"] = _parse_string_pairs(_extract_block(text, "kWfExtWords[]"))
    tables["WF_TEENS"] = _parse_str_arrays(_extract_block(text, "kWfTeens[]"))
    tables["WF_TENS"] = _parse_str_arrays(_extract_block(text, "kWfTens[]"))

    patterns = {}
    for name in [
        "kUnitsPattern",
        "kCtxStreetTypes",
        "kCtxModifier",
        "kCodeRe",
        "kNumSuffixRe",
        "kDimensionRe",
        "kCodeYearRe",
        "kFyRe",
        "kZipRe",
        "kRatioRe",
        "kAbbrevYearRe",
        "kDecimalSecondsRe",
        "kIpv4Re",
        "kMathOpRe",
        "kRomanRe",
        "kTimeRangeRe",
        "kMonthDayRangeRe",
        "kMonthToMonthRe",
    ]:
        val = _parse_const_str(text, name)
        if val is None:
            val = _parse_pattern_specs(text, name)
        patterns[name] = val
    pattern_specs = {}
    for name in [
        "kFeetInchesSymRe",
        "kFeetInchesWordRe",
        "kFractionUnitRe",
        "kCtxComboRe",
        "kCtxGlyphComboRe",
        "kCtxIdRe",
        "kCtxStrongRe",
        "kWfScoreCueRe",
        "kWfShortRangeRe",
        "kWfCountedRe",
        "kWfNotRangeAfterRe",
        "kWfNotRangeBeforeRe",
        "kWfHoursBeforeRe",
        "kWfHoursAfterRe",
        "kWfYearRangeRe",
        "kWfIdBeforeRe",
        "kWfMonthBeforeRe",
        "kWfDayRangeRe",
        "kWfBetweenRe",
        "kWfDottedTimeRe",
        "kWfNotClockRe",
        "kWfAfterMidnightRe",
        "kWfDottedWindowRe",
        "kWfWindowCueRe",
        "kWfExpiryRe",
        "kWfCardRe",
        "kWfHoursMinutesRe",
        "kWfHoursOnlyRe",
        "kWfDurationRe",
        "kWfClockRe",
        "kWfClockDashRe",
        "kWfLengthAfterRe",
        "kWfLabelHashRe",
        "kWfVRe",
        "kWfVersionRe",
        "kWfBigRe",
        "kWfBareBnRe",
        "kWfDollarRe",
        "kWfCentRe",
        "kWfOneDecimalRe",
        "kWfSharedBigRe",
        "kWfScaleRe",
        "kWfMetersRe",
        "kWfVolumeRe",
        "kWfEstablishedRe",
        "kWfEstimatedRe",
        "kWfPoRe",
        "kWfCodeCueRe",
        "kWfWordCodeRe",
        "kWfNotWordRe",
        "kWfFileRe",
    ]:
        pattern_specs[name] = _parse_pattern_specs(text, name)

    out = [
        '"""Generated from upstream english_tables.inc by gen_tables.py. Do not edit by hand.',
        "Regenerate: python gen_tables.py --inc <path> --out frontend_tables.py",
        '"""',
        "",
    ]
    for name, val in tables.items():
        out.append(_emit(name, val))
        out.append("")
    out.append("# --- pattern constants (regex strings verbatim from upstream) ---")
    for name, val in patterns.items():
        out.append(_emit(name, val))
    out.append("# --- PatternSpec (regex, flags) ---")
    for name, val in pattern_specs.items():
        out.append(_emit(name, val))
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inc", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    content = generate(args.inc)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"wrote {args.out} ({len(content.splitlines())} lines)")


if __name__ == "__main__":
    main()
