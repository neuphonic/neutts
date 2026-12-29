"""The text side of the web UI: cutting a script into calls, finding spoken words, captions."""

import html
import re
from typing import NamedTuple

# One call speaks at most 30 seconds, so each piece stays well under that.
MAX_CHARS = 240
MAX_CHARS_CJK = 70
CAPTION_CHARS = 42

_CJK = ("zh", "ja", "ko")
_SENTENCE = re.compile(r".+?(?:[.!?…]+[\"'”’)\]]*(?=\s|$)|[。！？]+[」』”]*|(?=\n)|$)", re.S)
_CLAUSE = re.compile(r".+?(?:[,;:–—](?=\s)|[，、；：]|$)", re.S)
_TOKEN = re.compile(r"[^\s\-–—]+")
_ABBREVIATION = re.compile(r"(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|vs|etc|No|[A-Z])\.$")


_LIST = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?")
_RULE = re.compile(r"\s*(?:(?:[-*_]\s*){3,}|=+|-+)$")
_TABLE_RULE = re.compile(r"\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")


class Piece(NamedTuple):
    start: int  # where it is in the script
    end: int
    new_paragraph: bool


def split(text: str, language: str) -> list[Piece]:
    """The script in pieces that each fit in one call: sentences, or parts of very long ones."""
    limit = MAX_CHARS_CJK if language.split("-")[0] in _CJK else MAX_CHARS
    pieces, new_paragraph = [], False
    for start, end in _sentences(text):
        if "\n" in text[pieces[-1].end if pieces else 0 : start]:
            new_paragraph = True
        for a, b in _fit(text, start, end, limit):
            pieces.append(Piece(a, b, new_paragraph and bool(pieces)))
            new_paragraph = False
    return pieces


def from_markdown(text: str) -> str:
    """The words of a Markdown file that are meant to be read aloud, one paragraph to a line."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n")
    text = re.sub(r"\A---\n.*?\n(?:---|\.\.\.)(?:\n|\Z)", "", text, flags=re.S)  # front matter
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    paragraphs, now, fence = [], [], None

    def end():
        if words := _inline(" ".join(now)):
            paragraphs.append(words)
        now.clear()

    for line in text.split("\n"):
        mark = re.match(r"\s*(?:>\s*)*(`{3,}|~{3,})", line)
        if fence:
            if mark and mark[1].startswith(fence) and not line.strip(" >`~"):
                fence = None
            continue
        if mark:
            end()
            fence = mark[1]
            continue
        line = re.sub(r"^\s*(?:>\s?)+", "", line)
        if not line.strip() or _RULE.match(line) or re.match(r"\s*\[[^\]]+\]:\s", line):
            end()
        elif "|" in line and _TABLE_RULE.match(line):
            continue
        elif line.lstrip().startswith("|"):
            end()
            now.append(", ".join(filter(None, (c.strip() for c in line.strip(" |").split("|")))))
            end()
        elif heading := re.match(r"\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$", line):
            end()
            now.append(heading[1])
            end()
        elif item := _LIST.match(line):
            end()
            now.append(line[item.end() :].strip())
        else:
            now.append(line.strip())
    end()
    return "\n\n".join(paragraphs)


def _inline(text):
    code = []

    def keep(match):
        code.append(match[2].strip())
        return f"\0{len(code) - 1}\0"

    text = re.sub(r"(`+)(.+?)\1", keep, text.replace("\0", ""))
    text = re.sub(r"!\[[^\]]*\](?:\([^)]*\)|\[[^\]]*\])", "", text)  # pictures
    text = re.sub(r"\[\^[^\]]+\]:?", "", text)  # footnotes
    text = re.sub(r"\[([^\]]+)\](?:\([^)]*\)|\[[^\]]*\])", r"\1", text)  # links
    text = re.sub(r"<(?:https?:|mailto:)[^>]*>|</?[a-zA-Z][^>]*>", "", text)
    text = re.sub(r"(?<![\\\w])(\*{1,3}|_{1,3}|~~)(?=\S)(.+?)(?<=[^\s\\])\1(?!\w)", r"\2", text)
    text = re.sub(r"(?<!\\)(\*{1,3}|~~)(?=\S)(.+?)(?<=\S)\1", r"\2", text)
    text = re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", text)
    text = re.sub(r"\0(\d+)\0", lambda m: code[int(m[1])], html.unescape(text))
    return " ".join(text.split())


def _trim(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _spoken(text, start, end):
    return any(c.isalnum() for c in text[start:end])


def _sentences(text):
    held = None  # the start of a sentence that an abbreviation cut
    for match in _SENTENCE.finditer(text):
        start, end = _trim(text, *match.span())
        if start == end:
            continue
        if held is not None and "\n" not in text[held:start]:
            start = held
        held = None
        rest = text[end:]
        if _ABBREVIATION.search(text[start:end]) and rest.strip() and not rest.startswith("\n"):
            held = start
            continue
        if _spoken(text, start, end):
            yield start, end


def _fit(text, start, end, limit):
    if end - start <= limit:
        return [(start, end)]
    parts, a = [], start
    for match in _CLAUSE.finditer(text, start, end):
        b = match.end()
        if b - a > limit and match.start() > a:
            parts.append((a, match.start()))
            a = match.start()
        while b - a > limit:  # no punctuation to cut at: a space, or anywhere in Chinese
            cut = text.rfind(" ", a + 1, a + limit)
            cut = cut if cut > a else a + limit
            parts.append((a, cut))
            a = cut
    parts.append((a, end))
    return [p for p in (_trim(text, *p) for p in parts) if p[0] < p[1] and _spoken(text, *p)]


def _plain(word):
    return "".join(c for c in word.casefold() if c.isalnum())


class Matcher:
    """Finds each spoken word in the script.

    The model says "five dollars" for "$5", so words don't match one to one: a word that isn't
    found close by belongs to the token the reading has reached. Chinese and Japanese come back as
    pinyin and kana, so there the whole piece is the match.
    """

    LOOK_AHEAD = 3

    def __init__(self, text: str, piece: Piece, language: str):
        self._whole = (piece.start, piece.end)
        self._tokens = []
        if language.split("-")[0] not in ("zh", "ja"):
            for match in _TOKEN.finditer(text, piece.start, piece.end):
                if plain := _plain(match.group()):
                    self._tokens.append((plain, match.start(), match.end()))
        self._next = 0

    def find(self, word: str) -> tuple[int, int]:
        if not self._tokens:
            return self._whole
        plain, last = _plain(word), len(self._tokens) - 1
        for i in range(self._next, min(self._next + self.LOOK_AHEAD, last + 1)):
            if self._tokens[i][0] == plain:
                self._next = i + 1
                return self._tokens[i][1:]
        return self._tokens[min(self._next, last)][1:]


def srt(text: str, words: list[dict]) -> str:
    """Captions from words with their time ("start", "end") and place in the text ("from", "to")."""
    cues = []
    for word in words:
        cue = cues[-1] if cues else None
        if cue and (word["from"], word["to"]) == cue["last"]:
            cue["end"] = word["end"]
            continue
        gap = text[cue["to"] : word["from"]] if cue else ""
        ended = cue and text[cue["to"] - 1] in ".!?…。！？"
        if cue and not ended and "\n" not in gap and word["to"] - cue["from"] <= CAPTION_CHARS:
            cue.update(end=word["end"], to=word["to"])
        else:
            cues.append({k: word[k] for k in ("start", "end", "from", "to")})
        cues[-1]["last"] = (word["from"], word["to"])
    blocks = []
    for i, cue in enumerate(cues, 1):
        line = " ".join(text[cue["from"] : cue["to"]].split())
        blocks.append(f"{i}\n{_clock(cue['start'])} --> {_clock(cue['end'])}\n{line}\n")
    return "\n".join(blocks)


def _clock(seconds):
    ms = round(max(seconds, 0) * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
