"""Wrap long string literals in _onnx_tables.py to <=100 cols (flake8 E501).

Splits only at points where the backslash run is even (never inside an
escape sequence), rejoined by implicit concatenation — byte-identical values.
Usage: python wrap_tables.py <tables.py>
"""

import re
import sys


def _safe_split(s, width=96):
    if len(s) <= width:
        return [s]
    chunks = []
    cur = ""
    i = 0
    while i < len(s):
        cur += s[i]
        i += 1
        if len(cur) >= width:
            # backtrack to a safe boundary (even backslash run before cut)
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
    return chunks


def wrap_file(path):
    text = open(path, encoding="utf-8").read()
    lines = text.splitlines()
    out = []
    for line in lines:
        if len(line) <= 100:
            out.append(line)
            continue
        m = re.match(r"^(\w+) = (.+)$", line)
        if not m:
            out.append(line)
            continue
        name, rhs = m.group(1), m.group(2)
        # Only handle simple string/tuple-of-strings assignments.
        try:
            value = eval(rhs, {"__builtins__": {}}, {})
        except Exception:
            out.append(line)
            continue
        if isinstance(value, str):
            parts = _safe_split(value)
            body = "\n".join(f"    {p!r}" for p in parts)
            out.append(f"{name} = (\n{body}\n)")
        elif isinstance(value, tuple) and value and all(isinstance(v, str) for v in value):
            items = []
            for v in value:
                parts = _safe_split(v)
                if len(parts) == 1:
                    items.append(f"    {parts[0]!r},")
                else:
                    joined = " ".join(f"{p!r}" for p in parts)
                    items.append(f"    ({joined}),")
            out.append(f"{name} = (\n" + "\n".join(items) + "\n)")
        else:
            out.append(line)
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")


if __name__ == "__main__":
    wrap_file(sys.argv[1])
    print(f"wrapped {sys.argv[1]}")
