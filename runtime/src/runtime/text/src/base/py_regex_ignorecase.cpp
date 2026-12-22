#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <unicode/uniset.h>

#include "base/py_ignorecase_data.h"
#include "base/py_regex_sets.h"
#include "normaliser/base/PyUnicode.h"

namespace normaliser::py {

namespace {

constexpr UChar32 kMaxCp = 0x10FFFF;

UChar32 SreLower(UChar32 c) {
  const auto* b = data::kSreLower;
  const auto* e = b + data::kSreLowerSize;
  auto it = std::lower_bound(b, e, static_cast<uint32_t>(c),
                             [](const data::CodePointPair& p, uint32_t v) { return p.from < v; });
  return (it != e && it->from == static_cast<uint32_t>(c)) ? static_cast<UChar32>(it->to) : c;
}

UChar32 SreUpper(UChar32 c) {
  const auto* b = data::kSreUpper;
  const auto* e = b + data::kSreUpperSize;
  auto it = std::lower_bound(b, e, static_cast<uint32_t>(c),
                             [](const data::CodePointPair& p, uint32_t v) { return p.from < v; });
  return (it != e && it->from == static_cast<uint32_t>(c)) ? static_cast<UChar32>(it->to) : c;
}

bool SreCased(UChar32 c) {
  const auto* b = data::kSreCased;
  const auto* e = b + data::kSreCasedSize;
  auto it = std::upper_bound(b, e, static_cast<uint32_t>(c),
                             [](uint32_t v, const data::CodePointRange& r) { return v < r.lo; });
  if (it == b) return false;
  --it;
  return static_cast<uint32_t>(c) <= it->hi;
}

std::vector<UChar32> Extra(UChar32 lo) {
  std::vector<UChar32> out;
  for (size_t i = 0; i < data::kSreExtraCasesSize; ++i) {
    if (data::kSreExtraCases[i].from == static_cast<uint32_t>(lo)) {
      out.push_back(static_cast<UChar32>(data::kSreExtraCases[i].to));
    }
  }
  return out;
}

const icu::UnicodeSet& SetFromRanges(const data::CodePointRange* r, size_t n) {

  auto* s = new icu::UnicodeSet();
  for (size_t i = 0; i < n; ++i) s->add(static_cast<UChar32>(r[i].lo), static_cast<UChar32>(r[i].hi));
  s->freeze();
  return *s;
}

const icu::UnicodeSet& WordSet() {
  static const icu::UnicodeSet& s = SetFromRanges(data::kReWord, data::kReWordSize);
  return s;
}
const icu::UnicodeSet& DigitSet() {
  static const icu::UnicodeSet& s = SetFromRanges(data::kReDigit, data::kReDigitSize);
  return s;
}
const icu::UnicodeSet& SpaceSet() {
  static const icu::UnicodeSet& s = SetFromRanges(data::kReSpace, data::kReSpaceSize);
  return s;
}

icu::UnicodeSet PreimageOfLower(const icu::UnicodeSet& v) {
  icu::UnicodeSet s;
  s.addAll(v);
  for (size_t i = 0; i < data::kSreLowerSize; ++i) {
    UChar32 x = static_cast<UChar32>(data::kSreLower[i].from);
    if (v.contains(static_cast<UChar32>(data::kSreLower[i].to))) {
      s.add(x);
    } else {
      s.remove(x);
    }
  }
  return s;
}

icu::UnicodeSet PreimageOfUpper(const icu::UnicodeSet& v) {
  icu::UnicodeSet s;
  s.addAll(v);
  for (size_t i = 0; i < data::kSreUpperSize; ++i) {
    UChar32 y = static_cast<UChar32>(data::kSreUpper[i].from);
    if (v.contains(static_cast<UChar32>(data::kSreUpper[i].to))) {
      s.add(y);
    } else {
      s.remove(y);
    }
  }
  return s;
}

icu::UnicodeString SetPattern(const icu::UnicodeSet& s) { return detail::SetPattern(s); }

[[noreturn]] void Unsupported(const icu::UnicodeString& p, const char* what) {
  std::string u8;
  p.toUTF8String(u8);
  throw std::invalid_argument(std::string("py::TranslateRegex(IGNORECASE): ") + what + " in pattern: " + u8);
}

bool IsHex(UChar32 c) {
  return (c >= u'0' && c <= u'9') || (c >= u'a' && c <= u'f') || (c >= u'A' && c <= u'F');
}
bool IsOct(UChar32 c) { return c >= u'0' && c <= u'7'; }

enum class Cat { kWord, kNotWord, kDigit, kNotDigit, kSpace, kNotSpace };

icu::UnicodeSet CatSet(Cat c) {

  icu::UnicodeSet s;
  switch (c) {
    case Cat::kWord: case Cat::kNotWord: s.addAll(WordSet()); break;
    case Cat::kDigit: case Cat::kNotDigit: s.addAll(DigitSet()); break;
    case Cat::kSpace: case Cat::kNotSpace: s.addAll(SpaceSet()); break;
  }
  if (c == Cat::kNotWord || c == Cat::kNotDigit || c == Cat::kNotSpace) s.complement(0, kMaxCp);
  return s;
}

struct Escape {
  enum Kind { kLiteral, kCategory, kOther } kind = kOther;
  UChar32 cp = 0;
  Cat cat = Cat::kWord;
};

int32_t ParseEscape(const icu::UnicodeString& p, int32_t i, bool in_class, Escape& out) {
  if (i + 1 >= p.length()) Unsupported(p, "trailing backslash");
  UChar32 n = p.char32At(i + 1);
  int32_t j = i + 1 + U16_LENGTH(n);
  out.kind = Escape::kLiteral;
  switch (n) {
    case u'w': out.kind = Escape::kCategory; out.cat = Cat::kWord; return j;
    case u'W': out.kind = Escape::kCategory; out.cat = Cat::kNotWord; return j;
    case u'd': out.kind = Escape::kCategory; out.cat = Cat::kDigit; return j;
    case u'D': out.kind = Escape::kCategory; out.cat = Cat::kNotDigit; return j;
    case u's': out.kind = Escape::kCategory; out.cat = Cat::kSpace; return j;
    case u'S': out.kind = Escape::kCategory; out.cat = Cat::kNotSpace; return j;
    case u'a': out.cp = 0x07; return j;
    case u'f': out.cp = 0x0C; return j;
    case u'n': out.cp = 0x0A; return j;
    case u'r': out.cp = 0x0D; return j;
    case u't': out.cp = 0x09; return j;
    case u'v': out.cp = 0x0B; return j;
    case u'b':
      if (in_class) { out.cp = 0x08; return j; }
      out.kind = Escape::kOther;
      return j;
    case u'x': case u'u': case u'U': {
      int32_t width = n == u'x' ? 2 : n == u'u' ? 4 : 8;
      UChar32 v = 0;
      for (int32_t k = 0; k < width; ++k) {
        if (j + k >= p.length() || !IsHex(p.charAt(j + k))) Unsupported(p, "bad \\x/\\u/\\U escape");
        UChar c = p.charAt(j + k);
        v = v * 16 + (c <= u'9' ? c - u'0' : (c | 0x20) - u'a' + 10);
      }
      out.cp = v;
      return j + width;
    }
    case u'N': Unsupported(p, "\\N{...} escape");
    default: break;
  }
  if (n == u'0' || (IsOct(n) && j + 1 < p.length() && IsOct(p.charAt(j)) && IsOct(p.charAt(j + 1)))) {

    UChar32 v = 0;
    int32_t k = i + 1;
    int32_t maxLen = 3;
    while (k < p.length() && maxLen > 0 && IsOct(p.charAt(k))) {
      v = v * 8 + (p.charAt(k) - u'0');
      ++k;
      --maxLen;
    }
    out.cp = v;
    return k;
  }
  if (n >= u'1' && n <= u'9') {
    if (in_class) Unsupported(p, "bad escape (digit) in class");
    out.kind = Escape::kOther;
    return j;
  }
  if ((n >= u'a' && n <= u'z') || (n >= u'A' && n <= u'Z')) {
    if (n == u'A' || n == u'B' || n == u'Z') {
      if (in_class) Unsupported(p, "bad escape in class");
      out.kind = Escape::kOther;
      return j;
    }
    Unsupported(p, "unknown escape");
  }
  out.cp = n;
  return j;
}

const std::unordered_map<UChar32, std::vector<UChar32>>& LowerPreimages() {
  static const auto* m = [] {
    auto* r = new std::unordered_map<UChar32, std::vector<UChar32>>();
    for (size_t i = 0; i < data::kSreLowerSize; ++i) {
      (*r)[static_cast<UChar32>(data::kSreLower[i].to)].push_back(static_cast<UChar32>(data::kSreLower[i].from));
    }
    return r;
  }();
  return *m;
}

icu::UnicodeSet LiteralSet(UChar32 c) {
  UChar32 lo = SreLower(c);
  std::vector<UChar32> v{lo};
  for (UChar32 k : Extra(lo)) v.push_back(k);
  auto inV = [&](UChar32 x) { return std::find(v.begin(), v.end(), x) != v.end(); };
  const auto& pre = LowerPreimages();
  icu::UnicodeSet s;
  for (UChar32 y : v) {
    UChar32 ly = SreLower(y);
    if (ly == y || inV(ly)) s.add(y);
    auto it = pre.find(y);
    if (it != pre.end()) {
      for (UChar32 x : it->second) s.add(x);
    }
  }
  return s;
}

struct ClassItems {
  bool negate = false;
  std::vector<UChar32> lits;
  std::vector<std::pair<UChar32, UChar32>> ranges;
  std::vector<Cat> cats;
};

icu::UnicodeSet ClassSet(const ClassItems& c) {
  bool hascased = false;
  for (UChar32 l : c.lits) hascased = hascased || SreCased(l);
  for (auto [lo, hi] : c.ranges) {
    for (UChar32 x = lo; x <= hi && !hascased; ++x) hascased = SreCased(x);
  }
  icu::UnicodeSet result;
  if (!hascased) {
    for (UChar32 l : c.lits) result.add(l);
    for (auto [lo, hi] : c.ranges) result.add(lo, hi);
    for (Cat cat : c.cats) result.addAll(CatSet(cat));
  } else {

    icu::UnicodeSet v;
    auto addLowered = [&v](UChar32 x) -> bool {
      UChar32 lo = SreLower(x);
      if (lo > 0xFFFF) return false;
      v.add(lo);
      for (UChar32 k : Extra(lo)) v.add(k);
      return true;
    };
    for (UChar32 l : c.lits) {
      if (!addLowered(l)) v.add(SreLower(l));
    }
    icu::UnicodeSet tailRanges;
    for (auto [lo, hi] : c.ranges) {
      bool overflow = false;
      for (UChar32 x = lo; x <= hi; ++x) {
        if (!addLowered(x)) { overflow = true; break; }
      }
      if (overflow) tailRanges.add(lo, hi);
    }
    for (Cat cat : c.cats) v.addAll(CatSet(cat));
    if (!tailRanges.isEmpty()) {
      v.addAll(tailRanges);
      v.addAll(PreimageOfUpper(tailRanges));
    }
    result = PreimageOfLower(v);
  }
  if (c.negate) result.complement(0, kMaxCp);

  result.remove(0xD800, 0xDFFF);
  return result;
}

int32_t ParseClass(const icu::UnicodeString& p, int32_t i, ClassItems& out) {
  ++i;
  if (i < p.length() && p.charAt(i) == u'^') {
    out.negate = true;
    ++i;
  }
  bool first = true;
  while (true) {
    if (i >= p.length()) Unsupported(p, "unterminated character set");
    UChar32 c = p.char32At(i);
    if (c == u']' && !first) return i + 1;
    first = false;

    Escape lhs;
    int32_t next;
    if (c == u'\\') {
      next = ParseEscape(p, i,  true, lhs);
    } else {
      lhs.kind = Escape::kLiteral;
      lhs.cp = c;
      next = i + U16_LENGTH(c);
    }
    if (lhs.kind == Escape::kCategory) {
      out.cats.push_back(lhs.cat);
      i = next;
      if (i < p.length() && p.charAt(i) == u'-' && i + 1 < p.length() && p.charAt(i + 1) != u']') {
        Unsupported(p, "bad character range (category on the left)");
      }
      continue;
    }
    if (lhs.kind != Escape::kLiteral) Unsupported(p, "unsupported escape in class");

    if (next < p.length() && p.charAt(next) == u'-' && next + 1 < p.length() && p.charAt(next + 1) != u']') {
      int32_t k = next + 1;
      UChar32 hc = p.char32At(k);
      Escape rhs;
      int32_t after;
      if (hc == u'\\') {
        after = ParseEscape(p, k, true, rhs);
      } else {
        rhs.kind = Escape::kLiteral;
        rhs.cp = hc;
        after = k + U16_LENGTH(hc);
      }
      if (rhs.kind != Escape::kLiteral) Unsupported(p, "bad character range (category on the right)");
      if (rhs.cp < lhs.cp) Unsupported(p, "bad character range (reversed)");
      out.ranges.emplace_back(lhs.cp, rhs.cp);
      i = after;
      continue;
    }
    out.lits.push_back(lhs.cp);
    i = next;
  }
}

bool At(const icu::UnicodeString& p, int32_t i, const char16_t* lit) {
  icu::UnicodeString l(lit);
  return p.tempSubString(i, l.length()) == l;
}

bool IsRegexMeta(UChar32 c) {
  switch (c) {
    case u'.': case u'^': case u'$': case u'*': case u'+': case u'?':
    case u'{': case u'}': case u'|': case u'(': case u')': case u'[': case u']':
      return true;
    default:
      return false;
  }
}

int LiteralWordness(UChar32 cp, bool ic) {
  icu::UnicodeSet s;
  if (ic && SreCased(cp)) s = LiteralSet(cp);
  else s.add(cp);
  return detail::Wordness(s);
}

int SetWordness(const icu::UnicodeSet& s, bool ic) {
  if (!ic) return detail::Wordness(s);
  if (s.size() > 4096) return -1;
  icu::UnicodeSet closed;
  for (int32_t r = 0; r < s.getRangeCount(); ++r) {
    for (UChar32 c = s.getRangeStart(r); c <= s.getRangeEnd(r); ++c) {
      if (SreCased(c)) closed.addAll(LiteralSet(c));
      else closed.add(c);
    }
  }
  return detail::Wordness(closed);
}

int MandatoryLiteralWordness(const icu::UnicodeString& p, int32_t j, bool ic) {
  if (j >= p.length()) return -1;
  UChar32 c = p.char32At(j);
  UChar32 cp;
  int32_t k;
  if (c == u'\\') {
    Escape e;
    k = ParseEscape(p, j,  false, e);
    if (e.kind != Escape::kLiteral) return -1;
    cp = e.cp;
  } else if (IsRegexMeta(c)) {
    return -1;
  } else {
    cp = c;
    k = j + U16_LENGTH(c);
  }
  if (k < p.length()) {
    UChar q = p.charAt(k);
    if (q == u'?' || q == u'*' || q == u'{') return -1;
  }
  return LiteralWordness(cp, ic);
}

}

icu::UnicodeString TranslateRegex(const icu::UnicodeString& python_pattern);

icu::UnicodeString TranslateRegex(const icu::UnicodeString& p, uint32_t py_flags) {
  bool ic = (py_flags & kIgnoreCase) != 0;
  if (!ic && p.indexOf(u"(?i") < 0 && p.indexOf(u"(?-i") < 0) return TranslateRegex(p);

  const icu::UnicodeString& W = ReWordSet();
  icu::UnicodeString out;
  std::vector<bool> stack;

  int prevWord = -1;
  for (int32_t i = 0; i < p.length();) {
    UChar32 c = p.char32At(i);
    const int prev = prevWord;
    prevWord = -1;
    if (c == u'\\') {
      Escape e;
      int32_t j = ParseEscape(p, i,  false, e);
      UChar32 n = p.char32At(i + 1);
      if (e.kind == Escape::kCategory) {
        out += SetPattern(CatSet(e.cat));
      } else if (e.kind == Escape::kOther) {
        if (n == u'b' || n == u'B') {
          const bool nonBoundary = n == u'B';
          int next = MandatoryLiteralWordness(p, j, ic);
          if (next < 0) {

            if (auto first = detail::ContinuationFirstSet(p, j)) next = SetWordness(*first, ic);
          }
          icu::UnicodeString shortcut = detail::BoundaryShortcut(nonBoundary, prev, next, W);
          if (shortcut.isEmpty()) {
            shortcut = nonBoundary ? detail::FullNonBoundary(W) : detail::FullBoundary(W);
          }
          out += shortcut;
        } else if (n == u'Z') {
          out += u"\\z";
        } else if (n == u'A') {
          out += u"\\A";
        } else {
          if (ic) Unsupported(p, "backreference under IGNORECASE");
          out += p.tempSubString(i, j - i);
        }
      } else if (ic && SreCased(e.cp)) {
        out += SetPattern(LiteralSet(e.cp));
        prevWord = LiteralWordness(e.cp, ic);
      } else {

        icu::UnicodeSet one(e.cp, e.cp);
        out += SetPattern(one);
        prevWord = LiteralWordness(e.cp, ic);
      }
      i = j;
      continue;
    }
    if (c == u'[') {
      ClassItems items;
      int32_t j = ParseClass(p, i, items);
      if (ic) {
        out += SetPattern(ClassSet(items));
      } else {

        icu::UnicodeSet s;
        for (UChar32 l : items.lits) s.add(l);
        for (auto [lo, hi] : items.ranges) s.add(lo, hi);
        for (Cat cat : items.cats) s.addAll(CatSet(cat));
        if (items.negate) s.complement(0, kMaxCp);
        s.remove(0xD800, 0xDFFF);
        out += SetPattern(s);
      }
      i = j;
      continue;
    }
    if (c == u'(') {
      if (!At(p, i, u"(?")) {
        stack.push_back(ic);
        out += u"(";
        ++i;
        continue;
      }
      if (At(p, i, u"(?P<")) {
        int32_t close = p.indexOf(u'>', i);
        if (close < 0) Unsupported(p, "unterminated group name");
        out += u"(?<" + p.tempSubString(i + 4, close - i - 4) + u">";
        stack.push_back(ic);
        i = close + 1;
        continue;
      }
      if (At(p, i, u"(?P=")) {
        if (ic) Unsupported(p, "named backreference under IGNORECASE");
        int32_t close = p.indexOf(u')', i);
        out += u"\\k<" + p.tempSubString(i + 4, close - i - 4) + u">";
        i = close + 1;
        continue;
      }
      if (At(p, i, u"(?#")) {
        int32_t close = p.indexOf(u')', i);
        if (close < 0) Unsupported(p, "unterminated comment");
        i = close + 1;
        continue;
      }
      static const char16_t* kGroupPrefixes[] = {u"(?:", u"(?=", u"(?!", u"(?<=", u"(?<!"};
      bool matched = false;
      for (const char16_t* pre : kGroupPrefixes) {
        int32_t len = static_cast<int32_t>(std::char_traits<char16_t>::length(pre));
        if (At(p, i, pre)) {
          out += icu::UnicodeString(pre);
          stack.push_back(ic);
          i += len;
          matched = true;
          break;
        }
      }
      if (matched) continue;

      int32_t k = i + 2;
      icu::UnicodeString on, off;
      bool minus = false;
      while (k < p.length() && p.charAt(k) != u')' && p.charAt(k) != u':') {
        UChar f = p.charAt(k);
        if (f == u'-') {
          minus = true;
        } else if (f == u'i' || f == u'm' || f == u's' || f == u'x' || f == u'a' || f == u'u' || f == u'L') {
          (minus ? off : on).append(f);
        } else {
          Unsupported(p, "unknown group construct");
        }
        ++k;
      }
      if (k >= p.length()) Unsupported(p, "unterminated flag group");
      if (on.indexOf(u'x') >= 0 || off.indexOf(u'x') >= 0) Unsupported(p, "verbose flag");
      if (on.indexOf(u'a') >= 0 || on.indexOf(u'L') >= 0) Unsupported(p, "ASCII/LOCALE flag");
      const bool turnsOn = on.indexOf(u'i') >= 0;
      const bool turnsOff = off.indexOf(u'i') >= 0;
      on.findAndReplace(u"i", u"");
      on.findAndReplace(u"u", u"");
      icu::UnicodeString offRest(off);
      offRest.findAndReplace(u"i", u"");
      if (p.charAt(k) == u')') {

        if (turnsOn) ic = true;
        if (turnsOff) ic = false;
        if (!on.isEmpty() || !offRest.isEmpty()) {
          out += u"(?" + on + (offRest.isEmpty() ? u"" : u"-" + offRest) + u")";
        }
      } else {
        stack.push_back(ic);
        if (turnsOn) ic = true;
        if (turnsOff) ic = false;
        out += u"(?" + on + (offRest.isEmpty() ? u"" : u"-" + offRest) + u":";
      }
      i = k + 1;
      continue;
    }
    if (c == u')') {
      if (stack.empty()) Unsupported(p, "unbalanced parenthesis");
      ic = stack.back();
      stack.pop_back();
      out += u")";
      ++i;
      continue;
    }
    if (ic && !IsRegexMeta(c) && SreCased(c)) {
      out += SetPattern(LiteralSet(c));
    } else {
      out.append(c);
    }
    if (!IsRegexMeta(c)) prevWord = LiteralWordness(c, ic);
    i += U16_LENGTH(c);
  }
  return out;
}

IcuRegex CompileRegex(const icu::UnicodeString& python_pattern, uint32_t py_flags) {
  IcuRegex re(TranslateRegex(python_pattern, py_flags), kRegexFlags);

  if ((py_flags & kIgnoreCase) == 0) {
    re.SetRequiredLiteral(RequiredLiteral(python_pattern));
    re.SetFirstSet(FirstCharSet(python_pattern));
  }
  return re;
}

}
