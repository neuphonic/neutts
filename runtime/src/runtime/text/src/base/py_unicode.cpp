#include "normaliser/base/PyUnicode.h"

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <vector>

#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/uniset.h>

#include "base/py_regex_sets.h"
#include "base/py_unicode_data.h"

namespace normaliser::py {

namespace {

bool InRanges(const data::CodePointRange* r, size_t n, UChar32 c) {
  if (c < 0) return false;
  uint32_t u = static_cast<uint32_t>(c);
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (u < r[mid].lo) hi = mid;
    else if (u > r[mid].hi) lo = mid + 1;
    else return true;
  }
  return false;
}

const char* LookupMap(const data::CaseMapEntry* m, size_t n, UChar32 c) {
  uint32_t u = static_cast<uint32_t>(c);
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (u < m[mid].cp) hi = mid;
    else if (u > m[mid].cp) lo = mid + 1;
    else return m[mid].utf8;
  }
  return nullptr;
}

icu::UnicodeString SetExpression(const data::CodePointRange* r, size_t n) {
  icu::UnicodeString out(u"[");
  auto hex = [](uint32_t c) {
    char buf[16];
    snprintf(buf, sizeof buf, "\\x{%X}", c);
    return icu::UnicodeString(buf, -1, icu::UnicodeString::kInvariant);
  };
  for (size_t i = 0; i < n; ++i) {
    out += hex(r[i].lo);
    if (r[i].hi != r[i].lo) {
      out += u"-";
      out += hex(r[i].hi);
    }
  }
  out += u"]";
  return out;
}

icu::UnicodeString Negated(const icu::UnicodeString& set) {
  return u"[^" + set + u"]";
}

template <typename Pred>
bool AllChars(const icu::UnicodeString& s, Pred p) {
  for (int32_t i = 0; i < s.length();) {
    UChar32 c = s.char32At(i);
    if (!p(c)) return false;
    i += U16_LENGTH(c);
  }
  return true;
}

void AppendMapped(icu::UnicodeString& out, UChar32 c, const data::CaseMapEntry* m, size_t n) {
  if (const char* mapped = LookupMap(m, n, c)) {
    out += icu::UnicodeString::fromUTF8(mapped);
  } else {
    out.append(c);
  }
}

bool IsFinalSigma(const icu::UnicodeString& s, int32_t i) {
  int32_t j = i;
  UChar32 c = 0;
  bool found = false;
  while (j > 0) {
    c = s.char32At(j - 1);
    j -= U16_LENGTH(c);
    if (!IsCaseIgnorable(c)) {
      found = true;
      break;
    }
  }
  bool final_sigma = found && IsCased(c);
  if (final_sigma) {
    int32_t k = i + 1;
    bool hit = false;
    while (k < s.length()) {
      c = s.char32At(k);
      k += U16_LENGTH(c);
      if (!IsCaseIgnorable(c)) {
        hit = true;
        break;
      }
    }
    final_sigma = !hit || !IsCased(c);
  }
  return final_sigma;
}

void LowerInto(icu::UnicodeString& out, const icu::UnicodeString& s, int32_t from) {
  for (int32_t i = from; i < s.length();) {
    UChar32 c = s.char32At(i);
    if (c == 0x03A3) {
      out.append(static_cast<UChar32>(IsFinalSigma(s, i) ? 0x03C2 : 0x03C3));
    } else {
      AppendMapped(out, c, data::kLowerMap, data::kLowerMapSize);
    }
    i += U16_LENGTH(c);
  }
}

}

#define NORMALISER_PY_PRED(fn, table) \
  bool fn(UChar32 c) { return InRanges(data::k##table, data::k##table##Size, c); }
NORMALISER_PY_PRED(IsReWord, ReWord)
NORMALISER_PY_PRED(IsReDigit, ReDigit)
NORMALISER_PY_PRED(IsReSpace, ReSpace)
NORMALISER_PY_PRED(IsAlpha, Alpha)
NORMALISER_PY_PRED(IsAlnum, Alnum)
NORMALISER_PY_PRED(IsStrDigit, StrDigit)
NORMALISER_PY_PRED(IsUpper, Upper)
NORMALISER_PY_PRED(IsLower, Lower)
NORMALISER_PY_PRED(IsTitle, Title)
NORMALISER_PY_PRED(IsCased, Cased)
NORMALISER_PY_PRED(IsCaseIgnorable, CaseIgnorable)
#undef NORMALISER_PY_PRED

bool StrIsUpper(const icu::UnicodeString& s) {

  bool cased = false;
  for (int32_t i = 0; i < s.length();) {
    UChar32 c = s.char32At(i);
    if (IsLower(c) || IsTitle(c)) return false;
    if (!cased && IsUpper(c)) cased = true;
    i += U16_LENGTH(c);
  }
  return cased;
}

bool StrIsLower(const icu::UnicodeString& s) {
  bool cased = false;
  for (int32_t i = 0; i < s.length();) {
    UChar32 c = s.char32At(i);
    if (IsUpper(c) || IsTitle(c)) return false;
    if (!cased && IsLower(c)) cased = true;
    i += U16_LENGTH(c);
  }
  return cased;
}

bool StrIsAlpha(const icu::UnicodeString& s) { return !s.isEmpty() && AllChars(s, IsAlpha); }
bool StrIsAlnum(const icu::UnicodeString& s) { return !s.isEmpty() && AllChars(s, IsAlnum); }
bool StrIsDigit(const icu::UnicodeString& s) { return !s.isEmpty() && AllChars(s, IsStrDigit); }
bool StrIsSpace(const icu::UnicodeString& s) { return !s.isEmpty() && AllChars(s, IsReSpace); }
bool StrIsAscii(const icu::UnicodeString& s) {
  for (int32_t i = 0; i < s.length(); ++i) {
    if (s.charAt(i) >= 0x80) return false;
  }
  return true;
}

icu::UnicodeString Lower(const icu::UnicodeString& s) {
  icu::UnicodeString out;
  LowerInto(out, s, 0);
  return out;
}

icu::UnicodeString Upper(const icu::UnicodeString& s) {
  icu::UnicodeString out;
  for (int32_t i = 0; i < s.length();) {
    UChar32 c = s.char32At(i);
    AppendMapped(out, c, data::kUpperMap, data::kUpperMapSize);
    i += U16_LENGTH(c);
  }
  return out;
}

icu::UnicodeString Capitalize(const icu::UnicodeString& s) {

  icu::UnicodeString out;
  if (s.isEmpty()) return out;
  UChar32 c = s.char32At(0);
  AppendMapped(out, c, data::kTitleMap, data::kTitleMapSize);
  LowerInto(out, s, U16_LENGTH(c));
  return out;
}

icu::UnicodeString LStrip(const icu::UnicodeString& s) {
  int32_t i = 0;
  while (i < s.length()) {
    UChar32 c = s.char32At(i);
    if (!IsReSpace(c)) break;
    i += U16_LENGTH(c);
  }
  return icu::UnicodeString(s, i);
}

icu::UnicodeString RStrip(const icu::UnicodeString& s) {
  int32_t end = s.length();
  while (end > 0) {
    UChar32 c = s.char32At(end - 1);
    if (!IsReSpace(c)) break;
    end -= U16_LENGTH(c);
  }
  return icu::UnicodeString(s, 0, end);
}

icu::UnicodeString Strip(const icu::UnicodeString& s) { return RStrip(LStrip(s)); }

std::string IntDigits(const icu::UnicodeString& s) {
  if (s.isEmpty()) throw std::invalid_argument("int(): empty string");
  std::string digits;
  for (int32_t i = 0; i < s.length();) {
    UChar32 c = s.char32At(i);
    if (!IsReDigit(c)) throw std::invalid_argument("int(): invalid literal");
    digits += static_cast<char>('0' + u_charDigitValue(c));
    i += U16_LENGTH(c);
  }
  if (digits.size() > 4300) {
    throw std::invalid_argument("int(): exceeds the limit (4300 digits) for integer string conversion");
  }
  size_t first = digits.find_first_not_of('0');
  return first == std::string::npos ? std::string("0") : digits.substr(first);
}

namespace {

int32_t SkipClass(const icu::UnicodeString& p, int32_t i) {
  int32_t j = i + 1;
  if (j < p.length() && p[j] == u'^') ++j;
  if (j < p.length() && p[j] == u']') ++j;
  while (j < p.length()) {
    if (p[j] == u'\\') { j += 2; continue; }
    if (p[j] == u']') return j + 1;
    ++j;
  }
  return -1;
}

int32_t SkipGroup(const icu::UnicodeString& p, int32_t i) {
  int depth = 0;
  for (int32_t j = i; j < p.length();) {
    UChar c = p[j];
    if (c == u'\\') { j += 2; continue; }
    if (c == u'[') {
      j = SkipClass(p, j);
      if (j < 0) return -1;
      continue;
    }
    if (c == u'(') ++depth;
    if (c == u')' && --depth == 0) return j + 1;
    ++j;
  }
  return -1;
}

int32_t Quantifier(const icu::UnicodeString& p, int32_t i, bool* optional) {
  *optional = false;
  if (i >= p.length()) return 0;
  int32_t len = 0;
  UChar c = p[i];
  if (c == u'?' || c == u'*') {
    *optional = true;
    len = 1;
  } else if (c == u'+') {
    len = 1;
  } else if (c == u'{') {
    int32_t j = i + 1;
    int32_t minStart = j;
    while (j < p.length() && p[j] >= u'0' && p[j] <= u'9') ++j;
    bool hasMin = j > minStart;
    bool minZero = !hasMin;
    if (hasMin) {
      minZero = true;
      for (int32_t k = minStart; k < j; ++k) if (p[k] != u'0') minZero = false;
    }
    if (j < p.length() && p[j] == u',') {
      ++j;
      while (j < p.length() && p[j] >= u'0' && p[j] <= u'9') ++j;
    } else if (!hasMin) {
      return -1;
    }
    if (j >= p.length() || p[j] != u'}') return -1;
    *optional = minZero;
    len = j + 1 - i;
  } else {
    return 0;
  }

  if (i + len < p.length() && (p[i + len] == u'?' || p[i + len] == u'+')) ++len;
  return len;
}

}

icu::UnicodeString RequiredLiteral(const icu::UnicodeString& p) {

  for (int32_t k = p.indexOf(u"(?"); k >= 0; k = p.indexOf(u"(?", k + 2)) {
    for (int32_t j = k + 2; j < p.length(); ++j) {
      UChar c = p[j];
      if (c == u'i' || c == u'x' || c == u'L') return icu::UnicodeString();
      if (!(c == u'a' || c == u'm' || c == u's' || c == u'u' || c == u'-')) break;
    }
  }
  icu::UnicodeString best, run;
  auto flush = [&] {
    if (run.countChar32() > best.countChar32()) best = run;
    run.remove();
  };
  for (int32_t i = 0; i < p.length();) {
    UChar32 c = p.char32At(i);
    bool literal = false;
    UChar32 atom = 0;
    int32_t next;
    if (c == u'\\') {
      if (i + 1 >= p.length()) return icu::UnicodeString();
      UChar32 e = p.char32At(i + 1);
      next = i + 1 + U16_LENGTH(e);
      if ((e >= u'0' && e <= u'9') || e == u'x' || e == u'u' || e == u'U' || e == u'N') {
        return icu::UnicodeString();
      }
      if ((e >= u'a' && e <= u'z') || (e >= u'A' && e <= u'Z')) {

        if (e == u'n') { literal = true; atom = u'\n'; }
        else if (e == u't') { literal = true; atom = u'\t'; }
        else if (e == u'r') { literal = true; atom = u'\r'; }
        else if (e == u'f') { literal = true; atom = u'\f'; }
        else if (e == u'v') { literal = true; atom = u'\v'; }
        else if (e == u'a') { literal = true; atom = 7; }
      } else {
        literal = true;
        atom = e;
      }
    } else if (c == u'[') {
      next = SkipClass(p, i);
      if (next < 0) return icu::UnicodeString();
    } else if (c == u'(') {
      next = SkipGroup(p, i);
      if (next < 0) return icu::UnicodeString();
    } else if (c == u'|') {
      return icu::UnicodeString();
    } else if (c == u')' || c == u'*' || c == u'+' || c == u'?' || c == u'{') {
      return icu::UnicodeString();
    } else if (c == u'.' || c == u'^' || c == u'$') {
      next = i + 1;
    } else {
      literal = true;
      atom = c;
      next = i + U16_LENGTH(c);
    }
    bool optional = false;
    int32_t q = Quantifier(p, next, &optional);
    if (q < 0) return icu::UnicodeString();
    if (literal && !optional) {
      run.append(atom);
      if (q > 0) flush();
    } else {
      flush();
    }
    i = next + q;
  }
  flush();
  return best;
}

IcuRegex CompileRegex(const icu::UnicodeString& python_pattern) {
  const icu::UnicodeString p = AtomicNumberRuns(python_pattern);
  IcuRegex re(TranslateRegex(p), kRegexFlags);
  re.SetRequiredLiteral(RequiredLiteral(p));
  re.SetFirstSet(FirstCharSet(p));
  return re;
}

namespace {

icu::UnicodeSet SetFromData(const data::CodePointRange* r, size_t n) {
  icu::UnicodeSet s;
  for (size_t i = 0; i < n; ++i) s.add(static_cast<UChar32>(r[i].lo), static_cast<UChar32>(r[i].hi));
  return s;
}

bool IsMeta(UChar32 c) {
  switch (c) {
    case u'.': case u'^': case u'$': case u'*': case u'+': case u'?': case u'{': case u'}':
    case u'[': case u']': case u'(': case u')': case u'|': case u'\\':
      return true;
    default:
      return false;
  }
}

bool IsAsciiAlnum(UChar32 c) {
  return (c >= u'0' && c <= u'9') || (c >= u'a' && c <= u'z') || (c >= u'A' && c <= u'Z');
}

int LiteralWordness(UChar32 c) { return InRanges(data::kReWord, data::kReWordSize, c) ? 1 : 0; }

int MandatoryLiteralWordness(const icu::UnicodeString& p, int32_t j) {
  if (j >= p.length()) return -1;
  UChar32 c = p.char32At(j);
  int32_t k;
  if (c == u'\\') {
    if (j + 1 >= p.length()) return -1;
    c = p.char32At(j + 1);
    if (IsAsciiAlnum(c)) return -1;
    k = j + 1 + U16_LENGTH(c);
  } else if (IsMeta(c)) {
    return -1;
  } else {
    k = j + U16_LENGTH(c);
  }
  if (k < p.length()) {
    UChar q = p.charAt(k);
    if (q == u'?' || q == u'*' || q == u'{') return -1;
  }
  return LiteralWordness(c);
}

int32_t GroupHeaderEnd(const icu::UnicodeString& p, int32_t i) {
  int32_t k = i + 2;
  if (k >= p.length()) return k;
  UChar c = p.charAt(k);
  if (c == u':' || c == u'=' || c == u'!' || c == u'>') return k + 1;
  if (c == u'<') return k + 2;
  if (c == u'P' || c == u'#') {
    int32_t close = p.indexOf(c == u'P' ? u'>' : u')', k);
    return close < 0 ? p.length() : close + 1;
  }
  while (k < p.length() && p.charAt(k) != u':' && p.charAt(k) != u')') ++k;
  return k + 1;
}

bool HasVerboseFlag(const icu::UnicodeString& p) {
  for (int32_t i = p.indexOf(u"(?"); i >= 0; i = p.indexOf(u"(?", i + 2)) {
    for (int32_t k = i + 2; k < p.length(); ++k) {
      UChar f = p.charAt(k);
      if (f == u'x') return true;
      if (f != u'a' && f != u'i' && f != u'L' && f != u'm' && f != u's' && f != u'u' && f != u'-') break;
    }
  }
  return false;
}

bool HasMatchingFlag(const icu::UnicodeString& p) {
  for (int32_t i = p.indexOf(u"(?"); i >= 0; i = p.indexOf(u"(?", i + 2)) {
    for (int32_t k = i + 2; k < p.length(); ++k) {
      UChar f = p.charAt(k);
      if (f == u'i' || f == u'x' || f == u'L') return true;
      if (f != u'a' && f != u'm' && f != u's' && f != u'u' && f != u'-') break;
    }
  }
  return false;
}

struct Parens {
  std::vector<int32_t> open;
  std::vector<bool> class_start;
};

bool ParseParens(const icu::UnicodeString& p, Parens* out) {
  out->open.assign(p.length(), -1);
  out->class_start.assign(p.length(), false);
  std::vector<int32_t> stack;
  for (int32_t i = 0; i < p.length();) {
    UChar c = p[i];
    if (c == u'\\') {
      i += 2;
    } else if (c == u'[') {
      out->class_start[i] = true;
      i = SkipClass(p, i);
      if (i < 0) return false;
    } else if (c == u'(' && p.tempSubString(i, 3) == u"(?#") {
      i = p.indexOf(u')', i);
      if (i < 0) return false;
      ++i;
    } else {
      if (c == u'(') stack.push_back(i);
      if (c == u')') {
        if (stack.empty()) return false;
        out->open[i] = stack.back();
        stack.pop_back();
      }
      ++i;
    }
  }
  return stack.empty();
}

bool IsQuantifierAt(const icu::UnicodeString& p, int32_t k) {
  if (k >= p.length()) return false;
  UChar c = p[k];
  return c == u'*' || c == u'+' || c == u'?' || c == u'{';
}

}

icu::UnicodeString AtomicNumberRuns(const icu::UnicodeString& p) {
  static const icu::UnicodeString kRun(u"[0-9\\.\\,]*[0-9]+");
  static const icu::UnicodeString kAtomic(u"(?>[0-9\\.\\,]+)(?<=[0-9])");
  int32_t i = p.indexOf(kRun);
  if (i < 0 || HasMatchingFlag(p)) return p;
  Parens parens;
  if (!ParseParens(p, &parens)) return p;
  static const icu::UnicodeSet* const kRunChars = [] {
    UErrorCode st = U_ZERO_ERROR;
    auto* s = new icu::UnicodeSet(icu::UnicodeString(u"[0-9.,]"), st);
    s->freeze();
    return s;
  }();
  icu::UnicodeString out;
  int32_t from = 0;
  for (; i >= 0; i = p.indexOf(kRun, i + kRun.length())) {
    if (!parens.class_start[i]) continue;
    int32_t k = i + kRun.length();
    if (IsQuantifierAt(p, k)) continue;

    bool ok = true;
    while (ok && k < p.length() && p[k] == u')') {
      int32_t o = parens.open[k];
      ok = o >= 0 && !IsQuantifierAt(p, k + 1) &&
           (p.charAt(o + 1) != u'?' || p.tempSubString(o, 3) == u"(?:" ||
            p.tempSubString(o, 4) == u"(?P<" || p.tempSubString(o, 3) == u"(?>");
      ++k;
    }
    if (!ok) continue;
    const std::unique_ptr<icu::UnicodeSet> next = detail::ContinuationFirstSet(p, k);
    if (next == nullptr || next->containsSome(*kRunChars)) continue;
    out.append(p, from, i - from).append(kAtomic);
    from = i + kRun.length();
  }
  if (from == 0) return p;
  out.append(p, from, p.length() - from);
  return out;
}

const icu::UnicodeString& ReWordSet() {
  static const icu::UnicodeString s = detail::SetPattern(detail::ReWordUSet());
  return s;
}
const icu::UnicodeString& ReDigitSet() {
  static const icu::UnicodeString s = detail::SetPattern(SetFromData(data::kReDigit, data::kReDigitSize));
  return s;
}
const icu::UnicodeString& ReSpaceSet() {
  static const icu::UnicodeString s = detail::SetPattern(SetFromData(data::kReSpace, data::kReSpaceSize));
  return s;
}

icu::UnicodeString TranslateRegex(const icu::UnicodeString& p) {
  const icu::UnicodeString& W = ReWordSet();
  icu::UnicodeString out;
  bool inClass = false;
  bool classStart = false;

  const bool verbose = HasVerboseFlag(p);
  int prevWord = -1;
  int32_t headerEnd = -1;
  for (int32_t i = 0; i < p.length();) {
    UChar32 c = p.char32At(i);
    int32_t len = U16_LENGTH(c);
    const int prev = verbose ? -1 : prevWord;
    prevWord = -1;
    if (c == u'\\' && i + 1 < p.length()) {
      UChar32 n = p.char32At(i + 1);
      int32_t nlen = U16_LENGTH(n);
      classStart = false;
      switch (n) {
        case u'w': out += W; break;
        case u'W': out += Negated(W); break;
        case u'd': out += ReDigitSet(); break;
        case u'D': out += Negated(ReDigitSet()); break;
        case u's': out += ReSpaceSet(); break;
        case u'S': out += Negated(ReSpaceSet()); break;
        case u'b':
        case u'B':
          if (inClass && n == u'b') {
            out += u"\\x{8}";
          } else {
            const bool nonBoundary = n == u'B';
            int next = -1;
            if (!verbose && !inClass) {
              next = MandatoryLiteralWordness(p, i + 2);
              if (next < 0) {
                if (auto first = detail::ContinuationFirstSet(p, i + 2)) next = detail::Wordness(*first);
              }
            }
            icu::UnicodeString shortcut = detail::BoundaryShortcut(nonBoundary, inClass ? -1 : prev, next, W);
            if (shortcut.isEmpty()) {
              shortcut = nonBoundary ? detail::FullNonBoundary(W) : detail::FullBoundary(W);
            }
            out += shortcut;
          }
          break;
        case u'Z':

          if (inClass) out.append(n);
          else out += u"\\z";
          break;
        default:
          out.append(c);
          out.append(n);
          if (!inClass && !IsAsciiAlnum(n)) {
            prevWord = LiteralWordness(n);
          } else if (!inClass) {

            headerEnd = i + len + nlen;
            while (headerEnd < p.length() &&
                   (IsAsciiAlnum(p.charAt(headerEnd)) || p.charAt(headerEnd) == u'{' ||
                    p.charAt(headerEnd) == u'}' || p.charAt(headerEnd) == u' ')) {
              ++headerEnd;
            }
          }
      }
      i += len + nlen;
      continue;
    }
    if (inClass) {
      if (c == u']' && !classStart) {
        inClass = false;
        out.append(c);
      } else if (c == u'[' || c == u'&' || (c == u']' && classStart)) {
        out += u"\\";
        out.append(c);
      } else {
        out.append(c);
      }
      classStart = false;
      i += len;
      continue;
    }
    if (c == u'[') {
      inClass = true;
      classStart = true;
      out.append(c);
      if (i + 1 < p.length() && p.charAt(i + 1) == u'^') {
        out.append(u'^');
        i += 2;
        continue;
      }
      i += len;
      continue;
    }
    if (c == u'(' && p.tempSubString(i, 4) == u"(?P<") {
      out += u"(?<";
      headerEnd = GroupHeaderEnd(p, i);
      i += 4;
      continue;
    }
    if (c == u'(' && p.tempSubString(i, 4) == u"(?P=") {
      int32_t close = p.indexOf(u')', i);
      out += u"\\k<" + p.tempSubString(i + 4, close - i - 4) + u">";
      i = close + 1;
      continue;
    }
    if (c == u'(' && i + 1 < p.length() && p.charAt(i + 1) == u'?') headerEnd = GroupHeaderEnd(p, i);
    if (i >= headerEnd && !IsMeta(c)) prevWord = LiteralWordness(c);
    out.append(c);
    i += len;
  }
  return out;
}

namespace {
icu::UnicodeString FromData(const char* utf8) { return icu::UnicodeString::fromUTF8(utf8); }
}

const icu::UnicodeString& LatinUpper() {
  static const icu::UnicodeString s = FromData(data::kLatinUpper);
  return s;
}
const icu::UnicodeString& CyrillicUpper() {
  static const icu::UnicodeString s = FromData(data::kCyrillicUpper);
  return s;
}
const icu::UnicodeString& GreekUpper() {
  static const icu::UnicodeString s = FromData(data::kGreekUpper);
  return s;
}

icu::UnicodeString EscapeClassBody(const icu::UnicodeString& chars) {
  icu::UnicodeString out;
  for (int32_t i = 0; i < chars.length();) {
    UChar32 c = chars.char32At(i);
    if (c == u'[' || c == u']' || c == u'\\' || c == u'^' || c == u'-' || c == u'&' ||
        c == u'{' || c == u'}' || c == u'$') {
      out += u"\\";
    }
    out.append(c);
    i += U16_LENGTH(c);
  }
  return out;
}

icu::UnicodeString EscapeRegex(const icu::UnicodeString& literal) {

  static const icu::UnicodeString kSpecial(u"()[]{}?*+-|^$\\.&~# \t\n\r\v\f");
  icu::UnicodeString out;
  for (int32_t i = 0; i < literal.length();) {
    UChar32 c = literal.char32At(i);
    if (c <= 0xFFFF && kSpecial.indexOf(static_cast<char16_t>(c)) >= 0) out += u"\\";
    out.append(c);
    i += U16_LENGTH(c);
  }
  return out;
}

const char* DataUnicodeVersion() { return data::kUnicodeVersion; }

namespace {

enum class NormForm { kNfkc, kNfkd, kNfc, kNfd };

const icu::Normalizer2& PyNormalizer(NormForm form) {
  static const std::array<const icu::Normalizer2*, 4> kNormalizers = [] {
    UErrorCode status = U_ZERO_ERROR;
    auto* assigned = new icu::UnicodeSet(
        icu::UnicodeString(u"[:age=") + icu::UnicodeString::fromUTF8(DataUnicodeVersion()) + u":]", status);
    assigned->freeze();
    const icu::Normalizer2* base[4] = {
        icu::Normalizer2::getNFKCInstance(status), icu::Normalizer2::getNFKDInstance(status),
        icu::Normalizer2::getNFCInstance(status), icu::Normalizer2::getNFDInstance(status)};
    if (U_FAILURE(status)) throw std::runtime_error("py::Nfkc: ICU normalizer or age set unavailable");
    std::array<const icu::Normalizer2*, 4> out{};
    for (int i = 0; i < 4; ++i) out[i] = new icu::FilteredNormalizer2(*base[i], *assigned);
    return out;
  }();
  return *kNormalizers[static_cast<int>(form)];
}

icu::UnicodeString Normalize(NormForm form, const icu::UnicodeString& s) {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString out = PyNormalizer(form).normalize(s, status);
  if (U_FAILURE(status)) throw std::runtime_error("py::Normalize: ICU normalization failed");
  return out;
}

}

icu::UnicodeString Nfkc(const icu::UnicodeString& s) { return Normalize(NormForm::kNfkc, s); }
icu::UnicodeString Nfkd(const icu::UnicodeString& s) { return Normalize(NormForm::kNfkd, s); }
icu::UnicodeString Nfc(const icu::UnicodeString& s) { return Normalize(NormForm::kNfc, s); }
icu::UnicodeString Nfd(const icu::UnicodeString& s) { return Normalize(NormForm::kNfd, s); }

}
