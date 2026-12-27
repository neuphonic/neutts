#include <memory>

#include <unicode/uniset.h>

#include "base/py_regex_sets.h"
#include "base/py_unicode_data.h"
#include "normaliser/base/PyUnicode.h"

namespace normaliser::py {

namespace {

icu::UnicodeSet FromRanges(const data::CodePointRange* r, size_t n) {
  icu::UnicodeSet s;
  for (size_t i = 0; i < n; ++i) s.add(static_cast<UChar32>(r[i].lo), static_cast<UChar32>(r[i].hi));
  return s;
}

const icu::UnicodeSet& WordSet() {
  static const icu::UnicodeSet s = FromRanges(data::kReWord, data::kReWordSize);
  return s;
}
const icu::UnicodeSet& DigitSet() {
  static const icu::UnicodeSet s = FromRanges(data::kReDigit, data::kReDigitSize);
  return s;
}
const icu::UnicodeSet& SpaceSet() {
  static const icu::UnicodeSet s = FromRanges(data::kReSpace, data::kReSpaceSize);
  return s;
}

struct GiveUp {};

struct First {
  icu::UnicodeSet set;
  bool nullable = true;
};

class Analyzer {
 public:
  explicit Analyzer(const icu::UnicodeString& p) : p_(p) {}

  First Run() {
    First f = Alternation();
    if (i_ != p_.length()) throw GiveUp{};
    return f;
  }

 private:
  const icu::UnicodeString& p_;
  int32_t i_ = 0;

  bool AtEnd() const { return i_ >= p_.length(); }
  UChar32 Peek(int32_t k = 0) const {
    int32_t j = i_;
    for (int32_t n = 0; n < k && j < p_.length(); ++n) j += U16_LENGTH(p_.char32At(j));
    return j < p_.length() ? p_.char32At(j) : -1;
  }
  UChar32 Next() {
    UChar32 c = p_.char32At(i_);
    i_ += U16_LENGTH(c);
    return c;
  }
  bool StartsWith(const char16_t* lit) const {
    icu::UnicodeString l(lit);
    return p_.compare(i_, l.length(), l) == 0;
  }

  First Alternation() {
    First acc = Sequence();
    while (!AtEnd() && Peek() == u'|') {
      Next();
      First alt = Sequence();
      acc.set.addAll(alt.set);
      acc.nullable = acc.nullable || alt.nullable;
    }
    return acc;
  }

  First Sequence() {
    First acc;
    while (!AtEnd() && Peek() != u'|' && Peek() != u')') {
      First item = Item();
      if (acc.nullable) {
        acc.set.addAll(item.set);
        acc.nullable = item.nullable;
      }
    }
    return acc;
  }

  bool Brace(bool* minZero) {
    int32_t j = i_ + 1;
    int32_t a = j;
    while (j < p_.length() && p_[j] >= u'0' && p_[j] <= u'9') ++j;
    bool hasMin = j > a;
    bool zero = true;
    for (int32_t k = a; k < j; ++k) if (p_[k] != u'0') zero = false;
    bool comma = false;
    if (j < p_.length() && p_[j] == u',') {
      comma = true;
      ++j;
      while (j < p_.length() && p_[j] >= u'0' && p_[j] <= u'9') ++j;
    }
    if (!hasMin && !comma) return false;
    if (j >= p_.length() || p_[j] != u'}') return false;
    *minZero = !hasMin || zero;
    i_ = j + 1;
    return true;
  }

  First Item() {
    First atom = Atom();

    if (!AtEnd()) {
      UChar32 q = Peek();
      bool quantified = false, minZero = false;
      if (q == u'*' || q == u'?') {
        Next();
        quantified = true;
        minZero = true;
      } else if (q == u'+') {
        Next();
        quantified = true;
      } else if (q == u'{') {
        quantified = Brace(&minZero);
      }
      if (quantified) {
        if (!AtEnd() && (Peek() == u'?' || Peek() == u'+')) Next();
        if (minZero) atom.nullable = true;
        if (!AtEnd() && (Peek() == u'*' || Peek() == u'+' || Peek() == u'?')) throw GiveUp{};
      }
    }
    return atom;
  }

  static First Char(UChar32 c) {
    First f;
    f.set.add(c);
    f.nullable = false;
    return f;
  }
  static First ZeroWidth() { return First{}; }

  void SkipGroupBody() {
    int depth = 1;
    while (!AtEnd()) {
      UChar32 c = Next();
      if (c == u'\\') {
        if (AtEnd()) throw GiveUp{};
        Next();
      } else if (c == u'[') {
        --i_;
        ClassSet();
      } else if (c == u'(') {
        ++depth;
      } else if (c == u')') {
        if (--depth == 0) return;
      }
    }
    throw GiveUp{};
  }

  First Group() {
    Next();
    if (StartsWith(u"?:") || StartsWith(u"?>")) {
      i_ += 2;
    } else if (StartsWith(u"?P<")) {
      int32_t close = p_.indexOf(u'>', i_);
      if (close < 0) throw GiveUp{};
      i_ = close + 1;
    } else if (StartsWith(u"?=") || StartsWith(u"?!")) {
      i_ += 2;
      SkipGroupBody();
      return ZeroWidth();
    } else if (StartsWith(u"?<=") || StartsWith(u"?<!")) {
      i_ += 3;
      SkipGroupBody();
      return ZeroWidth();
    } else if (StartsWith(u"?#")) {
      int32_t close = p_.indexOf(u')', i_);
      if (close < 0) throw GiveUp{};
      i_ = close + 1;
      return ZeroWidth();
    } else if (StartsWith(u"?")) {

      int32_t j = i_ + 1;
      while (j < p_.length()) {
        UChar c = p_[j];
        if (c == u'a' || c == u'm' || c == u's' || c == u'u' || c == u'-') {
          ++j;
          continue;
        }
        break;
      }
      if (j >= p_.length() || j == i_ + 1) throw GiveUp{};
      if (p_[j] == u')') {
        i_ = j + 1;
        return ZeroWidth();
      }
      if (p_[j] != u':') throw GiveUp{};
      i_ = j + 1;
    }
    First body = Alternation();
    if (AtEnd() || Next() != u')') throw GiveUp{};
    return body;
  }

  UChar32 Hex(int digits) {
    UChar32 v = 0;
    for (int k = 0; k < digits; ++k) {
      if (AtEnd()) throw GiveUp{};
      UChar32 c = Next();
      int d;
      if (c >= u'0' && c <= u'9') d = c - u'0';
      else if (c >= u'a' && c <= u'f') d = c - u'a' + 10;
      else if (c >= u'A' && c <= u'F') d = c - u'A' + 10;
      else throw GiveUp{};
      v = v * 16 + d;
    }
    if (v > 0x10FFFF) throw GiveUp{};
    return v;
  }

  int Escape(bool inClass, UChar32* lit, icu::UnicodeSet* set) {
    if (AtEnd()) throw GiveUp{};
    UChar32 e = Next();
    switch (e) {
      case u'd': *set = DigitSet(); return 1;
      case u'w': *set = WordSet(); return 1;
      case u's': *set = SpaceSet(); return 1;
      case u'D': *set = DigitSet(); set->complement(); return 1;
      case u'W': *set = WordSet(); set->complement(); return 1;
      case u'S': *set = SpaceSet(); set->complement(); return 1;
      case u'b':
        if (inClass) { *lit = 8; return 0; }
        return 2;
      case u'B': case u'A': case u'Z':
        if (inClass) throw GiveUp{};
        return 2;
      case u'n': *lit = u'\n'; return 0;
      case u't': *lit = u'\t'; return 0;
      case u'r': *lit = u'\r'; return 0;
      case u'f': *lit = u'\f'; return 0;
      case u'v': *lit = u'\v'; return 0;
      case u'a': *lit = 7; return 0;
      case u'x': *lit = Hex(2); return 0;
      case u'u': *lit = Hex(4); return 0;
      case u'U': *lit = Hex(8); return 0;
      default:

        if ((e >= u'0' && e <= u'9') || (e >= u'a' && e <= u'z') || (e >= u'A' && e <= u'Z')) {
          throw GiveUp{};
        }
        *lit = e;
        return 0;
    }
  }

  icu::UnicodeSet ClassSet() {
    Next();
    bool negate = false;
    if (!AtEnd() && Peek() == u'^') {
      Next();
      negate = true;
    }
    icu::UnicodeSet s;
    bool first = true;
    while (true) {
      if (AtEnd()) throw GiveUp{};
      UChar32 c = Peek();
      if (c == u']' && !first) {
        Next();
        break;
      }
      first = false;

      UChar32 lo;
      if (c == u'\\') {
        Next();
        icu::UnicodeSet cat;
        int kind = Escape( true, &lo, &cat);
        if (kind == 1) {
          s.addAll(cat);
          if (!AtEnd() && Peek() == u'-' && Peek(1) != u']') throw GiveUp{};
          continue;
        }
      } else {
        lo = Next();
        if (lo == u'[' && !AtEnd() && (Peek() == u':' || Peek() == u'=' || Peek() == u'.')) {
          throw GiveUp{};
        }
      }
      if (!AtEnd() && Peek() == u'-' && Peek(1) != u']' && Peek(1) != -1) {
        Next();
        UChar32 hi;
        if (Peek() == u'\\') {
          Next();
          icu::UnicodeSet cat;
          if (Escape(true, &hi, &cat) != 0) throw GiveUp{};
        } else {
          hi = Next();
        }
        if (hi < lo) throw GiveUp{};
        s.add(lo, hi);
      } else {
        s.add(lo);
      }
    }
    if (negate) s.complement();
    return s;
  }

  First Atom() {
    UChar32 c = Peek();
    if (c == u'(') return Group();
    if (c == u'[') {
      First f;
      f.set = ClassSet();
      f.nullable = false;
      return f;
    }
    if (c == u'\\') {
      Next();
      UChar32 lit = 0;
      icu::UnicodeSet set;
      int kind = Escape( false, &lit, &set);
      if (kind == 2) return ZeroWidth();
      if (kind == 1) {
        First f;
        f.set = set;
        f.nullable = false;
        return f;
      }
      return Char(lit);
    }
    if (c == u'^' || c == u'$') {
      Next();
      return ZeroWidth();
    }
    if (c == u'.') {
      Next();
      First f;
      f.set.add(0, 0x10FFFF);
      f.set.remove(u'\n');
      f.nullable = false;
      return f;
    }
    if (c == u'*' || c == u'+' || c == u'?') throw GiveUp{};
    if (c == u'{') {
      bool minZero;
      int32_t save = i_;
      if (Brace(&minZero)) throw GiveUp{};
      i_ = save;
    }
    return Char(Next());
  }
};

int32_t AlternativeEnd(const icu::UnicodeString& p, int32_t j) {
  int depth = 0;
  while (j < p.length()) {
    UChar c = p.charAt(j);
    if (c == u'\\') {
      j += 2;
      continue;
    }
    if (c == u'[') {
      ++j;
      if (j < p.length() && p.charAt(j) == u'^') ++j;
      if (j < p.length() && p.charAt(j) == u']') ++j;
      while (j < p.length() && p.charAt(j) != u']') j += p.charAt(j) == u'\\' ? 2 : 1;
      ++j;
      continue;
    }
    if (c == u'(') ++depth;
    if (c == u')') {
      if (depth == 0) return j;
      --depth;
    }
    if (c == u'|' && depth == 0) return j;
    ++j;
  }
  return p.length();
}

}

namespace detail {

std::unique_ptr<icu::UnicodeSet> ContinuationFirstSet(const icu::UnicodeString& p, int32_t j) {
  if (j >= p.length()) return nullptr;
  int32_t end = AlternativeEnd(p, j);
  if (end <= j) return nullptr;
  icu::UnicodeString rest(p, j, end - j);
  try {
    First f = Analyzer(rest).Run();
    if (f.nullable) return nullptr;
    return std::make_unique<icu::UnicodeSet>(f.set);
  } catch (const GiveUp&) {
    return nullptr;
  }
}

}

std::unique_ptr<icu::UnicodeSet> FirstCharSet(const icu::UnicodeString& python_pattern) {
  try {
    First f = Analyzer(python_pattern).Run();
    if (f.nullable) return nullptr;

    if (f.set.size() > 0x10000) return nullptr;
    auto s = std::make_unique<icu::UnicodeSet>(f.set);
    s->freeze();
    return s;
  } catch (const GiveUp&) {
    return nullptr;
  }
}

}
