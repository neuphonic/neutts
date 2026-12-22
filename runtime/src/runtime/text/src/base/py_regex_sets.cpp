#include "base/py_regex_sets.h"

#include <cstdio>
#include <vector>

#include "base/py_unicode_data.h"

namespace normaliser::py::detail {

namespace {

struct Base {
  icu::UnicodeString body;
  icu::UnicodeSet set;
};

const std::vector<Base>& Bases() {
  static const std::vector<Base>* bases = [] {
    auto* v = new std::vector<Base>;
    for (const char16_t* body : {u"\\p{L}\\p{N}_", u"\\p{Nd}", u"\\p{White_Space}"}) {
      UErrorCode status = U_ZERO_ERROR;
      icu::UnicodeSet s(u"[" + icu::UnicodeString(body) + u"]", status);
      if (U_FAILURE(status)) continue;
      s.freeze();
      v->push_back({icu::UnicodeString(body), std::move(s)});
    }
    return v;
  }();
  return *bases;
}

void AppendCodePoint(icu::UnicodeString& out, UChar32 c) {
  char buf[16];
  snprintf(buf, sizeof buf, "\\x{%X}", static_cast<unsigned>(c));
  out += icu::UnicodeString(buf, -1, icu::UnicodeString::kInvariant);
}

void AppendRanges(icu::UnicodeString& out, const icu::UnicodeSet& s) {
  for (int32_t i = 0; i < s.getRangeCount(); ++i) {
    AppendCodePoint(out, s.getRangeStart(i));
    if (s.getRangeEnd(i) != s.getRangeStart(i)) {
      out += u"-";
      AppendCodePoint(out, s.getRangeEnd(i));
    }
  }
}

constexpr int32_t kExplicitLimit = 24;

constexpr int32_t kPropertyCost = 8;

}

icu::UnicodeString SetPattern(const icu::UnicodeSet& s) {
  if (s.isEmpty()) return u"[^\\x{0}-\\x{10FFFF}]";
  const int32_t explicitCost = s.getRangeCount();
  if (explicitCost > kExplicitLimit) {

    icu::UnicodeSet complement;
    complement.addAll(s);
    complement.complement();
    int32_t bestCost = explicitCost;
    const Base* best = nullptr;
    bool negate = false;
    icu::UnicodeSet bestAdd, bestRemove;
    for (const Base& b : Bases()) {
      for (bool neg : {false, true}) {
        const icu::UnicodeSet& target = neg ? complement : s;
        icu::UnicodeSet add;
        add.addAll(target);
        add.removeAll(b.set);
        icu::UnicodeSet remove;
        remove.addAll(b.set);
        remove.removeAll(target);
        int32_t cost = add.getRangeCount() + remove.getRangeCount() + kPropertyCost;
        if (cost < bestCost) {
          bestCost = cost;
          best = &b;
          negate = neg;
          bestAdd = add;
          bestRemove = remove;
        }
      }
    }
    if (best != nullptr) {

      icu::UnicodeString positive(u"[");
      positive += best->body;
      AppendRanges(positive, bestAdd);
      positive += u"]";
      if (!bestRemove.isEmpty()) {
        icu::UnicodeString minus(u"[");
        AppendRanges(minus, bestRemove);
        minus += u"]";
        positive = u"[" + positive + u"--" + minus + u"]";
      }
      return negate ? u"[^" + positive + u"]" : positive;
    }
  }
  icu::UnicodeString out(u"[");
  AppendRanges(out, s);
  out += u"]";
  return out;
}

const icu::UnicodeSet& ReWordUSet() {
  static const icu::UnicodeSet* s = [] {
    auto* set = new icu::UnicodeSet();
    for (size_t i = 0; i < data::kReWordSize; ++i) {
      set->add(static_cast<UChar32>(data::kReWord[i].lo), static_cast<UChar32>(data::kReWord[i].hi));
    }
    set->freeze();
    return set;
  }();
  return *s;
}

int Wordness(const icu::UnicodeSet& matched) {
  if (matched.isEmpty()) return -1;
  if (ReWordUSet().containsAll(matched)) return 1;
  if (ReWordUSet().containsNone(matched)) return 0;
  return -1;
}

icu::UnicodeString BoundaryShortcut(bool non_boundary, int prev, int next,
                                    const icu::UnicodeString& w) {

  if (next >= 0) {
    bool wantWordBefore = non_boundary ? next == 1 : next == 0;
    return (wantWordBefore ? u"(?<=" : u"(?<!") + w + u")";
  }
  if (prev >= 0) {
    bool wantWordAfter = non_boundary ? prev == 1 : prev == 0;
    return (wantWordAfter ? u"(?=" : u"(?!") + w + u")";
  }
  return icu::UnicodeString();
}

icu::UnicodeString FullBoundary(const icu::UnicodeString& w) {
  return u"(?:(?<=" + w + u")(?!" + w + u")|(?<!" + w + u")(?=" + w + u"))";
}

icu::UnicodeString FullNonBoundary(const icu::UnicodeString& w) {

  return u"(?:(?<=" + w + u")(?=" + w + u")|(?<!" + w + u")(?!" + w + u")(?!\\A\\z))";
}

}
