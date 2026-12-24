#include "normaliser/english/resources/Units.h"

#include "EnglishTables.h"
#include "normaliser/base/PyUnicode.h"
#include "normaliser/english/resources/Context.h"

namespace normaliser::english {

namespace {

icu::UnicodeString Group(icu::RegexMatcher& m, int g) {
  UErrorCode status = U_ZERO_ERROR;
  return m.group(g, status);
}

}

EnglishUnits::EnglishUnits()
    : units_re_(py::CompileRegex(icu::UnicodeString(tables::kUnitsPattern))),
      feet_inches_sym_re_(tables::Compile(tables::kFeetInchesSymRe)),
      feet_inches_word_re_(tables::Compile(tables::kFeetInchesWordRe)),
      fraction_unit_re_(tables::Compile(tables::kFractionUnitRe)),
      inch_after_re_(py::CompileRegex(u"\\s*(?:$|[,;:)]|x\\b|by\\b|long|wide|tall|deep|high|thick)")) {
  for (const auto& p : tables::kUnitsDict) units_dict_[p.a] = p.b;
  for (const auto& p : tables::kSingularUnits) singular_units_[p.a] = p.b;
  for (const auto& p : tables::kUnitsIrregular) irregular_[p.a] = p.b;
  for (const auto* w : tables::kUnitsNoPlural) no_plural_.insert(w);
}

icu::UnicodeString EnglishUnits::Singular(const icu::UnicodeString& words) const {
  icu::UnicodeString out;
  int32_t start = 0;
  while (true) {
    int32_t sp = words.indexOf(u' ', start);
    int32_t end = sp < 0 ? words.length() : sp;
    icu::UnicodeString w(words, start, end - start);
    auto irr = irregular_.find(w);
    if (irr != irregular_.end()) {
      w = irr->second;
    } else if (w.endsWith(u"s") && !no_plural_.count(w)) {
      w.truncate(w.length() - 1);
    }
    if (start > 0) out += u' ';
    out += w;
    if (sp < 0) break;
    start = sp + 1;
  }
  return out;
}

icu::UnicodeString EnglishUnits::ExpandUnitsMatch(icu::RegexMatcher& m, const icu::UnicodeString& text) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString number = Group(m, 1);
  icu::UnicodeString unit = Group(m, 2);
  icu::UnicodeString boundary = Group(m, 3);
  int32_t end = m.end(status);

  if (unit == u"in" && m.start(2, status) > m.end(1, status)) {
    UErrorCode ms = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> after(
        const_cast<icu::RegexPattern&>(inch_after_re_.Pattern()).matcher(text, ms));
    after->region(end, text.length(), ms);
    bool sizeWord = after->lookingAt(ms);
    if (!sizeWord && boundary != u".") {
      return m.group(status);
    }
  }
  icu::UnicodeString words = units_dict_.at(unit);
  if (number == u"1") words = Singular(words);
  icu::UnicodeString num = FromUtf8(utils_.ExpandNumber(utils_.ExpandDecimal(ToUtf8(number))));
  icu::UnicodeString tail = boundary == u"." ? KeepDot(true, text, end) : icu::UnicodeString();
  if (tail.isEmpty() && boundary == u",") tail = u",";
  return num + u" " + words + tail;
}

icu::UnicodeString EnglishUnits::ExpandFeetInchesMatch(icu::RegexMatcher& m) const {
  std::string feet = utils_.ExpandNumber(ToUtf8(Group(m, 1)));
  std::string inches = utils_.ExpandNumber(ToUtf8(Group(m, 2)));
  return FromUtf8(feet + " feet " + inches + " inches");
}

icu::UnicodeString EnglishUnits::ExpandFractionOfAMatch(icu::RegexMatcher& m) const {
  auto it = singular_units_.find(Group(m, 2));
  if (it == singular_units_.end()) {
    UErrorCode status = U_ZERO_ERROR;
    return m.group(status);
  }
  return Group(m, 1) + u" of a " + it->second;
}

icu::UnicodeString EnglishUnits::ExpandUnits(const icu::UnicodeString& text) const {
  icu::UnicodeString t = feet_inches_sym_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandFeetInchesMatch(m); });
  t = feet_inches_word_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandFeetInchesMatch(m); });
  const icu::UnicodeString src = t;
  t = units_re_.ReplaceAllFn(src, [this, &src](icu::RegexMatcher& m) { return ExpandUnitsMatch(m, src); });
  return fraction_unit_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandFractionOfAMatch(m); });
}

std::string EnglishUnits::ExpandUnits(const std::string& text) const {
  return ToUtf8(ExpandUnits(FromUtf8(text)));
}

}
