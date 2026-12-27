#include "normaliser/french/resources/Ranges.h"

#include <unordered_map>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::french {

namespace {

std::string PyLower(const std::string& s) { return ToUtf8(py::Lower(FromUtf8(s))); }

const std::unordered_map<std::string, std::string>& MonthExpand() {
  static const std::unordered_map<std::string, std::string> m = {
      {"jan", "janvier"}, {"jan.", "janvier"}, {"fév", "février"}, {"fév.", "février"},
      {"fev", "février"}, {"fev.", "février"}, {"mar", "mars"}, {"mar.", "mars"},
      {"avr", "avril"}, {"avr.", "avril"}, {"mai", "mai"}, {"jun", "juin"},
      {"jun.", "juin"}, {"jul", "juillet"}, {"jul.", "juillet"}, {"août", "août"},
      {"aou", "août"}, {"aou.", "août"}, {"sep", "septembre"}, {"sep.", "septembre"},
      {"sept", "septembre"}, {"oct", "octobre"}, {"oct.", "octobre"}, {"nov", "novembre"},
      {"nov.", "novembre"}, {"déc", "décembre"}, {"déc.", "décembre"}, {"dec", "décembre"},
      {"dec.", "décembre"}, {"janvier", "janvier"}, {"février", "février"}, {"mars", "mars"},
      {"avril", "avril"}, {"juin", "juin"}, {"juillet", "juillet"}, {"septembre", "septembre"},
      {"octobre", "octobre"}, {"novembre", "novembre"}, {"décembre", "décembre"},
  };
  return m;
}

const std::unordered_map<std::string, std::string>& DayExpand() {
  static const std::unordered_map<std::string, std::string> m = {
      {"lun", "lundi"}, {"mar", "mardi"}, {"mer", "mercredi"}, {"jeu", "jeudi"},
      {"ven", "vendredi"}, {"sam", "samedi"}, {"dim", "dimanche"},
  };
  return m;
}

icu::UnicodeString SpaceCodeHyphens(const icu::UnicodeString& text) {
  static const IcuRegex code = py::CompileRegex(u"(?<![\\p{L}\\p{N}\\-\\–])[\\p{Lu}\\p{N}]+(?:[\\-\\–][\\p{Lu}\\p{N}]+)+(?![\\p{L}\\p{N}\\-\\–])");
  static const IcuRegex twoNumbers = py::CompileRegex(u"^[0-9]+[\\-\\–][0-9]+$");
  static const IcuRegex digit = py::CompileRegex(u"[0-9]");
  static const IcuRegex hyphen = py::CompileRegex(u"[\\-\\–]");
  return code.ReplaceAllFn(text, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString tok = m.group(status);
    if (!twoNumbers.FindAll(tok).empty() || digit.FindAll(tok).empty()) return tok;

    static const IcuRegex digitLetter = py::CompileRegex(u"(?<=[0-9])(?=\\p{Lu})");
    return digitLetter.ReplaceAll(hyphen.ReplaceAll(tok, u", "), u", ");
  });
}

}

FrenchRanges::FrenchRanges()
    : range_days_re_(py::CompileRegex(
          u"(mercredi|vendredi|dimanche|samedi|lundi|mardi|jeudi|lun\\.|mar\\.|mer\\.|jeu\\.|"
          u"ven\\.|sam\\.|dim\\.|lun|mar|mer|jeu|ven|sam|dim)[ ]*[\\-\\–\\—][ ]*(mercredi|"
          u"vendredi|dimanche|samedi|lundi|mardi|jeudi|lun\\.|mar\\.|mer\\.|jeu\\.|ven\\.|sam\\.|"
          u"dim\\.|lun|mar|mer|jeu|ven|sam|dim)")),
      range_months_re_(py::CompileRegex(
          u"(septembre|novembre|décembre|janvier|février|juillet|octobre|avril|jan\\.|fév\\.|"
          u"fev\\.|mar\\.|avr\\.|jun\\.|jul\\.|août|aou\\.|sep\\.|sept|oct\\.|nov\\.|déc\\.|dec\\.|"
          u"mars|juin|jan|fév|fev|mar|avr|mai|jun|jul|aou|sep|oct|nov|déc|dec)[ ]*[\\-\\–\\—][ ]*"
          u"(septembre|novembre|décembre|janvier|février|juillet|octobre|avril|jan\\.|fév\\.|"
          u"fev\\.|mar\\.|avr\\.|jun\\.|jul\\.|août|aou\\.|sep\\.|sept|oct\\.|nov\\.|déc\\.|dec\\.|"
          u"mars|juin|jan|fév|fev|mar|avr|mai|jun|jul|aou|sep|oct|nov|déc|dec)")),

      range_number_re_(py::CompileRegex(u"(?<![\\-\\–\\—\\p{L}\\p{N}])([0-9]+)[ ]*[\\-\\–\\—][ ]*([0-9]+)(?![\\-\\–\\—][\\p{L}\\p{N}])")),
      range_ordinal_re_(py::CompileRegex(u"([0-9]+(st|nd|rd|th))[ ]*[\\-\\–\\—][ ]*([0-9]+(st|nd|rd|th))")),
      range_letters_re_(py::CompileRegex(u"(?<![a-zA-Z])([A-Z]+)[ ]*[\\-\\–\\—][ ]*([A-Z]+)(?![a-z])")),
      negative_number_re_(py::CompileRegex(u"((?:^|[ ]))[\\-\\–\\—][ ]*([0-9]+)")),
      hyphened_number_re_(py::CompileRegex(u"([A-Za-z]+)[\\-\\–\\—][ ]*([0-9]+)")) {}

icu::UnicodeString FrenchRanges::ExpandRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string a = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string b = ToUtf8(m.group(2, s2));

  auto resolve = [](const std::string& s) -> std::string {
    std::string lower = PyLower(s);
    auto mit = MonthExpand().find(lower);
    if (mit != MonthExpand().end()) return mit->second;
    auto dit = DayExpand().find(lower);
    if (dit != DayExpand().end()) return dit->second;
    return s;
  };
  return FromUtf8(resolve(a) + " à " + resolve(b));
}

icu::UnicodeString FrenchRanges::ExpandNegativeNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString leading = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return leading + u"moins " + number;
}

icu::UnicodeString FrenchRanges::ExpandOrdinalRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString start = m.group(1, status);
  UErrorCode s3 = U_ZERO_ERROR;
  icu::UnicodeString end = m.group(3, s3);
  return start + u" to " + end;
}

icu::UnicodeString FrenchRanges::ExpandHyphenedNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString text = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return text + u" " + number;
}

std::string FrenchRanges::ExpandRanges(const std::string& text) const {
  icu::UnicodeString t = SpaceCodeHyphens(FromUtf8(text));

  static const IcuRegex hourRange = py::CompileRegex(u"(?<![\\d:.,])([0-9]{1,2})\\s?[hH]\\s?[-–]\\s?([0-9]{1,2})\\s?([hH])\\b");
  t = hourRange.ReplaceAll(t, u"$1 h à $2 h");

  t = range_days_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = range_months_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = range_letters_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = range_ordinal_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandOrdinalRangeMatch(m); });
  t = range_number_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = negative_number_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandNegativeNumberMatch(m); });
  t = hyphened_number_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandHyphenedNumberMatch(m); });
  return ToUtf8(t);
}

}
