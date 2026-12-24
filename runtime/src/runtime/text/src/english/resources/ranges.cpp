#include "normaliser/english/resources/Ranges.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::english {

namespace {

const std::vector<icu::UnicodeString>& Months() {
  static const std::vector<icu::UnicodeString> months = {
      u"jan", u"feb", u"mar", u"apr", u"may", u"jun", u"jul", u"aug", u"sept", u"oct",
      u"nov", u"dec", u"Jan", u"Feb", u"Mar", u"Apr", u"May", u"Jun", u"Jul", u"Aug",
      u"Sept", u"Oct", u"Nov", u"Dec", u"jan.", u"feb.", u"mar.", u"apr.", u"may.",
      u"jun.", u"jul.", u"aug.", u"sept.", u"oct.", u"nov.", u"dec.", u"Jan.", u"Feb.",
      u"Mar.", u"Apr.", u"May.", u"Jun.", u"Jul.", u"Aug.", u"Sept.", u"Oct.", u"Nov.",
      u"Dec.", u"January", u"February", u"March", u"April", u"May", u"June", u"July",
      u"August", u"September", u"October", u"November", u"December", u"january",
      u"february", u"march", u"april", u"may", u"june", u"july", u"august",
      u"september", u"october", u"november", u"december",
  };
  return months;
}

const std::vector<icu::UnicodeString>& Days() {
  static const std::vector<icu::UnicodeString> days = {
      u"mon", u"tues", u"weds", u"thurs", u"fri", u"sat", u"sun", u"mon.", u"tues.",
      u"weds.", u"thurs.", u"fri.", u"sat.", u"sun.", u"Mon", u"Tues", u"Weds",
      u"Thurs", u"Fri", u"Sat", u"Sun", u"Mon.", u"Tues.", u"Weds.", u"Thurs.",
      u"Fri.", u"Sat.", u"Sun.", u"Monday", u"Tuesday", u"Wednesday", u"Thursday",
      u"Friday", u"Saturday", u"Sunday",
  };
  return days;
}

icu::UnicodeString JoinAlternation(const std::vector<icu::UnicodeString>& items) {
  icu::UnicodeString out;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out += u"|";
    out += items[i];
  }
  return out;
}

}

EnglishRanges::EnglishRanges()
    : score_re_(py::CompileRegex(u"(?<![0-9])([0-9])-([0-9])(?![0-9])")),
      range_number_re_(py::CompileRegex(u"([0-9]+)[ ]*[\\-\\–\\—][ ]*([0-9]+)")),
      range_ordinal_re_(py::CompileRegex(u"([0-9]+(st|nd|rd|th))[ ]*[\\-\\–\\—][ ]*([0-9]+(st|nd|rd|th))")),
      range_letters_re_(py::CompileRegex(u"(?<![a-zA-Z])([A-Z]+)[ ]*[\\-\\–\\—][ ]*([A-Z]+)(?![a-z])")),
      range_days_re_(py::CompileRegex(icu::UnicodeString(u"(") + JoinAlternation(Days()) +
                      icu::UnicodeString(u")[ ]*[\\-\\–\\—][ ]*(") + JoinAlternation(Days()) +
                      icu::UnicodeString(u")"))),
      range_months_re_(py::CompileRegex(icu::UnicodeString(u"(") + JoinAlternation(Months()) +
                        icu::UnicodeString(u")[ ]*[\\-\\–\\—][ ]*(") + JoinAlternation(Months()) +
                        icu::UnicodeString(u")"))),
      negative_number_re_(py::CompileRegex(u"((?:^|[ ]))[\\-\\–\\—][ ]*([0-9]+)")),
      hyphened_number_re_(py::CompileRegex(u"([A-Za-z]+)[\\-\\–\\—][ ]*([0-9]+)")) {}

icu::UnicodeString EnglishRanges::ExpandRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString g1 = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString g2 = m.group(2, s2);
  return g1 + u" to " + g2;
}

icu::UnicodeString EnglishRanges::ExpandScoreMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString g1 = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString g2 = m.group(2, s2);
  return g1 + u" " + g2;
}

icu::UnicodeString EnglishRanges::ExpandNegativeNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString leading = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return leading + u"minus " + number;
}

icu::UnicodeString EnglishRanges::ExpandOrdinalRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString start = m.group(1, status);
  UErrorCode s3 = U_ZERO_ERROR;
  icu::UnicodeString end = m.group(3, s3);
  return start + u" to " + end;
}

icu::UnicodeString EnglishRanges::ExpandHyphenedNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString text = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return text + u" " + number;
}

std::string EnglishRanges::ExpandRanges(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = range_days_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = range_months_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = range_letters_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = range_ordinal_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandOrdinalRangeMatch(m); });
  t = score_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandScoreMatch(m); });
  t = range_number_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRangeMatch(m); });
  t = negative_number_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandNegativeNumberMatch(m); });
  t = hyphened_number_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandHyphenedNumberMatch(m); });
  return ToUtf8(t);
}

}
