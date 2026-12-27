#include "normaliser/chinese/resources/Ranges.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::chinese {

ChineseRanges::ChineseRanges()
    : ratio_re_(py::CompileRegex(u"([0-9]+)\\s*:\\s*([0-9]+)")),
      range_days_re_(py::CompileRegex(u"_DUMMY_DAYS_")),
      range_months_re_(py::CompileRegex(u"_DUMMY_MONTHS_")),
      range_number_re_(py::CompileRegex(u"([0-9]+)[ ]*[\\-\\–\\—][ ]*([0-9]+)")),
      range_ordinal_re_(py::CompileRegex(u"([0-9]+(st|nd|rd|th))[ ]*[\\-\\–\\—][ ]*([0-9]+(st|nd|rd|th))")),

      range_letters_re_(py::CompileRegex(u"(?<![a-zA-Z])([A-Z]+)[ ]*[\\-\\–\\—][ ]*([A-Z]+)(?![a-z])")),
      negative_number_re_(py::CompileRegex(u"((?:^|[ ]))[\\-\\–\\—][ ]*([0-9]+)")),
      hyphened_number_re_(py::CompileRegex(u"([A-Za-z]+)[\\-\\–\\—][ ]*([0-9]+)")) {}

icu::UnicodeString ChineseRanges::ExpandRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString a = m.group(1, s1);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString b = m.group(2, s2);
  return a + u"到" + b;
}

icu::UnicodeString ChineseRanges::ExpandOrdinalRangeMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString a = m.group(1, s1);
  UErrorCode s3 = U_ZERO_ERROR;
  icu::UnicodeString b = m.group(3, s3);
  return a + u"到" + b;
}

icu::UnicodeString ChineseRanges::ExpandNegativeNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString leading = m.group(1, s1);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return leading + u"负" + number;
}

icu::UnicodeString ChineseRanges::ExpandHyphenedNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString text = m.group(1, s1);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  return text + u" " + number;
}

std::string ChineseRanges::ExpandRanges(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  t = ratio_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode s1 = U_ZERO_ERROR;
    icu::UnicodeString g1 = m.group(1, s1);
    UErrorCode s2 = U_ZERO_ERROR;
    icu::UnicodeString g2 = m.group(2, s2);
    return g1 + u" 比 " + g2;
  });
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
