#include "normaliser/korean/resources/Ranges.h"

#include <map>

#include "normaliser/korean/resources/PyRegex.h"

namespace normaliser::korean {

namespace {

icu::UnicodeString Day(const icu::UnicodeString& s) {
  static const std::map<icu::UnicodeString, icu::UnicodeString> kDays = {
      {u"월", u"월요일"}, {u"화", u"화요일"}, {u"수", u"수요일"}, {u"목", u"목요일"},
      {u"금", u"금요일"}, {u"토", u"토요일"}, {u"일", u"일요일"},
      {u"월요일", u"월요일"}, {u"화요일", u"화요일"}, {u"수요일", u"수요일"}, {u"목요일", u"목요일"},
      {u"금요일", u"금요일"}, {u"토요일", u"토요일"}, {u"일요일", u"일요일"},
  };
  auto it = kDays.find(s);
  return it != kDays.end() ? it->second : s;
}

icu::UnicodeString ExpandRange(icu::RegexMatcher& m) {
  return Day(py::Group(m, 1)) + u" 에서 " + Day(py::Group(m, 2));
}

#define KO_DAYS u"(월요일|화요일|수요일|목요일|금요일|토요일|일요일|월|화|수|목|금|토|일)"

}

KoreanRanges::KoreanRanges()

    : ratio_re_(py::Compile(u"([0-9]+)\\s*:\\s*([0-9]+)")),

      score_re_(py::Compile(u"([0-9]+)[ ]*[\\-\\–\\—][ ]*([0-9]+)(?=[가-힣])")),
      range_days_re_(py::Compile(KO_DAYS u"\\s*[~\\-\\–\\—]\\s*" KO_DAYS)),
      range_letters_re_(py::Compile(u"(?<![a-zA-Z])([A-Z]+)\\s*[~\\-\\–\\—]\\s*([A-Z]+)(?![a-z])")),
      range_ordinal_re_(py::Compile(u"([0-9]+(st|nd|rd|th))\\s*[~\\-\\–\\—]\\s*([0-9]+(st|nd|rd|th))")),
      range_number_re_(py::Compile(u"([0-9]+)\\s*[~\\-\\–\\—]\\s*([0-9]+)")),
      negative_number_re_(py::Compile(u"((?:^|[ ]))[~\\-\\–\\—]\\s*([0-9]+)")),
      hyphened_number_re_(py::Compile(u"([A-Za-z가-힣]+)[~\\-\\–\\—]\\s*([0-9]+)")) {}

#undef KO_DAYS

std::string KoreanRanges::ExpandRanges(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  t = ratio_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return py::Group(m, 1) + u" 대 " + py::Group(m, 2);
  });

  t = score_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return py::Group(m, 1) + u" 대 " + py::Group(m, 2);
  });
  t = range_days_re_.ReplaceAllFn(t, ExpandRange);

  t = range_letters_re_.ReplaceAllFn(t, ExpandRange);

  t = range_ordinal_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return py::Group(m, 1) + u" to " + py::Group(m, 3);
  });
  t = range_number_re_.ReplaceAllFn(t, ExpandRange);

  t = negative_number_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return py::Group(m, 1) + u"마이너스 " + py::Group(m, 2);
  });

  t = hyphened_number_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return py::Group(m, 1) + u" " + py::Group(m, 2);
  });
  return ToUtf8(t);
}

}
