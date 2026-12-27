#include "normaliser/korean/resources/Date.h"

#include <array>
#include <stdexcept>

#include "normaliser/korean/resources/PyRegex.h"
#include "normaliser/korean/resources/Utils.h"

namespace normaliser::korean {

namespace {

const icu::UnicodeString& MonthName(long long m) {
  static const std::array<icu::UnicodeString, 13> kNames = {
      u"", u"일월", u"이월", u"삼월", u"사월", u"오월", u"유월",
      u"칠월", u"팔월", u"구월", u"시월", u"십일월", u"십이월",
  };

  return kNames.at(static_cast<size_t>(m));
}

long long Num(icu::RegexMatcher& m, int32_t g) { return py::SmallValue(py::PyInt(py::Group(m, g))); }

icu::UnicodeString Year(icu::RegexMatcher& m, int32_t g) { return SinoKoreanOf(py::Group(m, g)) + u"년"; }
icu::UnicodeString Day(icu::RegexMatcher& m, int32_t g) { return SinoKoreanOf(py::Group(m, g)) + u"일"; }

}

KoreanDate::KoreanDate()
    : iso_re_(py::Compile(
          u"\\b((?:19|20)\\d{2})[.\\-\\/](0?[1-9]|1[0-2])[.\\-\\/](0?[1-9]|[12]\\d|3[01])(?![0-9])")),
      dmy_re_(py::Compile(
          u"\\b(0?[1-9]|[12]\\d|3[01])[.\\-\\/](0?[1-9]|1[0-2])[.\\-\\/]((?:19|20)\\d{2})(?![0-9])")),
      korean_full_re_(py::Compile(
          u"\\b((?:19|20)\\d{2})년\\s*(0?[1-9]|1[0-2])월\\s*(0?[1-9]|[12]\\d|3[01])일\\b")),
      md_re_(py::Compile(u"\\b(0?[1-9]|1[0-2])월\\s*(0?[1-9]|[12]\\d|3[01])일\\b")),
      year_re_(py::Compile(u"\\b((?:19|20)\\d{2})년\\b")),
      month_only_re_(py::Compile(u"(?<![0-9])(0?[1-9]|1[0-2])월(?![0-9])")) {}

std::string KoreanDate::ExpandDecade(const std::string&) const {
  throw std::logic_error("KoreanDate::ExpandDecade: unreachable in the Python source");
}

std::string KoreanDate::ExpandDate(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  t = iso_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return Year(m, 1) + u" " + MonthName(Num(m, 2)) + u" " + Day(m, 3);
  });

  t = dmy_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return Year(m, 3) + u" " + MonthName(Num(m, 2)) + u" " + Day(m, 1);
  });

  t = korean_full_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return Year(m, 1) + u" " + MonthName(Num(m, 2)) + u" " + Day(m, 3);
  });

  t = md_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) { return MonthName(Num(m, 1)) + u" " + Day(m, 2); });

  t = year_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) { return Year(m, 1); });

  t = month_only_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) { return MonthName(Num(m, 1)); });
  return ToUtf8(t);
}

}
