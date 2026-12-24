#include "normaliser/korean/resources/Time.h"

#include <array>
#include <map>

#include "normaliser/korean/resources/PyRegex.h"
#include "normaliser/korean/resources/Utils.h"

namespace normaliser::korean {

namespace {

icu::UnicodeString HourWord(const std::string& canonical) {
  static const std::array<const char16_t*, 24> kNative = {
      nullptr,  u"한",     u"두",     u"세",     u"네",     u"다섯",   u"여섯",   u"일곱",
      u"여덟",  u"아홉",   u"열",     u"열한",   u"열두",   u"열세",   u"열네",   u"열다섯",
      u"열여섯", u"열일곱", u"열여덟", u"열아홉", u"스물",   u"스물한", u"스물두", u"스물세",
  };
  long long h = py::SmallValue(canonical);
  if (h >= 1 && h <= 23) return kNative[static_cast<size_t>(h)];
  return SinoKorean(canonical);
}

icu::UnicodeString AmPm(const icu::UnicodeString& marker) {
  static const std::map<icu::UnicodeString, icu::UnicodeString> kDict = {
      {u"AM", u"오전"},   {u"PM", u"오후"},   {u"am", u"오전"},   {u"pm", u"오후"},
      {u"A.M.", u"오전"}, {u"P.M.", u"오후"}, {u"a.m.", u"오전"}, {u"p.m.", u"오후"},
      {u"오전", u"오전"}, {u"오후", u"오후"},
  };
  auto it = kDict.find(marker);
  return it != kDict.end() ? it->second : icu::UnicodeString();
}

}

KoreanTime::KoreanTime()
    : time_re_(py::Compile(
          u"(오전|오후|AM|PM|am|pm|A\\.M\\.|P\\.M\\.|a\\.m\\.|p\\.m\\.)\\s*"
          u"(1[0-2]|0?[1-9])\\s*[:,시]\\s*([0-5][0-9])\\s*분?"
          u"|(1[0-2]|0?[1-9])\\s*[:,시]\\s*([0-5][0-9])\\s*분?\\s*"
          u"(오전|오후|AM|PM|am|pm|A\\.M\\.|P\\.M\\.|a\\.m\\.|p\\.m\\.)")),
      time_no_ampm_re_(py::Compile(
          u"\\b(2[0-3]|1[0-9]|0?[0-9])\\s*[:]\\s*([0-5][0-9])\\b"
          u"(?!\\s*(?:오전|오후|AM|PM|am|pm))")),
      hour_only_re_(py::Compile(u"\\b(1[0-2]|[1-9])시(?!\\s*[0-5])")),
      hour_min_re_(py::Compile(u"\\b(1[0-2]|[1-9])시\\s*([0-5][0-9])분")) {}

std::string KoreanTime::Normalise(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  t = time_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    icu::UnicodeString ampm;
    std::string hour, minute;

    if (py::Participated(m, 1) && !py::Group(m, 1).isEmpty()) {
      ampm = AmPm(py::Group(m, 1));
      hour = py::PyInt(py::Group(m, 2));
      minute = py::PyInt(py::Group(m, 3));
    } else {
      hour = py::PyInt(py::Group(m, 4));
      minute = py::PyInt(py::Group(m, 5));
      ampm = AmPm(py::Group(m, 6));
    }
    icu::UnicodeString out = ampm + u" " + HourWord(hour) + u" 시";
    if (!py::IsZero(minute)) out += icu::UnicodeString(u" ") + SinoKorean(minute) + u" 분";
    return py::Strip(out);
  });

  t = hour_min_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return HourWord(py::PyInt(py::Group(m, 1))) + u" 시 " + SinoKoreanOf(py::Group(m, 2)) + u" 분";
  });

  t = hour_only_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return HourWord(py::PyInt(py::Group(m, 1))) + u" 시";
  });

  t = time_no_ampm_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    std::string hour = py::PyInt(py::Group(m, 1));
    std::string minute = py::PyInt(py::Group(m, 2));
    if (py::IsZero(hour) && py::IsZero(minute)) return u"자정";
    if (py::IsZero(hour)) return icu::UnicodeString(u"영 시 ") + SinoKorean(minute) + u" 분";
    if (py::IsZero(minute)) return HourWord(hour) + u" 시";
    return HourWord(hour) + u" 시 " + SinoKorean(minute) + u" 분";
  });

  return ToUtf8(t);
}

}
