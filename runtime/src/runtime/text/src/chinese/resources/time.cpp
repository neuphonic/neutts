#include "normaliser/chinese/resources/Time.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/chinese/resources/Utils.h"

namespace normaliser::chinese {

ChineseTime::ChineseTime()
    : ampm_re_(py::CompileRegex(u"([0-9]{1,2}):([0-9]{2})[ ]*(AM|PM|am|pm|上午|下午)")),
      time_re_(py::CompileRegex(u"([0-9]{1,2}):([0-9]{2})")),
      cn_time_arabic_re_(py::CompileRegex(u"([0-9]{1,2})点([0-9]{1,2})分?")),
      cn_shi_fen_re_(py::CompileRegex(u"([0-9]{1,2})时([0-9]{1,2})分")),
      cn_shi_re_(py::CompileRegex(u"([0-9]{1,2})时(?![0-9])")) {}

icu::UnicodeString ChineseTime::ExpandHm(int hour, int minute) {
  icu::UnicodeString h = FromUtf8(IntToChinese(hour));
  if (minute == 0) return h + u"点钟";
  if (minute == 15) return h + u"点一刻";
  if (minute == 30) return h + u"点半";
  if (minute == 45) return h + u"点三刻";
  return h + u"点" + FromUtf8(IntToChinese(minute)) + u"分";
}

icu::UnicodeString ChineseTime::ExpandAmpmMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  int hour = std::stoi(ToUtf8(m.group(1, s1)));
  UErrorCode s2 = U_ZERO_ERROR;
  int minute = std::stoi(ToUtf8(m.group(2, s2)));
  UErrorCode s3 = U_ZERO_ERROR;

  icu::UnicodeString marker = py::Upper(m.group(3, s3));

  icu::UnicodeString prefix;
  if ((marker == u"PM" || marker == u"下午") && hour < 12) {
    prefix = u"下午";
  } else if (marker == u"AM" || marker == u"上午") {
    prefix = u"上午";
  }
  return prefix + ExpandHm(hour, minute);
}

icu::UnicodeString ChineseTime::ExpandTimeMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  int hour = std::stoi(ToUtf8(m.group(1, s1)));
  UErrorCode s2 = U_ZERO_ERROR;
  int minute = std::stoi(ToUtf8(m.group(2, s2)));
  return ExpandHm(hour, minute);
}

icu::UnicodeString ChineseTime::ExpandCnTimeArabicMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  int hour = std::stoi(ToUtf8(m.group(1, s1)));
  UErrorCode s2 = U_ZERO_ERROR;
  int minute = std::stoi(ToUtf8(m.group(2, s2)));
  return ExpandHm(hour, minute);
}

icu::UnicodeString ChineseTime::ExpandCnShiFenMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  int hour = std::stoi(ToUtf8(m.group(1, s1)));
  UErrorCode s2 = U_ZERO_ERROR;
  int minute = std::stoi(ToUtf8(m.group(2, s2)));
  return FromUtf8(IntToChinese(hour)) + u"时" + FromUtf8(IntToChinese(minute)) + u"分";
}

icu::UnicodeString ChineseTime::ExpandCnShiMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  int hour = std::stoi(ToUtf8(m.group(1, s1)));
  return FromUtf8(IntToChinese(hour)) + u"时";
}

std::string ChineseTime::Normalise(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = ampm_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandAmpmMatch(m); });
  t = time_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandTimeMatch(m); });
  t = cn_time_arabic_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandCnTimeArabicMatch(m); });
  t = cn_shi_fen_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandCnShiFenMatch(m); });
  t = cn_shi_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandCnShiMatch(m); });
  return ToUtf8(t);
}

}
