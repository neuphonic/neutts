#include "normaliser/chinese/resources/Date.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/chinese/resources/Utils.h"

namespace normaliser::chinese {

ChineseDate::ChineseDate()
    : cn_full_date_re_(py::CompileRegex(u"([0-9]{4})年([0-9]{1,2})月([0-9]{1,2})日")),
      cn_year_month_re_(py::CompileRegex(u"([0-9]{4})年([0-9]{1,2})月(?![0-9])")),
      cn_year_re_(py::CompileRegex(u"([0-9]{4})年")),
      cn_month_day_re_(py::CompileRegex(u"([0-9]{1,2})月([0-9]{1,2})日")),

      year_month_day_numerical_re_(py::CompileRegex(
          u"\\b(?P<year>[0-9]{4})[\\/\\-]"
          u"(?P<month>0?[1-9]|1[0-2])[\\/\\-]"
          u"(?P<day>0?[1-9]|[12][0-9]|3[01])\\b")) {}

icu::UnicodeString ChineseDate::ExpandCnFullDateMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  int year = std::stoi(ToUtf8(m.group(1, s1)));
  UErrorCode s2 = U_ZERO_ERROR;
  int month = std::stoi(ToUtf8(m.group(2, s2)));
  UErrorCode s3 = U_ZERO_ERROR;
  int day = std::stoi(ToUtf8(m.group(3, s3)));
  return FromUtf8(YearToChinese(year)) + u"年" + FromUtf8(IntToChinese(month)) + u"月" +
         FromUtf8(IntToChinese(day)) + u"日";
}

icu::UnicodeString ChineseDate::ExpandCnYearMonthMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  int year = std::stoi(ToUtf8(m.group(1, s1)));
  UErrorCode s2 = U_ZERO_ERROR;
  int month = std::stoi(ToUtf8(m.group(2, s2)));
  return FromUtf8(YearToChinese(year)) + u"年" + FromUtf8(IntToChinese(month)) + u"月";
}

icu::UnicodeString ChineseDate::ExpandCnYearMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  int year = std::stoi(ToUtf8(m.group(1, s1)));
  return FromUtf8(YearToChinese(year)) + u"年";
}

icu::UnicodeString ChineseDate::ExpandCnMonthDayMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  int month = std::stoi(ToUtf8(m.group(1, s1)));
  UErrorCode s2 = U_ZERO_ERROR;
  int day = std::stoi(ToUtf8(m.group(2, s2)));
  return FromUtf8(IntToChinese(month)) + u"月" + FromUtf8(IntToChinese(day)) + u"日";
}

icu::UnicodeString ChineseDate::ExpandWesternDateMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  int year = std::stoi(ToUtf8(m.group(1, s1)));
  UErrorCode s2 = U_ZERO_ERROR;
  int month = std::stoi(ToUtf8(m.group(2, s2)));
  UErrorCode s3 = U_ZERO_ERROR;
  int day = std::stoi(ToUtf8(m.group(3, s3)));
  return FromUtf8(YearToChinese(year)) + u"年" + FromUtf8(IntToChinese(month)) + u"月" +
         FromUtf8(IntToChinese(day)) + u"日";
}

std::string ChineseDate::ExpandDate(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = cn_full_date_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandCnFullDateMatch(m); });
  t = cn_year_month_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandCnYearMonthMatch(m); });
  t = cn_year_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandCnYearMatch(m); });
  t = cn_month_day_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandCnMonthDayMatch(m); });
  t = year_month_day_numerical_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandWesternDateMatch(m); });
  return ToUtf8(t);
}

std::string ChineseDate::ExpandMonth(const std::string& text) const { return text; }

std::string ChineseDate::ExpandDecade(const std::string& text) const { return text; }

}
