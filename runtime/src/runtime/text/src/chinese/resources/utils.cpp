#include "normaliser/chinese/resources/Utils.h"

#include <vector>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::chinese {

namespace {

const icu::UnicodeString& Digits() {
  static const icu::UnicodeString d = u"零一二三四五六七八九";
  return d;
}

UChar DigitChar(int n) { return Digits()[n]; }

icu::UnicodeString ChineseCardinal(int64_t n) {
  if (n < 10) return icu::UnicodeString(DigitChar(static_cast<int32_t>(n)));
  if (n < 100) {
    int64_t t = n / 10, o = n % 10;
    icu::UnicodeString s = icu::UnicodeString(DigitChar(static_cast<int32_t>(t))) + u"十";
    if (o) s += DigitChar(static_cast<int32_t>(o));
    return s;
  }
  if (n < 1000) {
    int64_t h = n / 100, r = n % 100;
    icu::UnicodeString s = icu::UnicodeString(DigitChar(static_cast<int32_t>(h))) + u"百";
    if (r == 0) return s;
    if (r < 10) return s + u"零" + DigitChar(static_cast<int32_t>(r));
    return s + ChineseCardinal(r);
  }
  if (n < 10000) {
    int64_t th = n / 1000, r = n % 1000;
    icu::UnicodeString s = icu::UnicodeString(DigitChar(static_cast<int32_t>(th))) + u"千";
    if (r == 0) return s;
    if (r < 100) return s + u"零" + ChineseCardinal(r);
    return s + ChineseCardinal(r);
  }
  if (n < 100000000LL) {
    int64_t w = n / 10000, r = n % 10000;
    icu::UnicodeString s = ChineseCardinal(w) + u"万";
    if (r == 0) return s;
    if (r < 1000) return s + u"零" + ChineseCardinal(r);
    return s + ChineseCardinal(r);
  }
  int64_t yi = n / 100000000LL, r = n % 100000000LL;
  icu::UnicodeString s = ChineseCardinal(yi) + u"亿";
  if (r == 0) return s;
  if (r < 10000000LL) return s + u"零" + ChineseCardinal(r);
  return s + ChineseCardinal(r);
}

icu::UnicodeString IntToChineseU(int64_t n) {
  if (n == 0) return icu::UnicodeString(u"零");
  if (n < 0) return icu::UnicodeString(u"负") + IntToChineseU(-n);
  icu::UnicodeString result = ChineseCardinal(n);
  if (result.startsWith(u"一十")) {
    result = icu::UnicodeString(result, 1);
  }
  return result;
}

icu::UnicodeString ChineseCardinalDigits(std::string digits) {
  std::vector<int64_t> groups;
  while (digits.size() > 18) {
    groups.push_back(std::stoll(digits.substr(digits.size() - 8)));
    digits.resize(digits.size() - 8);
  }
  icu::UnicodeString s = ChineseCardinal(std::stoll(digits));
  for (auto it = groups.rbegin(); it != groups.rend(); ++it) {
    s += u"亿";
    if (*it == 0) continue;
    if (*it < 10000000LL) s += u"零";
    s += ChineseCardinal(*it);
  }
  return s;
}

}

std::string IntToChinese(int64_t n) { return ToUtf8(IntToChineseU(n)); }

icu::UnicodeString PyIntToChinese(const icu::UnicodeString& s) {
  std::string digits = py::IntDigits(s);
  if (digits == "0") return icu::UnicodeString(u"零");
  icu::UnicodeString result = ChineseCardinalDigits(std::move(digits));
  if (result.startsWith(u"一十")) result = icu::UnicodeString(result, 1);
  return result;
}

std::string YearToChinese(int year) {
  std::string digits = std::to_string(year);
  icu::UnicodeString out;
  for (char c : digits) {
    if (c >= '0' && c <= '9') out += DigitChar(c - '0');
  }
  return ToUtf8(out);
}

ChineseUtils::ChineseUtils() : di_ordinal_re_(py::CompileRegex(u"第([0-9]+)")) {
  comma_number_re_ = py::CompileRegex(u"([1-9][0-9]{0,2}(?:,[0-9]{3})+)");
  decimal_number_re_ = py::CompileRegex(u"([0-9]+)\\.([0-9]+)");
}

std::string ChineseUtils::ConvertNumberToOrdinal(const std::string& number) const {
  return ToUtf8(PyIntToChinese(FromUtf8(number)));
}

icu::UnicodeString ChineseUtils::ExpandDecimalPointMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString intPart = m.group(1, s1);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString fracPart = m.group(2, s2);

  icu::UnicodeString out = PyIntToChinese(intPart) + u"点";
  for (int32_t i = 0; i < fracPart.length(); ++i) {
    UChar c = fracPart[i];
    if (c >= u'0' && c <= u'9') out += DigitChar(c - u'0');
  }
  return out;
}

icu::UnicodeString ChineseUtils::ExpandNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return PyIntToChinese(m.group(0, status));
}

icu::UnicodeString ChineseUtils::ExpandDiOrdinalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return icu::UnicodeString(u"第") + PyIntToChinese(m.group(1, status));
}

std::string ChineseUtils::ExpandOrdinal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = di_ordinal_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDiOrdinalMatch(m); });
  return ToUtf8(t);
}

}
