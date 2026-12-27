#include "normaliser/chinese/resources/Money.h"

#include "normaliser/base/PyUnicode.h"

#include <vector>

namespace normaliser::chinese {

namespace {

std::string RemoveCommas(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) if (c != ',') out.push_back(c);
  return out;
}

std::vector<std::string> SplitOnChar(const std::string& s, char sep) {
  std::vector<std::string> parts;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i) {
    if (i == s.size() || s[i] == sep) {
      parts.push_back(s.substr(start, i - start));
      start = i + 1;
    }
  }
  return parts;
}

}

ChineseMoney::ChineseMoney()
    : yuan_re_(py::CompileRegex(u"¥([0-9]+(?:\\.[0-9]{1,2})?)")),
      pounds_re_(py::CompileRegex(u"£([0-9\\.\\,]*[0-9]+)")),
      dollars_re_(py::CompileRegex(u"\\$([0-9\\.\\,]*[0-9]+)")),
      euros_re_(py::CompileRegex(u"€([0-9\\.\\,]*[0-9]+)")),
      kroner_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]{0,1}kr[\\.]{0,1}")),
      money_units_re_(py::CompileRegex(u"[¥£\\$€]([0-9\\.\\,]*[0-9]+)[ ]*(MM|k|K|M|B|b)\\.*")) {
  money_units_dict_ = {
      {"k", "千"}, {"K", "千"}, {"M", "百万"}, {"MM", "十亿"}, {"B", "十亿"}, {"b", "十亿"},
  };
}

icu::UnicodeString ChineseMoney::ExpandYuanMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));

  auto dotPos = amount.find('.');
  if (dotPos == std::string::npos) {
    return PyIntToChinese(FromUtf8(amount)) + u"元";
  }
  std::vector<std::string> parts = SplitOnChar(amount, '.');

  std::string padded = parts[1] + "0";
  std::string centsStr = padded.substr(0, 2);
  int jiao = centsStr[0] - '0';
  int fen = centsStr[1] - '0';

  icu::UnicodeString result = PyIntToChinese(FromUtf8(parts[0])) + u"元";
  if (jiao) result += FromUtf8(IntToChinese(jiao)) + u"角";
  if (fen) result += FromUtf8(IntToChinese(fen)) + u"分";
  return result;
}

std::string ChineseMoney::ExpandCurrencyGeneric(const std::string& amountRaw,
                                                 const icu::UnicodeString& majorWord,
                                                 const icu::UnicodeString& minorWord) const {
  std::string amount = RemoveCommas(amountRaw);
  auto dotPos = amount.find('.');
  if (dotPos == std::string::npos) {
    return ToUtf8(PyIntToChinese(FromUtf8(amount)) + majorWord);
  }
  std::vector<std::string> parts = SplitOnChar(amount, '.');
  icu::UnicodeString d = PyIntToChinese(FromUtf8(parts[0]));
  icu::UnicodeString c = (!parts[1].empty()) ? PyIntToChinese(FromUtf8(parts[1])) : icu::UnicodeString();
  if (!c.isEmpty()) {
    return ToUtf8(d + majorWord + c + minorWord);
  }
  return ToUtf8(d + majorWord);
}

icu::UnicodeString ChineseMoney::ExpandDollarsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, u"美元", u"美分"));
}

icu::UnicodeString ChineseMoney::ExpandPoundsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, u"英镑", u"便士"));
}

icu::UnicodeString ChineseMoney::ExpandEurosMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, u"欧元", u"欧分"));
}

icu::UnicodeString ChineseMoney::ExpandKronerMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, u"克朗", u"厄尔"));
}

icu::UnicodeString ChineseMoney::ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  std::string numberStr = RemoveCommas(ToUtf8(m.group(1, s1)));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string unitKey = ToUtf8(m.group(2, s2));
  UErrorCode s0 = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(s0);

  std::string number = utils_.ExpandDecimal(numberStr);
  number = utils_.ExpandNumber(number);
  const std::string& unitWord = money_units_dict_.at(unitKey);

  icu::UnicodeString currency;
  if (whole.indexOf(u'¥') >= 0) currency = u"人民币";
  else if (whole.indexOf(u'$') >= 0) currency = u"美元";
  else if (whole.indexOf(u'£') >= 0) currency = u"英镑";
  else if (whole.indexOf(u'€') >= 0) currency = u"欧元";

  return FromUtf8(number) + FromUtf8(unitWord) + currency;
}

std::string ChineseMoney::ExpandCurrency(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = money_units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMoneyUnitsMatch(m); });
  t = yuan_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandYuanMatch(m); });
  t = dollars_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });
  t = pounds_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = euros_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = kroner_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandKronerMatch(m); });
  return ToUtf8(t);
}

}
