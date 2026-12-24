#include "normaliser/spanish/resources/Money.h"

#include <algorithm>
#include <set>
#include <vector>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::spanish {

namespace {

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

std::string ToInt(const std::string& s) { return s.empty() ? std::string("0") : py::IntDigits(FromUtf8(s)); }

}

SpanishMoney::SpanishMoney()
    : pounds_re_(py::CompileRegex(u"£([0-9\\.\\,]*[0-9]+)")),
      dollars_re_(py::CompileRegex(u"\\$([0-9\\.\\,]*[0-9]+)")),
      euros_re_(py::CompileRegex(u"€([0-9\\.\\,]*[0-9]+)")),
      kroner_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]{0,1}kr[\\.]{0,1}")),

      money_units_re_(py::CompileRegex(u"[£|\\$|€]([0-9\\.\\,]*[0-9]+)[ ]*(MM|k|K|M|B|b)\\.*")),
      us_dollar_re_(py::CompileRegex(u"\\bUS\\$")),

      scale_word_re_(py::CompileRegex(u"([£\\$€])[ ]?([0-9]+(?:[.,][0-9]+)?)[ ]+(mil|millón|millones|billón|billones)\\b"
                                      u"(?:[ ]+(?:de[ ]+)?(?:dólares|dólar|euros?|libras?)\\b)?")),
      range_post_re_(py::CompileRegex(u"([0-9]+[ ]?[-–][ ]?[0-9]+)[ ]*€")),
      money_units_post_re_(py::CompileRegex(u"(?<![0-9.,])([0-9]+(?:[.,][0-9]+)?)[ ]*(MM|k|K|M|B|b)[ ]*[£\\$€]")),
      pounds_post_re_(py::CompileRegex(u"(?<![0-9.,])([0-9]+(?:[.,][0-9]{1,2})?)[ ]*£")),
      dollars_post_re_(py::CompileRegex(u"(?<![0-9.,])([0-9]+(?:[.,][0-9]{1,2})?)[ ]*\\$")),
      euros_post_re_(py::CompileRegex(u"(?<![0-9.,])([0-9]+(?:[.,][0-9]{1,2})?)[ ]*€")),
      pounds_spaced_re_(py::CompileRegex(u"£ ([0-9\\.\\,]*[0-9]+)")),
      dollars_spaced_re_(py::CompileRegex(u"\\$ ([0-9\\.\\,]*[0-9]+)")),
      euros_spaced_re_(py::CompileRegex(u"€ ([0-9\\.\\,]*[0-9]+)")),
      euro_sign_re_(py::CompileRegex(u"[ ]*€")) {
  money_units_dict_ = {
      {"k", "mil"}, {"K", "mil"}, {"M", "millones"},
      {"MM", "mil millones"}, {"B", "mil millones"}, {"b", "mil millones"},
  };
  currency_names_ = {
      {"dollar", {"dólar", "dólares"}}, {"cent", {"céntimo", "céntimos"}},
      {"pound", {"libra", "libras"}}, {"penny", {"penique", "peniques"}},
      {"pence", {"penique", "peniques"}}, {"euro", {"euro", "euros"}},
      {"krone", {"corona", "coronas"}}, {"ore", {"öre", "öre"}},
  };
}

std::pair<std::string, std::string> SpanishMoney::ParseAmount(const std::string& matchStr) const {
  static const IcuRegex thousandsDot = py::CompileRegex(u"\\.(?=[0-9]{3}(?:[,.]|$))");
  std::string normalized = ToUtf8(thousandsDot.ReplaceAll(FromUtf8(matchStr), u""));

  std::vector<std::string> parts;
  const bool hasComma = normalized.find(',') != std::string::npos;
  const bool hasDot = normalized.find('.') != std::string::npos;
  if (hasComma && hasDot) {

    const char sep = (normalized.rfind(',') > normalized.rfind('.')) ? ',' : '.';
    const char other = (sep == ',') ? '.' : ',';
    normalized.erase(std::remove(normalized.begin(), normalized.end(), other), normalized.end());
    parts = SplitOnChar(normalized, sep);
  } else if (hasComma) {
    parts = SplitOnChar(normalized, ',');
  } else if (normalized.find('.') != std::string::npos) {
    parts = SplitOnChar(normalized, '.');
  } else {
    parts = {normalized};
  }
  if (parts.size() == 2 && parts[1].size() == 1) parts[1] += '0';
  std::string major = ToInt(parts[0]);
  std::string minor = (parts.size() > 1) ? ToInt(parts[1]) : std::string("0");
  return {major, minor};
}

std::string SpanishMoney::Apocopate(const std::string& words, const std::string& unit) {
  static const std::set<std::string> kFeminineUnits = {"libra", "libras", "corona", "coronas"};
  const bool fem = kFeminineUnits.count(unit) > 0;
  auto endsWith = [&](const std::string& suffix) {
    return words.size() >= suffix.size() && words.compare(words.size() - suffix.size(), suffix.size(), suffix) == 0;
  };
  if (endsWith("veintiuno")) return words.substr(0, words.size() - 9) + (fem ? "veintiuna" : "veintiún");
  if (endsWith("uno")) return words.substr(0, words.size() - 3) + (fem ? "una" : "un");
  return words;
}

std::string SpanishMoney::ExpandCurrencyGeneric(const std::string& matchStr, const std::string& majorKey,
                                                 const std::string& minorKey) const {

  auto [major, minor] = ParseAmount(matchStr);
  const bool hasMajor = major != "0";
  const bool hasMinor = minor != "0";
  const auto& majorNames = currency_names_.at(majorKey);
  const auto& minorNames = currency_names_.at(minorKey);
  if (hasMajor && hasMinor) {
    const std::string& majorUnit = (major == "1") ? majorNames.first : majorNames.second;
    const std::string& minorUnit = (minor == "1") ? minorNames.first : minorNames.second;
    std::string majorWords = Apocopate(utils_.ExpandNumber(major), majorUnit);
    std::string minorWords = Apocopate(utils_.ExpandNumber(minor), minorUnit);
    return majorWords + " " + majorUnit + ", " + minorWords + " " + minorUnit;
  }
  if (hasMajor) {
    const std::string& majorUnit = (major == "1") ? majorNames.first : majorNames.second;
    std::string majorWords = Apocopate(utils_.ExpandNumber(major), majorUnit);
    return majorWords + " " + majorUnit;
  }
  if (hasMinor) {
    const std::string& minorUnit = (minor == "1") ? minorNames.first : minorNames.second;
    std::string minorWords = Apocopate(utils_.ExpandNumber(minor), minorUnit);
    return minorWords + " " + minorUnit;
  }
  return "cero " + majorNames.second;
}

icu::UnicodeString SpanishMoney::ExpandEurosMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "euro", "cent"));
}

icu::UnicodeString SpanishMoney::ExpandDollarsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "dollar", "cent"));
}

icu::UnicodeString SpanishMoney::ExpandPoundsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "pound", "penny"));
}

icu::UnicodeString SpanishMoney::ExpandKronerMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "krone", "ore"));
}

icu::UnicodeString SpanishMoney::ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string numberStr = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string unitKey = ToUtf8(m.group(2, s2));
  UErrorCode s0 = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(s0);

  std::string number = utils_.ExpandDecimal(numberStr);
  number = utils_.ExpandNumber(number);
  const std::string& unit = money_units_dict_.at(unitKey);

  static const std::vector<std::string> kLargeScale = {"M", "MM", "B", "b"};
  std::string currencyName;
  if (whole.indexOf(u'€') >= 0) currencyName = currency_names_.at("euro").second;
  else if (whole.indexOf(u'$') >= 0) currencyName = currency_names_.at("dollar").second;
  else if (whole.indexOf(u'£') >= 0) currencyName = currency_names_.at("pound").second;

  bool isLargeScale = false;
  for (const auto& k : kLargeScale) {
    if (k == unitKey) { isLargeScale = true; break; }
  }
  std::string currency = (!currencyName.empty() && isLargeScale) ? ("de " + currencyName) : currencyName;

  return py::Strip(FromUtf8(number + " " + unit + " " + currency));
}

icu::UnicodeString SpanishMoney::ExpandScaleWordMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  const icu::UnicodeString symbol = m.group(1, status), number = m.group(2, status), scale = m.group(3, status);
  const char* currency = symbol == u"€" ? "euro" : symbol == u"£" ? "pound" : "dollar";
  return (number == u"1" ? icu::UnicodeString(u"un") : number) + u" " + scale + (scale == u"mil" ? u" " : u" de ") +
         FromUtf8(currency_names_.at(currency).second);
}

std::string SpanishMoney::ExpandCurrency(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  static const IcuRegex negative = py::CompileRegex(
      u"(?<![\\w.,\\-−])(?<!\\d )[-−](?=(?:US|R)?[€$£]\\s?\\d|\\d[\\d.,]*\\s?[€$£])");
  t = negative.ReplaceAll(t, u"menos ");
  t = us_dollar_re_.ReplaceAll(t, u"\\$");
  t = scale_word_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandScaleWordMatch(m); });
  t = range_post_re_.ReplaceAll(t, u"$1 euros");
  t = money_units_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMoneyUnitsMatch(m); });

  t = money_units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMoneyUnitsMatch(m); });
  t = pounds_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });
  t = euros_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = pounds_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });
  t = euros_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = pounds_spaced_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_spaced_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });
  t = euros_spaced_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = euro_sign_re_.ReplaceAll(t, u" euros");
  t = kroner_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandKronerMatch(m); });
  return ToUtf8(t);
}

}
