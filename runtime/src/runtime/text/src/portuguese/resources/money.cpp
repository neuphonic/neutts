#include "normaliser/portuguese/resources/Money.h"

#include <algorithm>
#include <set>
#include <vector>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::portuguese {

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

PortugueseMoney::PortugueseMoney()
    : reais_re_(py::CompileRegex(u"R\\$\\s*([0-9](?:[0-9\\.,]*[0-9])?)")),
      pounds_re_(py::CompileRegex(u"£([0-9\\.\\,]*[0-9]+)")),
      dollars_re_(py::CompileRegex(u"\\$([0-9\\.\\,]*[0-9]+)")),
      euros_re_(py::CompileRegex(u"€([0-9\\.\\,]*[0-9]+)")),

      money_units_re_(py::CompileRegex(u"(?:R\\$\\s*|[\\$£€])([0-9\\.\\,]*[0-9]+)[ ]*(MM|mi|bi|tri|k|K|M|B|b)(?![a-zà-ú])\\.*")),
      us_dollar_re_(py::CompileRegex(u"\\bUS\\$")),

      scale_word_re_(py::CompileRegex(u"(R\\$|[£\\$€])[ ]?([0-9]+(?:[.,][0-9]+)?)[ ]+(mil|milhão|milhões|bilhão|bilhões|bilião|biliões|trilhão|trilhões)\\b"
                                      u"(?:[ ]+(?:de[ ]+)?(?:reais|real|dólares|dólar|euros?|libras?)\\b)?")),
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
      {"k", "mil"}, {"K", "mil"}, {"M", "milhões"},
      {"MM", "bilhões"}, {"B", "bilhões"}, {"b", "bilhões"},
      {"mi", "milhões"}, {"bi", "bilhões"}, {"tri", "trilhões"},
  };
  currency_names_ = {
      {"real", {"real", "reais"}}, {"centavo", {"centavo", "centavos"}},
      {"dollar", {"dólar", "dólares"}}, {"cent", {"centavo", "centavos"}},
      {"pound", {"libra", "libras"}}, {"penny", {"penny", "pence"}},
      {"euro", {"euro", "euros"}},
  };
}

std::pair<std::string, std::string> PortugueseMoney::ParseAmount(const std::string& matchStr) const {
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
  std::string major = ToInt(parts[0]);
  std::string minor = "0";
  if (parts.size() > 1 && !parts[1].empty()) {
    std::string frac = parts[1].substr(0, 2);
    while (frac.size() < 2) frac += "0";
    minor = ToInt(frac);
  }
  return {major, minor};
}

std::string PortugueseMoney::Agree(const std::string& words, const std::string& unit) {
  static const std::set<std::string> kFeminineUnits = {"libra", "libras", "coroa", "coroas"};
  if (kFeminineUnits.count(unit) == 0) return words;
  static const std::pair<std::string, std::string> kForms[] = {{"um", "uma"}, {"dois", "duas"}};
  for (const auto& [masc, fem] : kForms) {
    const std::string spaced = " " + masc;
    const bool endsSpaced = words.size() >= spaced.size() &&
                            words.compare(words.size() - spaced.size(), spaced.size(), spaced) == 0;
    if (words == masc || endsSpaced) return words.substr(0, words.size() - masc.size()) + fem;
  }
  return words;
}

std::string PortugueseMoney::ExpandCurrencyGeneric(const std::string& matchStr, const std::string& majorKey,
                                                     const std::string& minorKey) const {

  auto [major, minor] = ParseAmount(matchStr);
  const bool hasMajor = major != "0";
  const bool hasMinor = minor != "0";
  const auto& majorNames = currency_names_.at(majorKey);
  const auto& minorNames = currency_names_.at(minorKey);
  if (hasMajor && hasMinor) {
    const std::string& majorUnit = (major == "1") ? majorNames.first : majorNames.second;
    const std::string& minorUnit = (minor == "1") ? minorNames.first : minorNames.second;
    std::string majorWords = Agree(utils_.ExpandNumber(major), majorUnit);
    std::string minorWords = Agree(utils_.ExpandNumber(minor), minorUnit);
    return majorWords + " " + majorUnit + " e " + minorWords + " " + minorUnit;
  }
  if (hasMajor) {
    const std::string& majorUnit = (major == "1") ? majorNames.first : majorNames.second;
    return Agree(utils_.ExpandNumber(major), majorUnit) + " " + majorUnit;
  }
  if (hasMinor) {
    const std::string& minorUnit = (minor == "1") ? minorNames.first : minorNames.second;
    return Agree(utils_.ExpandNumber(minor), minorUnit) + " " + minorUnit;
  }
  return "zero " + majorNames.second;
}

icu::UnicodeString PortugueseMoney::ExpandReaisMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "real", "centavo"));
}

icu::UnicodeString PortugueseMoney::ExpandDollarsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "dollar", "cent"));
}

icu::UnicodeString PortugueseMoney::ExpandPoundsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "pound", "penny"));
}

icu::UnicodeString PortugueseMoney::ExpandEurosMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "euro", "cent"));
}

icu::UnicodeString PortugueseMoney::ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string numberStr = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string unitKey = ToUtf8(m.group(2, s2));
  UErrorCode s0 = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(s0);

  const std::string& scale = money_units_dict_.at(unitKey);

  std::string ccy = "euros";
  if (whole.indexOf(u'R') >= 0) ccy = "reais";
  else if (whole.indexOf(u'$') >= 0) ccy = "dólares";
  else if (whole.indexOf(u'£') >= 0) ccy = "libras";

  return FromUtf8(utils_.ExpandNumber(utils_.ExpandDecimal(numberStr)) + " " + scale + (scale == "mil" ? " " : " de ") + ccy);
}

icu::UnicodeString PortugueseMoney::ExpandScaleWordMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  const icu::UnicodeString symbol = m.group(1, status), number = m.group(2, status), scale = m.group(3, status);
  const char* currency = symbol == u"R$" ? "real" : symbol == u"€" ? "euro" : symbol == u"£" ? "pound" : "dollar";
  return number + u" " + scale + (scale == u"mil" ? u" " : u" de ") + FromUtf8(currency_names_.at(currency).second);
}

std::string PortugueseMoney::ExpandCurrency(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  static const IcuRegex negative = py::CompileRegex(
      u"(?<![\\w.,\\-−])(?<!\\d )[-−](?=(?:US|R)?[€$£]\\s?\\d|\\d[\\d.,]*\\s?[€$£])");
  t = negative.ReplaceAll(t, u"menos ");
  t = us_dollar_re_.ReplaceAll(t, u"\\$");
  t = scale_word_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandScaleWordMatch(m); });
  t = range_post_re_.ReplaceAll(t, u"$1 euros");
  t = money_units_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMoneyUnitsMatch(m); });

  t = money_units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMoneyUnitsMatch(m); });
  t = reais_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandReaisMatch(m); });
  t = euros_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = pounds_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });
  t = euros_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = pounds_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });
  t = euros_spaced_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = pounds_spaced_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_spaced_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });
  t = euro_sign_re_.ReplaceAll(t, u" euros");
  return ToUtf8(t);
}

}
