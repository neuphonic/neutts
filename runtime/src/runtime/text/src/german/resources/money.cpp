#include "normaliser/german/resources/Money.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::german {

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

constexpr size_t kPyIntMaxStrDigits = 4300;

icu::UnicodeString BuildUnitsAlternation(const std::vector<std::string>& keysInOrder) {
  std::vector<std::string> keys = keysInOrder;
  std::stable_sort(keys.begin(), keys.end(),
                    [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
  icu::UnicodeString out;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (i > 0) out += u"|";
    out += FromUtf8(keys[i]);
  }
  return out;
}

}

GermanMoney::GermanMoney()
    : pounds_re_(py::CompileRegex(u"£([0-9\\.\\,]*[0-9]+)")),
      dollars_re_(py::CompileRegex(u"\\$([0-9\\.\\,]*[0-9]+)")),
      euros_re_(py::CompileRegex(u"€([0-9\\.\\,]*[0-9]+)")),
      kroner_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]{0,1}kr[\\.]{0,1}")),

      money_units_re_(py::CompileRegex(u"(?!)")),
      money_units_post_re_(py::CompileRegex(u"(?!)")),
      euros_post_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]*€")),
      pounds_post_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]*£")),
      dollars_post_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]*\\$")),
      thousands_dot_re_(py::CompileRegex(u"\\.(?=[0-9]{3}(?:[,.]|$))")) {

  std::vector<std::pair<std::string, MoneyUnit>> unitsInOrder = {
      {"k", {3, "tausend", 'n'}}, {"K", {3, "tausend", 'n'}}, {"Tsd", {3, "tausend", 'n'}},
      {"Mio", {6, "Millionen", 'f'}}, {"Mrd", {9, "Milliarden", 'f'}},
      {"m", {6, "Millionen", 'f'}}, {"M", {6, "Millionen", 'f'}},
      {"b", {9, "Milliarden", 'f'}}, {"B", {9, "Milliarden", 'f'}},
  };
  std::vector<std::string> keyOrder;
  for (const auto& [k, v] : unitsInOrder) {
    money_units_full_[k] = v;
    keyOrder.push_back(k);
  }

  currency_names_ = {
      {"dollar", {"Dollar", "Dollar", 'n'}}, {"cent", {"Cent", "Cent", 'n'}},
      {"pound", {"Pfund", "Pfund", 'n'}}, {"penny", {"Penny", "Pence", 'n'}},
      {"pence", {"Penny", "Pence", 'n'}}, {"euro", {"Euro", "Euro", 'n'}},
      {"krone", {"Krone", "Kronen", 'f'}}, {"ore", {"Öre", "Öre", 'n'}},
  };

  icu::UnicodeString unitsAlt = BuildUnitsAlternation(keyOrder);
  money_units_re_ = py::CompileRegex(icu::UnicodeString(u"[£\\$€]([0-9\\.\\,]*[0-9]+)[ ]*(") + unitsAlt +
                                     u")\\.*");
  money_units_post_re_ = py::CompileRegex(icu::UnicodeString(u"([0-9\\.\\,]*[0-9]+)[ ]*(") + unitsAlt +
                                          u")\\.?[ ]*([£\\$€])");
}

std::pair<std::string, std::string> GermanMoney::ParseGermanAmount(const std::string& matchStr) const {
  std::string normalized = ToUtf8(thousands_dot_re_.ReplaceAll(FromUtf8(matchStr), u""));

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

std::string GermanMoney::ExpandAmount(const std::string& count, const CurrencyName& names) const {
  const bool isOne = (count == "1");
  const std::string& unit = isOne ? names.singular : names.plural;
  const std::string one = (names.gender == 'f') ? "eine" : "ein";
  std::string words;
  if (isOne) {
    words = one;
  } else {
    words = utils_.ExpandNumber(count);
    static const std::string kEins = "eins";
    if (words.size() >= kEins.size() && words.compare(words.size() - kEins.size(), kEins.size(), kEins) == 0) {
      words = words.substr(0, words.size() - kEins.size()) + one;
    }
  }
  return words + " " + unit;
}

std::string GermanMoney::ExpandCurrencyGeneric(const std::string& matchStr, const std::string& majorKey,
                                                const std::string& minorKey) const {
  auto [major, minor] = ParseGermanAmount(matchStr);
  const auto& majorNames = currency_names_.at(majorKey);
  const auto& minorNames = currency_names_.at(minorKey);
  std::vector<std::string> parts;
  if (major != "0") parts.push_back(ExpandAmount(major, majorNames));
  if (minor != "0") parts.push_back(ExpandAmount(minor, minorNames));
  if (parts.empty()) return "null " + majorNames.plural;
  std::string out = parts[0];
  for (size_t i = 1; i < parts.size(); ++i) out += ", " + parts[i];
  return out;
}

icu::UnicodeString GermanMoney::ExpandEurosMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "euro", "cent"));
}

icu::UnicodeString GermanMoney::ExpandDollarsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "dollar", "cent"));
}

icu::UnicodeString GermanMoney::ExpandPoundsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "pound", "penny"));
}

icu::UnicodeString GermanMoney::ExpandKronerMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "krone", "ore"));
}

icu::UnicodeString GermanMoney::ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string number = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string abbrev = ToUtf8(m.group(2, s2));
  UErrorCode s0 = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(s0);

  const MoneyUnit& mu = money_units_full_.at(abbrev);
  std::string unit = mu.name;
  if (number.find(',') != std::string::npos) {

    number = utils_.ExpandDecimal(number);
    if (mu.gender == 'f' && number.rfind("ein ", 0) == 0) number = "eine " + number.substr(4);
  } else {

    const std::string value = py::IntDigits(FromUtf8(number));
    std::string product = (value == "0") ? value : value + std::string(mu.zeros, '0');
    if (product.size() > kPyIntMaxStrDigits) {
      throw std::invalid_argument("GermanMoney: str() of an int exceeds the 4300-digit limit");
    }
    number = utils_.ExpandNumber(product);
    unit = "";
  }

  if (whole.indexOf(u'€') >= 0) return FromUtf8(number + " " + unit + " " + currency_names_.at("euro").plural);
  if (whole.indexOf(u'$') >= 0) return FromUtf8(number + " " + unit + " " + currency_names_.at("dollar").plural);
  if (whole.indexOf(u'£') >= 0) return FromUtf8(number + " " + unit + " " + currency_names_.at("pound").plural);
  return FromUtf8(number + " " + unit);
}

std::string GermanMoney::ExpandCurrency(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  static const IcuRegex negative = py::CompileRegex(
      u"(?<![\\w.,\\-−])(?<!\\d )[-−](?=(?:US|R)?[€$£]\\s?\\d|\\d[\\d.,]*\\s?[€$£])");
  t = negative.ReplaceAll(t, u"minus ");

  t = money_units_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMoneyUnitsMatch(m); });
  t = money_units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMoneyUnitsMatch(m); });
  t = pounds_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });
  t = euros_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = euros_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = pounds_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });

  static const IcuRegex spaced = py::CompileRegex(u"€ ([0-9\\.\\,]*[0-9]+)"), sign = py::CompileRegex(u"[ ]*€");
  t = spaced.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = sign.ReplaceAll(t, u" Euro");
  t = kroner_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandKronerMatch(m); });
  return ToUtf8(t);
}

}
