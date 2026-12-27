#include "normaliser/french/resources/Money.h"

#include <algorithm>
#include <tuple>
#include <vector>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::french {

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

std::string ElideDe(const std::string& word) {
  static const std::string kVowels = "aeiouéèêàâîïùûôœ";
  if (!word.empty()) {

    size_t clen = 1;
    unsigned char c0 = static_cast<unsigned char>(word[0]);
    if ((c0 & 0x80) != 0) {

      if ((c0 & 0xE0) == 0xC0) clen = 2;
      else if ((c0 & 0xF0) == 0xE0) clen = 3;
      else if ((c0 & 0xF8) == 0xF0) clen = 4;
    }
    std::string firstChar = word.substr(0, clen);
    if (kVowels.find(firstChar) != std::string::npos) return "d'";
  }
  return "de ";
}

}

FrenchMoney::FrenchMoney()

    : pounds_re_(py::CompileRegex(u"£([0-9\\.\\,]*[0-9]+)")),
      dollars_re_(py::CompileRegex(u"\\$([0-9\\.\\,]*[0-9]+)")),
      euros_re_(py::CompileRegex(u"€([0-9\\.\\,]*[0-9]+)")),
      kroner_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]{0,1}kr[\\.]{0,1}")),

      money_units_re_(py::CompileRegex(u"[£\\$€]([0-9\\.\\,]*[0-9]+)[ ]*(MM|k|K|M|B|b)\\.*")),
      money_units_post_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]*(MM|k|K|M|B|b)\\.?[ ]*([£\\$€])")),
      euros_post_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]*€")),
      pounds_post_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]*£")),
      dollars_post_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]*\\$")),
      thousands_dot_re_(py::CompileRegex(u"\\.(?=[0-9]{3}(?:[,.]|$))")),
      final_un_re_(py::CompileRegex(u"(?<![a-zà-ÿ])un$")) {
  money_units_dict_ = {
      {"k", {"mille", "mille"}},     {"K", {"mille", "mille"}},
      {"M", {"million", "millions"}}, {"MM", {"milliard", "milliards"}},
      {"B", {"milliard", "milliards"}}, {"b", {"milliard", "milliards"}},
  };
  currency_info_ = {
      {"euro", {true, "euro", "euros"}},
      {"centime", {true, "centime", "centimes"}},
      {"livre", {false, "livre", "livres"}},
      {"penny", {true, "penny", "pence"}},
      {"dollar", {true, "dollar", "dollars"}},
      {"franc", {true, "franc", "francs"}},
      {"couronne", {false, "couronne", "couronnes"}},
      {"ore", {true, "öre", "öre"}},
  };
}

std::pair<std::string, std::string> FrenchMoney::ParseAmount(const std::string& match_str) const {
  std::string normalized = ToUtf8(thousands_dot_re_.ReplaceAll(FromUtf8(match_str), u""));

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
  return {std::move(major), std::move(minor)};
}

std::string FrenchMoney::ExpandAmount(const std::string& n, const std::string& currency_key) const {
  const auto& [masc, sg, pl] = currency_info_.at(currency_key);

  if (n == "0") return "zéro " + sg;
  if (n == "1") return (masc ? std::string("un ") : std::string("une ")) + sg;
  std::string words = FrenchNumberToWordsDigits(n);

  if (!masc && !final_un_re_.FindAll(FromUtf8(words)).empty()) {
    words = words.substr(0, words.size() - 2) + "une";
  }
  return words + " " + pl;
}

std::string FrenchMoney::ExpandCurrencyGeneric(const std::string& match_str,
                                                const std::string& major_key,
                                                const std::string& minor_key) const {
  const auto [major, minor] = ParseAmount(match_str);

  const bool hasMajor = major != "0", hasMinor = minor != "0";
  if (hasMajor && hasMinor) return ExpandAmount(major, major_key) + ", " + ExpandAmount(minor, minor_key);
  if (hasMajor) return ExpandAmount(major, major_key);
  if (hasMinor) return ExpandAmount(minor, minor_key);
  return "zéro " + std::get<1>(currency_info_.at(major_key));
}

icu::UnicodeString FrenchMoney::ExpandEurosMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "euro", "centime"));
}

icu::UnicodeString FrenchMoney::ExpandDollarsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "dollar", "centime"));
}

icu::UnicodeString FrenchMoney::ExpandPoundsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "livre", "penny"));
}

icu::UnicodeString FrenchMoney::ExpandKronerMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(ExpandCurrencyGeneric(amount, "couronne", "ore"));
}

icu::UnicodeString FrenchMoney::ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string numberStr = ToUtf8(m.group(1, status));
  std::string unitKey = ToUtf8(m.group(2, status));
  icu::UnicodeString whole = m.group(status);

  std::string number = utils_.ExpandDecimal(numberStr);
  number = utils_.ExpandNumber(number);

  const auto& [sg, pl] = money_units_dict_.at(unitKey);

  const std::string& unit = (ToUtf8(py::Strip(FromUtf8(numberStr))) == "1") ? sg : pl;

  std::string currencyPl;
  if (whole.indexOf(u'€') >= 0) currencyPl = std::get<2>(currency_info_.at("euro"));
  else if (whole.indexOf(u'$') >= 0) currencyPl = std::get<2>(currency_info_.at("dollar"));
  else if (whole.indexOf(u'£') >= 0) currencyPl = std::get<2>(currency_info_.at("livre"));
  else return FromUtf8(number + " " + unit);

  if (unit == "mille") return FromUtf8(number + " " + unit + " " + currencyPl);
  std::string de = ElideDe(currencyPl);
  return FromUtf8(number + " " + unit + " " + de + currencyPl);
}

std::string FrenchMoney::ExpandCurrency(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  static const IcuRegex negative = py::CompileRegex(
      u"(?<![\\w.,\\-−])(?<!\\d )[-−](?=(?:US|R)?[€$£]\\s?\\d|\\d[\\d.,]*\\s?[€$£])");
  t = negative.ReplaceAll(t, u"moins ");
  t = money_units_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMoneyUnitsMatch(m); });
  t = money_units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandMoneyUnitsMatch(m); });
  t = pounds_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });
  t = euros_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = euros_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = pounds_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_post_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });

  static const IcuRegex spaced = py::CompileRegex(u"€ ([0-9\\.\\,]*[0-9]+)");
  t = spaced.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });

  static const IcuRegex elided = py::CompileRegex(u"\\b([dDlL])['’ ]?€"), sign = py::CompileRegex(u"[ ]*€");
  t = elided.ReplaceAll(t, u"$1'euros");
  t = sign.ReplaceAll(t, u" euros");
  t = kroner_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandKronerMatch(m); });
  return ToUtf8(t);
}

}
