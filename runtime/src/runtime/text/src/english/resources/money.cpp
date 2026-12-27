#include "normaliser/english/resources/Money.h"

#include "normaliser/base/PyUnicode.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <vector>

namespace normaliser::english {

namespace {

std::vector<std::string> SplitOnDot(const std::string& s) {
  std::vector<std::string> parts;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i) {
    if (i == s.size() || s[i] == '.') {
      parts.push_back(s.substr(start, i - start));
      start = i + 1;
    }
  }
  return parts;
}

std::string StripCommas(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c != ',') out.push_back(c);
  }
  return out;
}

std::string PythonInt(const std::string& s) { return py::IntDigits(FromUtf8(s)); }

std::string BuildMoneyUnitsPattern() {

  return "[£\\$€]([0-9\\.\\,]*[0-9]+)[ \\-]*"
         "(thousand|trillion|million|billion|mil|bil|k|m|b|K|M|B)\\b\\.*";
}

bool IsGb(const std::string& locale) {
  icu::UnicodeString l = py::Lower(FromUtf8(locale));
  l.findAndReplace(u"_", u"-");
  return l == u"en-gb";
}

}

EnglishMoney::EnglishMoney(const std::string& locale)
    : negative_(IsGb(locale) ? u"minus " : u"negative "),
      negative_dollars_re_(py::CompileRegex(u"-\\$([0-9\\.\\,]*[0-9]+)")),
      pounds_re_(py::CompileRegex(u"£([0-9\\.\\,]*[0-9]+)")),
      dollars_re_(py::CompileRegex(u"\\$([0-9\\.\\,]*[0-9]+)")),
      euros_re_(py::CompileRegex(u"€([0-9\\.\\,]*[0-9]+)")),
      kroner_re_(py::CompileRegex(u"([0-9\\.\\,]*[0-9]+)[ ]{0,1}kr[\\.]{0,1}")),
      yen_re_(py::CompileRegex(u"¥([0-9\\.\\,]*[0-9]+)")),
      rupee_re_(py::CompileRegex(u"₹([0-9\\.\\,]*[0-9]+)")),
      usd_re_(py::CompileRegex(u"\\bUSD\\s+([0-9\\.\\,]*[0-9]+)\\b")),
      money_units_re_(py::CompileRegex(FromUtf8(BuildMoneyUnitsPattern()))) {
  money_units_dict_ = {
      {"k", "thousand"}, {"mil", "million"}, {"m", "million"}, {"bil", "billion"},
      {"b", "billion"}, {"K", "thousand"}, {"M", "million"}, {"B", "billion"},
      {"thousand", "thousand"}, {"million", "million"}, {"billion", "billion"},
      {"trillion", "trillion"},
  };
  currency_names_ = {
      {"dollar", {"dollar", "dollars"}}, {"cent", {"cent", "cents"}},
      {"pound", {"pound", "pounds"}}, {"penny", {"penny", "pence"}},
      {"pence", {"penny", "pence"}}, {"euro", {"euro", "euros"}},
      {"krone", {"krone", "kroner"}}, {"ore", {"ore", "ore"}},
  };
}

std::string EnglishMoney::AmountWords(const std::string& raw) const {
  std::string stripped = StripCommas(raw);
  bool allDigits = !stripped.empty() &&
      std::all_of(stripped.begin(), stripped.end(),
                   [](unsigned char c) { return std::isdigit(c); });
  if (allDigits) return utils_.ExpandLargeNumber(PythonInt(stripped));
  return utils_.ExpandNumber(stripped);
}

icu::UnicodeString EnglishMoney::ExpandNegativeDollarsMatch(icu::RegexMatcher& m) const {

  return negative_ + ExpandDollarsMatch(m);
}

icu::UnicodeString EnglishMoney::ExpandYenMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(AmountWords(amount) + " yen");
}

icu::UnicodeString EnglishMoney::ExpandRupeeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(AmountWords(amount) + " rupees");
}

icu::UnicodeString EnglishMoney::ExpandUsdMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string amount = ToUtf8(m.group(1, status));
  return FromUtf8(AmountWords(amount) + " U S dollars");
}

icu::UnicodeString EnglishMoney::ExpandDollarsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string match = StripCommas(ToUtf8(m.group(1, status)));
  auto parts = SplitOnDot(match);
  std::string dollars = parts[0].empty() ? "0" : PythonInt(parts[0]);
  std::string cents = (parts.size() > 1 && !parts[1].empty()) ? PythonInt(parts[1]) : "0";

  if (dollars != "0" && cents != "0") {
    const char* dollarUnit = dollars == "1" ? "dollar" : "dollars";
    const char* centUnit = cents == "1" ? "cent" : "cents";
    std::string dWords = utils_.ExpandLargeNumber(dollars);
    std::string cWords = utils_.ExpandNumber(cents);
    return FromUtf8(dWords + " " + dollarUnit + ", and " + cWords + " " + centUnit);
  } else if (dollars != "0") {
    const char* dollarUnit = dollars == "1" ? "dollar" : "dollars";
    return FromUtf8(utils_.ExpandLargeNumber(dollars) + " " + dollarUnit);
  } else if (cents != "0") {
    const char* centUnit = cents == "1" ? "cent" : "cents";
    return FromUtf8(utils_.ExpandNumber(cents) + " " + centUnit);
  }
  return u"zero dollars";
}

icu::UnicodeString EnglishMoney::ExpandPoundsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string match = StripCommas(ToUtf8(m.group(1, status)));
  auto parts = SplitOnDot(match);
  std::string pounds = parts[0].empty() ? "0" : PythonInt(parts[0]);
  std::string pence = (parts.size() > 1 && !parts[1].empty()) ? PythonInt(parts[1]) : "0";

  if (pounds != "0" && pence != "0") {
    const char* poundUnit = pounds == "1" ? "pound" : "pounds";
    const char* penceUnit = pence == "1" ? "penny" : "pence";
    std::string pWords = utils_.ExpandLargeNumber(pounds);
    std::string peWords = utils_.ExpandNumber(pence);
    return FromUtf8(pWords + " " + poundUnit + ", and " + peWords + " " + penceUnit);
  } else if (pounds != "0") {
    const char* poundUnit = pounds == "1" ? "pound" : "pounds";
    return FromUtf8(utils_.ExpandLargeNumber(pounds) + " " + poundUnit);
  } else if (pence != "0") {
    const char* penceUnit = pence == "1" ? "penny" : "pence";
    return FromUtf8(utils_.ExpandNumber(pence) + " " + penceUnit);
  }
  return u"zero pounds";
}

icu::UnicodeString EnglishMoney::ExpandEurosMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string match = ToUtf8(m.group(1, status));
  auto parts = SplitOnDot(match);
  if (parts.size() > 2) {
    return FromUtf8(match + " " + currency_names_.at("euro").second);
  }
  std::string dollars = parts[0].empty() ? "0" : PythonInt(parts[0]);
  std::string cents = (parts.size() > 1 && !parts[1].empty()) ? PythonInt(parts[1]) : "0";

  if (dollars != "0" && cents != "0") {
    const std::string& dollarUnit = dollars == "1" ? currency_names_.at("euro").first
                                                   : currency_names_.at("euro").second;
    const std::string& centUnit = cents == "1" ? currency_names_.at("cent").first
                                                 : currency_names_.at("cent").second;
    std::string dWords = utils_.ExpandNumber(dollars);
    std::string cWords = utils_.ExpandNumber(cents);
    return FromUtf8(dWords + " " + dollarUnit + ", " + cWords + " " + centUnit);
  } else if (dollars != "0") {
    const std::string& dollarUnit = dollars == "1" ? currency_names_.at("euro").first
                                                   : currency_names_.at("euro").second;
    return FromUtf8(utils_.ExpandNumber(dollars) + " " + dollarUnit);
  } else if (cents != "0") {
    const std::string& centUnit = cents == "1" ? currency_names_.at("cent").first
                                                 : currency_names_.at("cent").second;
    return FromUtf8(utils_.ExpandNumber(cents) + " " + centUnit);
  }
  return FromUtf8("zero " + currency_names_.at("euro").second);
}

icu::UnicodeString EnglishMoney::ExpandKronerMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string match = ToUtf8(m.group(1, status));
  auto parts = SplitOnDot(match);
  if (parts.size() > 2) {
    return FromUtf8(match + " " + currency_names_.at("krone").second);
  }
  std::string dollars = parts[0].empty() ? "0" : PythonInt(parts[0]);
  std::string cents = (parts.size() > 1 && !parts[1].empty()) ? PythonInt(parts[1]) : "0";

  if (dollars != "0" && cents != "0") {
    const std::string& kroneUnit = dollars == "1" ? currency_names_.at("krone").first
                                                  : currency_names_.at("krone").second;
    const std::string& oreUnit = cents == "1" ? currency_names_.at("ore").first
                                                : currency_names_.at("ore").second;
    std::string dWords = utils_.ExpandNumber(dollars);
    std::string cWords = utils_.ExpandNumber(cents);
    return FromUtf8(dWords + " " + kroneUnit + ", " + cWords + " " + oreUnit);
  } else if (dollars != "0") {
    const std::string& kroneUnit = dollars == "1" ? currency_names_.at("krone").first
                                                  : currency_names_.at("krone").second;
    return FromUtf8(utils_.ExpandNumber(dollars) + " " + kroneUnit);
  } else if (cents != "0") {
    const std::string& oreUnit = cents == "1" ? currency_names_.at("ore").first
                                                : currency_names_.at("ore").second;
    return FromUtf8(utils_.ExpandNumber(cents) + " " + oreUnit);
  }
  return FromUtf8("zero " + currency_names_.at("krone").second);
}

icu::UnicodeString EnglishMoney::ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string number = ToUtf8(m.group(1, status));
  std::string unit = ToUtf8(m.group(2, status));
  icu::UnicodeString whole = m.group(status);

  number = utils_.ExpandDecimal(number);
  number = utils_.ExpandNumber(number);
  const std::string& unitWord = money_units_dict_.at(unit);

  std::string currency;
  if (whole.indexOf(u'$') >= 0) {
    currency = currency_names_.at("dollar").second;
  } else if (whole.indexOf(u'£') >= 0) {
    currency = currency_names_.at("pound").second;
  } else {
    currency = currency_names_.at("euro").second;
  }
  return FromUtf8(number + " " + unitWord + " " + currency);
}

std::string EnglishMoney::ExpandCurrency(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = negative_dollars_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandNegativeDollarsMatch(m); });

  static const IcuRegex negative = py::CompileRegex(u"(?<![\\w.,])[-−](?=[€£][0-9])");
  t = negative.ReplaceAll(t, negative_);
  t = usd_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandUsdMatch(m); });
  t = yen_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandYenMatch(m); });
  t = rupee_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandRupeeMatch(m); });
  t = money_units_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandMoneyUnitsMatch(m); });
  t = pounds_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPoundsMatch(m); });
  t = dollars_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandDollarsMatch(m); });
  t = euros_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEurosMatch(m); });
  t = kroner_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandKronerMatch(m); });
  return ToUtf8(t);
}

}
