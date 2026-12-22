#pragma once

#include <string>
#include <unordered_map>
#include <utility>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/english/resources/Utils.h"

namespace normaliser::english {

class EnglishMoney : public normaliser::Money {
 public:
  explicit EnglishMoney(const std::string& locale = "en-US");

  std::string ExpandCurrency(const std::string& text) const override;

 private:

  EnglishUtils utils_;

  std::unordered_map<std::string, std::string> money_units_dict_;

  std::unordered_map<std::string, std::pair<std::string, std::string>> currency_names_;

  icu::UnicodeString negative_;
  IcuRegex negative_dollars_re_;
  IcuRegex pounds_re_;
  IcuRegex dollars_re_;
  IcuRegex euros_re_;
  IcuRegex kroner_re_;
  IcuRegex yen_re_;
  IcuRegex rupee_re_;
  IcuRegex usd_re_;
  IcuRegex money_units_re_;

  std::string AmountWords(const std::string& raw) const;

  icu::UnicodeString ExpandNegativeDollarsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandYenMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandRupeeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandUsdMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandDollarsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandPoundsMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandEurosMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandKronerMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const;
};

}
