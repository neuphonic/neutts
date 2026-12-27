#pragma once

#include <string>
#include <unordered_map>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/chinese/resources/Utils.h"

namespace normaliser::chinese {

class ChineseMoney : public normaliser::Money {
 public:
  ChineseMoney();

  std::string ExpandCurrency(const std::string& text) const override;

 private:
  ChineseUtils utils_;

  std::unordered_map<std::string, std::string> money_units_dict_;

  IcuRegex yuan_re_;
  IcuRegex pounds_re_;
  IcuRegex dollars_re_;
  IcuRegex euros_re_;
  IcuRegex kroner_re_;
  IcuRegex money_units_re_;

  std::string ExpandCurrencyGeneric(const std::string& amountRaw, const icu::UnicodeString& majorWord,
                                     const icu::UnicodeString& minorWord) const;

  icu::UnicodeString ExpandYuanMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandDollarsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandPoundsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandEurosMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandKronerMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const;
};

}
