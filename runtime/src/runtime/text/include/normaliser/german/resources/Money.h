#pragma once

#include <string>
#include <unordered_map>
#include <utility>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/german/resources/Utils.h"

namespace normaliser::german {

class GermanMoney : public normaliser::Money {
 public:
  GermanMoney();

  std::string ExpandCurrency(const std::string& text) const override;

 private:
  GermanUtils utils_;

  struct MoneyUnit {
    int zeros;
    std::string name;
    char gender;
  };

  struct CurrencyName {
    std::string singular;
    std::string plural;
    char gender;
  };
  std::unordered_map<std::string, MoneyUnit> money_units_full_;
  std::unordered_map<std::string, CurrencyName> currency_names_;

  IcuRegex pounds_re_;
  IcuRegex dollars_re_;
  IcuRegex euros_re_;
  IcuRegex kroner_re_;
  IcuRegex money_units_re_;
  IcuRegex money_units_post_re_;
  IcuRegex euros_post_re_;
  IcuRegex pounds_post_re_;
  IcuRegex dollars_post_re_;
  IcuRegex thousands_dot_re_;

  std::pair<std::string, std::string> ParseGermanAmount(const std::string& matchStr) const;

  std::string ExpandAmount(const std::string& count, const CurrencyName& names) const;
  std::string ExpandCurrencyGeneric(const std::string& matchStr, const std::string& majorKey,
                                     const std::string& minorKey) const;

  icu::UnicodeString ExpandEurosMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandDollarsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandPoundsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandKronerMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const;
};

}
