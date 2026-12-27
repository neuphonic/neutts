#pragma once

#include <string>
#include <unordered_map>
#include <utility>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/french/resources/Utils.h"

namespace normaliser::french {

class FrenchMoney : public normaliser::Money {
 public:
  FrenchMoney();

  std::string ExpandCurrency(const std::string& text) const override;

 private:
  FrenchUtils utils_;

  std::unordered_map<std::string, std::pair<std::string, std::string>> money_units_dict_;

  std::unordered_map<std::string, std::tuple<bool, std::string, std::string>> currency_info_;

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
  IcuRegex final_un_re_;

  std::pair<std::string, std::string> ParseAmount(const std::string& match_str) const;

  std::string ExpandAmount(const std::string& n, const std::string& currency_key) const;
  std::string ExpandCurrencyGeneric(const std::string& match_str, const std::string& major_key,
                                     const std::string& minor_key) const;

  icu::UnicodeString ExpandEurosMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandDollarsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandPoundsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandKronerMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const;
};

}
