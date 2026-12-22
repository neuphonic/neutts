#pragma once

#include <string>
#include <unordered_map>
#include <utility>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/spanish/resources/Utils.h"

namespace normaliser::spanish {

class SpanishMoney : public normaliser::Money {
 public:
  SpanishMoney();

  std::string ExpandCurrency(const std::string& text) const override;

 private:
  SpanishUtils utils_;

  std::unordered_map<std::string, std::string> money_units_dict_;

  std::unordered_map<std::string, std::pair<std::string, std::string>> currency_names_;

  IcuRegex pounds_re_;
  IcuRegex dollars_re_;
  IcuRegex euros_re_;
  IcuRegex kroner_re_;
  IcuRegex money_units_re_;

  IcuRegex us_dollar_re_;
  IcuRegex scale_word_re_;
  IcuRegex range_post_re_;
  IcuRegex money_units_post_re_;
  IcuRegex pounds_post_re_;
  IcuRegex dollars_post_re_;
  IcuRegex euros_post_re_;
  IcuRegex pounds_spaced_re_;
  IcuRegex dollars_spaced_re_;
  IcuRegex euros_spaced_re_;
  IcuRegex euro_sign_re_;

  std::pair<std::string, std::string> ParseAmount(const std::string& matchStr) const;

  static std::string Apocopate(const std::string& words, const std::string& unit);
  std::string ExpandCurrencyGeneric(const std::string& matchStr, const std::string& majorKey,
                                     const std::string& minorKey) const;

  icu::UnicodeString ExpandEurosMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandDollarsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandPoundsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandKronerMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandMoneyUnitsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandScaleWordMatch(icu::RegexMatcher& m) const;
};

}
