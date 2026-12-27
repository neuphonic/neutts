#pragma once

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/spanish/resources/Utils.h"

namespace normaliser::spanish {

class SpanishDate : public normaliser::Date {
 public:
  SpanishDate();

  std::string ExpandDate(const std::string& text) const override;
  std::string ExpandMonth(const std::string& text) const override;
  std::string ExpandDecade(const std::string& text) const override;

 private:
  SpanishUtils utils_;

  std::unordered_map<std::string, std::string> month_number_dict_;

  std::unordered_map<std::string, std::string> month_dict_;

  IcuRegex day_month_re_;
  IcuRegex month_day_re_;
  IcuRegex month_day_year_re_;
  IcuRegex day_month_year_re_;
  IcuRegex day_dot_month_year_re_;
  IcuRegex year_month_day_re_;
  IcuRegex year_month_day_numerical_re_;
  IcuRegex day_month_year_numerical_re_;
  IcuRegex month_day_year_numerical_re_;

  icu::UnicodeString ExpandDateMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandMonthSecondMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandMonthFirstMatch(icu::RegexMatcher& m) const;
};

}
