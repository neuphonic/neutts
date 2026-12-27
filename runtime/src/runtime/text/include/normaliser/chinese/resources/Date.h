#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::chinese {

class ChineseDate : public normaliser::Date {
 public:
  ChineseDate();

  std::string ExpandDate(const std::string& text) const override;
  std::string ExpandMonth(const std::string& text) const override;
  std::string ExpandDecade(const std::string& text) const override;

 private:
  IcuRegex cn_full_date_re_;
  IcuRegex cn_year_month_re_;
  IcuRegex cn_year_re_;
  IcuRegex cn_month_day_re_;
  IcuRegex year_month_day_numerical_re_;

  icu::UnicodeString ExpandCnFullDateMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandCnYearMonthMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandCnYearMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandCnMonthDayMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandWesternDateMatch(icu::RegexMatcher& m) const;
};

}
