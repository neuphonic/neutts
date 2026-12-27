#pragma once

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::german {

class GermanDate : public normaliser::Date {
 public:
  GermanDate();

  std::string ExpandDate(const std::string& text) const override;
  std::string ExpandMonth(const std::string& text) const override;
  std::string ExpandDecade(const std::string& text) const override;

 private:
  std::unordered_map<std::string, std::string> month_number_dict_;

  std::vector<std::pair<std::string, std::string>> month_dict_;

  IcuRegex day_month_re_;
  IcuRegex month_day_re_;
  IcuRegex month_day_year_re_;
  IcuRegex day_month_year_re_;
  IcuRegex year_month_day_re_;
  IcuRegex year_month_day_numerical_re_;
  IcuRegex day_month_year_numerical_re_;
  IcuRegex month_day_year_numerical_re_;

  std::string DayToWord(int64_t dayInt) const;
  icu::UnicodeString MonthToWord(const icu::UnicodeString& month) const;

  icu::UnicodeString MonthDictLookup(const icu::UnicodeString& month) const;
  std::string YearToWords(const icu::UnicodeString& year) const;

  icu::UnicodeString ExpandDateMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandDayMonthTextMatch(icu::RegexMatcher& m) const;
};

}
