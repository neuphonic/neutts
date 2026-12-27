#pragma once

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::french {

class FrenchDate : public normaliser::Date {
 public:
  FrenchDate();

  std::string ExpandDate(const std::string& text) const override;
  std::string ExpandMonth(const std::string& text) const override;

  std::string ExpandDecade(const std::string& text) const override;

 private:
  std::unordered_map<std::string, std::string> month_number_dict_;

  std::vector<std::pair<std::string, std::string>> month_dict_;

  std::vector<std::pair<IcuRegex, icu::UnicodeString>> month_abbr_res_;

  IcuRegex day_month_re_;
  IcuRegex month_day_re_;
  IcuRegex month_day_year_re_;
  IcuRegex day_month_year_re_;
  IcuRegex year_month_day_numerical_re_;
  IcuRegex day_month_year_numerical_re_;
  IcuRegex month_day_year_numerical_re_;

  std::string DayToWord(int64_t day_int) const;

  icu::UnicodeString MonthToWord(const icu::UnicodeString& month_str) const;
  std::string YearToWords(const std::string& year_str) const;

  static std::string FormatDate(const std::string& day_word, const std::string& month_word,
                                 const std::string& year_word);

  icu::UnicodeString ExpandDayMonthYearMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandDayMonthTextMatch(icu::RegexMatcher& m) const;
};

}
