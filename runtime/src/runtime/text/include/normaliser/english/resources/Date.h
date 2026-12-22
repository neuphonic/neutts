#pragma once

#include <string>
#include <unordered_map>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/english/resources/Utils.h"

namespace normaliser::english {

class EnglishDate : public normaliser::Date {
 public:

  explicit EnglishDate(const std::string& locale = "en-US");

  std::string ExpandDate(const std::string& text) const override;
  std::string ExpandMonth(const std::string& text) const override;
  std::string ExpandDecade(const std::string& text) const override;
  icu::UnicodeString ExpandDate(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandMonth(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandDecade(const icu::UnicodeString& text) const;

 private:
  EnglishUtils utils_;
  bool gb_ = false;

  std::unordered_map<std::string, std::string> month_number_dict_;
  std::unordered_map<std::string, std::string> month_dict_;

  IcuRegex decade_re_;
  IcuRegex day_month_re_;
  IcuRegex month_day_re_;
  IcuRegex month_day_year_re_;
  IcuRegex day_month_year_re_;
  IcuRegex year_month_day_re_;
  IcuRegex year_month_day_numerical_re_;
  IcuRegex month_day_year_numerical_re_;
  IcuRegex day_month_year_numerical_re_;
  IcuRegex month_day_range_re_;
  IcuRegex month_to_month_re_;
  int month_day_range_month_ = 0, month_day_range_d1_ = 0, month_day_range_d2_ = 0;

  icu::UnicodeString MonthWord(const icu::UnicodeString& raw) const;
  icu::UnicodeString OrdinalDay(const icu::UnicodeString& day) const;

  void ExpandDateParts(icu::RegexMatcher& m, int dayG, int monthG, int yearG,
                       icu::UnicodeString* day, icu::UnicodeString* month,
                       icu::UnicodeString* year) const;
  icu::UnicodeString MonthDayYear(icu::RegexMatcher& m, int dayG, int monthG, int yearG) const;
  icu::UnicodeString DayMonthYear(icu::RegexMatcher& m, int dayG, int monthG, int yearG) const;
  icu::UnicodeString ExpandMonthDayRangeMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandMonthNameMatch(icu::RegexMatcher& m, int monthG, int dayG) const;
  icu::UnicodeString ReplaceDecadeMatch(icu::RegexMatcher& m) const;
};

}
