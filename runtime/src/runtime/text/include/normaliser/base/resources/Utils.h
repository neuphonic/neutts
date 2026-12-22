#pragma once

#include <string>

#include "normaliser/IcuRegex.h"

namespace normaliser {

class Utils {
 public:
  Utils();
  virtual ~Utils() = default;

  std::string ConvertRomanToNumber(const std::string& s) const;

  virtual std::string ConvertNumberToOrdinal(const std::string& number) const = 0;

  virtual icu::UnicodeString ExpandOrdinalMatch(icu::RegexMatcher& m) const;

  virtual icu::UnicodeString ExpandAlphaNumericMatch(icu::RegexMatcher& m) const;

  virtual icu::UnicodeString ExpandDecimalPointMatch(icu::RegexMatcher& m) const = 0;
  virtual icu::UnicodeString ExpandNumberMatch(icu::RegexMatcher& m) const = 0;

  std::string ExpandNumber(const std::string& text) const;
  std::string ExpandDecimal(const std::string& text) const;
  std::string ExpandAlphaNumeric(const std::string& text) const;
  std::string ExpandOrdinal(const std::string& text) const;
  std::string RemoveCommas(const std::string& text) const;
  std::string BracketsToComma(const std::string& text) const;

  static icu::UnicodeString JoinSpacedThousands(const icu::UnicodeString& text);

 protected:

  IcuRegex comma_number_re_;
  IcuRegex decimal_number_re_;
  IcuRegex range_number_re_;
  IcuRegex ordinal_re_;
  IcuRegex number_re_;
  IcuRegex roman_re_;
  IcuRegex matching_brackets_re_;
  IcuRegex alpha_numeric_re_;
  IcuRegex numeric_alpha_re_;

 private:
  icu::UnicodeString BracketsToCommaMatch(icu::RegexMatcher& m) const;
};

}
