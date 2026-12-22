#pragma once

#include <set>
#include <string>

#include "normaliser/base/Normaliser.h"
#include "normaliser/english/resources/Book.h"
#include "normaliser/english/resources/Context.h"
#include "normaliser/english/resources/Date.h"
#include "normaliser/english/resources/Electronic.h"
#include "normaliser/english/resources/Money.h"
#include "normaliser/english/resources/Ranges.h"
#include "normaliser/english/resources/Telephone.h"
#include "normaliser/english/resources/Time.h"
#include "normaliser/english/resources/Units.h"
#include "normaliser/english/resources/Utils.h"
#include "normaliser/english/resources/WrittenForms.h"

namespace normaliser::english {

class EnglishNormaliser : public normaliser::Normaliser {
 public:

  explicit EnglishNormaliser(const std::string& locale = "en-US");

  std::string operator()(const std::string& input) const override;

 protected:
  icu::UnicodeString NormalizeNumbers(const icu::UnicodeString& text) const override;
  icu::UnicodeString ExpandSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString RemoveSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString Speller(const icu::UnicodeString& input) const override;
  icu::UnicodeString ExpandRomanNumerals(const icu::UnicodeString& text) const override;
  icu::UnicodeString ExpandFractions(const icu::UnicodeString& text) const override;

  icu::UnicodeString ExpandAbbreviations(const icu::UnicodeString& text) const override;

  icu::UnicodeString NormaliseQuotes(const icu::UnicodeString& text) const override;

 private:

  EnglishUtils* english_utils_ = nullptr;

  EnglishWrittenForms written_forms_;
  EnglishContext context_;
  EnglishDate date_;
  EnglishTelephone telephone_;
  EnglishMoney money_;
  EnglishUnits unit_;
  EnglishRanges ranges_;
  EnglishTime time_;
  EnglishBook book_;
  EnglishElectronic electronic_;

  std::set<icu::UnicodeString> ordinal_roman_preceding_;

  IcuRegex abbrev_year_quote_re_;
  IcuRegex code_re_;
  IcuRegex num_suffix_re_;
  IcuRegex dimension_re_;
  IcuRegex code_year_re_;
  IcuRegex decimal_seconds_re_;
  IcuRegex english_roman_re_;

  IcuRegex ratio_re_;
  IcuRegex zip_re_;
  IcuRegex fy_re_;
  IcuRegex abbrev_year_re_;
  IcuRegex ipv4_re_;
  IcuRegex ip_like_re_;
  IcuRegex math_op_re_;
  IcuRegex mixed_fraction_re_;

  std::string ExpandZip(const std::string& digits) const;
  std::string ExpandFy(const std::string& year_digits) const;
  icu::UnicodeString ExpandAbbrevYearMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandCodeMatch(icu::RegexMatcher& m) const;
  std::string OctetWords(const std::string& digits) const;
  icu::UnicodeString ExpandIpv4Match(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandIpLike(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandMath(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandMixedFractionMatch(icu::RegexMatcher& m) const;

  static bool TryRomanToInt(const icu::UnicodeString& upper, int* out);
};

}
