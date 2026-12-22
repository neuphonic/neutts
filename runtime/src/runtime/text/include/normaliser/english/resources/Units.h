#pragma once

#include <map>
#include <set>
#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/english/resources/Utils.h"

namespace normaliser::english {

class EnglishUnits : public normaliser::Units {
 public:
  EnglishUnits();

  std::string ExpandUnits(const std::string& text) const override;
  icu::UnicodeString ExpandUnits(const icu::UnicodeString& text) const;

 private:
  EnglishUtils utils_;

  std::map<icu::UnicodeString, icu::UnicodeString> units_dict_;
  std::map<icu::UnicodeString, icu::UnicodeString> singular_units_;
  std::map<icu::UnicodeString, icu::UnicodeString> irregular_;
  std::set<icu::UnicodeString> no_plural_;

  IcuRegex units_re_;
  IcuRegex feet_inches_sym_re_;
  IcuRegex feet_inches_word_re_;
  IcuRegex fraction_unit_re_;
  IcuRegex inch_after_re_;

  icu::UnicodeString Singular(const icu::UnicodeString& words) const;
  icu::UnicodeString ExpandUnitsMatch(icu::RegexMatcher& m, const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandFeetInchesMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandFractionOfAMatch(icu::RegexMatcher& m) const;
};

}
