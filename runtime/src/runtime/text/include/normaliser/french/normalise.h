#pragma once

#include <string>

#include "normaliser/base/Normaliser.h"
#include "normaliser/french/resources/Book.h"
#include "normaliser/french/resources/Date.h"
#include "normaliser/french/resources/Electronic.h"
#include "normaliser/french/resources/Money.h"
#include "normaliser/french/resources/Ranges.h"
#include "normaliser/french/resources/Telephone.h"
#include "normaliser/french/resources/Time.h"
#include "normaliser/french/resources/Units.h"
#include "normaliser/french/resources/Utils.h"

namespace normaliser::french {

class FrenchNormaliser : public normaliser::Normaliser {
 public:
  FrenchNormaliser();

 protected:
  icu::UnicodeString NormalizeNumbers(const icu::UnicodeString& text) const override;
  icu::UnicodeString ExpandSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString RemoveSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString Speller(const icu::UnicodeString& input) const override;
  icu::UnicodeString Dehyphen(const icu::UnicodeString& text) const override;
  icu::UnicodeString ExpandAbbreviations(const icu::UnicodeString& text) const override;

 private:

  FrenchUtils* french_utils_ = nullptr;

  FrenchDate date_;
  FrenchTelephone telephone_;
  FrenchMoney money_;
  FrenchUnits unit_;
  FrenchRanges ranges_;
  FrenchTime time_;
  FrenchBook book_;
  FrenchElectronic electronic_;

  IcuRegex postal_code_re_;
  IcuRegex credit_card_re_;
  IcuRegex roman_ordinal_re_;

  IcuRegex semicolon_colon_re_;
  IcuRegex multi_space_re_;
  IcuRegex dashes_re_;
  IcuRegex disallowed_re_;
  IcuRegex whitespace_re_;

  const std::vector<std::pair<IcuRegex, icu::UnicodeString>>* multi_abbreviations_ = nullptr;

  icu::UnicodeString ExpandPostalCodeMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandCreditCardMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandRomanOrdinalMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandRomanOrdinals(const icu::UnicodeString& text) const;

  static icu::UnicodeString DigitsToWordsFr(const icu::UnicodeString& digits);
};

}
