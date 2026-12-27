#pragma once

#include <string>

#include "normaliser/base/Normaliser.h"
#include "normaliser/korean/resources/Book.h"
#include "normaliser/korean/resources/Date.h"
#include "normaliser/korean/resources/Electronic.h"
#include "normaliser/korean/resources/Money.h"
#include "normaliser/korean/resources/Ranges.h"
#include "normaliser/korean/resources/Telephone.h"
#include "normaliser/korean/resources/Time.h"
#include "normaliser/korean/resources/Units.h"
#include "normaliser/korean/resources/Utils.h"

namespace normaliser::korean {

class KoreanNormaliser : public normaliser::Normaliser {
 public:
  KoreanNormaliser();

 protected:
  icu::UnicodeString NormalizeNumbers(const icu::UnicodeString& text) const override;
  icu::UnicodeString ExpandSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString RemoveSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString Speller(const icu::UnicodeString& input) const override;

  icu::UnicodeString ExpandRomanNumerals(const icu::UnicodeString& text) const override;

 private:

  KoreanUtils* korean_utils_ = nullptr;

  KoreanDate date_;
  KoreanTelephone telephone_;
  KoreanMoney money_;
  KoreanUnits unit_;
  KoreanRanges ranges_;
  KoreanTime time_;
  KoreanBook book_;
  KoreanElectronic electronic_;

  IcuRegex serial_number_re_;
  IcuRegex single_cap_re_;
  IcuRegex dotted_acronym_re_;

  icu::UnicodeString ExpandSerialContexts(const icu::UnicodeString& text) const;

  icu::UnicodeString SpellStandaloneCapitals(const icu::UnicodeString& text) const;

  icu::UnicodeString ExpandHashtagNumbersPy(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandVersionNumbersPy(const icu::UnicodeString& text) const;

  IcuRegex hashtag_number_re_;
  IcuRegex version_number_re_;
  IcuRegex roman_token_re_;
};

}
