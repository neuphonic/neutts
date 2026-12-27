#pragma once

#include <string>

#include "normaliser/base/Normaliser.h"
#include "normaliser/german/resources/Book.h"
#include "normaliser/german/resources/Date.h"
#include "normaliser/german/resources/Electronic.h"
#include "normaliser/german/resources/Money.h"
#include "normaliser/german/resources/Ranges.h"
#include "normaliser/german/resources/Telephone.h"
#include "normaliser/german/resources/Time.h"
#include "normaliser/german/resources/Units.h"
#include "normaliser/german/resources/Utils.h"

namespace normaliser::german {

class GermanNormaliser : public normaliser::Normaliser {
 public:
  GermanNormaliser();

 protected:
  icu::UnicodeString NormalizeNumbers(const icu::UnicodeString& text) const override;
  icu::UnicodeString ExpandSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString RemoveSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString Speller(const icu::UnicodeString& input) const override;
  icu::UnicodeString Dehyphen(const icu::UnicodeString& text) const override;

 private:

  GermanUtils* german_utils_ = nullptr;

  GermanDate date_;
  GermanTelephone telephone_;
  GermanMoney money_;
  GermanUnits unit_;
  GermanRanges ranges_;
  GermanTime time_;
  GermanBook book_;
  GermanElectronic electronic_;

  IcuRegex serial_number_re_;

  IcuRegex double_section_re_;
  IcuRegex section_re_;
  IcuRegex disallowed_re_;
  IcuRegex dashes_re_;
  IcuRegex whitespace_re_;

  icu::UnicodeString ExpandSerialContexts(const icu::UnicodeString& text,
                                           const IcuRegex& contextsRe) const;
  icu::UnicodeString ExpandSerialContextMatch(icu::RegexMatcher& m) const;
};

}
