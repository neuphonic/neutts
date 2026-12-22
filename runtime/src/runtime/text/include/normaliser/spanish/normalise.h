#pragma once

#include <string>

#include "normaliser/base/Normaliser.h"
#include "normaliser/spanish/resources/Abbreviations.h"
#include "normaliser/spanish/resources/Book.h"
#include "normaliser/spanish/resources/Date.h"
#include "normaliser/spanish/resources/Electronic.h"
#include "normaliser/spanish/resources/Money.h"
#include "normaliser/spanish/resources/Ranges.h"
#include "normaliser/spanish/resources/Telephone.h"
#include "normaliser/spanish/resources/Time.h"
#include "normaliser/spanish/resources/Units.h"
#include "normaliser/spanish/resources/Utils.h"

namespace normaliser::spanish {

class SpanishNormaliser : public normaliser::Normaliser {
 public:
  SpanishNormaliser();

 protected:
  icu::UnicodeString NormalizeNumbers(const icu::UnicodeString& text) const override;
  icu::UnicodeString ExpandSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString RemoveSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString Speller(const icu::UnicodeString& input) const override;
  icu::UnicodeString ExpandAbbreviations(const icu::UnicodeString& text) const override;

 private:

  SpanishUtils* spanish_utils_ = nullptr;

  SpanishDate date_;
  SpanishTelephone telephone_;
  SpanishMoney money_;
  SpanishUnits unit_;
  SpanishRanges ranges_;
  SpanishTime time_;
  SpanishBook book_;
  SpanishElectronic electronic_;

  IcuRegex serial_number_re_;

  icu::UnicodeString ExpandMultiAbbreviations(const icu::UnicodeString& text) const;

  icu::UnicodeString ExpandSerialContexts(const icu::UnicodeString& text,
                                           const IcuRegex& contextsRe) const;
  icu::UnicodeString ExpandSerialContextMatch(icu::RegexMatcher& m) const;
};

}
