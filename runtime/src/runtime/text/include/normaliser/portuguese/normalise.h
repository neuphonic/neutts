#pragma once

#include <string>

#include "normaliser/base/Normaliser.h"
#include "normaliser/portuguese/resources/Abbreviations.h"
#include "normaliser/portuguese/resources/Book.h"
#include "normaliser/portuguese/resources/Date.h"
#include "normaliser/portuguese/resources/Electronic.h"
#include "normaliser/portuguese/resources/Money.h"
#include "normaliser/portuguese/resources/Ranges.h"
#include "normaliser/portuguese/resources/Telephone.h"
#include "normaliser/portuguese/resources/Time.h"
#include "normaliser/portuguese/resources/Units.h"
#include "normaliser/portuguese/resources/Utils.h"

namespace normaliser::portuguese {

class PortugueseNormaliser : public normaliser::Normaliser {
 public:
  PortugueseNormaliser();

  std::string operator()(const std::string& input) const override;

 protected:
  icu::UnicodeString NormalizeNumbers(const icu::UnicodeString& text) const override;
  icu::UnicodeString ExpandSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString RemoveSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString Speller(const icu::UnicodeString& input) const override;
  icu::UnicodeString ExpandAbbreviations(const icu::UnicodeString& text) const override;
  icu::UnicodeString Dehyphen(const icu::UnicodeString& text) const override;

 private:

  PortugueseUtils* portuguese_utils_ = nullptr;

  PortugueseDate date_;
  PortugueseTelephone telephone_;
  PortugueseMoney money_;
  PortugueseUnits unit_;
  PortugueseRanges ranges_;
  PortugueseTime time_;
  PortugueseBook book_;
  PortugueseElectronic electronic_;

  IcuRegex serial_number_re_;

  icu::UnicodeString ExpandMultiAbbreviations(const icu::UnicodeString& text) const;

  icu::UnicodeString ExpandSerialContexts(const icu::UnicodeString& text,
                                           const IcuRegex& contextsRe) const;
  icu::UnicodeString ExpandSerialContextMatch(icu::RegexMatcher& m) const;
};

}
