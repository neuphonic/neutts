#pragma once

#include <map>
#include <string>

#include "normaliser/base/Normaliser.h"
#include "normaliser/chinese/resources/Abbreviations.h"
#include "normaliser/chinese/resources/Book.h"
#include "normaliser/chinese/resources/Date.h"
#include "normaliser/chinese/resources/Electronic.h"
#include "normaliser/chinese/resources/Money.h"
#include "normaliser/chinese/resources/Ranges.h"
#include "normaliser/chinese/resources/Telephone.h"
#include "normaliser/chinese/resources/Time.h"
#include "normaliser/chinese/resources/Units.h"
#include "normaliser/chinese/resources/Utils.h"

namespace normaliser::chinese {

class ChineseNormaliser : public normaliser::Normaliser {
 public:
  ChineseNormaliser();

  std::string operator()(const std::string& input) const override;

 protected:

  icu::UnicodeString NormalizeNumbers(const icu::UnicodeString& text) const override;
  icu::UnicodeString ExpandSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString RemoveSymbols(const icu::UnicodeString& text) const override;
  icu::UnicodeString Speller(const icu::UnicodeString& input) const override;
  icu::UnicodeString ExpandAbbreviations(const icu::UnicodeString& text) const override;

  icu::UnicodeString Frontend(const icu::UnicodeString& text) const override;

 private:
  ChineseUtils* chinese_utils_ = nullptr;

  ChineseDate date_;
  ChineseTelephone telephone_;
  ChineseMoney money_;
  ChineseUnits unit_;
  ChineseRanges ranges_;
  ChineseTime time_;
  ChineseBook book_;
  ChineseElectronic electronic_;

  static const std::map<UChar32, icu::UnicodeString>& LatinLetterNames();

  IcuRegex acronym_re_;

  IcuRegex percent_re_;
  IcuRegex fraction_re_;
  IcuRegex temp_c_re_;
  IcuRegex temp_f_re_;
  IcuRegex serial_number_re_;

  icu::UnicodeString ExpandHashtagNumbersCn(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandVersionNumbersCn(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandUnicodeFractionsCn(const icu::UnicodeString& text) const;

  icu::UnicodeString ExpandPercentMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandFractionMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTempCMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandTempFMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandSerialContexts(const icu::UnicodeString& text, const IcuRegex& contextsRe) const;
  icu::UnicodeString ExpandSerialContextMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandAcronyms(const icu::UnicodeString& text) const;
  icu::UnicodeString ExpandAcronymMatch(icu::RegexMatcher& m) const;
};

}
