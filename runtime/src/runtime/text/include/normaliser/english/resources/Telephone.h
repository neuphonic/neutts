#pragma once

#include <array>
#include <string>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/english/resources/Utils.h"

namespace normaliser::english {

class EnglishTelephone : public normaliser::Telephone {
 public:
  EnglishTelephone();

  std::string ExpandPhone(const std::string& text) const override;
  icu::UnicodeString ExpandPhone(const icu::UnicodeString& text) const;

 private:
  EnglishUtils utils_;

  IcuRegex phone_re_;
  IcuRegex bracket_cc_phone_re_;
  IcuRegex word_phone_re_;
  IcuRegex toll_free_re_;

  std::array<icu::UnicodeString, 10> digit_words_;

  icu::UnicodeString DigitWords(const icu::UnicodeString& s) const;
  void SplitPhoneGroups(const icu::UnicodeString& number, std::vector<icu::UnicodeString>* groups) const;

  icu::UnicodeString ExpandPhoneNumber(const icu::UnicodeString& country_code,
                                        const icu::UnicodeString& number,
                                        const icu::UnicodeString& whole) const;
  icu::UnicodeString ExpandPhoneNumberMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandBracketCcMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString WordPhoneSubMatch(icu::RegexMatcher& m) const;
};

}
