#pragma once

#include <optional>
#include <string>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::french {

class FrenchTelephone : public normaliser::Telephone {
 public:
  FrenchTelephone();

  std::string ExpandPhone(const std::string& text) const override;

 private:

  IcuRegex phone_re_;
  IcuRegex bracket_cc_phone_re_;
  IcuRegex word_phone_re_;
  IcuRegex bare_digits_re_;

  struct PhoneMatch {
    bool matched = false;
    icu::UnicodeString country_code;
    icu::UnicodeString number;
    icu::UnicodeString whole;
  };

  PhoneMatch MatchPhoneAtStart(const icu::UnicodeString& s) const;

  std::string DigitWords(const std::string& s) const;

  std::string ExpandGroup(const std::string& clean) const;

  std::optional<std::string> BuildPhoneExpansion(const icu::UnicodeString& country_code,
                                                  const icu::UnicodeString& number) const;

  icu::UnicodeString ExpandBracketCcMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandPhoneNumberMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString WordPhoneSubMatch(icu::RegexMatcher& m) const;
};

}
