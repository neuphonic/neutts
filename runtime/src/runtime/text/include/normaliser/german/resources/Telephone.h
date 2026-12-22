#pragma once

#include <optional>
#include <string>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::german {

class GermanTelephone : public normaliser::Telephone {
 public:
  GermanTelephone();

  std::string ExpandPhone(const std::string& text) const override;

 private:
  IcuRegex phone_re_;
  IcuRegex bracket_cc_phone_re_;
  IcuRegex word_phone_re_;

  IcuRegex intl_phone_re_;

  IcuRegex bare_digits_re_;

  struct PhoneMatch {
    bool matched = false;
    icu::UnicodeString country_code;
    icu::UnicodeString number;
    icu::UnicodeString whole;
  };

  PhoneMatch MatchPhoneAtStart(const icu::UnicodeString& s) const;

  std::string DigitWords(const std::string& s) const;

  std::vector<std::string> SplitPhoneGroups(const icu::UnicodeString& number) const;

  std::string BuildPhoneExpansion(const icu::UnicodeString& countryCode,
                                   const icu::UnicodeString& number,
                                   const icu::UnicodeString& whole) const;

  bool IsBareDigitRunNoCountryCode(const icu::UnicodeString& countryCode,
                                    const icu::UnicodeString& number) const;

  icu::UnicodeString ExpandPhoneNumberMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandBracketCcMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString WordPhoneSubMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandIntlMatch(icu::RegexMatcher& m) const;
};

}
