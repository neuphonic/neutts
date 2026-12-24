#pragma once

#include <optional>
#include <string>
#include <vector>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::chinese {

class ChineseTelephone : public normaliser::Telephone {
 public:
  ChineseTelephone();

  std::string ExpandPhone(const std::string& text) const override;

 private:
  IcuRegex phone_re_;
  IcuRegex bracket_cc_phone_re_;
  IcuRegex word_phone_re_;

  struct PhoneMatch {
    bool matched = false;
    icu::UnicodeString country_code;
    icu::UnicodeString number;
    icu::UnicodeString whole;
  };

  PhoneMatch MatchPhoneAtStart(const icu::UnicodeString& s) const;

  static icu::UnicodeString DigitToChinese(UChar32 c);

  static icu::UnicodeString DigitWords(const icu::UnicodeString& s);

  std::optional<icu::UnicodeString> BuildPhoneExpansion(const icu::UnicodeString& country_code,
                                                         const icu::UnicodeString& number) const;

  icu::UnicodeString ExpandPhoneNumberMatch(icu::RegexMatcher& m) const;

  icu::UnicodeString ExpandBracketCcMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString WordPhoneSubMatch(icu::RegexMatcher& m) const;
};

}
