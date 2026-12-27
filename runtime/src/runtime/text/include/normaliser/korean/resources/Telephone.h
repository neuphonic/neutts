#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::korean {

class KoreanTelephone : public normaliser::Telephone {
 public:
  KoreanTelephone();
  std::string ExpandPhone(const std::string& text) const override;

 private:
  IcuRegex cc_dash_re_;
  IcuRegex phone_re_;
  IcuRegex service_phone_re_;
  IcuRegex intl_bare_phone_re_;
  IcuRegex cc_prefix_re_;
  IcuRegex split_re_;

  icu::UnicodeString ExpandPhoneNumberMatch(icu::RegexMatcher& m) const;
};

}
