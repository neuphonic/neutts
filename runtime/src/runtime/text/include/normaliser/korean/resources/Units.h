#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/korean/resources/Utils.h"

namespace normaliser::korean {

class KoreanUnits : public normaliser::Units {
 public:
  KoreanUnits();
  std::string ExpandUnits(const std::string& text) const override;

 private:
  KoreanUtils utils_;
  IcuRegex units_re_;
  IcuRegex celsius_re_;
  IcuRegex fahrenheit_re_;

  icu::UnicodeString ExpandNumber(const icu::UnicodeString& number) const;
};

}
