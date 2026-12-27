#pragma once

#include <string>
#include <unordered_map>
#include <utility>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/portuguese/resources/Utils.h"

namespace normaliser::portuguese {

class PortugueseUnits : public normaliser::Units {
 public:
  PortugueseUnits();

  std::string ExpandUnits(const std::string& text) const override;

 private:
  PortugueseUtils utils_;

  std::unordered_map<std::string, std::pair<std::string, std::string>> units_dict_full_;

  IcuRegex units_re_;
  IcuRegex frac_unit_re_;

  icu::UnicodeString ExpandUnitsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandFracUnitMatch(icu::RegexMatcher& m) const;
};

}
