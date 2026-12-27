#pragma once

#include <string>
#include <unordered_map>
#include <tuple>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/german/resources/Utils.h"

namespace normaliser::german {

class GermanUnits : public normaliser::Units {
 public:
  GermanUnits();

  std::string ExpandUnits(const std::string& text) const override;

 private:
  GermanUtils utils_;

  std::unordered_map<std::string, std::tuple<std::string, std::string, char>> units_full_;
  std::unordered_map<std::string, std::string> units_dict_;

  IcuRegex units_re_;

  IcuRegex frac_unit_re_;
  bool has_frac_unit_re_ = false;

  icu::UnicodeString ExpandUnitsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandFracUnitMatch(icu::RegexMatcher& m) const;
};

}
