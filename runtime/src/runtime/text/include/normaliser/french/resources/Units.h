#pragma once

#include <string>
#include <unordered_map>
#include <utility>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/french/resources/Utils.h"

namespace normaliser::french {

class FrenchUnits : public normaliser::Units {
 public:
  FrenchUnits();

  std::string ExpandUnits(const std::string& text) const override;

 private:
  FrenchUtils utils_;

  std::unordered_map<std::string, std::string> units_dict_;

  std::unordered_map<std::string, std::tuple<bool, std::string, std::string>> unit_gendered_;

  std::unordered_map<std::string, std::pair<std::string, std::string>> number_prefixes_;

  IcuRegex units_re_;

  icu::UnicodeString ExpandUnitsMatch(icu::RegexMatcher& m) const;
};

}
