#pragma once

#include <string>
#include <unordered_map>
#include <utility>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/spanish/resources/Utils.h"

namespace normaliser::spanish {

class SpanishUnits : public normaliser::Units {
 public:
  SpanishUnits();

  std::string ExpandUnits(const std::string& text) const override;

 private:
  SpanishUtils utils_;

  std::unordered_map<std::string, std::pair<std::string, std::string>> units_dict_full_;

  IcuRegex units_re_;
  IcuRegex fraction_unit_re_;

  icu::UnicodeString ExpandUnitsMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandFractionUnitMatch(icu::RegexMatcher& m) const;
};

}
