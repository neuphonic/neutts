#pragma once

#include <string>
#include <unordered_map>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/chinese/resources/Utils.h"

namespace normaliser::chinese {

class ChineseUnits : public normaliser::Units {
 public:
  ChineseUnits();

  std::string ExpandUnits(const std::string& text) const override;

 private:
  ChineseUtils utils_;
  std::unordered_map<std::string, std::string> units_dict_full_;
  IcuRegex units_re_;

  icu::UnicodeString ExpandUnitsMatch(icu::RegexMatcher& m) const;
};

}
