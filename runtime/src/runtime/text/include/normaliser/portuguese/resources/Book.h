#pragma once

#include <string>
#include <unordered_map>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/portuguese/resources/Utils.h"

namespace normaliser::portuguese {

class PortugueseBook : public normaliser::Book {
 public:
  PortugueseBook();

  std::string ExpandBook(const std::string& text) const override;

 private:
  PortugueseUtils utils_;
  std::unordered_map<std::string, std::string> book_unit_dict_;
  IcuRegex book_re_;

  icu::UnicodeString ExpandBookMatch(icu::RegexMatcher& m) const;
};

}
