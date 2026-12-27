#pragma once

#include <string>
#include <unordered_map>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/english/resources/Utils.h"

namespace normaliser::english {

class EnglishBook : public normaliser::Book {
 public:
  EnglishBook();

  std::string ExpandBook(const std::string& text) const override;

 private:
  EnglishUtils utils_;
  std::unordered_map<std::string, std::string> book_unit_dict_;
  IcuRegex book_re_;

  icu::UnicodeString ExpandBookMatch(icu::RegexMatcher& m) const;
};

}
