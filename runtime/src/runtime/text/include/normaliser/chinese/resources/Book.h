#pragma once

#include <string>
#include <unordered_map>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/chinese/resources/Utils.h"

namespace normaliser::chinese {

class ChineseBook : public normaliser::Book {
 public:
  ChineseBook();

  std::string ExpandBook(const std::string& text) const override;

 private:
  ChineseUtils utils_;
  std::unordered_map<std::string, std::string> book_unit_dict_;
  IcuRegex book_re_;
  IcuRegex cn_section_re_;

  icu::UnicodeString ExpandBookMatch(icu::RegexMatcher& m) const;
  icu::UnicodeString ExpandCnSectionMatch(icu::RegexMatcher& m) const;
};

}
