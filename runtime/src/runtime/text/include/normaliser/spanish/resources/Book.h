#pragma once

#include <string>
#include <unordered_map>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"
#include "normaliser/spanish/resources/Utils.h"

namespace normaliser::spanish {

class SpanishBook : public normaliser::Book {
 public:
  SpanishBook();

  std::string ExpandBook(const std::string& text) const override;

 private:
  SpanishUtils utils_;
  std::unordered_map<std::string, std::string> book_unit_dict_;
  IcuRegex book_re_;

  icu::UnicodeString ExpandBookMatch(icu::RegexMatcher& m) const;
};

}
