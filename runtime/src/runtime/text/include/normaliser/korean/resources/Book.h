#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::korean {

class KoreanBook : public normaliser::Book {
 public:
  KoreanBook();
  std::string ExpandBook(const std::string& text) const override;

 private:
  IcuRegex book_re_;
  IcuRegex plain_book_re_;
};

}
