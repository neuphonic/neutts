#pragma once

#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::korean {

class KoreanRanges : public normaliser::Ranges {
 public:
  KoreanRanges();
  std::string ExpandRanges(const std::string& text) const override;

 private:
  IcuRegex ratio_re_;
  IcuRegex score_re_;
  IcuRegex range_days_re_;
  IcuRegex range_letters_re_;
  IcuRegex range_ordinal_re_;
  IcuRegex range_number_re_;
  IcuRegex negative_number_re_;
  IcuRegex hyphened_number_re_;
};

}
