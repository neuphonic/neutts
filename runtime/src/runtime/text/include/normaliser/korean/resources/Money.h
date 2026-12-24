#pragma once

#include <map>
#include <string>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/resources/ResourceInterfaces.h"

namespace normaliser::korean {

class KoreanMoney : public normaliser::Money {
 public:
  KoreanMoney();
  std::string ExpandCurrency(const std::string& text) const override;

 private:
  IcuRegex money_units_re_;
  IcuRegex won_re_;
  IcuRegex won_text_re_;
  IcuRegex dollars_re_;
  IcuRegex euros_re_;
  IcuRegex pounds_re_;
  IcuRegex kroner_re_;
};

}
