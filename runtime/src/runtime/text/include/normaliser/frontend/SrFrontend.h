#pragma once

#include <string>

#include "normaliser/frontend/Frontend.h"

namespace normaliser::frontend {

std::string SerbianToLatin(const std::string& text);

class SrFrontend : public Frontend {
 public:
  std::string operator()(const std::string& text) const override;
};

}
