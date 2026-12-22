#pragma once

#include <string>

#include "normaliser/frontend/Frontend.h"

namespace normaliser::frontend {

std::string ArabicScriptFrontend(const std::string& text);

class ArFrontend : public Frontend {
 public:
  std::string operator()(const std::string& text) const override;
};

}
