#pragma once

#include <string>
#include <vector>

#include "normaliser/frontend/Frontend.h"

namespace normaliser::frontend {

class JaFrontend : public Frontend {
 public:
  std::string operator()(const std::string& text) const override;

  std::vector<std::string> Units(const std::string& text) const;
};

}
