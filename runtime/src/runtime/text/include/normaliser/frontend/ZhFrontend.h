#pragma once

#include "normaliser/frontend/Frontend.h"

namespace normaliser::frontend {

class ZhFrontend : public Frontend {
 public:

  ZhFrontend();
  std::string operator()(const std::string& text) const override;
};

}
