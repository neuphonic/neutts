#pragma once

#include <memory>
#include <string>

namespace normaliser::frontend {

class Frontend {
 public:
  virtual ~Frontend() = default;
  virtual std::string operator()(const std::string& text) const = 0;
};

std::unique_ptr<Frontend> FrontendFor(const std::string& iso);

std::string NormalizeText(const std::string& text, const Frontend* frontend);

}
