#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace normaliser::num2words::detail {

#define NORMALISER_N2W_DECLARE(xx)                                        \
  std::optional<std::string> Cardinal_##xx(std::string_view digits);      \
  std::optional<std::string> Ordinal_##xx(std::string_view digits);

#undef NORMALISER_N2W_DECLARE

}
