#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace normaliser::num2words {

std::optional<std::string> Cardinal(std::string_view lang, std::string_view digits);
std::optional<std::string> Ordinal(std::string_view lang, std::string_view digits);

}
