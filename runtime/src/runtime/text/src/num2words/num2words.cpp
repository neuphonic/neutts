#include "normaliser/num2words/Num2Words.h"

#include "num2words/internal.h"

namespace normaliser::num2words {
namespace {

using Fn = std::optional<std::string> (*)(std::string_view);

struct Entry {
  std::string_view lang;
  Fn cardinal;
  Fn ordinal;
};

constexpr Entry kLanguages[] = {
    {"", nullptr, nullptr},
};

const Entry* Find(std::string_view lang) {
  for (const auto& e : kLanguages) {
    if (e.lang == lang) return &e;
  }
  return nullptr;
}

std::optional<std::string_view> Canonical(std::string_view digits) {
  for (char c : digits) {
    if (c < '0' || c > '9') return std::nullopt;
  }
  auto first = digits.find_first_not_of('0');
  if (first == std::string_view::npos) return std::string_view("0");
  return digits.substr(first);
}

}

std::optional<std::string> Cardinal(std::string_view lang, std::string_view digits) {
  const Entry* e = Find(lang);
  auto d = Canonical(digits);
  if (e == nullptr || !d) return std::nullopt;
  return e->cardinal(*d);
}

std::optional<std::string> Ordinal(std::string_view lang, std::string_view digits) {
  const Entry* e = Find(lang);
  auto d = Canonical(digits);
  if (e == nullptr || !d) return std::nullopt;
  return e->ordinal(*d);
}

}
