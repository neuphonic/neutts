#include "normaliser/light/Registry.h"

namespace normaliser::light {

#define NORMALISER_LIGHT_LANGUAGE(iso, Name, dir) std::unique_ptr<Normaliser> Make##Name##Normaliser();
#include "light/languages.def"
#undef NORMALISER_LIGHT_LANGUAGE

namespace {

struct Entry {
  const char* iso;
  std::unique_ptr<Normaliser> (*make)();
};

const Entry kEntries[] = {
#define NORMALISER_LIGHT_LANGUAGE(iso, Name, dir) {#iso, &Make##Name##Normaliser},
#include "light/languages.def"
#undef NORMALISER_LIGHT_LANGUAGE
};

}

std::unique_ptr<Normaliser> MakeNormaliser(std::string_view iso) {
  for (const auto& e : kEntries) {
    if (iso == e.iso) return e.make();
  }
  return nullptr;
}

const std::vector<std::string>& Languages() {
  static const std::vector<std::string> isos = [] {
    std::vector<std::string> out;
    for (const auto& e : kEntries) out.emplace_back(e.iso);
    return out;
  }();
  return isos;
}

}
