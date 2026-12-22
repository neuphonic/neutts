#include "normaliser/french/resources/Units.h"

#include <cstdlib>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::french {

namespace {

const char16_t* const kUnitsAlt =
    u"heure|km/h|km/s|km²|km2|km³|km3|lbs|mph|gal|kWh|"
    u"kHz|MHz|GHz|sec|min|bar|km|KM|m²|m2|m³|m3|cm|CM|mm|MM|kg|KG|mg|MG|lb|oz|kt|ml|mL|ML|"
    u"ha|ft|mi|yd|kV|mV|mA|kW|KW|MW|Hz|KB|MB|GB|TB|ms|MS|hr|°C|°F|°K|dB|db|HP|hp|kJ|m|M|g|"
    u"G|t|l|L|V|v|A|W|s";
const char16_t* const kNumbersAlt =
    u"trois quarts|un cinquième|un huitième|un sixième|une quart|"
    u"une tiers|une demi|un quart|un tiers|un demi|1/2|1/3|1/4|3/4|1/5|1/6|1/8|une|un|1";

bool GroupParticipated(icu::RegexMatcher& m, const char16_t* name, icu::UnicodeString& out) {
  UErrorCode status = U_ZERO_ERROR;
  int32_t g = m.pattern().groupNumberFromName(icu::UnicodeString(name), status);
  UErrorCode s2 = U_ZERO_ERROR;
  if (m.start(g, s2) < 0) return false;
  UErrorCode s3 = U_ZERO_ERROR;
  out = m.group(g, s3);
  return true;
}

}

FrenchUnits::FrenchUnits()

    : units_re_(py::CompileRegex(
          icu::UnicodeString(u"(?<!\\w)(?:(?P<dnum>[0-9\\.\\,]*[0-9]+)[ ]*(?P<dunit>") + kUnitsAlt +
          u")|(?P<wnum>" + kNumbersAlt + u")[ ]+(?P<wunit>" + kUnitsAlt + u"))(?:\\b|\\.|,)(?!['’])")) {
  units_dict_ = {
      {"km", "kilomètres"}, {"KM", "kilomètres"}, {"km²", "kilomètres carrés"},
      {"km2", "kilomètres carrés"}, {"km³", "kilomètres cubes"}, {"km3", "kilomètres cubes"},
      {"km/h", "kilomètres par heure"}, {"km/s", "kilomètres par seconde"},
      {"m", "mètres"}, {"M", "mètres"}, {"m²", "mètres carrés"}, {"m2", "mètres carrés"},
      {"m³", "mètres cubes"}, {"m3", "mètres cubes"}, {"cm", "centimètres"}, {"CM", "centimètres"},
      {"mm", "millimètres"}, {"MM", "millimètres"},
      {"kg", "kilogrammes"}, {"KG", "kilogrammes"}, {"g", "grammes"}, {"G", "grammes"},
      {"mg", "milligrammes"}, {"MG", "milligrammes"}, {"t", "tonnes"}, {"lb", "livres"},
      {"lbs", "livres"}, {"oz", "onces"},
      {"mph", "miles par heure"}, {"kt", "nœuds"},
      {"ml", "millilitres"}, {"mL", "millilitres"}, {"ML", "millilitres"}, {"l", "litres"},
      {"L", "litres"}, {"gal", "gallons"},
      {"ha", "hectares"},
      {"ft", "pieds"}, {"mi", "miles"}, {"yd", "yards"},
      {"V", "volts"}, {"v", "volts"}, {"kV", "kilovolts"}, {"mV", "millivolts"},
      {"A", "ampères"}, {"mA", "milliampères"},
      {"W", "watts"}, {"kW", "kilowatts"}, {"KW", "kilowatts"}, {"MW", "mégawatts"},
      {"kWh", "kilowattheures"},
      {"Hz", "hertz"}, {"kHz", "kilohertz"}, {"MHz", "mégahertz"}, {"GHz", "gigahertz"},
      {"KB", "kilo-octets"}, {"MB", "mégaoctets"}, {"GB", "gigaoctets"}, {"TB", "téraoctets"},
      {"ms", "millisecondes"}, {"MS", "millisecondes"}, {"sec", "secondes"}, {"min", "minutes"},
      {"s", "secondes"}, {"hr", "heures"}, {"heure", "heures"},
      {"°C", "degrés Celsius"}, {"°F", "degrés Fahrenheit"}, {"°K", "kelvins"},
      {"dB", "décibels"}, {"db", "décibels"},
      {"HP", "chevaux-vapeur"}, {"hp", "chevaux-vapeur"}, {"bar", "bars"}, {"kJ", "kilojoules"},
  };
  unit_gendered_ = {
      {"km", {true, "kilomètre", "kilomètres"}}, {"m", {true, "mètre", "mètres"}},
      {"cm", {true, "centimètre", "centimètres"}}, {"mm", {true, "millimètre", "millimètres"}},
      {"kg", {true, "kilogramme", "kilogrammes"}}, {"g", {true, "gramme", "grammes"}},
      {"mg", {true, "milligramme", "milligrammes"}}, {"t", {false, "tonne", "tonnes"}},
      {"L", {true, "litre", "litres"}}, {"l", {true, "litre", "litres"}},
      {"ml", {true, "millilitre", "millilitres"}}, {"mL", {true, "millilitre", "millilitres"}},
      {"min", {false, "minute", "minutes"}}, {"s", {false, "seconde", "secondes"}},
      {"sec", {false, "seconde", "secondes"}}, {"ms", {false, "milliseconde", "millisecondes"}},
      {"hr", {false, "heure", "heures"}}, {"heure", {false, "heure", "heures"}},
  };
  number_prefixes_ = {
      {"1/2", {"un demi-", "une demi-"}}, {"1/3", {"un tiers de ", "un tiers de "}},
      {"1/4", {"un quart de ", "un quart de "}}, {"3/4", {"trois quarts de ", "trois quarts de "}},
      {"1/5", {"un cinquième de ", "un cinquième de "}}, {"1/6", {"un sixième de ", "un sixième de "}},
      {"1/8", {"un huitième de ", "un huitième de "}},
      {"un demi", {"un demi-", "une demi-"}}, {"une demi", {"un demi-", "une demi-"}},
      {"un quart", {"un quart de ", "un quart de "}}, {"une quart", {"un quart de ", "un quart de "}},
      {"trois quarts", {"trois quarts de ", "trois quarts de "}},
      {"un tiers", {"un tiers de ", "un tiers de "}}, {"une tiers", {"un tiers de ", "un tiers de "}},
      {"un cinquième", {"un cinquième de ", "un cinquième de "}},
      {"un sixième", {"un sixième de ", "un sixième de "}},
      {"un huitième", {"un huitième de ", "un huitième de "}},
      {"1", {"un ", "une "}}, {"un", {"un ", "une "}}, {"une", {"un ", "une "}},
  };
}

icu::UnicodeString FrenchUnits::ExpandUnitsMatch(icu::RegexMatcher& m) const {

  icu::UnicodeString numberStrU, unitU;
  if (!GroupParticipated(m, u"dnum", numberStrU)) GroupParticipated(m, u"wnum", numberStrU);
  if (!GroupParticipated(m, u"dunit", unitU)) GroupParticipated(m, u"wunit", unitU);
  std::string unit = ToUtf8(unitU);
  std::string numberStr = ToUtf8(numberStrU);

  std::string number = utils_.ExpandDecimal(numberStr);
  number = utils_.ExpandNumber(number);

  std::string key = ToUtf8(py::Strip(numberStrU));

  auto npIt = number_prefixes_.find(key);
  auto ugIt = unit_gendered_.find(unit);
  if (npIt != number_prefixes_.end() && ugIt != unit_gendered_.end()) {
    const auto& [masc, sg, pl] = ugIt->second;
    const auto& [mascPrefix, femPrefix] = npIt->second;
    return FromUtf8((masc ? mascPrefix : femPrefix) + sg);
  }

  if (ugIt != unit_gendered_.end()) {

    std::string floatStr = key;
    for (char& c : floatStr) if (c == ',') c = '.';
    char* end = nullptr;
    double val = std::strtod(floatStr.c_str(), &end);
    bool parsed = end != floatStr.c_str() && *end == '\0' && !floatStr.empty();
    if (parsed) {
      const auto& [masc, sg, pl] = ugIt->second;
      return FromUtf8(number + " " + (val <= 1.0 ? sg : pl));
    }
  }

  return FromUtf8(number + " " + units_dict_.at(unit));
}

std::string FrenchUnits::ExpandUnits(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandUnitsMatch(m); });
  return ToUtf8(t);
}

}
