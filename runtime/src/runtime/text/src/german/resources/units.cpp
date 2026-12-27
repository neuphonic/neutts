#include "normaliser/german/resources/Units.h"

#include <algorithm>
#include <vector>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::german {

namespace {

icu::UnicodeString BuildAlternation(std::vector<std::string> keys) {

  std::stable_sort(keys.begin(), keys.end(), [](const std::string& a, const std::string& b) {
    return FromUtf8(a).countChar32() > FromUtf8(b).countChar32();
  });
  icu::UnicodeString out;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (i > 0) out += u"|";
    out += FromUtf8(keys[i]);
  }
  return out;
}

}

GermanUnits::GermanUnits()
    : units_re_(py::CompileRegex(u"(?!)")), frac_unit_re_(py::CompileRegex(u"(?!)")) {

  std::vector<std::pair<std::string, std::tuple<std::string, std::string, char>>> unitsInOrder = {
      {"km", {"Kilometer", "Kilometer", 'm'}}, {"KM", {"Kilometer", "Kilometer", 'm'}},
      {"km²", {"Quadratkilometer", "Quadratkilometer", 'm'}}, {"km2", {"Quadratkilometer", "Quadratkilometer", 'm'}},
      {"KM²", {"Quadratkilometer", "Quadratkilometer", 'm'}}, {"KM2", {"Quadratkilometer", "Quadratkilometer", 'm'}},
      {"km³", {"Kubikkilometer", "Kubikkilometer", 'm'}}, {"km3", {"Kubikkilometer", "Kubikkilometer", 'm'}},
      {"km/h", {"Stundenkilometer", "Stundenkilometer", 'm'}}, {"km/s", {"Kilometer pro Sekunde", "Kilometer pro Sekunde", 'm'}},
      {"m", {"Meter", "Meter", 'm'}}, {"M", {"Meter", "Meter", 'm'}},
      {"m²", {"Quadratmeter", "Quadratmeter", 'm'}}, {"m2", {"Quadratmeter", "Quadratmeter", 'm'}},
      {"M²", {"Quadratmeter", "Quadratmeter", 'm'}}, {"M2", {"Quadratmeter", "Quadratmeter", 'm'}},
      {"m³", {"Kubikmeter", "Kubikmeter", 'm'}}, {"m3", {"Kubikmeter", "Kubikmeter", 'm'}},
      {"M³", {"Kubikmeter", "Kubikmeter", 'm'}}, {"M3", {"Kubikmeter", "Kubikmeter", 'm'}},
      {"cm", {"Zentimeter", "Zentimeter", 'm'}}, {"CM", {"Zentimeter", "Zentimeter", 'm'}},
      {"mm", {"Millimeter", "Millimeter", 'm'}}, {"MM", {"Millimeter", "Millimeter", 'm'}},
      {"mmHg", {"Millimeter Quecksilber", "Millimeter Quecksilber", 'm'}},
      {"mm Hg", {"Millimeter Quecksilber", "Millimeter Quecksilber", 'm'}},
      {"kg", {"Kilogramm", "Kilogramm", 'n'}}, {"KG", {"Kilogramm", "Kilogramm", 'n'}},
      {"kg/m3", {"Kilogramm pro Kubikmeter", "Kilogramm pro Kubikmeter", 'n'}},
      {"g", {"Gramm", "Gramm", 'n'}}, {"G", {"Gramm", "Gramm", 'n'}},
      {"mg", {"Milligramm", "Milligramm", 'n'}}, {"MG", {"Milligramm", "Milligramm", 'n'}},
      {"mg/kg", {"Milligramm pro Kilogramm", "Milligramm pro Kilogramm", 'n'}},
      {"µg", {"Mikrogramm", "Mikrogramm", 'n'}},
      {"t", {"Tonne", "Tonnen", 'f'}},
      {"lb", {"Pfund", "Pfund", 'n'}}, {"LB", {"Pfund", "Pfund", 'n'}},
      {"lbs", {"Pfund", "Pfund", 'n'}}, {"LBS", {"Pfund", "Pfund", 'n'}},
      {"oz", {"Unze", "Unzen", 'f'}}, {"OZ", {"Unze", "Unzen", 'f'}},
      {"mph", {"Meile pro Stunde", "Meilen pro Stunde", 'f'}}, {"MPH", {"Meile pro Stunde", "Meilen pro Stunde", 'f'}},
      {"kt", {"Knoten", "Knoten", 'm'}}, {"KT", {"Knoten", "Knoten", 'm'}},
      {"ml", {"Milliliter", "Milliliter", 'm'}}, {"ML", {"Milliliter", "Milliliter", 'm'}},
      {"mL", {"Milliliter", "Milliliter", 'm'}},
      {"l", {"Liter", "Liter", 'm'}}, {"L", {"Liter", "Liter", 'm'}},
      {"gal", {"Gallone", "Gallonen", 'f'}}, {"GAL", {"Gallone", "Gallonen", 'f'}},
      {"ha", {"Hektar", "Hektar", 'm'}}, {"HA", {"Hektar", "Hektar", 'm'}},
      {"sq mi", {"Quadratmeile", "Quadratmeilen", 'f'}},
      {"ft", {"Fuß", "Fuß", 'm'}}, {"FT", {"Fuß", "Fuß", 'm'}},
      {"mi", {"Meile", "Meilen", 'f'}}, {"MI", {"Meile", "Meilen", 'f'}},
      {"yd", {"Yard", "Yards", 'n'}}, {"YD", {"Yard", "Yards", 'n'}},
      {"\"", {"Zoll", "Zoll", 'm'}}, {"'", {"Fuß", "Fuß", 'm'}},
      {"AU", {"Astronomische Einheit", "Astronomische Einheiten", 'f'}},
      {"au", {"Astronomische Einheit", "Astronomische Einheiten", 'f'}},
      {"V", {"Volt", "Volt", 'n'}}, {"v", {"Volt", "Volt", 'n'}},
      {"kV", {"Kilovolt", "Kilovolt", 'n'}}, {"KV", {"Kilovolt", "Kilovolt", 'n'}}, {"kv", {"Kilovolt", "Kilovolt", 'n'}},
      {"mV", {"Millivolt", "Millivolt", 'n'}}, {"MV", {"Millivolt", "Millivolt", 'n'}}, {"mv", {"Millivolt", "Millivolt", 'n'}},
      {"A", {"Ampere", "Ampere", 'n'}},
      {"kA", {"Kiloampere", "Kiloampere", 'n'}}, {"KA", {"Kiloampere", "Kiloampere", 'n'}}, {"ka", {"Kiloampere", "Kiloampere", 'n'}},
      {"mA", {"Milliampere", "Milliampere", 'n'}},
      {"MA", {"Megaampere", "Megaampere", 'n'}}, {"ma", {"Megaampere", "Megaampere", 'n'}},
      {"W", {"Watt", "Watt", 'n'}},
      {"kW", {"Kilowatt", "Kilowatt", 'n'}}, {"KW", {"Kilowatt", "Kilowatt", 'n'}},
      {"Kw", {"Kilowatt", "Kilowatt", 'n'}}, {"kw", {"Kilowatt", "Kilowatt", 'n'}},
      {"MW", {"Megawatt", "Megawatt", 'n'}}, {"mW", {"Megawatt", "Megawatt", 'n'}}, {"mw", {"Megawatt", "Megawatt", 'n'}},
      {"kWh", {"Kilowattstunde", "Kilowattstunden", 'f'}}, {"KWH", {"Kilowattstunde", "Kilowattstunden", 'f'}},
      {"Hz", {"Hertz", "Hertz", 'm'}}, {"HZ", {"Hertz", "Hertz", 'm'}}, {"hz", {"Hertz", "Hertz", 'm'}},
      {"kHz", {"Kilohertz", "Kilohertz", 'm'}}, {"KHZ", {"Kilohertz", "Kilohertz", 'm'}}, {"khz", {"Kilohertz", "Kilohertz", 'm'}},
      {"MHz", {"Megahertz", "Megahertz", 'm'}}, {"MHZ", {"Megahertz", "Megahertz", 'm'}}, {"mhz", {"Megahertz", "Megahertz", 'm'}},
      {"GHz", {"Gigahertz", "Gigahertz", 'm'}}, {"GHZ", {"Gigahertz", "Gigahertz", 'm'}}, {"ghz", {"Gigahertz", "Gigahertz", 'm'}},
      {"KB", {"Kilobyte", "Kilobyte", 'n'}}, {"kb", {"Kilobyte", "Kilobyte", 'n'}},
      {"MB", {"Megabyte", "Megabyte", 'n'}}, {"mb", {"Megabyte", "Megabyte", 'n'}},
      {"MB/S", {"Megabyte pro Sekunde", "Megabyte pro Sekunde", 'n'}}, {"mb/s", {"Megabyte pro Sekunde", "Megabyte pro Sekunde", 'n'}},
      {"GB", {"Gigabyte", "Gigabyte", 'n'}}, {"gb", {"Gigabyte", "Gigabyte", 'n'}},
      {"ms", {"Millisekunde", "Millisekunden", 'f'}}, {"MS", {"Millisekunde", "Millisekunden", 'f'}},
      {"sec", {"Sekunde", "Sekunden", 'f'}}, {"min", {"Minute", "Minuten", 'f'}}, {"hr", {"Stunde", "Stunden", 'f'}},
      {"Std", {"Stunde", "Stunden", 'f'}}, {"Min", {"Minute", "Minuten", 'f'}}, {"Sek", {"Sekunde", "Sekunden", 'f'}},
      {"TL", {"Teelöffel", "Teelöffel", 'm'}}, {"EL", {"Esslöffel", "Esslöffel", 'm'}},
      {"CHF", {"Franken", "Franken", 'm'}},
      {"°C", {"Grad Celsius", "Grad Celsius", 'm'}}, {"°F", {"Grad Fahrenheit", "Grad Fahrenheit", 'm'}}, {"°K", {"Kelvin", "Kelvin", 'n'}},
      {"dB", {"Dezibel", "Dezibel", 'n'}}, {"db", {"Dezibel", "Dezibel", 'n'}},
      {"HP", {"PS", "PS", 'f'}}, {"hp", {"PS", "PS", 'f'}},
      {"bar", {"Bar", "Bar", 'n'}}, {"BAR", {"Bar", "Bar", 'n'}},
      {"kJ", {"Kilojoule", "Kilojoule", 'n'}},
      {"Kilometer", {"Kilometer", "Kilometer", 'm'}}, {"Meter", {"Meter", "Meter", 'm'}},
      {"Zentimeter", {"Zentimeter", "Zentimeter", 'm'}}, {"Millimeter", {"Millimeter", "Millimeter", 'm'}},
      {"Kilogramm", {"Kilogramm", "Kilogramm", 'n'}}, {"Gramm", {"Gramm", "Gramm", 'n'}},
      {"Liter", {"Liter", "Liter", 'm'}}, {"Milliliter", {"Milliliter", "Milliliter", 'm'}},
      {"Tonne", {"Tonne", "Tonnen", 'f'}}, {"Tonnen", {"Tonne", "Tonnen", 'f'}},
      {"Minute", {"Minute", "Minuten", 'f'}}, {"Minuten", {"Minute", "Minuten", 'f'}},
      {"Stunde", {"Stunde", "Stunden", 'f'}}, {"Stunden", {"Stunde", "Stunden", 'f'}},
      {"Sekunde", {"Sekunde", "Sekunden", 'f'}}, {"Sekunden", {"Sekunde", "Sekunden", 'f'}},
      {"Watt", {"Watt", "Watt", 'n'}}, {"Kilowatt", {"Kilowatt", "Kilowatt", 'n'}},
      {"Volt", {"Volt", "Volt", 'n'}}, {"Ampere", {"Ampere", "Ampere", 'n'}}, {"Hertz", {"Hertz", "Hertz", 'm'}},
  };

  std::vector<std::string> keyOrder;
  for (const auto& [k, v] : unitsInOrder) {
    units_full_[k] = v;
    units_dict_[k] = std::get<1>(v);
    keyOrder.push_back(k);
  }

  icu::UnicodeString unitsAlt = BuildAlternation(keyOrder);
  units_re_ = py::CompileRegex(icu::UnicodeString(u"([0-9\\.\\,]*[0-9]+)[ ]*(") + unitsAlt + u")(\\b|\\.|,)");

  std::vector<std::string> abbrevKeys;
  for (const auto& k : keyOrder) {
    icu::UnicodeString u = FromUtf8(k);
    if (u.countChar32() > 6) continue;
    UChar32 first = u.char32At(0);
    if (!py::IsAlpha(first)) continue;
    if (py::IsUpper(first)) continue;
    abbrevKeys.push_back(k);
  }
  if (!abbrevKeys.empty()) {
    icu::UnicodeString fracAlt = BuildAlternation(abbrevKeys);
    frac_unit_re_ = py::CompileRegex(
        icu::UnicodeString(u"([a-zA-ZäöüÄÖÜß](?:[a-zA-ZäöüÄÖÜß ]*[a-zA-ZäöüÄÖÜß])?)\\s+(") + fracAlt +
        u")(\\b|,|\\.)");
    has_frac_unit_re_ = true;
  }
}

icu::UnicodeString GermanUnits::ExpandUnitsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string numberStr = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string abbrev = ToUtf8(m.group(2, s2));
  UErrorCode s3 = U_ZERO_ERROR;
  icu::UnicodeString boundary = m.group(3, s3);
  std::string suffix = (boundary == u"." || boundary == u",") ? ToUtf8(boundary) : "";

  const auto& [singular, plural, gender] = units_full_.at(abbrev);
  std::string number = utils_.ExpandDecimal(numberStr);
  number = utils_.ExpandNumber(number);

  if (number == "eins") {
    std::string article = (gender == 'f') ? "eine" : "ein";
    return FromUtf8(article + " " + singular + suffix);
  }
  return FromUtf8(number + " " + plural + suffix);
}

icu::UnicodeString GermanUnits::ExpandFracUnitMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString prefix = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  std::string abbrev = ToUtf8(m.group(2, s2));
  UErrorCode s3 = U_ZERO_ERROR;
  icu::UnicodeString boundary = m.group(3, s3);
  const std::string& singular = std::get<0>(units_full_.at(abbrev));
  return prefix + u" " + FromUtf8(singular) + boundary;
}

std::string GermanUnits::ExpandUnits(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandUnitsMatch(m); });
  if (has_frac_unit_re_) {
    t = frac_unit_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandFracUnitMatch(m); });
  }
  return ToUtf8(t);
}

}
