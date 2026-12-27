#include "normaliser/german/resources/Abbreviations.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::german {

namespace {

using WordPair = std::pair<icu::UnicodeString, icu::UnicodeString>;

const std::vector<WordPair>& AbbreviationWords() {
  static const std::vector<WordPair> words = {
      {u"hr", u"Herr"}, {u"dr", u"Doktor"}, {u"prof", u"Professor"}, {u"dipl", u"Diplom"},
      {u"ing", u"Ingenieur"}, {u"mag", u"Magister"}, {u"bsc", u"Bachelor of Science"},
      {u"msc", u"Master of Science"}, {u"jr", u"Junior"}, {u"sr", u"Senior"},
      {u"\\^3", u"cubed"}, {u"\\^2", u"squared"},
      {u"gen", u"General"}, {u"kpt", u"Kapitän"}, {u"maj", u"Major"}, {u"sgt", u"Sergeant"},
      {u"str", u"Straße"}, {u"gasse", u"Gasse"}, {u"pl", u"Platz"}, {u"allee", u"Allee"}, {u"st", u"Sankt"},
      {u"gmbh", u"Gesellschaft mit beschränkter Haftung"}, {u"ag", u"Aktiengesellschaft"},
      {u"ev", u"eingetragener Verein"},
      {u"ca", u"circa"}, {u"nr", u"Nummer"}, {u"tel", u"Telefon"}, {u"fax", u"Fax"},
      {u"hrsg", u"Herausgeber"}, {u"aufl", u"Auflage"}, {u"abb", u"Abbildung"}, {u"abs", u"Absatz"},
      {u"kap", u"Kapitel"}, {u"bd", u"Band"}, {u"jg", u"Jahrgang"}, {u"abt", u"Abteilung"},
      {u"bzw", u"beziehungsweise"}, {u"dh", u"das heißt"}, {u"ua", u"unter anderem"},
      {u"usw", u"und so weiter"}, {u"zb", u"zum Beispiel"}, {u"etc", u"et cetera"}, {u"vs", u"versus"},
      {u"ggf", u"gegebenenfalls"}, {u"evtl", u"eventuell"}, {u"inkl", u"inklusive"},
      {u"exkl", u"exklusive"}, {u"zzgl", u"zuzüglich"}, {u"ges", u"gesamt"},
      {u"mfg", u"mit freundlichen Grüßen"}, {u"gez", u"gezeichnet"},
      {u"jan", u"Januar"}, {u"feb", u"Februar"}, {u"mär", u"März"}, {u"apr", u"April"},
      {u"jun", u"Juni"}, {u"jul", u"Juli"}, {u"aug", u"August"}, {u"sep", u"September"},
      {u"sept", u"September"}, {u"okt", u"Oktober"}, {u"nov", u"November"}, {u"dez", u"Dezember"},
  };
  return words;
}

const std::vector<WordPair>& ShorteningWords() {
  static const std::vector<WordPair> words = {
      {u"Mo", u"Montag"}, {u"Di", u"Dienstag"}, {u"Mi", u"Mittwoch"}, {u"Do", u"Donnerstag"},
      {u"Fr", u"Freitag"}, {u"Sa", u"Samstag"},
      {u"Jan", u"Januar"}, {u"Feb", u"Februar"}, {u"Mär", u"März"}, {u"Apr", u"April"},
      {u"Jun", u"Juni"}, {u"Jul", u"Juli"}, {u"Aug", u"August"}, {u"Sep", u"September"},
      {u"Okt", u"Oktober"}, {u"Nov", u"November"}, {u"Dez", u"Dezember"},
      {u"Dr", u"Doktor"}, {u"Prof", u"Professor"}, {u"Hr", u"Herr"},
      {u"bzw", u"beziehungsweise"}, {u"usw", u"und so weiter"}, {u"etc", u"et cetera"}, {u"vs", u"versus"},
  };
  return words;
}

}

const AbbreviationList& Abbreviations() {
  static const AbbreviationList list = [] {
    AbbreviationList l;

    l.emplace_back(py::CompileRegex(u"\\bMo\\.?\\s?[-–]\\s?Fr\\.?(?!\\w)"), u"Montag bis Freitag");
    l.emplace_back(py::CompileRegex(u"\\bMo\\.?\\s?[-–]\\s?Sa\\.?(?!\\w)"), u"Montag bis Samstag");
    l.emplace_back(py::CompileRegex(u"\\bMo\\.?\\s?[-–]\\s?So\\.?(?!\\w)"), u"Montag bis Sonntag");

    l.emplace_back(py::CompileRegex(u"(?<![\\d.])(?<!\\d\\s)\\bKG\\.(?!\\w)"), u"Kommanditgesellschaft");
    l.emplace_back(py::CompileRegex(u"(?<![\\w.])Co\\.(?![\\w.])"), u"Kompanie");

    l.emplace_back(py::CompileRegex(u"(?<=\\d\\s)(Std|Min|Sek)\\.(?=\\s+\\S)"), u"$1");
    l.emplace_back(py::CompileRegex(u"\\bFr\\.\\s+(?=[A-ZÄÖÜ])"), u"Frau ");
    l.emplace_back(py::CompileRegex(u"\\bFr\\.", py::kIgnoreCase), u"Freitag");
    l.emplace_back(py::CompileRegex(u"\\bArt\\.\\s+(?=\\d)"), u"Artikel ");
    l.emplace_back(py::CompileRegex(u"\\bLt\\.\\s+(?=[A-ZÄÖÜ])"), u"Leutnant ");
    l.emplace_back(py::CompileRegex(u"\\blt\\."), u"laut");
    l.emplace_back(py::CompileRegex(u"\\bv\\.\\s?Chr\\.?(?!\\w)"), u"vor Christus");
    l.emplace_back(py::CompileRegex(u"\\bn\\.\\s?Chr\\.?(?!\\w)"), u"nach Christus");
    l.emplace_back(py::CompileRegex(u"\\bz\\.\\s*B\\.", py::kIgnoreCase), u"zum Beispiel");
    l.emplace_back(py::CompileRegex(u"\\bd\\.\\s*h\\.", py::kIgnoreCase), u"das heißt");
    l.emplace_back(py::CompileRegex(u"\\bu\\.\\s*a\\.", py::kIgnoreCase), u"unter anderem");
    l.emplace_back(py::CompileRegex(u"\\bu\\.\\s*U\\.", py::kIgnoreCase), u"unter Umständen");
    l.emplace_back(py::CompileRegex(u"\\bz\\.\\s*T\\.", py::kIgnoreCase), u"zum Teil");
    l.emplace_back(py::CompileRegex(u"\\bi\\.\\s*d\\.\\s*R\\.", py::kIgnoreCase), u"in der Regel");

    l.emplace_back(py::CompileRegex(u"\\be\\.\\s*V\\.", py::kIgnoreCase), u"eingetragener Verein");
    for (const auto& [word, repl] : AbbreviationWords()) {

      l.emplace_back(py::CompileRegex(icu::UnicodeString(u"\\b") + word + u"\\.", py::kIgnoreCase), repl);
    }
    return l;
  }();
  return list;
}

const AbbreviationList& Shortenings() {
  static const AbbreviationList list = [] {
    AbbreviationList l;
    for (const auto& [word, repl] : ShorteningWords()) {
      l.emplace_back(py::CompileRegex(icu::UnicodeString(u"\\b") + word + u"\\b"), repl);
    }
    l.emplace_back(py::CompileRegex(u"\\bHg\\b", py::kIgnoreCase), u"Quecksilber");
    return l;
  }();
  return list;
}

}
