#include "normaliser/french/resources/Abbreviations.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::french {

namespace {

using WordPair = std::pair<icu::UnicodeString, icu::UnicodeString>;

const std::vector<WordPair>& AbbreviationWords() {
  static const std::vector<WordPair> words = {
      {u"lun", u"lundi"}, {u"mar", u"mardi"}, {u"ven", u"vendredi"},
      {u"sam", u"samedi"}, {u"dim", u"dimanche"},
      {u"mme", u"Madame"}, {u"mlle", u"Mademoiselle"}, {u"dre", u"docteure"},
      {u"dr", u"docteur"}, {u"prof", u"Professeur"}, {u"m", u"Monsieur"},
      {u"me", u"Maître"},
      {u"blvd", u"Boulevard"}, {u"blv", u"Boulevard"}, {u"bvd", u"Boulevard"},
      {u"av", u"avenue"}, {u"bd", u"boulevard"}, {u"pl", u"place"},
      {u"ste", u"Sainte"}, {u"st", u"Saint"},
      {u"env", u"environ"}, {u"aprox", u"approximativement"},
      {u"tel", u"téléphone"}, {u"nº", u"numéro"}, {u"n°", u"numéro"},
      {u"nb", u"nota bene"}, {u"etc", u"et cetera"}, {u"vs", u"versus"},
      {u"p", u"page"}, {u"pp", u"pages"}, {u"fig", u"figure"},
      {u"vol", u"volume"}, {u"art", u"article"}, {u"chap", u"chapitre"},
      {u"ch", u"chapitre"}, {u"ed", u"édition"}, {u"trad", u"traduction"},
      {u"jan", u"janvier"}, {u"fév", u"février"}, {u"fev", u"février"},
      {u"mar", u"mars"}, {u"avr", u"avril"}, {u"jun", u"juin"},
      {u"jul", u"juillet"}, {u"août", u"août"}, {u"aou", u"août"},

      {u"sep", u"septembre"}, {u"oct", u"octobre"},
      {u"nov", u"novembre"}, {u"déc", u"décembre"}, {u"dec", u"décembre"},
  };
  return words;
}

const std::vector<WordPair>& ShorteningWords() {
  static const std::vector<WordPair> words = {
      {u"Mme", u"Madame"}, {u"Mlle", u"Mademoiselle"}, {u"Dre", u"docteure"},
      {u"Dr", u"docteur"}, {u"Prof", u"Professeur"}, {u"Me", u"Maître"},
      {u"Ste", u"Sainte"}, {u"St", u"Saint"},
      {u"Jan", u"janvier"}, {u"Fév", u"février"}, {u"Mar", u"mars"},
      {u"Avr", u"avril"}, {u"Mai", u"mai"}, {u"Jun", u"juin"},
      {u"Jul", u"juillet"}, {u"Sep", u"septembre"}, {u"Oct", u"octobre"},
      {u"Nov", u"novembre"}, {u"Déc", u"décembre"},
      {u"jan", u"janvier"}, {u"fév", u"février"}, {u"mar", u"mars"},
      {u"avr", u"avril"}, {u"mai", u"mai"}, {u"jun", u"juin"},
      {u"jul", u"juillet"}, {u"sep", u"septembre"}, {u"oct", u"octobre"},
      {u"nov", u"novembre"}, {u"déc", u"décembre"},
      {u"lun", u"lundi"}, {u"mar", u"mardi"}, {u"ven", u"vendredi"},
      {u"sam", u"samedi"}, {u"dim", u"dimanche"},
  };
  return words;
}

}

const AbbreviationList& Abbreviations() {
  static const AbbreviationList list = [] {
    AbbreviationList l;
    l.reserve(AbbreviationWords().size());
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
    l.reserve(ShorteningWords().size());
    for (const auto& [word, repl] : ShorteningWords()) {

      l.emplace_back(
          py::CompileRegex(icu::UnicodeString(u"(?<![a-zA-ZÀ-ÿ0-9-])") + word + u"(?![a-zA-ZÀ-ÿ0-9-])"),
          repl);
    }
    return l;
  }();
  return list;
}

const AbbreviationList& MultiAbbreviations() {
  static const AbbreviationList list = [] {
    AbbreviationList l;
    l.reserve(6);
    l.emplace_back(py::CompileRegex(u"\\bp\\.ex\\."), u"par exemple");
    l.emplace_back(py::CompileRegex(u"\\bp\\.e\\."), u"par exemple");
    l.emplace_back(py::CompileRegex(u"\\bc\\.-à-d\\."), u"c'est-à-dire");
    l.emplace_back(py::CompileRegex(u"\\bi\\.e\\."), u"c'est-à-dire");
    l.emplace_back(py::CompileRegex(u"\\be\\.g\\."), u"par exemple");
    l.emplace_back(py::CompileRegex(u"\\bn[°º]"), u"numéro");
    return l;
  }();
  return list;
}

}
