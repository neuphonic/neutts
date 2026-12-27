#include "normaliser/portuguese/resources/Abbreviations.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::portuguese {

namespace {

using WordPair = std::pair<icu::UnicodeString, icu::UnicodeString>;

const std::vector<WordPair>& AbbreviationWords() {
  static const std::vector<WordPair> words = {

      {u"dr", u"Doutor"}, {u"dra", u"Doutora"}, {u"prof", u"Professor"}, {u"profa", u"Professora"},
      {u"sr", u"Senhor"}, {u"sra", u"Senhora"}, {u"srta", u"Senhorita"},
      {u"eng", u"Engenheiro"}, {u"arq", u"Arquiteto"},

      {u"núm", u"número"}, {u"num", u"número"}, {u"aprox", u"aproximadamente"}, {u"tel", u"telefone"},
      {u"mte", u"monte"},
      {u"etc", u"etcétera"}, {u"vs", u"versus"}, {u"pág", u"página"}, {u"págs", u"páginas"},
      {u"cap", u"capítulo"}, {u"vol", u"volume"}, {u"art", u"artigo"}, {u"fig", u"figura"},
      {u"ed", u"edição"}, {u"trad", u"tradução"},

      {u"av", u"avenida"}, {u"r", u"rua"}, {u"sto", u"Santo"}, {u"sta", u"Santa"},

      {u"jan", u"janeiro"}, {u"fev", u"fevereiro"}, {u"abr", u"abril"}, {u"mai", u"maio"},
      {u"jun", u"junho"}, {u"jul", u"julho"}, {u"ago", u"agosto"}, {u"set", u"setembro"},
      {u"out", u"outubro"}, {u"nov", u"novembro"}, {u"dez", u"dezembro"},
  };
  return words;
}

const std::vector<WordPair>& ShorteningWords() {
  static const std::vector<WordPair> words = {
      {u"seg", u"segunda-feira"}, {u"qua", u"quarta-feira"}, {u"qui", u"quinta-feira"},
      {u"sex", u"sexta-feira"}, {u"sáb", u"sábado"},
      {u"Jan", u"janeiro"}, {u"Fev", u"fevereiro"}, {u"Abr", u"abril"}, {u"Mai", u"maio"},
      {u"Jun", u"junho"}, {u"Jul", u"julho"}, {u"Ago", u"agosto"}, {u"Set", u"setembro"},
      {u"Out", u"outubro"}, {u"Nov", u"novembro"}, {u"Dez", u"dezembro"},
  };
  return words;
}

}

const AbbreviationList& Abbreviations() {
  static const AbbreviationList list = [] {
    AbbreviationList l;

    l.emplace_back(py::CompileRegex(u"\\bn\\.?[º°]", py::kIgnoreCase), u"número");
    l.reserve(1 + AbbreviationWords().size());
    for (const auto& [word, repl] : AbbreviationWords()) {

      l.emplace_back(
          py::CompileRegex(icu::UnicodeString(u"\\b") + word + icu::UnicodeString(u"\\."), py::kIgnoreCase),
          repl);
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

      l.emplace_back(py::CompileRegex(icu::UnicodeString(u"\\b") + word + icu::UnicodeString(u"\\b")), repl);
    }
    return l;
  }();
  return list;
}

const AbbreviationList& MultiAbbreviations() {
  static const AbbreviationList list = [] {
    AbbreviationList l;
    l.emplace_back(py::CompileRegex(u"\\bp\\.ex\\."), u"por exemplo");
    l.emplace_back(py::CompileRegex(u"\\bi\\.e\\."), u"isto é");
    l.emplace_back(py::CompileRegex(u"\\be\\.g\\."), u"por exemplo");
    return l;
  }();
  return list;
}

}
