#include "normaliser/spanish/resources/Abbreviations.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::spanish {

namespace {

using WordPair = std::pair<icu::UnicodeString, icu::UnicodeString>;

const std::vector<WordPair>& AbbreviationWords() {
  static const std::vector<WordPair> words = {

      {u"dr", u"Doctor"}, {u"dra", u"Doctora"}, {u"prof", u"Profesor"}, {u"profa", u"Profesora"},
      {u"sr", u"Señor"}, {u"sra", u"Señora"}, {u"srta", u"Señorita"}, {u"d", u"don"}, {u"dña", u"doña"},
      {u"lic", u"Licenciado"}, {u"licda", u"Licenciada"}, {u"ing", u"Ingeniero"}, {u"inga", u"Ingeniera"},
      {u"arq", u"Arquitecto"}, {u"pres", u"Presidente"},

      {u"núm", u"número"}, {u"num", u"número"}, {u"aprox", u"aproximadamente"}, {u"tel", u"teléfono"},
      {u"fax", u"fax"}, {u"etc", u"etcétera"}, {u"vs", u"versus"}, {u"pág", u"página"}, {u"págs", u"páginas"},
      {u"cap", u"capítulo"}, {u"vol", u"volumen"}, {u"art", u"artículo"}, {u"fig", u"figura"},
      {u"ed", u"edición"}, {u"trad", u"traducción"}, {u"dpto", u"departamento"},

      {u"av", u"avenida"}, {u"avda", u"avenida"}, {u"c", u"calle"}, {u"pza", u"plaza"}, {u"pl", u"plaza"},
      {u"sto", u"Santo"}, {u"sta", u"Santa"},

      {u"ene", u"enero"}, {u"feb", u"febrero"}, {u"mar", u"marzo"}, {u"abr", u"abril"}, {u"may", u"mayo"},
      {u"jun", u"junio"}, {u"jul", u"julio"}, {u"ago", u"agosto"}, {u"sep", u"septiembre"},
      {u"sept", u"septiembre"}, {u"oct", u"octubre"}, {u"nov", u"noviembre"}, {u"dic", u"diciembre"},
  };
  return words;
}

const std::vector<WordPair>& ShorteningWords() {
  static const std::vector<WordPair> words = {
      {u"lu", u"lunes"}, {u"ma", u"martes"}, {u"ju", u"jueves"}, {u"sá", u"sábado"},
      {u"Ene", u"enero"}, {u"Feb", u"febrero"}, {u"Abr", u"abril"}, {u"May", u"mayo"},
      {u"Jun", u"junio"}, {u"Jul", u"julio"}, {u"Ago", u"agosto"}, {u"Sep", u"septiembre"},
      {u"Oct", u"octubre"}, {u"Nov", u"noviembre"}, {u"Dic", u"diciembre"},
      {u"ene", u"enero"}, {u"feb", u"febrero"}, {u"abr", u"abril"}, {u"may", u"mayo"},
      {u"jun", u"junio"}, {u"jul", u"julio"}, {u"ago", u"agosto"}, {u"sep", u"septiembre"},
      {u"oct", u"octubre"}, {u"nov", u"noviembre"}, {u"dic", u"diciembre"},
  };
  return words;
}

}

const AbbreviationList& Abbreviations() {
  static const AbbreviationList list = [] {
    AbbreviationList l;
    l.reserve(AbbreviationWords().size());
    for (const auto& [word, repl] : AbbreviationWords()) {

      if (word.length() == 1) {

        const icu::UnicodeString both = icu::UnicodeString(u"[") + word + py::Upper(word) + u"]";
        l.emplace_back(py::CompileRegex(icu::UnicodeString(u"(?<![°º.\\w])(?<![°º]\\s)(?<!\\b\\w\\.\\s)(?<!\\b\\w\\.)\\b") +
                                        both + icu::UnicodeString(u"\\.(?!\\s?\\w\\.)(?=\\s+\\p{Lu}\\p{Ll})")),
                       repl);
        continue;
      }

      l.emplace_back(
          py::CompileRegex(icu::UnicodeString(u"(?<![°º])\\b") + word + icu::UnicodeString(u"\\."), py::kIgnoreCase),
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

    l.emplace_back(py::CompileRegex(u"\\ba\\.\\s?C\\.?(?!\\w)"), u"antes de Cristo");
    l.emplace_back(py::CompileRegex(u"\\bd\\.\\s?C\\.?(?!\\w)"), u"después de Cristo");
    l.emplace_back(py::CompileRegex(u"\\b[nN]\\.\\s?[º°o](?=\\s*[\\p{Lu}\\d])"), u"número");
    l.emplace_back(py::CompileRegex(u"\\bRR\\.\\s?HH\\.?(?!\\w)"), u"recursos humanos");

    l.emplace_back(py::CompileRegex(u"\\bEE\\.\\s?UU\\.?(?!\\w)"), u"Estados Unidos");
    l.emplace_back(py::CompileRegex(u"\\bFF\\.\\s?AA\\.?(?!\\w)"), u"Fuerzas Armadas");
    l.emplace_back(py::CompileRegex(u"\\bp\\.ej\\."), u"por ejemplo");
    l.emplace_back(py::CompileRegex(u"\\bp\\.e\\."), u"por ejemplo");
    l.emplace_back(py::CompileRegex(u"\\bi\\.e\\."), u"es decir");
    l.emplace_back(py::CompileRegex(u"\\be\\.g\\."), u"por ejemplo");
    return l;
  }();
  return list;
}

}
