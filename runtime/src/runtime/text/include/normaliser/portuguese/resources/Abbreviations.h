#pragma once

#include <utility>
#include <vector>

#include "normaliser/IcuRegex.h"

namespace normaliser::portuguese {

using AbbreviationList = std::vector<std::pair<IcuRegex, icu::UnicodeString>>;

const AbbreviationList& Abbreviations();

const AbbreviationList& Shortenings();

const AbbreviationList& MultiAbbreviations();

}
