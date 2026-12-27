#pragma once

#include <utility>
#include <vector>

#include "normaliser/IcuRegex.h"

namespace normaliser::chinese {

using AbbreviationList = std::vector<std::pair<IcuRegex, icu::UnicodeString>>;

const AbbreviationList& Abbreviations();

}
