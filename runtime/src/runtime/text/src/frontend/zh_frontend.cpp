#include "normaliser/frontend/ZhFrontend.h"

#include "frontend/zh_g2p.h"

namespace normaliser::frontend {

ZhFrontend::ZhFrontend() { zh::EnsureLoaded(); }

std::string ZhFrontend::operator()(const std::string& text) const { return zh::G2p(text); }

}
