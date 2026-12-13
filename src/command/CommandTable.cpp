#include "CommandTable.hpp"

namespace command {

Plan planOf(const Spec& spec, Origin origin, std::string_view whyNot, bool screenShown, bool hasValue) {
    Plan plan;
    if (!whyNot.empty()) {
        plan.refused = std::string(whyNot);
        return plan;
    }
    if (spec.takes == Takes::Nothing && hasValue) {
        plan.refused = "It takes no value.";
        return plan;
    }
    if (spec.takes != Takes::Nothing && !hasValue) {
        plan.refused = "It needs a value.";
        return plan;
    }
    if (spec.kind == Kind::Asks && origin == Origin::Assistant) {
        plan.refused = "The assistant does not run it by itself.";
        return plan;
    }
    plan.showScreen = origin != Origin::User && spec.screen != Screen::Any && !screenShown;
    plan.type       = spec.takes == Takes::Typed;
    plan.light      = origin == Origin::Assistant && spec.control && !plan.type;
    return plan;
}

}  // namespace command
