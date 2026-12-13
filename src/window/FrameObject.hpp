#pragma once
// The objects of the whole frame (the assistant's hand, the notices), which
// any page names without being handed them: QML singletons. Each is made by
// the window before the pages and lent to the QML engine under a name
// (lendToPages); the singleton's factory finds it there (frameObject). So
// the pages' types are known to Qt's QML tools, which a singleton registered
// at run time is not, and no object is reached through a static.
#include <QJSEngine>
#include <QQmlEngine>
#include <QVariant>

namespace window {

template <class T>
void lendToPages(QQmlEngine& engine, const char* name, T* object) {
    engine.setProperty(name, QVariant::fromValue(object));
}

// For a singleton's create(): the object lent under that name, which stays
// the window's (the engine does not delete it). Null when none was lent, and
// Qt then says the singleton could not be made.
template <class T>
T* frameObject(QQmlEngine* engine, const char* name) {
    T* object = engine->property(name).template value<T*>();
    if (object) QJSEngine::setObjectOwnership(object, QJSEngine::CppOwnership);
    return object;
}

}  // namespace window
