#include "FileDrop.hpp"

#ifdef _WIN32

#include "../managers/Logger.hpp"

#include <utility>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <ole2.h>
#include <shellapi.h>

namespace platform {

namespace {

bool g_available = false;
bool g_wanted    = false;
bool g_held      = false;
std::vector<std::string> g_dropped;

std::string utf8Of(const std::wstring& text) {
    if (text.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0,
                                      nullptr, nullptr);
    std::string out(static_cast<std::size_t>(n > 0 ? n : 0), '\0');
    if (n > 0)
        WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), n, nullptr, nullptr);
    return out;
}

FORMATETC fileList() {
    FORMATETC format{};
    format.cfFormat = CF_HDROP;
    format.dwAspect = DVASPECT_CONTENT;
    format.lindex   = -1;
    format.tymed    = TYMED_HGLOBAL;
    return format;
}

// The window's drop target. One object for the life of the app: its counter
// is kept for COM's sake and never frees it.
class DropTarget final : public IDropTarget {
public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void** out) override {
        if (!out) return E_POINTER;
        if (IsEqualIID(id, IID_IUnknown) || IsEqualIID(id, IID_IDropTarget)) {
            *out = static_cast<IDropTarget*>(this);
            AddRef();
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++count_; }
    ULONG STDMETHODCALLTYPE Release() override { return count_ > 1 ? --count_ : 1; }

    HRESULT STDMETHODCALLTYPE DragEnter(IDataObject* data, DWORD, POINTL, DWORD* effect) override {
        FORMATETC format = fileList();
        files_ = data && data->QueryGetData(&format) == S_OK;
        g_held = files_ && g_wanted;
        if (effect) *effect = g_held ? DROPEFFECT_COPY : DROPEFFECT_NONE;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE DragOver(DWORD, POINTL, DWORD* effect) override {
        g_held = files_ && g_wanted;
        if (effect) *effect = g_held ? DROPEFFECT_COPY : DROPEFFECT_NONE;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE DragLeave() override {
        files_ = false;
        g_held = false;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Drop(IDataObject* data, DWORD, POINTL, DWORD* effect) override {
        const bool take = files_ && g_wanted && data;
        files_ = false;
        g_held = false;
        if (effect) *effect = take ? DROPEFFECT_COPY : DROPEFFECT_NONE;
        if (!take) return S_OK;

        FORMATETC format = fileList();
        STGMEDIUM medium{};
        if (FAILED(data->GetData(&format, &medium))) return S_OK;
        if (const HDROP drop = static_cast<HDROP>(GlobalLock(medium.hGlobal))) {
            const UINT count = DragQueryFileW(drop, 0xFFFFFFFF, nullptr, 0);
            for (UINT i = 0; i < count; ++i) {
                const UINT length = DragQueryFileW(drop, i, nullptr, 0);
                std::wstring path(length + 1, L'\0');
                const UINT written = DragQueryFileW(drop, i, path.data(), length + 1);
                path.resize(written);
                if (!path.empty()) g_dropped.push_back(utf8Of(path));
            }
            GlobalUnlock(medium.hGlobal);
            Logger::info("File drop: " + std::to_string(count) + " file(s) dropped on the window");
        }
        ReleaseStgMedium(&medium);
        return S_OK;
    }

private:
    ULONG count_ = 1;
    bool  files_ = false;   // what is held over the window is a list of files
};

} // namespace

bool fileDropAvailable() { return g_available; }

void enableFileDrop(void* nativeWindowHandle) {
    if (g_available || !nativeWindowHandle) return;
    // OLE on this thread (the UI thread: the target's calls come with the
    // window's messages). Kept for the life of the app.
    const HRESULT ole = OleInitialize(nullptr);
    if (FAILED(ole)) {
        Logger::warn("File drop: OLE could not be started on the window's thread (code "
                     + std::to_string(static_cast<long>(ole)) + "); files cannot be dropped on the window");
        return;
    }
    static DropTarget target;
    const HRESULT registered = RegisterDragDrop(static_cast<HWND>(nativeWindowHandle), &target);
    if (FAILED(registered)) {
        Logger::warn("File drop: the window refused the drop target (code "
                     + std::to_string(static_cast<long>(registered)) + "); files cannot be dropped on the window");
        return;
    }
    g_available = true;
    Logger::info("File drop: files can be dropped on the window");
}

void setFileDropWanted(bool wanted) {
    g_wanted = wanted;
    if (!wanted) g_held = false;
}

bool filesHeldOver() { return g_held; }

std::vector<std::string> takeDroppedFiles() { return std::exchange(g_dropped, {}); }

} // namespace platform

#else

namespace platform {

bool fileDropAvailable() { return false; }
void enableFileDrop(void*) {}
void setFileDropWanted(bool) {}
bool filesHeldOver() { return false; }
std::vector<std::string> takeDroppedFiles() { return {}; }

} // namespace platform

#endif
