#include "FileDialogs.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <atomic>
#else
#include "../import/Subprocess.hpp"
#include "../managers/Logger.hpp"
#include <filesystem>
#include <system_error>
#include <vector>
#endif

namespace platform {

#ifdef _WIN32

namespace {

// Written once at start, before any chooser; read by the choosers' threads.
std::atomic<HWND> g_owner{nullptr};

// The owner when it is still a window (the app may be closing).
HWND dialogOwner() {
    const HWND owner = g_owner.load();
    return owner && IsWindow(owner) ? owner : nullptr;
}

std::wstring wide(const std::string& utf8) {
    if (utf8.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), n);
    return out;
}

std::string utf8(const wchar_t* text) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), n, nullptr, nullptr);
    return out;
}

int CALLBACK selectStartFolder(HWND hwnd, UINT msg, LPARAM, LPARAM data) {
    if (msg == BFFM_INITIALIZED && data)
        SendMessageW(hwnd, BFFM_SETSELECTIONW, TRUE, data);
    return 0;
}

} // namespace

void setDialogOwner(void* nativeWindowHandle) { g_owner.store(static_cast<HWND>(nativeWindowHandle)); }

namespace {

// The old tree of folders: shown only when the Explorer's dialog cannot be made.
std::string pickFolderInTree(const std::wstring& start) {
    BROWSEINFOW bi  = {};
    bi.hwndOwner    = dialogOwner();
    bi.ulFlags      = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
    bi.lpszTitle    = L"Select folder";
    bi.lpfn         = selectStartFolder;
    bi.lParam       = start.empty() ? 0 : reinterpret_cast<LPARAM>(start.c_str());
    std::string result;
    PIDLIST_ABSOLUTE pidl = SHBrowseForFolderW(&bi);
    if (pidl) {
        wchar_t path[MAX_PATH] = {};
        if (SHGetPathFromIDListW(pidl, path)) result = utf8(path);
        CoTaskMemFree(pidl);
    }
    return result;
}

// The Explorer's own dialog, choosing a folder: the same window as the file
// chooser (address bar, favourites, search, "New folder"). False when the
// dialog could not be made; `result` stays empty when it was closed.
bool pickFolderInExplorer(const std::wstring& start, std::string& result) {
    IFileOpenDialog* dialog = nullptr;
    if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))
        || !dialog)
        return false;
    DWORD options = 0;
    if (FAILED(dialog->GetOptions(&options))
        || FAILED(dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST
                                     // As OFN_NOCHANGEDIR in pickFile: the app's paths
                                     // are counted from its working directory.
                                     | FOS_NOCHANGEDIR))) {
        dialog->Release();
        return false;
    }
    dialog->SetTitle(L"Select folder");
    if (!start.empty()) {
        // A start folder that is not there is left out: the dialog opens where
        // it was last.
        IShellItem* folder = nullptr;
        if (SUCCEEDED(SHCreateItemFromParsingName(start.c_str(), nullptr, IID_PPV_ARGS(&folder))) && folder) {
            dialog->SetFolder(folder);
            folder->Release();
        }
    }
    if (SUCCEEDED(dialog->Show(dialogOwner()))) {   // closed: an error code, nothing chosen
        IShellItem* chosen = nullptr;
        if (SUCCEEDED(dialog->GetResult(&chosen)) && chosen) {
            PWSTR path = nullptr;
            if (SUCCEEDED(chosen->GetDisplayName(SIGDN_FILESYSPATH, &path)) && path) {
                result = utf8(path);
                CoTaskMemFree(path);
            }
            chosen->Release();
        }
    }
    dialog->Release();
    return true;
}

} // namespace

std::string pickFolder(const std::string& startPath) {
    CoInitialize(nullptr);
    // The dialog wants an absolute path with backslashes.
    std::wstring start = wide(startPath);
    if (!start.empty()) {
        wchar_t full[4096] = {};
        const DWORD n = GetFullPathNameW(start.c_str(), 4096, full, nullptr);
        if (n > 0 && n < 4096) start = full;
    }
    std::string result;
    if (!pickFolderInExplorer(start, result)) result = pickFolderInTree(start);
    CoUninitialize();
    return result;
}

std::string pickFile(const std::string& title, const FileFilter& filter, const std::string& startDir) {
    // The filter as the dialog reads it: pairs of label and patterns, each
    // ended by a zero, the list ended by one more.
    std::wstring filters;
    if (!filter.patterns.empty()) {
        std::string patterns;
        for (const std::string& p : filter.patterns) patterns += (patterns.empty() ? "" : ";") + p;
        filters += wide(filter.label);
        filters.push_back(L'\0');
        filters += wide(patterns);
        filters.push_back(L'\0');
    }
    filters += L"All files";
    filters.push_back(L'\0');
    filters += L"*.*";
    filters.push_back(L'\0');
    filters.push_back(L'\0');

    const std::wstring wideTitle = wide(title);
    const std::wstring wideStart = wide(startDir);
    wchar_t buf[4096] = {};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner   = dialogOwner();
    ofn.lpstrFilter = filters.c_str();
    ofn.lpstrFile   = buf;
    ofn.nMaxFile    = 4096;
    ofn.lpstrTitle  = wideTitle.c_str();
    if (!wideStart.empty()) ofn.lpstrInitialDir = wideStart.c_str();
    // OFN_NOCHANGEDIR: the dialog must not change the process working directory;
    // config.json / presets.json / outputDir are resolved relative to it.
    ofn.Flags       = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    return GetOpenFileNameW(&ofn) ? utf8(buf) : std::string{};
}

std::vector<std::string> pickFiles(const std::string& title, const FileFilter& filter,
                                   const std::string& startDir) {
    std::vector<std::string> result;
    CoInitialize(nullptr);
    IFileOpenDialog* dialog = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))
        && dialog) {
        DWORD options = 0;
        dialog->GetOptions(&options);
        dialog->SetOptions(options | FOS_ALLOWMULTISELECT | FOS_FILEMUSTEXIST | FOS_PATHMUSTEXIST
                           | FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR);   // as OFN_NOCHANGEDIR in pickFile
        const std::wstring wideTitle = wide(title);
        dialog->SetTitle(wideTitle.c_str());

        // The filter asked for, then every file.
        std::string patterns;
        for (const std::string& p : filter.patterns) patterns += (patterns.empty() ? "" : ";") + p;
        const std::wstring label = wide(filter.label), spec = wide(patterns);
        COMDLG_FILTERSPEC types[2];
        UINT count = 0;
        if (!filter.patterns.empty()) types[count++] = {label.c_str(), spec.c_str()};
        types[count++] = {L"All files", L"*.*"};
        dialog->SetFileTypes(count, types);

        std::wstring start = wide(startDir);
        if (!start.empty()) {
            wchar_t full[4096] = {};
            const DWORD n = GetFullPathNameW(start.c_str(), 4096, full, nullptr);
            if (n > 0 && n < 4096) start = full;
            IShellItem* folder = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(start.c_str(), nullptr, IID_PPV_ARGS(&folder))) && folder) {
                dialog->SetFolder(folder);
                folder->Release();
            }
        }
        if (SUCCEEDED(dialog->Show(dialogOwner()))) {   // closed: an error code, nothing chosen
            IShellItemArray* chosen = nullptr;
            if (SUCCEEDED(dialog->GetResults(&chosen)) && chosen) {
                DWORD items = 0;
                chosen->GetCount(&items);
                for (DWORD i = 0; i < items; ++i) {
                    IShellItem* item = nullptr;
                    if (FAILED(chosen->GetItemAt(i, &item)) || !item) continue;
                    PWSTR path = nullptr;
                    if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)) && path) {
                        result.push_back(utf8(path));
                        CoTaskMemFree(path);
                    }
                    item->Release();
                }
                chosen->Release();
            }
        }
        dialog->Release();
    }
    CoUninitialize();
    return result;
}

#else

namespace {

// zenity ends with 0 on a choice and 1 when it is closed; anything else is a
// chooser that could not be shown (not installed: 127 from the failed exec).
bool pathExists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

// Everything zenity wrote, a line each; empty when it could not be started.
std::vector<std::string> zenityLines(const std::vector<std::string>& args) {
    Subprocess zenity;
    if (!zenity.start(args)) {
        Logger::warn("File chooser: zenity could not be started");
        return {};
    }
    std::vector<std::string> lines;
    std::string line;
    while (zenity.readLine(line)) lines.push_back(line);
    const int code = zenity.wait();
    if (code != 0 && code != 1)
        Logger::warn("File chooser: zenity ended with code " + std::to_string(code)
                     + (code == 127 ? " (is it installed?)" : ""));
    return lines;
}

std::string runZenity(const std::vector<std::string>& args) { return chosenPath(zenityLines(args), pathExists); }

} // namespace

void setDialogOwner(void*) {}   // zenity is its own process

std::string pickFolder(const std::string& startPath) {
    return runZenity(zenityArgs("Select folder", /*directory=*/true, {}, startPath));
}

std::string pickFile(const std::string& title, const FileFilter& filter, const std::string& startDir) {
    return runZenity(zenityArgs(title, /*directory=*/false, filter, startDir));
}

std::vector<std::string> pickFiles(const std::string& title, const FileFilter& filter,
                                   const std::string& startDir) {
    return chosenPaths(zenityLines(zenityArgs(title, /*directory=*/false, filter, startDir, /*multiple=*/true)),
                       pathExists);
}

#endif

} // namespace platform
