#include "CrashTrace.hpp"

#include "../managers/Logger.hpp"

#include <atomic>
#include <cstring>
#include <iterator>
#include <string>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <dbghelp.h>
#endif

namespace crashtrace {
namespace {

// Appends to a fixed buffer, always ended by a 0; what does not fit is cut.
struct Out {
    char*       at;
    std::size_t size;
    std::size_t used = 0;

    void put(std::string_view s) noexcept {
        for (const char c : s) {
            if (used + 1 >= size) break;
            at[used++] = c;
        }
        if (size > 0) at[used < size ? used : size - 1] = '\0';
    }
    void hex(std::uint64_t v) noexcept {
        char digits[19] = "0x";
        char reversed[16];
        int  n = 0;
        do {
            reversed[n++] = "0123456789abcdef"[v & 0xF];
            v >>= 4;
        } while (v != 0 && n < 16);
        int k = 2;
        while (n > 0) digits[k++] = reversed[--n];
        put(std::string_view(digits, static_cast<std::size_t>(k)));
    }
    void hexUpper8(std::uint32_t v) noexcept {   // 0xC0000005, as Windows writes codes
        char digits[11] = "0x";
        for (int i = 0; i < 8; ++i) digits[2 + i] = "0123456789ABCDEF"[(v >> (28 - 4 * i)) & 0xF];
        put(std::string_view(digits, 10));
    }
    void decimal(unsigned long v) noexcept {
        char reversed[24];
        int  n = 0;
        do {
            reversed[n++] = static_cast<char>('0' + v % 10);
            v /= 10;
        } while (v != 0 && n < 24);
        char digits[24];
        int  k = 0;
        while (n > 0) digits[k++] = reversed[--n];
        put(std::string_view(digits, static_cast<std::size_t>(k)));
    }
};

const char* nameOf(std::uint32_t code) noexcept {
    switch (code) {
        case 0xC0000005u: return "access violation";
        case 0xC00000FDu: return "stack overflow";
        case 0xC0000094u: return "integer division by zero";
        case 0xC000008Eu: return "float division by zero";
        case 0xC000001Du: return "illegal instruction";
        case 0xC0000096u: return "privileged instruction";
        case 0xC0000409u: return "stack buffer overrun";
        case 0xC0000374u: return "heap corruption";
        case 0x80000003u: return "breakpoint";
        case 0xC0000006u: return "in-page error";
        default:          return nullptr;
    }
}

} // namespace

std::size_t formatLine(const Seen& seen, char* out, std::size_t size) noexcept {
    Out o{out, size};
    if (size > 0) out[0] = '\0';
    o.put("exception ");
    o.hexUpper8(seen.code);
    if (const char* name = nameOf(seen.code)) {
        o.put(" (");
        o.put(name);
        if (seen.code == 0xC0000005u && seen.accessKind >= 0) {
            o.put(seen.accessKind == 1 ? ", writing " : seen.accessKind == 8 ? ", executing " : ", reading ");
            o.hex(seen.accessAddress);
        }
        o.put(")");
    }
    if (!seen.module.empty()) {
        o.put(" in ");
        o.put(seen.module);
        o.put("+");
        o.hex(seen.offset);
    }
    o.put(", thread ");
    o.decimal(seen.thread);
    if (!seen.dumpName.empty()) {
        o.put("; minidump ");
        o.put(seen.dumpName);
    }
    return o.used;
}

#if defined(_WIN32)

namespace {

using MiniDumpWriteDumpFn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, MINIDUMP_TYPE, PMINIDUMP_EXCEPTION_INFORMATION,
                                          PMINIDUMP_USER_STREAM_INFORMATION, PMINIDUMP_CALLBACK_INFORMATION);

// Set before a crash, read in it: no lock there.
MiniDumpWriteDumpFn  g_writeDump = nullptr;
HANDLE               g_go        = nullptr;   // the filter asks the writer for a dump
HANDLE               g_done      = nullptr;   // the writer has finished
EXCEPTION_POINTERS*  g_pointers  = nullptr;
DWORD                g_crashedThread = 0;
std::atomic<bool>    g_dumpWritten{false};
std::atomic<bool>    g_installed{false};
std::atomic<bool>    g_replacedSaid{false};
std::atomic<bool>    g_crashing{false};

// The minidump's path and name (setDumpPath); g_dumpReady says they are whole.
wchar_t              g_dumpPath[1024] = {};
char                 g_dumpName[256]  = {};
std::atomic<bool>    g_dumpReady{false};

DWORD WINAPI dumpWriter(LPVOID) {
    WaitForSingleObject(g_go, INFINITE);
    if (g_writeDump && g_dumpReady.load()) {
        const HANDLE file = CreateFileW(g_dumpPath, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL,
                                        nullptr);
        if (file != INVALID_HANDLE_VALUE) {
            MINIDUMP_EXCEPTION_INFORMATION info{};
            info.ThreadId          = g_crashedThread;
            info.ExceptionPointers = g_pointers;
            info.ClientPointers    = FALSE;
            // Threads, stacks, modules, handles; not the data segments (CUDA's
            // are huge): a few MB.
            const auto type = static_cast<MINIDUMP_TYPE>(MiniDumpNormal | MiniDumpWithThreadInfo
                                                         | MiniDumpWithUnloadedModules | MiniDumpWithHandleData);
            g_dumpWritten.store(g_writeDump(GetCurrentProcess(), GetCurrentProcessId(), file, type, &info, nullptr,
                                            nullptr) != FALSE);
            CloseHandle(file);
        }
    }
    SetEvent(g_done);
    return 0;
}

LONG WINAPI onUnhandled(EXCEPTION_POINTERS* pointers) {
    // A second crash, from another thread, while the first is written: it
    // waits for the end of the process.
    if (g_crashing.exchange(true)) {
        Sleep(INFINITE);
        return EXCEPTION_EXECUTE_HANDLER;
    }
    const EXCEPTION_RECORD* record = pointers ? pointers->ExceptionRecord : nullptr;
    Seen seen;
    seen.thread = GetCurrentThreadId();
    char moduleName[260] = {};
    if (record) {
        seen.code = static_cast<std::uint32_t>(record->ExceptionCode);
        if (record->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && record->NumberParameters >= 2) {
            seen.accessKind    = static_cast<int>(record->ExceptionInformation[0]);
            seen.accessAddress = static_cast<std::uint64_t>(record->ExceptionInformation[1]);
        }
        HMODULE module = nullptr;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               static_cast<LPCWSTR>(record->ExceptionAddress), &module)) {
            wchar_t path[MAX_PATH] = {};
            const DWORD n = GetModuleFileNameW(module, path, MAX_PATH);
            const wchar_t* name = path;
            for (DWORD i = 0; i < n; ++i)
                if (path[i] == L'\\' || path[i] == L'/') name = path + i + 1;
            const int written = WideCharToMultiByte(CP_UTF8, 0, name, -1, moduleName, sizeof(moduleName) - 1,
                                                    nullptr, nullptr);
            if (written > 0) seen.module = std::string_view(moduleName);
            seen.offset = reinterpret_cast<std::uintptr_t>(record->ExceptionAddress)
                        - reinterpret_cast<std::uintptr_t>(module);
        }
    }
    const bool dumping = g_writeDump && g_go && g_dumpReady.load();
    if (dumping) seen.dumpName = std::string_view(g_dumpName);
    char line[640];
    formatLine(seen, line, sizeof(line));
    Logger::crashLine(line);   // first: if the dump hangs, the line is there

    if (dumping) {
        g_pointers      = pointers;
        g_crashedThread = GetCurrentThreadId();
        SetEvent(g_go);
        if (WaitForSingleObject(g_done, 60000) != WAIT_OBJECT_0 || !g_dumpWritten.load())
            Logger::crashLine("the minidump could not be written");
    }
    // The process ends with the exception's code; no dialog, no report.
    return EXCEPTION_EXECUTE_HANDLER;
}

} // namespace

void install() {
    // Loaded now: loading a library inside the filter can deadlock.
    if (const HMODULE dbghelp = LoadLibraryW(L"dbghelp.dll")) {
        const FARPROC proc = GetProcAddress(dbghelp, "MiniDumpWriteDump");
        g_writeDump = reinterpret_cast<MiniDumpWriteDumpFn>(reinterpret_cast<void (*)()>(proc));
    }
    if (!g_writeDump) Logger::warn("Crash trace: dbghelp.dll could not be loaded; a crash writes no minidump");
    g_go   = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g_done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (g_go && g_done) {
        if (const HANDLE writer = CreateThread(nullptr, 256 * 1024, dumpWriter, nullptr, 0, nullptr))
            CloseHandle(writer);
        else
            g_go = nullptr;
    }
    SetUnhandledExceptionFilter(onUnhandled);
    g_installed.store(true);
}

void ensureInstalled() {
    if (!g_installed.load()) return;
    const LPTOP_LEVEL_EXCEPTION_FILTER before = SetUnhandledExceptionFilter(onUnhandled);
    if (before != onUnhandled && !g_replacedSaid.exchange(true))
        Logger::warn("Crash trace: the crash filter had been replaced (by a library loaded since); put back");
}

void setDumpPath(const std::filesystem::path& path) {
    g_dumpReady.store(false);
    const std::wstring wide = path.wstring();
    const std::string  name = path.filename().string();
    if (wide.size() >= std::size(g_dumpPath) || name.size() >= std::size(g_dumpName)) return;
    std::memcpy(g_dumpPath, wide.c_str(), (wide.size() + 1) * sizeof(wchar_t));
    std::memcpy(g_dumpName, name.c_str(), name.size() + 1);
    g_dumpReady.store(true);
}

#else

void install() {}
void ensureInstalled() {}
void setDumpPath(const std::filesystem::path&) {}

#endif

} // namespace crashtrace
