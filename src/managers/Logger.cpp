#include "Logger.hpp"

#include <iostream>
#include <fstream>
#include <chrono>
#include <ctime>
#include <mutex>

static std::ofstream s_logFile;
// The logger is called from the UI thread, the generation thread and the
// LLM / import / thumbnail workers; serialise the timestamp + stream writes.
static std::mutex    s_logMutex;

static std::string currentTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    char buf[20]; // "YYYY-MM-DD HH:MM:SS\0"
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    return buf;
}

static void writeLine(const std::string& line) {
    if (s_logFile.is_open()) {
        s_logFile << line << "\n";
        s_logFile.flush();
    }
}

void Logger::init(const std::string& path) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    s_logFile.open(path, std::ios::out | std::ios::trunc);
    writeLine("=== Image generation log — " + currentTimestamp() + " ===");
}

void Logger::info(const std::string& msg) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    const std::string line = "[" + currentTimestamp() + "][INFO] " + msg;
    std::cout << line << std::endl;
    writeLine(line);
}

void Logger::error(const std::string& msg) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    const std::string line = "[" + currentTimestamp() + "][ERROR] " + msg;
    std::cerr << line << std::endl;
    writeLine(line);
}
