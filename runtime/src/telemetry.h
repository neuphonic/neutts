// telemetry.h - the usage counts behind neutts_telemetry_report() (README.md, "Telemetry").
//
// Counts, and the app's identifier, the platform, the processor type and the library version: never the text, the
// audio, a voice's recording or transcript, a file path or anything that names a person. Nothing here writes a file or
// sends anything: the platform layers (telemetry_apple.m, the AAR's Java) and the Python package take the report, keep
// it and send it.
#ifndef NEUTTS_TELEMETRY_H
#define NEUTTS_TELEMETRY_H

#include "neutts.h"

#include <string>

// Set by CMakeLists.txt: NEUTTS_TELEMETRY_DEFAULT (1, 0 or -1) and NEUTTS_TELEMETRY_FIELDS (1, 2 or 3).
#if !defined(NEUTTS_TELEMETRY_DEFAULT) || !defined(NEUTTS_TELEMETRY_FIELDS)
#    error "build with CMakeLists.txt, which sets NEUTTS_TELEMETRY_DEFAULT and NEUTTS_TELEMETRY_FIELDS"
#endif

struct mtts_result;

namespace telemetry {

// False in builds without reporting (NEUTTS_TELEMETRY_DEFAULT -1) and when the environment turns it off:
// NEUTTS_TELEMETRY=0, DO_NOT_TRACK=1, a CI service, an Xcode test run.
bool allowed();

// The caller sends the reports (neutts_telemetry_caller_sends): the platform layer doesn't start.
void caller_sends();

void model_opened(const char * backbone_path, const char * decoder_path, int n_threads, double open_ms);
void synthesized(bool stream, const std::string & language, const char * text, const std::string & voice_path,
                 const mtts_result * result);
void unsupported_language(const std::string & language);
void word_timings_read();
void voice_created();  // a voice cloned from a recording (neutts_voice_create)
void error(const char * function, neutts_status status);

// While one exists, this process is generating speech: the platform layers wait (neutts_telemetry_busy).
struct Speaking {
    Speaking();
    ~Speaking();
    Speaking(const Speaking &)             = delete;
    Speaking & operator=(const Speaking &) = delete;
};
bool speaking();

// The counts since the last call as one JSON object (ASCII only), then cleared; "" when nothing was counted.
std::string take_report();

}  // namespace telemetry

#endif
