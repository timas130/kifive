// KiFiveConnection.h - the Live Link ConnectionString of a KiFive source (pure C++17).
//
// The ConnectionString is what Live Link stores in presets (ULiveLinkSourceSettings::ConnectionString)
// and hands back to UKiFiveLiveLinkSourceFactory::CreateSource to recreate the source, so it must
// contain everything the source needs.
//
// Canonical form (what the plugin writes):
//     Port=39600;BindAddress=0.0.0.0
//
// Accepted input (what CreateSource parses):
//  * empty string                      -> defaults (port 39600, bind 0.0.0.0)
//  * key=value items separated by ';' or ',', optionally wrapped in one pair of parentheses,
//    whitespace ignored, values optionally double-quoted. Keys are case-insensitive:
//      Port                              UDP port, 1..65535
//      BindAddress | Bind | Address | IP local IPv4 address to bind (0.0.0.0 = all interfaces)
//    Unknown keys are ignored (forward compatibility). This also accepts Unreal's struct text
//    export form, e.g. (BindAddress="0.0.0.0",Port=39600).
//  * shorthands: "39600", "192.168.1.20", "192.168.1.20:39600".
#pragma once

#include <cstdint>
#include <string>

namespace kifive
{
namespace connection
{

constexpr std::uint16_t kDefaultPort = 39600;
constexpr const char* kDefaultBindAddress = "0.0.0.0";

struct ConnectionConfig
{
	std::uint16_t port = kDefaultPort;
	std::string bind_address = kDefaultBindAddress;
};

/** Strict dotted-quad IPv4 check ("a.b.c.d", each 0..255, 1-3 digits). */
bool IsValidIPv4(const std::string& Text);

/**
 * Parses a ConnectionString (see the file comment). On success fills Out (unspecified keys keep
 * their defaults) and returns true. On failure returns false, leaves Out at the defaults and, when
 * Error is non-null, describes the problem.
 */
bool ParseConnectionString(const std::string& Text, ConnectionConfig& Out, std::string* Error = nullptr);

/** Canonical ConnectionString, e.g. "Port=39600;BindAddress=0.0.0.0". */
std::string FormatConnectionString(const ConnectionConfig& Config);

}  // namespace connection
}  // namespace kifive
