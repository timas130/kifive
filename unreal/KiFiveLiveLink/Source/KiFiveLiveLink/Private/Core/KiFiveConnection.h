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
//
// It also holds the endpoint comparison and the reuse rule of the "Add KiFive Live Link Source"
// Blueprint node (FindReusableSource), so they can be tested without Unreal.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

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

/**
 * Canonical text of a valid IPv4 address: decimal octets without leading zeros, which is how
 * Unreal's FIPv4Address::Parse reads them ("010.0.0.001" -> "10.0.0.1"). Empty when Text is not a
 * valid address (IsValidIPv4).
 */
std::string CanonicalIPv4(const std::string& Text);

/**
 * True when both configs name the same UDP endpoint: the same port and the same bind address
 * (compared in canonical form). A config with an invalid bind address matches nothing.
 */
bool SameEndpoint(const ConnectionConfig& A, const ConnectionConfig& B);

/** A KiFive source that already exists, as the "Add KiFive Live Link Source" node sees it. */
struct ExistingSource
{
	/** Where the source listens, or where it is moving to after an endpoint change in its settings. */
	ConnectionConfig endpoint;
	/** In the Live Link client (added, not removed or pending kill) and not shutting down. */
	bool active = false;
};

/**
 * Reuse rule of the "Add KiFive Live Link Source" Blueprint node: the index of the first active
 * source on Wanted's endpoint, or -1 when a new source has to be added. Live Link keeps sources
 * until they are removed (across PIE sessions and level loads, and sources from the "+ Source" menu
 * or a preset count too), and a second source on the same endpoint could never bind the port, so
 * the node hands out the existing source instead of adding a duplicate.
 */
int FindReusableSource(const std::vector<ExistingSource>& Sources, const ConnectionConfig& Wanted);

}  // namespace connection
}  // namespace kifive
