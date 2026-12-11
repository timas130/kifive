// KiFiveSubjectRegistry.h - per-subject state machine of the KiFive Live Link source (pure C++17).
//
// Decides, for every decoded KFLL packet, what the Unreal source must do, so that the threading glue
// (FKiFiveLiveLinkSource) stays trivial and the policy is unit-tested outside the engine:
//
//  * STATIC: push static data to Live Link only for a new subject or when the subject's static_id
//    changed (Live Link clears the subject's frame buffer on every static push, so identical STATIC
//    packets - the hub repeats them every second - must NOT be re-pushed).
//  * FRAME: push only if the subject is known and the frame's static_id equals the current one, the
//    bone/curve counts match the STATIC (Live Link rejects the whole frame otherwise), and the
//    frame is not a duplicate / late reordered packet (frame_seq, wrap-aware).
//  * Subjects that sent nothing (neither STATIC nor FRAME) for longer than the timeout (5 s by
//    default, SPEC 13) are returned by ExpireSilent() so the source can remove them from Live Link.
//  * Frame-rate measurement per subject for the status line ("Receiving 60 Hz").
//
// Subject keys are compared ASCII-case-insensitively, like Unreal FNames.
// Not thread-safe: owned by the receiver thread.
#pragma once

#include "KiFiveWire.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace kifive
{
namespace live
{

constexpr double kDefaultSubjectTimeoutSeconds = 5.0;
/** A frame_seq this many frames (or fewer) behind the newest accepted one is treated as stale. */
constexpr std::uint32_t kDefaultReorderWindow = 120;

/** Windowed rate meter: rate = events / elapsed over windows of at least WindowSeconds. */
class RateMeter
{
public:
	explicit RateMeter(double InWindowSeconds = 1.0) : WindowSeconds(InWindowSeconds) {}

	void AddEvent(double NowSeconds);
	/** Last measured rate (Hz); 0 when no event arrived during the last 2 windows. */
	double RateHz(double NowSeconds) const;
	void Reset();

private:
	double WindowSeconds;
	double WindowStart = -1.0;
	double LastEvent = -1.0;
	std::uint64_t Count = 0;
	double Rate = 0.0;
};

struct SubjectState
{
	std::string name;  ///< as first received (used for the Live Link subject name)
	std::uint32_t static_id = 0;
	wire::SubjectRole role = wire::SubjectRole::Animation;
	std::size_t num_bones = 0;
	std::size_t num_curves = 0;
	double last_packet_s = 0.0;
	bool has_frame = false;
	std::uint32_t last_frame_seq = 0;
	std::uint64_t frames_pushed = 0;
	std::uint64_t frames_dropped = 0;
	RateMeter rate;
};

enum class StaticDecision : std::uint8_t
{
	PushNew,      ///< unknown subject: push static data (creates the Live Link subject)
	PushChanged,  ///< static_id changed: push the new static data
	Unchanged,    ///< same static_id: do nothing (only refreshes the timeout)
};

enum class FrameDecision : std::uint8_t
{
	Push,
	DropUnknownSubject,  ///< no STATIC seen yet for this subject (or it expired)
	DropStaticMismatch,  ///< frame static_id differs from the subject's current STATIC
	DropCountMismatch,   ///< num_bones / num_curves differ from the STATIC
	DropDuplicate,       ///< same frame_seq as the newest accepted frame
	DropStale,           ///< older than the newest accepted frame (UDP reordering)
};

const char* FrameDecisionName(FrameDecision Decision);

class SubjectRegistry
{
public:
	explicit SubjectRegistry(double InTimeoutSeconds = kDefaultSubjectTimeoutSeconds,
		std::uint32_t InReorderWindow = kDefaultReorderWindow);

	StaticDecision OnStatic(const wire::StaticPacket& Packet, double NowSeconds);
	FrameDecision OnFrame(const wire::FramePacket& Packet, double NowSeconds);

	/** Removes subjects silent for more than the timeout and returns their names. */
	std::vector<std::string> ExpireSilent(double NowSeconds);

	/** Forgets one subject (e.g. after a failed push); returns false if unknown. */
	bool Remove(const std::string& Name);
	void Clear();

	const SubjectState* Find(const std::string& Name) const;
	std::size_t NumSubjects() const { return Subjects.size(); }
	std::vector<std::string> SubjectNames() const;

	/** Highest per-subject frame rate (Hz) - what the status line shows. */
	double MaxFrameRateHz(double NowSeconds) const;

	void SetTimeoutSeconds(double Seconds) { TimeoutSeconds = Seconds; }
	double GetTimeoutSeconds() const { return TimeoutSeconds; }

	/** The case-folded key used for a subject name. */
	static std::string KeyOf(const std::string& Name) { return wire::AsciiLower(Name); }

private:
	double TimeoutSeconds;
	std::uint32_t ReorderWindow;
	std::unordered_map<std::string, SubjectState> Subjects;
};

/** Inputs of the human-readable source status (GetSourceStatus). */
struct StatusSnapshot
{
	bool socket_ok = false;           ///< the UDP socket is bound
	bool running = false;             ///< receiver thread running
	std::string endpoint;             ///< "0.0.0.0:39600"
	std::size_t num_subjects = 0;
	double frame_rate_hz = 0.0;       ///< MaxFrameRateHz
	double seconds_since_valid = -1;  ///< since the last valid KFLL packet (< 0: never)
	double seconds_since_any = -1;    ///< since the last datagram of any kind (< 0: never)
};

/**
 * Status line shown in the Live Link panel, e.g. "Receiving 60 Hz (2 subjects)",
 * "Waiting for data on 0.0.0.0:39600", "Receiving invalid data (not KFLL?)",
 * "Socket error: cannot bind 0.0.0.0:39600 (port in use?)", "Stopped".
 */
std::string FormatStatus(const StatusSnapshot& Snapshot);

}  // namespace live
}  // namespace kifive
