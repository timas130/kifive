// KiFiveSubjectRegistry.cpp - see KiFiveSubjectRegistry.h.
#include "KiFiveSubjectRegistry.h"

#include <cstdio>

namespace kifive
{
namespace live
{

// ------------------------------------------------------------------------------------------------
// RateMeter
// ------------------------------------------------------------------------------------------------
void RateMeter::AddEvent(double NowSeconds)
{
	if (WindowStart < 0.0)
	{
		WindowStart = NowSeconds;
		Count = 0;
	}
	else
	{
		++Count;  // number of intervals since WindowStart
		const double Elapsed = NowSeconds - WindowStart;
		if (Elapsed >= WindowSeconds)
		{
			Rate = static_cast<double>(Count) / Elapsed;
			WindowStart = NowSeconds;
			Count = 0;
		}
	}
	LastEvent = NowSeconds;
}

double RateMeter::RateHz(double NowSeconds) const
{
	if (LastEvent < 0.0 || NowSeconds - LastEvent > 2.0 * WindowSeconds)
	{
		return 0.0;
	}
	if (Rate <= 0.0 && Count >= 2u && LastEvent > WindowStart)
	{
		// Provisional estimate before the first full window completed.
		return static_cast<double>(Count) / (LastEvent - WindowStart);
	}
	return Rate;
}

void RateMeter::Reset()
{
	WindowStart = -1.0;
	LastEvent = -1.0;
	Count = 0;
	Rate = 0.0;
}

// ------------------------------------------------------------------------------------------------
// SubjectRegistry
// ------------------------------------------------------------------------------------------------
const char* FrameDecisionName(FrameDecision Decision)
{
	switch (Decision)
	{
	case FrameDecision::Push: return "push";
	case FrameDecision::DropUnknownSubject: return "unknown subject";
	case FrameDecision::DropStaticMismatch: return "static_id mismatch";
	case FrameDecision::DropCountMismatch: return "bone/curve count mismatch";
	case FrameDecision::DropDuplicate: return "duplicate";
	case FrameDecision::DropStale: return "stale (reordered)";
	}
	return "unknown";
}

SubjectRegistry::SubjectRegistry(double InTimeoutSeconds, std::uint32_t InReorderWindow)
	: TimeoutSeconds(InTimeoutSeconds), ReorderWindow(InReorderWindow)
{
}

StaticDecision SubjectRegistry::OnStatic(const wire::StaticPacket& Packet, double NowSeconds)
{
	const std::string Key = KeyOf(Packet.subject);
	auto It = Subjects.find(Key);
	if (It == Subjects.end())
	{
		SubjectState State;
		State.name = Packet.subject;
		State.static_id = Packet.static_id;
		State.role = Packet.role;
		State.num_bones = Packet.bones.size();
		State.num_curves = Packet.curves.size();
		State.last_packet_s = NowSeconds;
		Subjects.emplace(Key, State);
		return StaticDecision::PushNew;
	}
	SubjectState& State = It->second;
	State.last_packet_s = NowSeconds;
	if (State.static_id == Packet.static_id && State.role == Packet.role && State.num_bones == Packet.bones.size() &&
		State.num_curves == Packet.curves.size())
	{
		return StaticDecision::Unchanged;
	}
	State.static_id = Packet.static_id;
	State.role = Packet.role;
	State.num_bones = Packet.bones.size();
	State.num_curves = Packet.curves.size();
	State.has_frame = false;  // new layout: accept the next frame whatever its sequence number
	return StaticDecision::PushChanged;
}

FrameDecision SubjectRegistry::OnFrame(const wire::FramePacket& Packet, double NowSeconds)
{
	auto It = Subjects.find(KeyOf(Packet.subject));
	if (It == Subjects.end())
	{
		return FrameDecision::DropUnknownSubject;
	}
	SubjectState& State = It->second;
	State.last_packet_s = NowSeconds;
	FrameDecision Decision = FrameDecision::Push;
	if (Packet.static_id != State.static_id)
	{
		Decision = FrameDecision::DropStaticMismatch;
	}
	else if (Packet.transforms.size() != State.num_bones || Packet.curves.size() != State.num_curves)
	{
		Decision = FrameDecision::DropCountMismatch;
	}
	else if (State.has_frame)
	{
		// Wrap-aware comparison of u32 sequence numbers.
		const std::uint32_t Ahead = Packet.frame_seq - State.last_frame_seq;
		if (Ahead == 0u)
		{
			Decision = FrameDecision::DropDuplicate;
		}
		else if (Ahead > 0x80000000u)
		{
			const std::uint32_t Behind = 0u - Ahead;
			// Slightly older: a reordered datagram, drop it. Far older: the hub restarted its
			// counter, accept and resynchronise.
			if (Behind <= ReorderWindow)
			{
				Decision = FrameDecision::DropStale;
			}
		}
	}
	if (Decision != FrameDecision::Push)
	{
		++State.frames_dropped;
		return Decision;
	}
	State.has_frame = true;
	State.last_frame_seq = Packet.frame_seq;
	++State.frames_pushed;
	State.rate.AddEvent(NowSeconds);
	return FrameDecision::Push;
}

std::vector<std::string> SubjectRegistry::ExpireSilent(double NowSeconds)
{
	std::vector<std::string> Expired;
	for (auto It = Subjects.begin(); It != Subjects.end();)
	{
		if (NowSeconds - It->second.last_packet_s > TimeoutSeconds)
		{
			Expired.push_back(It->second.name);
			It = Subjects.erase(It);
		}
		else
		{
			++It;
		}
	}
	return Expired;
}

bool SubjectRegistry::Remove(const std::string& Name) { return Subjects.erase(KeyOf(Name)) > 0u; }

void SubjectRegistry::Clear() { Subjects.clear(); }

const SubjectState* SubjectRegistry::Find(const std::string& Name) const
{
	auto It = Subjects.find(KeyOf(Name));
	return It == Subjects.end() ? nullptr : &It->second;
}

std::vector<std::string> SubjectRegistry::SubjectNames() const
{
	std::vector<std::string> Names;
	Names.reserve(Subjects.size());
	for (const auto& Entry : Subjects)
	{
		Names.push_back(Entry.second.name);
	}
	return Names;
}

double SubjectRegistry::MaxFrameRateHz(double NowSeconds) const
{
	double Best = 0.0;
	for (const auto& Entry : Subjects)
	{
		const double Rate = Entry.second.rate.RateHz(NowSeconds);
		if (Rate > Best)
		{
			Best = Rate;
		}
	}
	return Best;
}

// ------------------------------------------------------------------------------------------------
// Status line
// ------------------------------------------------------------------------------------------------
std::string FormatStatus(const StatusSnapshot& S)
{
	char Buffer[256];
	if (!S.socket_ok)
	{
		std::snprintf(Buffer, sizeof(Buffer), "Socket error: cannot bind %s (port in use?)", S.endpoint.c_str());
		return Buffer;
	}
	if (!S.running)
	{
		return "Stopped";
	}
	const bool bFreshValid = S.seconds_since_valid >= 0.0 && S.seconds_since_valid < 1.0;
	const bool bFreshAny = S.seconds_since_any >= 0.0 && S.seconds_since_any < 1.0;
	const char* Plural = S.num_subjects == 1u ? "" : "s";
	if (bFreshValid && S.frame_rate_hz > 0.0)
	{
		if (S.frame_rate_hz >= 10.0)
		{
			std::snprintf(Buffer, sizeof(Buffer), "Receiving %.0f Hz (%zu subject%s)", S.frame_rate_hz, S.num_subjects, Plural);
		}
		else
		{
			std::snprintf(Buffer, sizeof(Buffer), "Receiving %.1f Hz (%zu subject%s)", S.frame_rate_hz, S.num_subjects, Plural);
		}
		return Buffer;
	}
	if (bFreshValid)
	{
		std::snprintf(Buffer, sizeof(Buffer), "Connected, waiting for frames (%zu subject%s)", S.num_subjects, Plural);
		return Buffer;
	}
	if (bFreshAny)
	{
		return "Receiving invalid data (not KFLL?)";
	}
	std::snprintf(Buffer, sizeof(Buffer), "Waiting for data on %s", S.endpoint.c_str());
	return Buffer;
}

}  // namespace live
}  // namespace kifive
