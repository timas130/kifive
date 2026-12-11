// test_registry.cpp - subject state machine (static push policy, frame dropping, timeout, rate, status).
#include "KiFiveSubjectRegistry.h"
#include "kf_util.h"

using namespace kifive;
using namespace kifive::live;
using namespace kifive::wire;

namespace
{

StaticPacket MakeStatic(const std::string& Subject, std::size_t Bones, std::size_t Curves, SubjectRole Role = SubjectRole::Animation)
{
	StaticPacket P;
	P.subject = Subject;
	P.role = Role;
	for (std::size_t I = 0; I < Bones; ++I)
	{
		P.bones.push_back({"bone" + std::to_string(I), static_cast<std::int16_t>(static_cast<int>(I) - 1)});
	}
	for (std::size_t I = 0; I < Curves; ++I)
	{
		P.curves.push_back("curve" + std::to_string(I));
	}
	std::vector<std::uint8_t> Bytes;
	EncodeStatic(P, Bytes, &P.static_id);
	return P;
}

FramePacket MakeFrame(const StaticPacket& S, std::uint32_t Seq)
{
	FramePacket F;
	F.subject = S.subject;
	F.static_id = S.static_id;
	F.frame_seq = Seq;
	F.transforms.resize(S.bones.size());
	F.curves.resize(S.curves.size());
	return F;
}

}  // namespace

TEST_CASE(Registry_StaticPushPolicy)
{
	SubjectRegistry Reg;
	const StaticPacket A = MakeStatic("KiFive", 64, 22);
	CHECK_EQ(Reg.OnStatic(A, 0.0), StaticDecision::PushNew);
	CHECK_EQ(Reg.OnStatic(A, 1.0), StaticDecision::Unchanged);  // hub repeats STATIC every second
	CHECK_EQ(Reg.OnStatic(A, 2.0), StaticDecision::Unchanged);
	const StaticPacket B = MakeStatic("KiFive", 64, 23);  // curve list changed -> new static_id
	CHECK(B.static_id != A.static_id);
	CHECK_EQ(Reg.OnStatic(B, 3.0), StaticDecision::PushChanged);
	CHECK_EQ(Reg.OnStatic(B, 4.0), StaticDecision::Unchanged);
	// Subject names compare like FNames (case-insensitive).
	StaticPacket C = B;
	C.subject = "kifive";
	CHECK_EQ(Reg.OnStatic(C, 4.5), StaticDecision::Unchanged);
	CHECK_EQ(Reg.NumSubjects(), static_cast<std::size_t>(1));
	CHECK_EQ(Reg.Find("KIFIVE")->name, std::string("KiFive"));
	// A second subject.
	const StaticPacket Face = MakeStatic("KiFive_Face", 0, 19, SubjectRole::Basic);
	CHECK_EQ(Reg.OnStatic(Face, 5.0), StaticDecision::PushNew);
	CHECK_EQ(Reg.NumSubjects(), static_cast<std::size_t>(2));
}

TEST_CASE(Registry_FrameDecisions)
{
	SubjectRegistry Reg;
	const StaticPacket A = MakeStatic("KiFive", 3, 2);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 1), 0.0), FrameDecision::DropUnknownSubject);  // before STATIC
	CHECK_EQ(Reg.OnStatic(A, 0.1), StaticDecision::PushNew);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 1), 0.2), FrameDecision::Push);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 2), 0.3), FrameDecision::Push);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 2), 0.3), FrameDecision::DropDuplicate);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 1), 0.3), FrameDecision::DropStale);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 5), 0.4), FrameDecision::Push);  // gaps are fine
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 4), 0.4), FrameDecision::DropStale);

	FramePacket Wrong = MakeFrame(A, 6);
	Wrong.static_id ^= 1u;
	CHECK_EQ(Reg.OnFrame(Wrong, 0.5), FrameDecision::DropStaticMismatch);
	FramePacket FewerBones = MakeFrame(A, 6);
	FewerBones.transforms.pop_back();
	CHECK_EQ(Reg.OnFrame(FewerBones, 0.5), FrameDecision::DropCountMismatch);
	FramePacket MoreCurves = MakeFrame(A, 6);
	MoreCurves.curves.push_back(0.0f);
	CHECK_EQ(Reg.OnFrame(MoreCurves, 0.5), FrameDecision::DropCountMismatch);
	FramePacket Other = MakeFrame(A, 6);
	Other.subject = "Nobody";
	CHECK_EQ(Reg.OnFrame(Other, 0.5), FrameDecision::DropUnknownSubject);

	// Hub restart: sequence jumps far back -> resynchronise.
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 100000), 0.6), FrameDecision::Push);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 0), 0.7), FrameDecision::Push);
	// Wrap-aware: seen from 0, 0xFFFFFFFE is 2 frames in the past.
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 0xFFFFFFFEu), 0.75), FrameDecision::DropStale);
	// u32 wrap-around: walk forward to just below 2^32, then wrap to 0.
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 0x7FFF0000u), 0.8), FrameDecision::Push);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 0xFFFF0000u), 0.8), FrameDecision::Push);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 0xFFFFFFFEu), 0.8), FrameDecision::Push);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 0xFFFFFFFFu), 0.9), FrameDecision::Push);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 0u), 1.0), FrameDecision::Push);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 0xFFFFFFFFu), 1.0), FrameDecision::DropStale);

	// After a STATIC change the old frames are dropped, new ones accepted whatever their seq.
	const StaticPacket B = MakeStatic("KiFive", 4, 2);
	CHECK_EQ(Reg.OnStatic(B, 1.1), StaticDecision::PushChanged);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 1), 1.2), FrameDecision::DropStaticMismatch);
	CHECK_EQ(Reg.OnFrame(MakeFrame(B, 0), 1.2), FrameDecision::Push);

	const SubjectState* S = Reg.Find("KiFive");
	REQUIRE(S != nullptr);
	CHECK_EQ(S->frames_pushed, static_cast<std::uint64_t>(11));
	CHECK_EQ(S->frames_dropped, static_cast<std::uint64_t>(9));
}

TEST_CASE(Registry_BasicRoleFrames)
{
	SubjectRegistry Reg;
	const StaticPacket Face = MakeStatic("KiFive_Face", 0, 2, SubjectRole::Basic);
	CHECK_EQ(Reg.OnStatic(Face, 0.0), StaticDecision::PushNew);
	CHECK_EQ(Reg.OnFrame(MakeFrame(Face, 1), 0.1), FrameDecision::Push);
	FramePacket WithBones = MakeFrame(Face, 2);
	WithBones.transforms.resize(1);
	CHECK_EQ(Reg.OnFrame(WithBones, 0.2), FrameDecision::DropCountMismatch);
}

TEST_CASE(Registry_SilentSubjectsExpire)
{
	SubjectRegistry Reg;  // default 5 s
	const StaticPacket A = MakeStatic("KiFive", 2, 0);
	const StaticPacket B = MakeStatic("KiFive_Face", 0, 2, SubjectRole::Basic);
	Reg.OnStatic(A, 0.0);
	Reg.OnStatic(B, 0.0);
	for (int I = 1; I <= 60; ++I)
	{
		Reg.OnFrame(MakeFrame(A, static_cast<std::uint32_t>(I)), I / 60.0);
	}
	CHECK(Reg.ExpireSilent(4.9).empty());
	// B has been silent since t = 0: expires after 5 s; A (last frame t = 1) is still alive.
	const std::vector<std::string> Gone = Reg.ExpireSilent(5.5);
	REQUIRE_EQ(Gone.size(), static_cast<std::size_t>(1));
	CHECK_EQ(Gone[0], std::string("KiFive_Face"));
	CHECK(Reg.Find("KiFive_Face") == nullptr);
	CHECK(Reg.Find("KiFive") != nullptr);
	// A STATIC alone keeps a subject alive (the hub repeats STATIC every second).
	Reg.OnStatic(A, 5.9);
	CHECK(Reg.ExpireSilent(10.8).empty());
	CHECK_EQ(Reg.ExpireSilent(11.0).size(), static_cast<std::size_t>(1));
	CHECK_EQ(Reg.NumSubjects(), static_cast<std::size_t>(0));
	// After expiry, frames are dropped until the next STATIC re-creates the subject (PushNew).
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 100), 11.1), FrameDecision::DropUnknownSubject);
	CHECK_EQ(Reg.OnStatic(A, 11.2), StaticDecision::PushNew);
	CHECK_EQ(Reg.OnFrame(MakeFrame(A, 100), 11.3), FrameDecision::Push);
}

TEST_CASE(Registry_FrameRate)
{
	SubjectRegistry Reg;
	const StaticPacket A = MakeStatic("KiFive", 2, 0);
	const StaticPacket B = MakeStatic("KiFive_Face", 0, 1, SubjectRole::Basic);
	Reg.OnStatic(A, 0.0);
	Reg.OnStatic(B, 0.0);
	double T = 0.0;
	for (std::uint32_t I = 1; I <= 300; ++I)
	{
		T = I / 60.0;
		Reg.OnFrame(MakeFrame(A, I), T);
		if (I % 2u == 0u)
		{
			Reg.OnFrame(MakeFrame(B, I), T);  // 30 Hz
		}
	}
	CHECK_NEAR(Reg.MaxFrameRateHz(T), 60.0, 0.5);
	CHECK_NEAR(Reg.Find("KiFive_Face")->rate.RateHz(T), 30.0, 0.5);
	CHECK_EQ(Reg.MaxFrameRateHz(T + 3.0), 0.0);  // stale -> 0

	RateMeter M;
	CHECK_EQ(M.RateHz(0.0), 0.0);
	M.AddEvent(0.0);
	M.AddEvent(0.1);
	M.AddEvent(0.2);
	CHECK_NEAR(M.RateHz(0.2), 10.0, 1e-9);  // provisional estimate before the first window
}

TEST_CASE(Registry_StatusText)
{
	StatusSnapshot S;
	S.endpoint = "0.0.0.0:39600";
	CHECK_EQ(FormatStatus(S), std::string("Socket error: cannot bind 0.0.0.0:39600 (port in use?)"));
	S.socket_ok = true;
	CHECK_EQ(FormatStatus(S), std::string("Stopped"));
	S.running = true;
	CHECK_EQ(FormatStatus(S), std::string("Waiting for data on 0.0.0.0:39600"));
	S.seconds_since_any = 0.2;
	CHECK_EQ(FormatStatus(S), std::string("Receiving invalid data (not KFLL?)"));
	S.seconds_since_valid = 0.2;
	S.num_subjects = 1;
	CHECK_EQ(FormatStatus(S), std::string("Connected, waiting for frames (1 subject)"));
	S.frame_rate_hz = 59.7;
	S.num_subjects = 2;
	CHECK_EQ(FormatStatus(S), std::string("Receiving 60 Hz (2 subjects)"));
	S.frame_rate_hz = 7.26;
	CHECK_EQ(FormatStatus(S), std::string("Receiving 7.3 Hz (2 subjects)"));
	S.seconds_since_valid = 3.0;
	S.seconds_since_any = 3.0;
	CHECK_EQ(FormatStatus(S), std::string("Waiting for data on 0.0.0.0:39600"));
}
