// test_hub_fixture.cpp - cross-implementation check against packets and reference numbers produced by
// the Python hub's own encoder and forward kinematics (Tests/tools/make_hub_fixture.py, fixtures/).
//
// Checks that full-size hub packets (64 bones, 22 curves; Basic face subject) decode, pass the subject
// policy, and that forward kinematics of the decoded Unreal-frame local transforms equals the hub's
// world-frame global pose converted with SPEC 2.1 - i.e. hub and plugin agree on the wire format, the
// coordinate conversion and the bone hierarchy. Then the retarget onto an identical skeleton.
#include "KiFiveRetarget.h"
#include "KiFiveSkeleton.h"
#include "KiFiveSubjectRegistry.h"
#include "KiFiveWire.h"
#include "kf_util.h"

#ifndef KIFIVE_FIXTURES_DIR
#define KIFIVE_FIXTURES_DIR ""
#endif

using namespace kifive;
using kftest::RotDiffDeg;
using kftest::VecDiff;

namespace
{

std::string FixturePath(const std::string& Name) { return std::string(KIFIVE_FIXTURES_DIR) + "/" + Name; }

bool LoadFixture(kfjson::Value& Out)
{
	std::string Text;
	return kftest::ReadText(FixturePath("hub_fixture.json"), Text) && kfjson::Parse(Text, Out);
}

Vec3 JsonVec3(const kfjson::Value& V) { return Vec3(V[0].number, V[1].number, V[2].number); }

}  // namespace

TEST_CASE(HubFixture_StaticPacketsDecode)
{
	kfjson::Value F;
	REQUIRE(LoadFixture(F));
	std::vector<std::uint8_t> Bytes;
	REQUIRE(kftest::ReadFile(FixturePath(F["static"]["file"].text), Bytes));
	wire::StaticPacket S;
	REQUIRE_EQ(wire::ParseStatic(Bytes.data(), Bytes.size(), S), wire::ParseStatus::Ok);
	CHECK_EQ(S.subject, std::string("KiFive"));
	CHECK(S.role == wire::SubjectRole::Animation);
	CHECK_EQ(static_cast<double>(S.static_id), F["static"]["static_id"].number);
	REQUIRE_EQ(S.bones.size(), skeleton::kNumBones);
	REQUIRE_EQ(S.curves.size(), F["static"]["curves"].Size());
	for (std::size_t I = 0; I < S.bones.size(); ++I)
	{
		CHECK_EQ(S.bones[I].name, F["static"]["bones"][I].text);
		CHECK_EQ(static_cast<double>(S.bones[I].parent), F["static"]["parents"][I].number);
	}
	for (std::size_t I = 0; I < S.curves.size(); ++I)
	{
		CHECK_EQ(S.curves[I], F["static"]["curves"][I].text);
	}
	// The hub skeleton equals this plugin's SPEC 8 table (same names, same parents by name, same rest
	// offsets) even though the bone order differs.
	const std::vector<Vec3> MyRest = skeleton::RestLocalTranslationsUnreal();
	for (std::size_t I = 0; I < S.bones.size(); ++I)
	{
		const int Mine = skeleton::FindBone(S.bones[I].name);
		REQUIRE(Mine >= 0);
		const int MyParent = skeleton::BoneParents()[static_cast<std::size_t>(Mine)];
		const std::string MyParentName = MyParent < 0 ? std::string() : skeleton::BoneNames()[static_cast<std::size_t>(MyParent)];
		const std::string HubParentName = S.bones[I].parent < 0 ? std::string() : S.bones[static_cast<std::size_t>(S.bones[I].parent)].name;
		CHECK_EQ(HubParentName, MyParentName);
		CHECK_NEAR(VecDiff(JsonVec3(F["static"]["rest_local_ue"][I]), MyRest[static_cast<std::size_t>(Mine)]), 0.0, 1e-9);
	}

	REQUIRE(kftest::ReadFile(FixturePath(F["face_static"]["file"].text), Bytes));
	wire::StaticPacket Face;
	REQUIRE_EQ(wire::ParseStatic(Bytes.data(), Bytes.size(), Face), wire::ParseStatus::Ok);
	CHECK(Face.role == wire::SubjectRole::Basic);
	CHECK(Face.bones.empty());
	CHECK_EQ(Face.curves.size(), F["face_static"]["curves"].Size());
	CHECK_EQ(static_cast<double>(Face.static_id), F["face_static"]["static_id"].number);
}

TEST_CASE(HubFixture_FramesDecodeAndMatchHubForwardKinematics)
{
	kfjson::Value F;
	REQUIRE(LoadFixture(F));
	std::vector<std::uint8_t> Bytes;
	REQUIRE(kftest::ReadFile(FixturePath(F["static"]["file"].text), Bytes));
	wire::StaticPacket S;
	REQUIRE_EQ(wire::ParseStatic(Bytes.data(), Bytes.size(), S), wire::ParseStatus::Ok);
	REQUIRE(kftest::ReadFile(FixturePath(F["face_static"]["file"].text), Bytes));
	wire::StaticPacket Face;
	REQUIRE_EQ(wire::ParseStatic(Bytes.data(), Bytes.size(), Face), wire::ParseStatus::Ok);

	live::SubjectRegistry Registry;
	CHECK_EQ(Registry.OnStatic(S, 0.0), live::StaticDecision::PushNew);
	CHECK_EQ(Registry.OnStatic(Face, 0.0), live::StaticDecision::PushNew);

	std::vector<int> Parents;
	for (const wire::BoneDef& B : S.bones)
	{
		Parents.push_back(B.parent);
	}

	double MaxPosErr = 0.0;
	double MaxRotErr = 0.0;
	const kfjson::Value& Frames = F["frames"];
	REQUIRE(Frames.Size() >= 1u);
	for (std::size_t K = 0; K < Frames.Size(); ++K)
	{
		const kfjson::Value& Expected = Frames[K];
		REQUIRE(kftest::ReadFile(FixturePath(Expected["file"].text), Bytes));
		wire::FramePacket Frame;
		REQUIRE_EQ(wire::ParseFrame(Bytes.data(), Bytes.size(), Frame), wire::ParseStatus::Ok);
		CHECK_EQ(Registry.OnFrame(Frame, 0.1 * static_cast<double>(K + 1u)), live::FrameDecision::Push);
		CHECK_EQ(static_cast<double>(Frame.frame_seq), Expected["frame_seq"].number);
		CHECK_EQ(Frame.timestamp_s, Expected["timestamp_s"].number);
		REQUIRE_EQ(Frame.transforms.size(), S.bones.size());
		REQUIRE_EQ(Frame.curves.size(), S.curves.size());
		for (std::size_t C = 0; C < Frame.curves.size(); ++C)
		{
			CHECK_EQ(Frame.curves[C], static_cast<float>(Expected["curves"][C].number));
		}
		const wire::SanitizeReport Report = wire::SanitizeFrame(Frame);
		CHECK_EQ(Report.transforms_fixed, static_cast<std::size_t>(0));

		std::vector<Transform> Local;
		for (const wire::BoneTransform& T : Frame.transforms)
		{
			Local.emplace_back(Quat(T.qx, T.qy, T.qz, T.qw), Vec3(T.tx, T.ty, T.tz));
		}
		std::vector<Transform> Global;
		retarget::ComputeComponentSpace(Parents, Local, Global);
		for (std::size_t I = 0; I < Global.size(); ++I)
		{
			const Vec3 Pos = JsonVec3(Expected["global_pos_ue"][I]);
			const kfjson::Value& Q = Expected["global_rot_ue_xyzw"][I];
			const Quat Rot(Q[0].number, Q[1].number, Q[2].number, Q[3].number);
			const double PosErr = VecDiff(Global[I].translation, Pos);
			const double RotErr = RotDiffDeg(Global[I].rotation, Rot);
			MaxPosErr = PosErr > MaxPosErr ? PosErr : MaxPosErr;
			MaxRotErr = RotErr > MaxRotErr ? RotErr : MaxRotErr;
			CHECK_MSG(PosErr < 1e-3, S.bones[I].name + " position");  // float32 on the wire
			CHECK_MSG(RotErr < 1e-3, S.bones[I].name + " rotation");
		}

		// The face subject (Basic role, curves only).
		REQUIRE(kftest::ReadFile(FixturePath(Expected["face_file"].text), Bytes));
		wire::FramePacket FaceFrame;
		REQUIRE_EQ(wire::ParseFrame(Bytes.data(), Bytes.size(), FaceFrame), wire::ParseStatus::Ok);
		CHECK(FaceFrame.transforms.empty());
		CHECK_EQ(FaceFrame.curves.size(), Face.curves.size());
		CHECK_EQ(Registry.OnFrame(FaceFrame, 0.1 * static_cast<double>(K + 1u)), live::FrameDecision::Push);
	}
	std::printf("      hub fixture: max |FK position error| %.2e cm, max rotation error %.2e deg\n", MaxPosErr, MaxRotErr);
}

TEST_CASE(HubFixture_RetargetOntoIdenticalSkeletonReproducesHubFrames)
{
	kfjson::Value F;
	REQUIRE(LoadFixture(F));
	retarget::SourceSkeleton Source;
	retarget::TargetSkeleton Target;
	std::vector<Vec3> Rest;
	for (std::size_t I = 0; I < F["static"]["bones"].Size(); ++I)
	{
		Source.names.push_back(F["static"]["bones"][I].text);
		Source.parents.push_back(static_cast<int>(F["static"]["parents"][I].number));
		Rest.push_back(JsonVec3(F["static"]["rest_local_ue"][I]));
		Target.ref_local.emplace_back(Quat::Identity(), Rest.back());
	}
	Target.names = Source.names;
	Target.parents = Source.parents;
	retarget::HumanoidRetargeter R;
	REQUIRE(R.Configure(Source, Rest, Target, retarget::ResolveBoneMap(Source.names, Target.names, {}, true), retarget::Options()));
	CHECK_NEAR(R.FacingYawDeg(), 0.0, 1e-12);
	CHECK_NEAR(R.PelvisScale(), 1.0, 1e-12);

	std::vector<std::uint8_t> Bytes;
	REQUIRE(kftest::ReadFile(FixturePath(F["frames"][0]["file"].text), Bytes));
	wire::FramePacket Frame;
	REQUIRE_EQ(wire::ParseFrame(Bytes.data(), Bytes.size(), Frame), wire::ParseStatus::Ok);
	std::vector<Transform> Local;
	for (const wire::BoneTransform& T : Frame.transforms)
	{
		Local.emplace_back(Normalized(Quat(T.qx, T.qy, T.qz, T.qw)), Vec3(T.tx, T.ty, T.tz));
	}
	// The rest translations of the frame equal the ones used to configure (only the pelvis moves).
	CHECK(!R.RestTranslationsChanged(Local, 1e-3));
	std::vector<Transform> Out;
	REQUIRE(R.Solve(Local, nullptr, Out));
	for (std::size_t I = 0; I < Out.size(); ++I)
	{
		CHECK_MSG(RotDiffDeg(Out[I].rotation, Local[I].rotation) < 1e-6, Source.names[I]);
		// Non-pelvis translations are the target's (double) rest offsets, the frame carries float32.
		CHECK_NEAR(VecDiff(Out[I].translation, Local[I].translation), 0.0, 1e-5);
	}
}
