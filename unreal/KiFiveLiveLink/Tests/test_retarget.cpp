// test_retarget.cpp - humanoid retarget (SPEC 13) properties:
//  (a) a target identical to KiFive reproduces the input local rotations;
//  (b) an A-posed target with other bone axes, other proportions, extra/missing bones, other names and
//      facing +X reaches the KiFive T-pose at KiFive rest (arms horizontal, palms down, facing kept);
//  (c) rotating a KiFive bone by q rotates the mapped target bone's component orientation by F q F^-1;
//  (d) the pelvis translation is scaled by the hip-height ratio (and the options work);
// plus a realistic UE5 Mannequin reference pose (docs/research/layouts.md 3.3) and edge cases.
#include "KiFiveRetarget.h"
#include "KiFiveSkeleton.h"
#include "kf_util.h"

using namespace kifive;
using namespace kifive::retarget;
using kftest::Rng;
using kftest::RotDiffDeg;
using kftest::VecDiff;
using kftest::VecStr;

namespace
{

/** The KiFive skeleton (SPEC 8) in Unreal centimetres. */
struct KiFive
{
	std::vector<std::string> Names = skeleton::BoneNames();
	std::vector<int> Parents = skeleton::BoneParents();
	std::vector<Vec3> RestLocal = skeleton::RestLocalTranslationsUnreal();
	std::vector<Vec3> RestGlobal;

	KiFive()
	{
		RestGlobal.resize(Names.size());
		for (std::size_t I = 0; I < Names.size(); ++I)
		{
			const int P = Parents[I];
			RestGlobal[I] = P < 0 ? RestLocal[I] : RestGlobal[static_cast<std::size_t>(P)] + RestLocal[I];
		}
	}

	std::size_t Idx(const std::string& Name) const
	{
		const int I = skeleton::FindBone(Name);
		return I < 0 ? Names.size() : static_cast<std::size_t>(I);
	}
	SourceSkeleton Source() const { return SourceSkeleton{Names, Parents}; }

	/** A frame at the KiFive rest pose: identity rotations, rest translations (pelvis at 95 cm). */
	std::vector<Transform> RestFrame() const
	{
		std::vector<Transform> F;
		for (const Vec3& T : RestLocal)
		{
			F.emplace_back(Quat::Identity(), T);
		}
		return F;
	}

	bool InSubtree(std::size_t Node, std::size_t Root) const
	{
		for (int N = static_cast<int>(Node); N >= 0; N = Parents[static_cast<std::size_t>(N)])
		{
			if (static_cast<std::size_t>(N) == Root)
			{
				return true;
			}
		}
		return false;
	}

	/** Component rotations G of a frame (KiFive FK). */
	std::vector<Quat> ComponentRotations(const std::vector<Transform>& Frame) const
	{
		std::vector<Transform> C;
		ComputeComponentSpace(Parents, Frame, C);
		std::vector<Quat> Out;
		for (const Transform& T : C)
		{
			Out.push_back(T.rotation);
		}
		return Out;
	}
};

/** Builds a target skeleton from component-space positions and (arbitrary) component rotations. */
struct TargetBuilder
{
	std::vector<std::string> Names;
	std::vector<int> Parents;
	std::vector<Vec3> Positions;
	std::vector<Quat> Rotations;

	int Add(const std::string& Name, int Parent, const Vec3& Position, const Quat& Rotation)
	{
		Names.push_back(Name);
		Parents.push_back(Parent);
		Positions.push_back(Position);
		Rotations.push_back(Normalized(Rotation));
		return static_cast<int>(Names.size()) - 1;
	}
	int Find(const std::string& Name) const
	{
		for (std::size_t I = 0; I < Names.size(); ++I)
		{
			if (Names[I] == Name)
			{
				return static_cast<int>(I);
			}
		}
		return -1;
	}
	TargetSkeleton Build() const
	{
		TargetSkeleton T;
		T.names = Names;
		T.parents = Parents;
		for (std::size_t I = 0; I < Names.size(); ++I)
		{
			const int P = Parents[I];
			if (P < 0)
			{
				T.ref_local.emplace_back(Rotations[I], Positions[I]);
			}
			else
			{
				const std::size_t Pi = static_cast<std::size_t>(P);
				T.ref_local.push_back(RelativeTo(Transform(Rotations[Pi], Positions[Pi]), Transform(Rotations[I], Positions[I])));
			}
		}
		return T;
	}
};

struct APoseTarget
{
	TargetSkeleton Target;
	std::vector<BoneMapEntry> Map;
	std::vector<std::string> ExtraBones;  // unmapped bones that exist only in the target
	double Scale = 1.1;
	double YawDeg = -90.0;                // the target faces +X
	double ForearmTwistDeg = 30.0;
};

/**
 * A humanoid that is NOT in KiFive's T-pose: KiFive's shape scaled by 1.1, fingers curled, elbows bent
 * 30 deg forward, forearms twisted 30 deg, arms 45 deg down (A-pose), legs splayed 5 deg, turned to
 * face +X, random bone axes, "Rig_" bone names, an extra spine bone, a twist bone and an IK bone,
 * and no neck_02.
 */
APoseTarget MakeAPoseTarget(const KiFive& K, Rng& R, bool bRandomAxes = true)
{
	APoseTarget Out;
	std::vector<Vec3> X = K.RestGlobal;
	auto RotateSubtree = [&](const char* Root, const Quat& Q) {
		const std::size_t RootIdx = K.Idx(Root);
		const Vec3 Pivot = X[RootIdx];
		for (std::size_t I = 0; I < X.size(); ++I)
		{
			if (K.InSubtree(I, RootIdx))
			{
				X[I] = Pivot + Rotate(Q, X[I] - Pivot);
			}
		}
	};
	const Vec3 Up(0, 0, 1);
	const Vec3 Fwd(0, 1, 0);
	for (const char* Finger : {"index_02_l", "middle_02_l", "ring_02_l", "pinky_02_l"})
	{
		RotateSubtree(Finger, FromAxisAngle(Fwd, 20.0 * kDegToRad));
	}
	for (const char* Finger : {"index_02_r", "middle_02_r", "ring_02_r", "pinky_02_r"})
	{
		RotateSubtree(Finger, FromAxisAngle(Fwd, -20.0 * kDegToRad));
	}
	RotateSubtree("lowerarm_l", FromAxisAngle(Up, 30.0 * kDegToRad));
	RotateSubtree("lowerarm_r", FromAxisAngle(Up, -30.0 * kDegToRad));
	RotateSubtree("lowerarm_l", FromAxisAngle(X[K.Idx("hand_l")] - X[K.Idx("lowerarm_l")], Out.ForearmTwistDeg * kDegToRad));
	RotateSubtree("lowerarm_r", FromAxisAngle(X[K.Idx("hand_r")] - X[K.Idx("lowerarm_r")], -Out.ForearmTwistDeg * kDegToRad));
	RotateSubtree("upperarm_l", FromAxisAngle(Fwd, 45.0 * kDegToRad));
	RotateSubtree("upperarm_r", FromAxisAngle(Fwd, -45.0 * kDegToRad));
	RotateSubtree("thigh_l", FromAxisAngle(Fwd, -5.0 * kDegToRad));
	RotateSubtree("thigh_r", FromAxisAngle(Fwd, 5.0 * kDegToRad));
	const Quat Yaw = YawRotation(Out.YawDeg * kDegToRad);
	for (Vec3& P : X)
	{
		P = Rotate(Yaw, P * Out.Scale);
	}

	TargetBuilder B;
	std::vector<int> KToT(K.Names.size(), -1);
	auto Axes = [&]() { return bRandomAxes ? R.RandomRotation() : Quat::Identity(); };
	for (std::size_t I = 0; I < K.Names.size(); ++I)
	{
		const std::string& Name = K.Names[I];
		if (Name == "neck_02")
		{
			Out.Map.push_back({Name, ""});  // explicitly unmapped (the target has no neck_02)
			continue;
		}
		int Parent = K.Parents[I] < 0 ? -1 : KToT[static_cast<std::size_t>(K.Parents[I])];
		if (Name == "head")
		{
			Parent = KToT[K.Idx("neck_01")];
		}
		if (Name == "spine_04")
		{
			Parent = B.Find("Rig_spine_extra");
		}
		KToT[I] = B.Add("Rig_" + Name, Parent, X[I], Axes());
		Out.Map.push_back({Name, "Rig_" + Name});
		if (Name == "root")
		{
			B.Add("Rig_ik_hand_root", KToT[I], Vec3(), Axes());
			Out.ExtraBones.push_back("Rig_ik_hand_root");
		}
		if (Name == "spine_03")
		{
			B.Add("Rig_spine_extra", KToT[I], 0.5 * (X[I] + X[K.Idx("spine_04")]), Axes());
			Out.ExtraBones.push_back("Rig_spine_extra");
		}
		if (Name == "upperarm_l")
		{
			B.Add("Rig_upperarm_twist_01_l", KToT[I], 0.5 * (X[I] + X[K.Idx("lowerarm_l")]), Axes());
			Out.ExtraBones.push_back("Rig_upperarm_twist_01_l");
		}
	}
	Out.Target = B.Build();
	return Out;
}

int TargetIndex(const TargetSkeleton& T, const std::string& Name)
{
	for (std::size_t I = 0; I < T.names.size(); ++I)
	{
		if (T.names[I] == Name)
		{
			return static_cast<int>(I);
		}
	}
	return -1;
}

std::vector<Vec3> ComponentPositions(const TargetSkeleton& T, const std::vector<Transform>& Local)
{
	std::vector<Transform> C;
	ComputeComponentSpace(T.parents, Local, C);
	std::vector<Vec3> Out;
	for (const Transform& X : C)
	{
		Out.push_back(X.translation);
	}
	return Out;
}

std::vector<Quat> ComponentRotations(const TargetSkeleton& T, const std::vector<Transform>& Local)
{
	std::vector<Transform> C;
	ComputeComponentSpace(T.parents, Local, C);
	std::vector<Quat> Out;
	for (const Transform& X : C)
	{
		Out.push_back(X.rotation);
	}
	return Out;
}

/** A random but plausible KiFive frame (local rotations up to MaxDeg, pelvis moved). */
std::vector<Transform> RandomFrame(const KiFive& K, Rng& R, double MaxDeg)
{
	std::vector<Transform> F = K.RestFrame();
	for (std::size_t I = 1; I < F.size(); ++I)
	{
		F[I].rotation = R.SmallRotation(MaxDeg);
	}
	F[K.Idx("pelvis")].translation = Vec3(R.Range(-100, 100), R.Range(-100, 100), R.Range(60, 110));
	return F;
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// (a) identical skeleton
// ------------------------------------------------------------------------------------------------
TEST_CASE(Retarget_A_IdenticalTargetReproducesInput)
{
	const KiFive K;
	TargetSkeleton T;
	T.names = K.Names;
	T.parents = K.Parents;
	for (const Vec3& L : K.RestLocal)
	{
		T.ref_local.emplace_back(Quat::Identity(), L);
	}
	std::vector<std::string> Warnings;
	const std::vector<int> Map = ResolveBoneMap(K.Names, T.names, {}, true, &Warnings);
	CHECK(Warnings.empty());
	for (std::size_t I = 0; I < Map.size(); ++I)
	{
		CHECK_EQ(Map[I], static_cast<int>(I));
	}
	HumanoidRetargeter R;
	std::string Error;
	REQUIRE(R.Configure(K.Source(), K.RestLocal, T, Map, Options(), &Error));
	CHECK(R.Warnings().empty());
	CHECK_NEAR(R.FacingYawDeg(), 0.0, 1e-12);
	CHECK_NEAR(R.PelvisScale(), 1.0, 1e-12);
	CHECK_NEAR(R.SourceHipHeight(), 93.0, 1e-9);  // pelvis 95 cm, ball 2 cm
	for (const BoneSetupInfo& S : R.SetupInfo())
	{
		CHECK_NEAR(S.swing_deg, 0.0, 1e-6);
		CHECK_NEAR(S.twist_deg, 0.0, 1e-6);
	}
	for (std::size_t J = 0; J < T.names.size(); ++J)
	{
		CHECK_NEAR(RotDiffDeg(R.TposedComponentRotations()[J], Quat::Identity()), 0.0, 1e-6);
	}

	Rng Rand(42);
	for (int Iter = 0; Iter < 50; ++Iter)
	{
		const std::vector<Transform> Frame = RandomFrame(K, Rand, 170.0);
		std::vector<Transform> Out;
		std::vector<std::uint8_t> Written;
		REQUIRE(R.Solve(Frame, nullptr, Out, &Written));
		REQUIRE_EQ(Out.size(), Frame.size());
		for (std::size_t J = 0; J < Out.size(); ++J)
		{
			CHECK_NEAR(RotDiffDeg(Out[J].rotation, Frame[J].rotation), 0.0, 1e-6);
			CHECK_NEAR(VecDiff(Out[J].translation, Frame[J].translation), 0.0, 1e-9);
			CHECK((Written[J] & kWroteRotation) != 0u);
			CHECK_EQ((Written[J] & kWroteTranslation) != 0u, J == K.Idx("pelvis"));
		}
	}
}

// ------------------------------------------------------------------------------------------------
// (b) A-pose, re-axed, re-faced, re-named, re-proportioned target reaches the T-pose at KiFive rest
// ------------------------------------------------------------------------------------------------
TEST_CASE(Retarget_B_APoseTargetReachesTPoseAtRest)
{
	const KiFive K;
	Rng Rand(2026);
	const APoseTarget A = MakeAPoseTarget(K, Rand);
	const TargetSkeleton& T = A.Target;
	std::vector<std::string> Warnings;
	const std::vector<int> Map = ResolveBoneMap(K.Names, T.names, A.Map, false, &Warnings);
	CHECK(Warnings.empty());
	CHECK_EQ(Map[K.Idx("neck_02")], -1);
	CHECK_EQ(Map[K.Idx("pelvis")], TargetIndex(T, "Rig_pelvis"));

	HumanoidRetargeter R;
	std::string Error;
	REQUIRE(R.Configure(K.Source(), K.RestLocal, T, Map, Options(), &Error));
	CHECK_NEAR(R.FacingYawDeg(), A.YawDeg, 1e-9);  // auto-detected from the thighs
	CHECK_NEAR(R.PelvisScale(), A.Scale, 1e-9);
	CHECK_NEAR(R.TargetHipHeight(), 93.0 * A.Scale, 1e-6);
	CHECK_NEAR(R.SetupInfo()[K.Idx("upperarm_l")].swing_deg, 45.0, 1e-6);
	CHECK_NEAR(R.SetupInfo()[K.Idx("lowerarm_l")].swing_deg, 30.0, 1e-6);
	CHECK_NEAR(std::fabs(R.SetupInfo()[K.Idx("lowerarm_l")].twist_deg), A.ForearmTwistDeg, 1e-6);
	CHECK_NEAR(std::fabs(R.SetupInfo()[K.Idx("lowerarm_r")].twist_deg), A.ForearmTwistDeg, 1e-6);
	CHECK_NEAR(R.SetupInfo()[K.Idx("hand_l")].twist_deg, 0.0, 1e-6);  // nothing left for the hand
	CHECK_NEAR(R.SetupInfo()[K.Idx("thigh_r")].swing_deg, 5.0, 1e-6);
	// Leaves have no KiFive rest direction and are not swung.
	for (const char* Leaf : {"head", "ball_l", "index_03_l", "thumb_03_r"})
	{
		CHECK_EQ(R.SetupInfo()[K.Idx(Leaf)].direction_end, -1);
	}
	// Chains skip unmapped bones: neck_01's direction end is the head (neck_02 is missing).
	CHECK_EQ(R.SetupInfo()[K.Idx("neck_01")].direction_end, static_cast<int>(K.Idx("head")));

	std::vector<Transform> Out;
	std::vector<std::uint8_t> Written;
	REQUIRE(R.Solve(K.RestFrame(), nullptr, Out, &Written));
	const std::vector<Vec3> X = ComponentPositions(T, Out);
	const Quat F = YawRotation(A.YawDeg * kDegToRad);
	auto Pos = [&](const char* KName) { return X[static_cast<std::size_t>(TargetIndex(T, std::string("Rig_") + KName))]; };

	// Every mapped bone sits exactly where the (scaled, turned) KiFive T-pose puts it.
	for (std::size_t I = 0; I < K.Names.size(); ++I)
	{
		const int J = Map[I];
		if (J < 0)
		{
			continue;
		}
		const Vec3 Expected = Rotate(F, K.RestGlobal[I] * A.Scale);
		CHECK_MSG(VecDiff(X[static_cast<std::size_t>(J)], Expected) < 1e-6,
			K.Names[I] + " at " + VecStr(X[static_cast<std::size_t>(J)]) + " expected " + VecStr(Expected));
	}
	// Arms horizontal, pointing to the character's sides (its left is -Y now that it faces +X).
	const Vec3 UpperL = Normalized(Pos("lowerarm_l") - Pos("upperarm_l"));
	const Vec3 UpperR = Normalized(Pos("lowerarm_r") - Pos("upperarm_r"));
	const Vec3 ForeL = Normalized(Pos("hand_l") - Pos("lowerarm_l"));
	CHECK_NEAR(VecDiff(UpperL, Vec3(0, -1, 0)), 0.0, 1e-9);
	CHECK_NEAR(VecDiff(UpperR, Vec3(0, 1, 0)), 0.0, 1e-9);
	CHECK_NEAR(VecDiff(ForeL, Vec3(0, -1, 0)), 0.0, 1e-9);
	// Legs vertical, facing preserved (left hip towards -Y), spine vertical.
	CHECK_NEAR(VecDiff(Normalized(Pos("calf_l") - Pos("thigh_l")), Vec3(0, 0, -1)), 0.0, 1e-9);
	CHECK_NEAR(VecDiff(Normalized(Pos("thigh_l") - Pos("thigh_r")), Vec3(0, -1, 0)), 0.0, 1e-9);
	CHECK_NEAR(VecDiff(Normalized(Pos("spine_05") - Pos("spine_01")), Vec3(0, 0, 1)), 0.0, 1e-9);
	// Feet point forward (+X): the ball is in front of the ankle.
	CHECK(Pos("ball_l").x - Pos("foot_l").x > 10.0);
	// Palms down: the index knuckle is in front (+X) of the pinky knuckle at the same height.
	const Vec3 Across = Pos("pinky_01_l") - Pos("index_01_l");
	CHECK_NEAR(Across.z, 0.0, 1e-9);
	CHECK(Across.x < -5.0);
	// Unmapped target bones keep their reference local transform.
	for (const std::string& Extra : A.ExtraBones)
	{
		const std::size_t J = static_cast<std::size_t>(TargetIndex(T, Extra));
		CHECK_EQ(Written[J], static_cast<std::uint8_t>(kWroteNothing));
		CHECK_NEAR(RotDiffDeg(Out[J].rotation, T.ref_local[J].rotation), 0.0, 1e-9);
		CHECK_NEAR(VecDiff(Out[J].translation, T.ref_local[J].translation), 0.0, 1e-12);
	}
	// The extra spine bone stays between spine_03 and spine_04, the twist bone on the upper arm.
	const Vec3 Mid = X[static_cast<std::size_t>(TargetIndex(T, "Rig_spine_extra"))];
	CHECK_NEAR(VecDiff(Mid, 0.5 * (Pos("spine_03") + Pos("spine_04"))), 0.0, 1e-6);
	const Vec3 Twist = X[static_cast<std::size_t>(TargetIndex(T, "Rig_upperarm_twist_01_l"))];
	CHECK_NEAR(VecDiff(Twist, 0.5 * (Pos("upperarm_l") + Pos("lowerarm_l"))), 0.0, 1e-6);

	// Fixed facing gives the same result as auto-detection.
	Options Fixed;
	Fixed.facing_mode = FacingMode::Fixed;
	Fixed.facing_yaw_deg = -90.0;
	HumanoidRetargeter R2;
	REQUIRE(R2.Configure(K.Source(), K.RestLocal, T, Map, Fixed, &Error));
	std::vector<Transform> Out2;
	REQUIRE(R2.Solve(K.RestFrame(), nullptr, Out2));
	for (std::size_t J = 0; J < Out.size(); ++J)
	{
		CHECK_NEAR(RotDiffDeg(Out[J].rotation, Out2[J].rotation), 0.0, 1e-9);
	}
}

TEST_CASE(Retarget_B_TwistAlignmentOption)
{
	const KiFive K;
	Rng Rand(7);
	const APoseTarget A = MakeAPoseTarget(K, Rand);
	const std::vector<int> Map = ResolveBoneMap(K.Names, A.Target.names, A.Map, false);
	Options NoTwist;
	NoTwist.align_twist = false;
	HumanoidRetargeter R;
	REQUIRE(R.Configure(K.Source(), K.RestLocal, A.Target, Map, NoTwist));
	std::vector<Transform> Out;
	REQUIRE(R.Solve(K.RestFrame(), nullptr, Out));
	const std::vector<Vec3> X = ComponentPositions(A.Target, Out);
	auto Pos = [&](const char* KName) { return X[static_cast<std::size_t>(TargetIndex(A.Target, std::string("Rig_") + KName))]; };
	// Arms still horizontal, but the palm keeps the reference forearm twist (30 deg).
	const Vec3 Axis = Normalized(Pos("hand_l") - Pos("lowerarm_l"));
	CHECK_NEAR(VecDiff(Axis, Vec3(0, -1, 0)), 0.0, 1e-9);
	const Vec3 Across = RejectFrom(Pos("pinky_01_l") - Pos("index_01_l"), Axis);
	const Vec3 Expected = RejectFrom(Rotate(YawRotation(A.YawDeg * kDegToRad),
		K.RestGlobal[K.Idx("pinky_01_l")] - K.RestGlobal[K.Idx("index_01_l")]), Axis);
	// ~30 deg (the hand swing towards middle_01 changes it slightly): clearly not aligned.
	CHECK_NEAR(AngleBetween(Across, Expected) * kRadToDeg, A.ForearmTwistDeg, 1.0);
}

// ------------------------------------------------------------------------------------------------
// (c) rotation equivariance, conjugated by the facing
// ------------------------------------------------------------------------------------------------
TEST_CASE(Retarget_C_RotatingAKiFiveBoneRotatesTheTargetBone)
{
	const KiFive K;
	Rng Rand(99);
	const APoseTarget A = MakeAPoseTarget(K, Rand);
	const TargetSkeleton& T = A.Target;
	const std::vector<int> Map = ResolveBoneMap(K.Names, T.names, A.Map, false);
	HumanoidRetargeter R;
	REQUIRE(R.Configure(K.Source(), K.RestLocal, T, Map, Options()));
	const Quat F = R.Facing();
	const std::vector<Quat>& Tq = R.TposedComponentRotations();

	// One bone: upperarm_l rotated by q -> its whole mapped subtree turns by F q F^-1, the rest stays.
	for (int Iter = 0; Iter < 20; ++Iter)
	{
		const Quat Q = Rand.RandomRotation();
		std::vector<Transform> Frame = K.RestFrame();
		const std::size_t Upper = K.Idx("upperarm_l");
		Frame[Upper].rotation = Q;
		std::vector<Transform> Out;
		REQUIRE(R.Solve(Frame, nullptr, Out));
		const std::vector<Quat> C = ComponentRotations(T, Out);
		const Quat Expected = F * Q * Conjugate(F);
		for (std::size_t I = 0; I < K.Names.size(); ++I)
		{
			const int J = Map[I];
			if (J < 0)
			{
				continue;
			}
			const Quat Delta = C[static_cast<std::size_t>(J)] * Conjugate(Tq[static_cast<std::size_t>(J)]);
			const Quat Want = K.InSubtree(I, Upper) ? Expected : Quat::Identity();
			CHECK_MSG(RotDiffDeg(Delta, Want) < 1e-6, K.Names[I]);
		}
		// The upper arm's direction follows: target dir = F q F^-1 (T-posed dir) = F q (KiFive rest dir).
		const std::vector<Vec3> X = ComponentPositions(T, Out);
		const Vec3 Dir = Normalized(X[static_cast<std::size_t>(Map[K.Idx("lowerarm_l")])] - X[static_cast<std::size_t>(Map[Upper])]);
		CHECK_NEAR(VecDiff(Dir, Rotate(F * Q, Vec3(1, 0, 0))), 0.0, 1e-9);
	}

	// Full random poses, with a non-reference input pose for the unmapped target bones: every mapped
	// bone satisfies component(target) = F G F^-1 T-posed, whatever the unmapped bones in between do.
	for (int Iter = 0; Iter < 30; ++Iter)
	{
		const std::vector<Transform> Frame = RandomFrame(K, Rand, 120.0);
		const std::vector<Quat> G = K.ComponentRotations(Frame);
		std::vector<Transform> Input = T.ref_local;
		for (const std::string& Extra : A.ExtraBones)
		{
			Input[static_cast<std::size_t>(TargetIndex(T, Extra))].rotation = Rand.RandomRotation();
		}
		std::vector<Transform> Out;
		std::vector<std::uint8_t> Written;
		REQUIRE(R.Solve(Frame, &Input, Out, &Written));
		const std::vector<Quat> C = ComponentRotations(T, Out);
		for (std::size_t I = 0; I < K.Names.size(); ++I)
		{
			const int J = Map[I];
			if (J < 0)
			{
				continue;
			}
			const Quat Delta = C[static_cast<std::size_t>(J)] * Conjugate(Tq[static_cast<std::size_t>(J)]);
			CHECK_MSG(RotDiffDeg(Delta, F * G[I] * Conjugate(F)) < 1e-6, K.Names[I]);
		}
		for (const std::string& Extra : A.ExtraBones)
		{
			const std::size_t J = static_cast<std::size_t>(TargetIndex(T, Extra));
			CHECK_EQ(Written[J], static_cast<std::uint8_t>(kWroteNothing));
			CHECK_NEAR(RotDiffDeg(Out[J].rotation, Input[J].rotation), 0.0, 1e-9);
		}
		// Segment directions with a direct mapped child follow the KiFive ones (conjugated by F).
		const std::vector<Vec3> X = ComponentPositions(T, Out);
		for (const char* Bone : {"upperarm_l", "lowerarm_r", "thigh_l", "calf_r", "clavicle_l"})
		{
			const std::size_t I = K.Idx(Bone);
			const std::size_t Child = static_cast<std::size_t>(R.SetupInfo()[I].direction_end);
			const Vec3 Want = Rotate(F * G[I], Normalized(K.RestLocal[Child]));
			const Vec3 Got = Normalized(X[static_cast<std::size_t>(Map[Child])] - X[static_cast<std::size_t>(Map[I])]);
			CHECK_MSG(VecDiff(Got, Want) < 1e-9, Bone);
		}
	}
}

// ------------------------------------------------------------------------------------------------
// (d) pelvis translation
// ------------------------------------------------------------------------------------------------
TEST_CASE(Retarget_D_PelvisTranslationScaledByHipHeight)
{
	const KiFive K;
	// A target 1.2x the size of KiFive, same axes and facing.
	TargetBuilder B;
	for (std::size_t I = 0; I < K.Names.size(); ++I)
	{
		B.Add(K.Names[I], K.Parents[I], K.RestGlobal[I] * 1.2, Quat::Identity());
	}
	const TargetSkeleton T = B.Build();
	const std::vector<int> Map = ResolveBoneMap(K.Names, T.names, {}, true);
	const std::size_t Pelvis = K.Idx("pelvis");

	HumanoidRetargeter R;
	REQUIRE(R.Configure(K.Source(), K.RestLocal, T, Map, Options()));
	CHECK_NEAR(R.SourceHipHeight(), 93.0, 1e-9);
	CHECK_NEAR(R.TargetHipHeight(), 93.0 * 1.2, 1e-9);
	CHECK_NEAR(R.PelvisScale(), 1.2, 1e-12);
	std::vector<Transform> Frame = K.RestFrame();
	Frame[Pelvis].translation = Vec3(12, -7, 90);
	std::vector<Transform> Out;
	std::vector<std::uint8_t> Written;
	REQUIRE(R.Solve(Frame, nullptr, Out, &Written));
	CHECK_NEAR(VecDiff(Out[Pelvis].translation, Vec3(12, -7, 90) * 1.2), 0.0, 1e-9);
	CHECK((Written[Pelvis] & kWroteTranslation) != 0u);
	// Other translations keep the target's proportions.
	const std::size_t Calf = K.Idx("calf_l");
	CHECK_NEAR(VecDiff(Out[Calf].translation, T.ref_local[Calf].translation), 0.0, 1e-12);

	// Override.
	Options Override;
	Override.pelvis_scale_override = 2.0;
	REQUIRE(R.Configure(K.Source(), K.RestLocal, T, Map, Override));
	REQUIRE(R.Solve(Frame, nullptr, Out));
	CHECK_NEAR(VecDiff(Out[Pelvis].translation, Vec3(24, -14, 180)), 0.0, 1e-9);

	// Translation off: the pelvis keeps its reference/input translation.
	Options Off;
	Off.translate_pelvis = false;
	REQUIRE(R.Configure(K.Source(), K.RestLocal, T, Map, Off));
	REQUIRE(R.Solve(Frame, nullptr, Out, &Written));
	CHECK_NEAR(VecDiff(Out[Pelvis].translation, T.ref_local[Pelvis].translation), 0.0, 1e-12);
	CHECK_EQ(Written[Pelvis] & kWroteTranslation, 0);

	// Facing +X target with arbitrary axes: the pelvis lands at F (s p) in component space.
	Rng Rand(5);
	const APoseTarget A = MakeAPoseTarget(K, Rand);
	const std::vector<int> MapA = ResolveBoneMap(K.Names, A.Target.names, A.Map, false);
	REQUIRE(R.Configure(K.Source(), K.RestLocal, A.Target, MapA, Options()));
	for (int Iter = 0; Iter < 10; ++Iter)
	{
		const std::vector<Transform> F2 = RandomFrame(K, Rand, 60.0);
		REQUIRE(R.Solve(F2, nullptr, Out));
		const std::vector<Vec3> X = ComponentPositions(A.Target, Out);
		const Vec3 Want = Rotate(R.Facing(), F2[Pelvis].translation * A.Scale);
		CHECK_NEAR(VecDiff(X[static_cast<std::size_t>(MapA[Pelvis])], Want), 0.0, 1e-9);
	}
}

// ------------------------------------------------------------------------------------------------
// Realistic target: UE5 Mannequin reference pose (A-pose) from docs/research/layouts.md 3.3
// ------------------------------------------------------------------------------------------------
TEST_CASE(Retarget_UE5MannequinReferencePose)
{
	struct Row
	{
		const char* Name;
		const char* Parent;
		double X, Y, Z;
	};
	// SKM_Manny reference pose, UE component space (cm), centre + left side; right = mirror.
	const Row Rows[] = {
		{"root", nullptr, 0.00, 0.00, 0.00}, {"pelvis", "root", 0.00, 2.28, 95.90},
		{"spine_01", "pelvis", 0.00, 2.05, 99.57}, {"spine_02", "spine_01", 0.00, 3.32, 106.24},
		{"spine_03", "spine_02", 0.00, 4.25, 113.42}, {"spine_04", "spine_03", 0.00, 3.72, 121.93},
		{"spine_05", "spine_04", 0.00, 0.53, 141.10}, {"neck_01", "spine_05", 0.00, -1.57, 152.80},
		{"neck_02", "neck_01", 0.00, -0.35, 157.77}, {"head", "neck_02", 0.00, 0.66, 162.58},
		{"clavicle_l", "spine_05", 1.43, -1.74, 146.30}, {"upperarm_l", "clavicle_l", 19.01, -2.56, 143.58},
		{"lowerarm_l", "upperarm_l", 35.01, -1.91, 120.89}, {"hand_l", "lowerarm_l", 47.77, 15.70, 104.47},
		{"thumb_01_l", "hand_l", 46.23, 18.50, 102.96}, {"thumb_02_l", "thumb_01_l", 45.19, 22.22, 100.91},
		{"thumb_03_l", "thumb_02_l", 45.05, 24.23, 98.57},
		{"index_metacarpal_l", "hand_l", 48.14, 19.70, 103.23}, {"index_01_l", "index_metacarpal_l", 50.53, 23.73, 99.68},
		{"index_02_l", "index_01_l", 50.99, 25.94, 96.28}, {"index_03_l", "index_02_l", 50.81, 26.93, 93.89},
		{"middle_metacarpal_l", "hand_l", 49.69, 18.13, 102.92}, {"middle_01_l", "middle_metacarpal_l", 52.65, 21.98, 99.22},
		{"middle_02_l", "middle_01_l", 52.97, 24.27, 94.60}, {"middle_03_l", "middle_02_l", 52.39, 24.88, 92.28},
		{"ring_metacarpal_l", "hand_l", 50.33, 17.13, 102.40}, {"ring_01_l", "ring_metacarpal_l", 53.69, 19.78, 98.72},
		{"ring_02_l", "ring_01_l", 54.47, 21.69, 94.19}, {"ring_03_l", "ring_02_l", 54.15, 22.25, 92.01},
		{"pinky_metacarpal_l", "hand_l", 50.95, 16.07, 101.90}, {"pinky_01_l", "pinky_metacarpal_l", 53.54, 17.63, 97.97},
		{"pinky_02_l", "pinky_01_l", 54.55, 18.76, 94.47}, {"pinky_03_l", "pinky_02_l", 54.36, 19.20, 92.48},
		{"thigh_l", "pelvis", 9.97, 2.54, 93.54}, {"calf_l", "thigh_l", 12.33, 2.60, 50.27},
		{"foot_l", "calf_l", 14.09, -0.99, 8.24}, {"ball_l", "foot_l", 15.78, 13.93, 0.75},
	};
	TargetBuilder B;
	Rng Rand(1);
	for (const Row& Rw : Rows)
	{
		B.Add(Rw.Name, Rw.Parent ? B.Find(Rw.Parent) : -1, Vec3(Rw.X, Rw.Y, Rw.Z), Rand.RandomRotation());
	}
	for (const Row& Rw : Rows)
	{
		const std::string N = Rw.Name;
		if (N.size() > 2 && N.compare(N.size() - 2, 2, "_l") == 0)
		{
			std::string P = Rw.Parent;
			if (P.size() > 2 && P.compare(P.size() - 2, 2, "_l") == 0)
			{
				P = P.substr(0, P.size() - 2) + "_r";
			}
			B.Add(N.substr(0, N.size() - 2) + "_r", B.Find(P), Vec3(-Rw.X, Rw.Y, Rw.Z), Rand.RandomRotation());
		}
	}
	const TargetSkeleton T = B.Build();
	const KiFive K;
	std::vector<std::string> Warnings;
	const std::vector<int> Map = ResolveBoneMap(K.Names, T.names, {}, true, &Warnings);
	for (int M : Map)
	{
		CHECK(M >= 0);  // all 64 KiFive bones exist on Manny
	}
	HumanoidRetargeter R;
	REQUIRE(R.Configure(K.Source(), K.RestLocal, T, Map, Options()));
	CHECK_NEAR(R.FacingYawDeg(), 0.0, 1e-9);  // Manny faces +Y like KiFive
	CHECK(R.PelvisScale() > 0.99 && R.PelvisScale() < 1.06);
	// Manny's A-pose: the clavicle is raised 9.2 deg to KiFive's horizontal one, then the upper arm
	// (54.8 deg below horizontal in the reference pose) has 46.2 deg left to go; the elbow is bent 39 deg.
	CHECK_NEAR(R.SetupInfo()[K.Idx("clavicle_l")].swing_deg, 9.18, 0.05);
	CHECK_NEAR(R.SetupInfo()[K.Idx("upperarm_l")].swing_deg, 46.17, 0.05);
	CHECK_NEAR(R.SetupInfo()[K.Idx("lowerarm_l")].swing_deg, 38.99, 0.05);
	// Palms are already roughly down after the swings: a moderate forearm twist, a tiny hand residual.
	CHECK(std::fabs(R.SetupInfo()[K.Idx("lowerarm_l")].twist_deg) < 30.0);
	CHECK(std::fabs(R.SetupInfo()[K.Idx("hand_l")].twist_deg) < 3.0);
	CHECK_NEAR(R.SetupInfo()[K.Idx("lowerarm_l")].twist_deg, -R.SetupInfo()[K.Idx("lowerarm_r")].twist_deg, 1e-6);  // mirror
	CHECK_NEAR(R.TargetHipHeight(), 95.88, 0.05);

	std::vector<Transform> Out;
	REQUIRE(R.Solve(K.RestFrame(), nullptr, Out));
	const std::vector<Vec3> X = ComponentPositions(T, Out);
	// Every swung bone points along its KiFive rest direction.
	for (std::size_t I = 0; I < K.Names.size(); ++I)
	{
		const int E = R.SetupInfo()[I].direction_end;
		if (E < 0)
		{
			continue;
		}
		const Vec3 Want = Normalized(K.RestGlobal[static_cast<std::size_t>(E)] - K.RestGlobal[I]);
		const Vec3 Got = Normalized(X[static_cast<std::size_t>(Map[static_cast<std::size_t>(E)])] - X[static_cast<std::size_t>(Map[I])]);
		CHECK_MSG(VecDiff(Got, Want) < 1e-9, K.Names[I] + " " + VecStr(Got) + " vs " + VecStr(Want));
	}
	// Palms down: across-palm vector perpendicular to the hand axis is horizontal.
	for (const char* Side : {"_l", "_r"})
	{
		const std::string S = Side;
		const Vec3 Axis = Normalized(X[static_cast<std::size_t>(Map[K.Idx("middle_01" + S)])] - X[static_cast<std::size_t>(Map[K.Idx("hand" + S)])]);
		const Vec3 Across = Normalized(RejectFrom(X[static_cast<std::size_t>(Map[K.Idx("pinky_01" + S)])] -
			X[static_cast<std::size_t>(Map[K.Idx("index_01" + S)])], Axis));
		CHECK_NEAR(Across.z, 0.0, 1e-9);
		CHECK(Across.y < -0.9);  // index in front (+Y), pinky behind
	}
	// The pelvis follows the KiFive pelvis, scaled.
	CHECK_NEAR(X[static_cast<std::size_t>(Map[K.Idx("pelvis")])].z, 95.0 * R.PelvisScale(), 1e-9);
}

// ------------------------------------------------------------------------------------------------
// Mapping, options and edge cases
// ------------------------------------------------------------------------------------------------
TEST_CASE(Retarget_ResolveBoneMap)
{
	const std::vector<std::string> Src = {"root", "pelvis", "spine_01", "thigh_l", "thigh_r", "extra"};
	const std::vector<std::string> Tgt = {"Root", "Hips", "Spine", "LeftUpLeg", "RightUpLeg", "pelvis"};
	std::vector<std::string> W;
	// By name only (case-insensitive): root -> Root, pelvis -> pelvis.
	std::vector<int> M = ResolveBoneMap(Src, Tgt, {}, true, &W);
	CHECK_EQ(M[0], 0);
	CHECK_EQ(M[1], 5);
	CHECK_EQ(M[2], -1);
	// Explicit entries win, empty target = unmapped, missing target = warning.
	W.clear();
	M = ResolveBoneMap(Src, Tgt,
		{{"pelvis", "hips"}, {"spine_01", "Spine"}, {"thigh_l", "LeftUpLeg"}, {"thigh_r", "RightUpLeg"}, {"root", ""},
			{"extra", "DoesNotExist"}},
		true, &W);
	CHECK_EQ(M[0], -1);
	CHECK_EQ(M[1], 1);
	CHECK_EQ(M[2], 2);
	CHECK_EQ(M[3], 3);
	CHECK_EQ(M[4], 4);
	CHECK_EQ(M[5], -1);
	CHECK_EQ(W.size(), static_cast<std::size_t>(1));
	// Without auto-mapping only explicit entries count.
	M = ResolveBoneMap(Src, Tgt, {{"thigh_l", "LeftUpLeg"}}, false);
	CHECK_EQ(M[1], -1);
	CHECK_EQ(M[3], 3);
	// Injective: the second claim of a target bone is dropped.
	W.clear();
	M = ResolveBoneMap(Src, Tgt, {{"spine_01", "Hips"}, {"pelvis", "Hips"}}, false, &W);
	CHECK_EQ(M[1], 1);
	CHECK_EQ(M[2], -1);
	CHECK_EQ(W.size(), static_cast<std::size_t>(1));
}

TEST_CASE(Retarget_ConfigureRejectsInvalidInput)
{
	const KiFive K;
	TargetSkeleton T;
	T.names = {"a", "b"};
	T.parents = {-1, 0};
	T.ref_local.resize(2);
	HumanoidRetargeter R;
	std::string Error;
	std::vector<int> Map(K.Names.size(), -1);
	CHECK(R.Configure(K.Source(), K.RestLocal, T, Map, Options(), &Error));  // nothing mapped is valid
	CHECK(!R.Configure(K.Source(), std::vector<Vec3>(3), T, Map, Options(), &Error));
	CHECK(!Error.empty());
	CHECK(!R.IsConfigured());
	TargetSkeleton Bad = T;
	Bad.parents = {1, -1};  // parent after child
	CHECK(!R.Configure(K.Source(), K.RestLocal, Bad, Map, Options(), &Error));
	Map[0] = 5;  // out of range
	CHECK(!R.Configure(K.Source(), K.RestLocal, T, Map, Options(), &Error));
	std::vector<Transform> Out;
	CHECK(!R.Solve(K.RestFrame(), nullptr, Out));  // not configured
	Map[0] = 0;
	REQUIRE(R.Configure(K.Source(), K.RestLocal, T, Map, Options(), &Error));
	CHECK(!R.Solve(std::vector<Transform>(3), nullptr, Out));  // wrong frame size
	std::vector<Transform> WrongInput(5);
	CHECK(!R.Solve(K.RestFrame(), &WrongInput, Out));
	// No legs mapped -> no facing pair, no hip height: warnings, scale 1.
	CHECK(!R.Warnings().empty());
	CHECK_NEAR(R.PelvisScale(), 1.0, 0.0);
}

TEST_CASE(Retarget_KeepReferenceDirectionAndRestChange)
{
	const KiFive K;
	Rng Rand(77);
	const APoseTarget A = MakeAPoseTarget(K, Rand);
	const std::vector<int> Map = ResolveBoneMap(K.Names, A.Target.names, A.Map, false);
	Options Opt;
	Opt.keep_reference_direction = {"clavicle_l", "UPPERARM_L"};
	HumanoidRetargeter R;
	REQUIRE(R.Configure(K.Source(), K.RestLocal, A.Target, Map, Opt));
	const std::size_t Clav = static_cast<std::size_t>(Map[K.Idx("clavicle_l")]);
	const std::size_t Upper = static_cast<std::size_t>(Map[K.Idx("upperarm_l")]);
	CHECK_EQ(R.SetupInfo()[K.Idx("upperarm_l")].direction_end, -1);
	CHECK_NEAR(RotDiffDeg(R.TposedLocal()[Upper].rotation, A.Target.ref_local[Upper].rotation), 0.0, 1e-9);
	CHECK_NEAR(RotDiffDeg(R.TposedLocal()[Clav].rotation, A.Target.ref_local[Clav].rotation), 0.0, 1e-9);
	// The right arm is still T-posed.
	CHECK_NEAR(R.SetupInfo()[K.Idx("upperarm_r")].swing_deg, 45.0, 1e-6);

	// Rest translation change detection (e.g. the hub switched to "actor" proportions).
	std::vector<Transform> Frame = K.RestFrame();
	CHECK(!R.RestTranslationsChanged(Frame, 0.05));
	Frame[K.Idx("pelvis")].translation = Vec3(50, 50, 80);  // live root motion: ignored
	CHECK(!R.RestTranslationsChanged(Frame, 0.05));
	Frame[K.Idx("calf_l")].translation.z -= 3.0;
	CHECK(R.RestTranslationsChanged(Frame, 0.05));
}
