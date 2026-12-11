// test_math.cpp - KiFiveMath (Hamilton product, rotate, inverse, from-to, slerp, transforms) and the
// SPEC 2.1 world -> Unreal conversions + the SPEC 8 skeleton table.
#include "KiFiveMath.h"
#include "KiFiveSkeleton.h"
#include "kf_util.h"

using namespace kifive;
using kftest::Rng;
using kftest::RotDiffDeg;
using kftest::VecDiff;

TEST_CASE(Math_HamiltonProductAndRotate)
{
	const Quat I = Quat::Identity();
	const Quat Qi(1, 0, 0, 0);
	const Quat Qj(0, 1, 0, 0);
	const Quat Qk(0, 0, 1, 0);
	// i*j = k, j*k = i, k*i = j, i*i = -1
	const Quat Ij = Qi * Qj;
	CHECK_NEAR(Ij.z, 1.0, 1e-15);
	CHECK_NEAR(Ij.w, 0.0, 1e-15);
	const Quat Jk = Qj * Qk;
	CHECK_NEAR(Jk.x, 1.0, 1e-15);
	const Quat Ki = Qk * Qi;
	CHECK_NEAR(Ki.y, 1.0, 1e-15);
	const Quat Ii = Qi * Qi;
	CHECK_NEAR(Ii.w, -1.0, 1e-15);
	CHECK_NEAR(RotDiffDeg(I * Qi, Qi), 0.0, 1e-9);

	// +90 deg about +Z turns +X into +Y (Unreal positive yaw).
	const Quat Yaw = FromAxisAngle(Vec3(0, 0, 1), 0.5 * kPi);
	CHECK_NEAR(VecDiff(Rotate(Yaw, Vec3(1, 0, 0)), Vec3(0, 1, 0)), 0.0, 1e-12);
	// +90 about +X turns +Y into +Z; +90 about +Y turns +Z into +X.
	CHECK_NEAR(VecDiff(Rotate(FromAxisAngle(Vec3(1, 0, 0), 0.5 * kPi), Vec3(0, 1, 0)), Vec3(0, 0, 1)), 0.0, 1e-12);
	CHECK_NEAR(VecDiff(Rotate(FromAxisAngle(Vec3(0, 1, 0), 0.5 * kPi), Vec3(0, 0, 1)), Vec3(1, 0, 0)), 0.0, 1e-12);

	Rng R(7);
	for (int N = 0; N < 1000; ++N)
	{
		const Quat A = R.RandomRotation();
		const Quat B = R.RandomRotation();
		const Vec3 V(R.Range(-10, 10), R.Range(-10, 10), R.Range(-10, 10));
		// (a * b) v == a (b v)
		CHECK_NEAR(VecDiff(Rotate(A * B, V), Rotate(A, Rotate(B, V))), 0.0, 1e-10);
		// Rotations preserve length; inverse undoes.
		CHECK_NEAR(Length(Rotate(A, V)), Length(V), 1e-10);
		CHECK_NEAR(VecDiff(InverseRotate(A, Rotate(A, V)), V), 0.0, 1e-10);
		CHECK_NEAR(RotDiffDeg(A * Inverse(A), I), 0.0, 1e-6);
		// Inverse of a non-unit quaternion.
		const Quat S(A.x * 3, A.y * 3, A.z * 3, A.w * 3);
		const Quat P = S * Inverse(S);
		CHECK_NEAR(P.w, 1.0, 1e-12);
	}
	// Degenerate input never produces NaN.
	CHECK(IsFinite(Normalized(Quat(0, 0, 0, 0))));
	CHECK(IsFinite(Inverse(Quat(0, 0, 0, 0))));
	CHECK(IsFinite(Normalized(Vec3(0, 0, 0))));
	CHECK(IsFinite(FromAxisAngle(Vec3(0, 0, 0), 1.0)));
}

TEST_CASE(Math_FromTo)
{
	Rng R(11);
	for (int N = 0; N < 2000; ++N)
	{
		const Vec3 A(R.Range(-1, 1), R.Range(-1, 1), R.Range(-1, 1));
		const Vec3 B(R.Range(-1, 1), R.Range(-1, 1), R.Range(-1, 1));
		const Quat Q = FromTo(A, B);
		CHECK_NEAR(VecDiff(Rotate(Q, Normalized(A)), Normalized(B)), 0.0, 1e-10);
		// Shortest arc: rotation angle equals the angle between the vectors, axis perpendicular to both.
		CHECK_NEAR(AngleBetween(Q, Quat::Identity()), AngleBetween(A, B), 1e-9);
	}
	// Parallel, opposite, nearly opposite, zero.
	CHECK_NEAR(RotDiffDeg(FromTo(Vec3(1, 0, 0), Vec3(2, 0, 0)), Quat::Identity()), 0.0, 1e-9);
	for (const Vec3& A : {Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1), Vec3(1, 2, 3)})
	{
		const Quat Q = FromTo(A, -A);
		CHECK_NEAR(VecDiff(Rotate(Q, Normalized(A)), -Normalized(A)), 0.0, 1e-12);
		const Vec3 Almost = -A + Vec3(1e-7, -2e-7, 1e-7);
		CHECK_NEAR(VecDiff(Rotate(FromTo(A, Almost), Normalized(A)), Normalized(Almost)), 0.0, 1e-6);
	}
	CHECK_NEAR(RotDiffDeg(FromTo(Vec3(), Vec3(1, 0, 0)), Quat::Identity()), 0.0, 1e-12);
}

TEST_CASE(Math_SlerpAndAngles)
{
	const Quat A = Quat::Identity();
	const Quat B = FromAxisAngle(Vec3(0, 0, 1), kPi / 2);
	CHECK_NEAR(RotDiffDeg(Slerp(A, B, 0.0), A), 0.0, 1e-9);
	CHECK_NEAR(RotDiffDeg(Slerp(A, B, 1.0), B), 0.0, 1e-9);
	CHECK_NEAR(RotDiffDeg(Slerp(A, B, 0.5), FromAxisAngle(Vec3(0, 0, 1), kPi / 4)), 0.0, 1e-9);
	// Shortest path with a negated endpoint.
	const Quat NegB(-B.x, -B.y, -B.z, -B.w);
	CHECK_NEAR(RotDiffDeg(Slerp(A, NegB, 0.5), FromAxisAngle(Vec3(0, 0, 1), kPi / 4)), 0.0, 1e-9);
	// Nearly identical endpoints (linear branch).
	const Quat C = FromAxisAngle(Vec3(1, 0, 0), 1e-5);
	CHECK(IsFinite(Slerp(A, C, 0.3)));
	CHECK_NEAR(SignedAngleAbout(Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1)), kPi / 2, 1e-12);
	CHECK_NEAR(SignedAngleAbout(Vec3(0, 1, 0), Vec3(1, 0, 0), Vec3(0, 0, 1)), -kPi / 2, 1e-12);
	CHECK_NEAR(AngleBetween(Vec3(1, 0, 0), Vec3(-1, 1e-9, 0)), kPi, 1e-8);
}

TEST_CASE(Math_TransformCompose)
{
	Rng R(3);
	for (int N = 0; N < 500; ++N)
	{
		const Transform Parent(R.RandomRotation(), Vec3(R.Range(-50, 50), R.Range(-50, 50), R.Range(-50, 50)));
		const Transform Local(R.RandomRotation(), Vec3(R.Range(-50, 50), R.Range(-50, 50), R.Range(-50, 50)));
		const Vec3 P(R.Range(-5, 5), R.Range(-5, 5), R.Range(-5, 5));
		const Transform Global = Compose(Parent, Local);
		CHECK_NEAR(VecDiff(TransformPoint(Global, P), TransformPoint(Parent, TransformPoint(Local, P))), 0.0, 1e-9);
		const Transform Back = RelativeTo(Parent, Global);
		CHECK_NEAR(RotDiffDeg(Back.rotation, Local.rotation), 0.0, 1e-6);
		CHECK_NEAR(VecDiff(Back.translation, Local.translation), 0.0, 1e-9);
		const Transform Inv = InverseTransform(Global);
		CHECK_NEAR(VecDiff(TransformPoint(Inv, TransformPoint(Global, P)), P), 0.0, 1e-9);
		CHECK_NEAR(VecDiff(InverseTransformPoint(Global, TransformPoint(Global, P)), P), 0.0, 1e-9);
	}
}

TEST_CASE(Math_WorldToUnrealConversionIsConsistent)
{
	// SPEC 2.1: p_U = 100 (x, -y, z), q_U = (w, -x, y, -z). Rotating in W then converting must equal
	// converting then rotating in U (the conversion is a mirror, so this checks the quaternion rule).
	Rng R(5);
	for (int N = 0; N < 1000; ++N)
	{
		const Quat Qw = R.RandomRotation();
		const Vec3 Pw(R.Range(-2, 2), R.Range(-2, 2), R.Range(-2, 2));
		const Vec3 A = skeleton::WorldToUnrealPosition(Rotate(Qw, Pw));
		const Vec3 B = Rotate(skeleton::WorldToUnrealRotation(Qw), skeleton::WorldToUnrealPosition(Pw));
		CHECK_NEAR(VecDiff(A, B), 0.0, 1e-9);
	}
	// The KiFive character faces -Y_W, i.e. +Y_U; its left (+X_W) stays +X_U.
	CHECK_NEAR(VecDiff(skeleton::WorldToUnrealPosition(Vec3(0, -1, 0)), Vec3(0, 100, 0)), 0.0, 1e-12);
	CHECK_NEAR(VecDiff(skeleton::WorldToUnrealPosition(Vec3(1, 0, 0)), Vec3(100, 0, 0)), 0.0, 1e-12);
}

TEST_CASE(Skeleton_TableMatchesSpec)
{
	const auto& Names = skeleton::BoneNames();
	const auto& Parents = skeleton::BoneParents();
	const auto& Pos = skeleton::RestPositionsWorld();
	REQUIRE_EQ(Names.size(), skeleton::kNumBones);
	CHECK_EQ(Names[0], std::string("root"));
	CHECK_EQ(Parents[0], -1);
	for (std::size_t I = 1; I < Names.size(); ++I)
	{
		CHECK(Parents[I] >= 0 && static_cast<std::size_t>(Parents[I]) < I);
		for (std::size_t K = 0; K < I; ++K)
		{
			CHECK(Names[K] != Names[I]);
		}
	}
	// Mirror symmetry of the rest pose and the hierarchy (SPEC 8: _r mirrors _l with x -> -x).
	for (std::size_t I = 0; I < Names.size(); ++I)
	{
		const std::string& N = Names[I];
		if (N.size() > 2 && N.compare(N.size() - 2, 2, "_l") == 0)
		{
			const int R = skeleton::FindBone(N.substr(0, N.size() - 2) + "_r");
			REQUIRE(R >= 0);
			const Vec3 L = Pos[I];
			const Vec3 M = Pos[static_cast<std::size_t>(R)];
			CHECK_NEAR(L.x, -M.x, 1e-12);
			CHECK_NEAR(L.y, M.y, 1e-12);
			CHECK_NEAR(L.z, M.z, 1e-12);
			const std::string& PL = Names[static_cast<std::size_t>(Parents[I])];
			const std::string& PR = Names[static_cast<std::size_t>(Parents[static_cast<std::size_t>(R)])];
			if (PL.size() > 2 && PL.compare(PL.size() - 2, 2, "_l") == 0)
			{
				CHECK_EQ(PR, PL.substr(0, PL.size() - 2) + "_r");
			}
			else
			{
				CHECK_EQ(PR, PL);
			}
		}
	}
	// SPEC 8 parents.
	auto ParentOf = [&](const char* N) { return Names[static_cast<std::size_t>(Parents[static_cast<std::size_t>(skeleton::FindBone(N))])]; };
	CHECK_EQ(ParentOf("spine_01"), std::string("pelvis"));
	CHECK_EQ(ParentOf("thigh_l"), std::string("pelvis"));
	CHECK_EQ(ParentOf("neck_01"), std::string("spine_05"));
	CHECK_EQ(ParentOf("clavicle_r"), std::string("spine_05"));
	CHECK_EQ(ParentOf("thumb_01_l"), std::string("hand_l"));
	CHECK_EQ(ParentOf("ring_metacarpal_r"), std::string("hand_r"));
	CHECK_EQ(ParentOf("index_01_l"), std::string("index_metacarpal_l"));
	CHECK_EQ(ParentOf("ball_r"), std::string("foot_r"));
	// Rest local translations in Unreal cm: e.g. upperarm_l is 15 cm along +X from clavicle_l,
	// ball_l is 13 cm forward (+Y_U) and 7 cm down from foot_l.
	const auto Local = skeleton::RestLocalTranslationsUnreal();
	CHECK_NEAR(VecDiff(Local[static_cast<std::size_t>(skeleton::FindBone("upperarm_l"))], Vec3(15, 0, 0)), 0.0, 1e-9);
	CHECK_NEAR(VecDiff(Local[static_cast<std::size_t>(skeleton::FindBone("ball_l"))], Vec3(0, 13, -7)), 0.0, 1e-9);
	CHECK_NEAR(VecDiff(Local[static_cast<std::size_t>(skeleton::FindBone("pelvis"))], Vec3(0, 0, 95)), 0.0, 1e-9);
}
