// KiFiveRetarget.cpp - humanoid retarget, see KiFiveRetarget.h for the math.
#include "KiFiveRetarget.h"

#include "KiFiveWire.h"

#include <cmath>
#include <unordered_map>

namespace kifive
{
namespace retarget
{
namespace retarget_detail
{

using NameLookup = std::unordered_map<std::string, int>;

NameLookup BuildLookup(const std::vector<std::string>& Names)
{
	NameLookup Lookup;
	Lookup.reserve(Names.size() * 2u);
	for (std::size_t I = 0; I < Names.size(); ++I)
	{
		// First occurrence wins (FName-equal duplicates cannot both be addressed by name anyway).
		Lookup.emplace(wire::AsciiLower(Names[I]), static_cast<int>(I));
	}
	return Lookup;
}

int Find(const NameLookup& Lookup, const std::string& Name)
{
	const auto It = Lookup.find(wire::AsciiLower(Name));
	return It == Lookup.end() ? -1 : It->second;
}

/** Parents are -1 or an earlier index. */
bool ParentsValid(const std::vector<int>& Parents)
{
	for (std::size_t I = 0; I < Parents.size(); ++I)
	{
		const int P = Parents[I];
		if (P < -1 || (P >= 0 && static_cast<std::size_t>(P) >= I))
		{
			return false;
		}
	}
	return true;
}

/** True when Ancestor is a strict ancestor of Node (requires valid parents, so it terminates). */
bool IsStrictDescendant(const std::vector<int>& Parents, int Node, int Ancestor)
{
	if (Node < 0 || Ancestor < 0)
	{
		return false;
	}
	int P = Parents[static_cast<std::size_t>(Node)];
	while (P >= 0)
	{
		if (P == Ancestor)
		{
			return true;
		}
		P = Parents[static_cast<std::size_t>(P)];
	}
	return false;
}

/** Preferred direction ends for KiFive bones with several children (first mapped one wins). */
struct PreferredEnds
{
	const char* Bone;
	const char* Ends[6];
};

const PreferredEnds kPreferredEnds[] = {
	{"pelvis", {"spine_01", "spine_02", "spine_03", "spine_04", "spine_05", nullptr}},
	{"spine_05", {"neck_01", "neck_02", "head", nullptr, nullptr, nullptr}},
	{"hand_l", {"middle_01_l", "ring_01_l", "index_01_l", "pinky_01_l", "middle_metacarpal_l", nullptr}},
	{"hand_r", {"middle_01_r", "ring_01_r", "index_01_r", "pinky_01_r", "middle_metacarpal_r", nullptr}},
};

/** Left/right pairs used for facing detection, in order of preference. */
const char* const kFacingPairs[][2] = {
	{"thigh_l", "thigh_r"},
	{"upperarm_l", "upperarm_r"},
	{"clavicle_l", "clavicle_r"},
	{"foot_l", "foot_r"},
};

/** Leg bones whose lowest point defines the floor for the hip height. */
const char* const kLegBones[] = {"thigh_l", "calf_l", "foot_l", "ball_l", "thigh_r", "calf_r", "foot_r", "ball_r"};

}  // namespace retarget_detail

std::vector<TwistHint> DefaultTwistHints()
{
	return {
		{"lowerarm_l", "index_01_l", "pinky_01_l"},
		{"hand_l", "index_01_l", "pinky_01_l"},
		{"lowerarm_r", "index_01_r", "pinky_01_r"},
		{"hand_r", "index_01_r", "pinky_01_r"},
	};
}

std::vector<std::string> DefaultKeepReferenceDirection()
{
	return {"index_metacarpal_l", "middle_metacarpal_l", "ring_metacarpal_l", "pinky_metacarpal_l",
		"index_metacarpal_r", "middle_metacarpal_r", "ring_metacarpal_r", "pinky_metacarpal_r"};
}

std::vector<int> ResolveBoneMap(const std::vector<std::string>& SourceNames, const std::vector<std::string>& TargetNames,
	const std::vector<BoneMapEntry>& Map, bool bMapUnlistedByName, std::vector<std::string>* Warnings)
{
	using namespace retarget_detail;
	const NameLookup TargetLookup = BuildLookup(TargetNames);
	std::unordered_map<std::string, std::string> Explicit;
	for (const BoneMapEntry& Entry : Map)
	{
		const std::string Key = wire::AsciiLower(Entry.source);
		if (Explicit.count(Key) != 0u && Warnings != nullptr)
		{
			Warnings->push_back("bone map lists '" + Entry.source + "' more than once; the last entry wins");
		}
		Explicit[Key] = Entry.target;
	}

	std::vector<int> Result(SourceNames.size(), -1);
	std::vector<int> ClaimedBy(TargetNames.size(), -1);
	for (std::size_t I = 0; I < SourceNames.size(); ++I)
	{
		int Target = -1;
		const auto It = Explicit.find(wire::AsciiLower(SourceNames[I]));
		if (It != Explicit.end())
		{
			if (!It->second.empty())
			{
				Target = Find(TargetLookup, It->second);
				if (Target < 0 && Warnings != nullptr)
				{
					Warnings->push_back("target bone '" + It->second + "' (for '" + SourceNames[I] + "') not found");
				}
			}
		}
		else if (bMapUnlistedByName)
		{
			Target = Find(TargetLookup, SourceNames[I]);
		}
		if (Target >= 0)
		{
			const std::size_t T = static_cast<std::size_t>(Target);
			if (ClaimedBy[T] >= 0)
			{
				if (Warnings != nullptr)
				{
					Warnings->push_back("target bone '" + TargetNames[T] + "' is mapped from both '" +
						SourceNames[static_cast<std::size_t>(ClaimedBy[T])] + "' and '" + SourceNames[I] + "'; keeping the first");
				}
				Target = -1;
			}
			else
			{
				ClaimedBy[T] = static_cast<int>(I);
			}
		}
		Result[I] = Target;
	}
	return Result;
}

void ComputeComponentSpace(const std::vector<int>& Parents, const std::vector<Transform>& Local, std::vector<Transform>& OutComponent)
{
	OutComponent.resize(Local.size());
	for (std::size_t I = 0; I < Local.size(); ++I)
	{
		const int P = I < Parents.size() ? Parents[I] : -1;
		if (P < 0 || static_cast<std::size_t>(P) >= I)
		{
			OutComponent[I] = Transform(Normalized(Local[I].rotation), Local[I].translation);
		}
		else
		{
			const Transform& Parent = OutComponent[static_cast<std::size_t>(P)];
			OutComponent[I] = Transform(Normalized(Parent.rotation * Local[I].rotation),
				Parent.translation + Rotate(Parent.rotation, Local[I].translation));
		}
	}
}

void HumanoidRetargeter::Reset()
{
	*this = HumanoidRetargeter();
}

bool HumanoidRetargeter::Configure(const SourceSkeleton& Source, const std::vector<Vec3>& SourceRestLocalTranslations,
	const TargetSkeleton& Target, const std::vector<int>& SourceToTargetMap, const Options& Opt, std::string* Error)
{
	using namespace retarget_detail;
	Reset();
	auto Fail = [Error](const std::string& Message) {
		if (Error != nullptr)
		{
			*Error = Message;
		}
		return false;
	};

	const std::size_t Ns = Source.names.size();
	const std::size_t Nt = Target.names.size();
	if (Source.parents.size() != Ns || SourceRestLocalTranslations.size() != Ns || SourceToTargetMap.size() != Ns)
	{
		return Fail("source skeleton arrays have inconsistent sizes");
	}
	if (Target.parents.size() != Nt || Target.ref_local.size() != Nt)
	{
		return Fail("target skeleton arrays have inconsistent sizes");
	}
	if (!ParentsValid(Source.parents))
	{
		return Fail("source skeleton: a parent does not precede its child");
	}
	if (!ParentsValid(Target.parents))
	{
		return Fail("target skeleton: a parent does not precede its child");
	}
	for (int T : SourceToTargetMap)
	{
		if (T < -1 || (T >= 0 && static_cast<std::size_t>(T) >= Nt))
		{
			return Fail("bone mapping refers to a target bone out of range");
		}
	}

	SrcParents = Source.parents;
	TgtParents = Target.parents;
	TgtRefLocal = Target.ref_local;
	for (Transform& T : TgtRefLocal)
	{
		T.rotation = Normalized(T.rotation);
	}
	// Enforce an injective mapping (one target bone driven by at most one source bone).
	SrcToTgt.assign(Ns, -1);
	TgtToSrc.assign(Nt, -1);
	for (std::size_t I = 0; I < Ns; ++I)
	{
		const int T = SourceToTargetMap[I];
		if (T < 0)
		{
			continue;
		}
		if (TgtToSrc[static_cast<std::size_t>(T)] >= 0)
		{
			ConfigWarnings.push_back("target bone '" + Target.names[static_cast<std::size_t>(T)] + "' mapped twice; '" +
				Source.names[I] + "' ignored");
			continue;
		}
		SrcToTgt[I] = T;
		TgtToSrc[static_cast<std::size_t>(T)] = static_cast<int>(I);
	}

	const NameLookup SrcLookup = BuildLookup(Source.names);
	auto Src = [&SrcLookup](const std::string& Name) { return Find(SrcLookup, Name); };

	SourcePelvisIndex = Src(Opt.pelvis_bone);
	RestTranslationsUsed = SourceRestLocalTranslations;
	SrcLiveTranslation.assign(Ns, 0);
	for (std::size_t I = 0; I < Ns; ++I)
	{
		if (SrcParents[I] < 0)
		{
			SrcLiveTranslation[I] = 1;
		}
	}
	if (SourcePelvisIndex >= 0)
	{
		SrcLiveTranslation[static_cast<std::size_t>(SourcePelvisIndex)] = 1;
	}

	// KiFive rest positions: rest rotations are identity, so positions are sums of local offsets.
	std::vector<Vec3> RestPos(Ns);
	std::vector<std::vector<int>> SrcChildren(Ns);
	for (std::size_t I = 0; I < Ns; ++I)
	{
		const int P = SrcParents[I];
		RestPos[I] = P < 0 ? SourceRestLocalTranslations[I] : RestPos[static_cast<std::size_t>(P)] + SourceRestLocalTranslations[I];
		if (P >= 0)
		{
			SrcChildren[static_cast<std::size_t>(P)].push_back(static_cast<int>(I));
		}
	}

	std::vector<Transform> RefComp;
	ComputeComponentSpace(TgtParents, TgtRefLocal, RefComp);

	// ---- facing --------------------------------------------------------------------------------
	double YawRad = 0.0;
	if (Opt.facing_mode == FacingMode::Fixed)
	{
		YawRad = Opt.facing_yaw_deg * kDegToRad;
	}
	else
	{
		bool bFound = false;
		for (const auto& Pair : kFacingPairs)
		{
			const int L = Src(Pair[0]);
			const int R = Src(Pair[1]);
			if (L < 0 || R < 0)
			{
				continue;
			}
			const int TL = SrcToTgt[static_cast<std::size_t>(L)];
			const int TR = SrcToTgt[static_cast<std::size_t>(R)];
			if (TL < 0 || TR < 0)
			{
				continue;
			}
			Vec3 LateralSrc = RestPos[static_cast<std::size_t>(L)] - RestPos[static_cast<std::size_t>(R)];
			Vec3 LateralTgt = RefComp[static_cast<std::size_t>(TL)].translation - RefComp[static_cast<std::size_t>(TR)].translation;
			LateralSrc.z = 0.0;
			LateralTgt.z = 0.0;
			if (Length(LateralSrc) < 0.5 || Length(LateralTgt) < 0.5)
			{
				continue;
			}
			YawRad = std::atan2(Cross(LateralSrc, LateralTgt).z, Dot(LateralSrc, LateralTgt));
			bFound = true;
			break;
		}
		if (!bFound)
		{
			ConfigWarnings.push_back("facing: no mapped left/right bone pair; assuming the target faces +Y like KiFive");
		}
		if (Opt.facing_snap_deg > 0.0)
		{
			const double Deg = YawRad * kRadToDeg;
			const double Nearest = 90.0 * std::round(Deg / 90.0);
			if (std::fabs(Deg - Nearest) <= Opt.facing_snap_deg)
			{
				YawRad = Nearest * kDegToRad;
			}
		}
	}
	// Normalise to (-180, 180].
	FacingYaw = std::remainder(YawRad * kRadToDeg, 360.0);
	if (FacingYaw <= -180.0)
	{
		FacingYaw += 360.0;
	}
	FacingRotation = YawRotation(FacingYaw * kDegToRad);

	// ---- T-pose of the target reference pose ---------------------------------------------------
	std::vector<std::uint8_t> Keep(Ns, 0);
	for (const std::string& Name : Opt.keep_reference_direction)
	{
		const int I = Src(Name);
		if (I >= 0)
		{
			Keep[static_cast<std::size_t>(I)] = 1;
		}
	}

	// Candidate direction ends of a KiFive bone.
	auto Candidates = [&](std::size_t I) {
		std::vector<int> Out;
		const std::string Lower = wire::AsciiLower(Source.names[I]);
		for (const PreferredEnds& Pref : kPreferredEnds)
		{
			if (Lower == Pref.Bone)
			{
				for (const char* End : Pref.Ends)
				{
					if (End == nullptr)
					{
						break;
					}
					const int E = Src(End);
					if (E >= 0)
					{
						Out.push_back(E);
					}
				}
				return Out;
			}
		}
		// Single-child chain: child, grand-child, ... while each bone has exactly one child.
		std::size_t Node = I;
		while (SrcChildren[Node].size() == 1u)
		{
			const int Child = SrcChildren[Node][0];
			Out.push_back(Child);
			Node = static_cast<std::size_t>(Child);
		}
		return Out;
	};

	TposeLocal = TgtRefLocal;
	TposeRot.assign(Nt, Quat::Identity());
	TposePos.assign(Nt, Vec3());
	Setup.assign(Ns, BoneSetupInfo());

	// Position of target bone K (a strict descendant of J) given the current pose of J and the
	// not-yet-processed (reference) locals of the bones between them.
	std::vector<int> Path;
	auto PosBelow = [&](std::size_t J, int K) {
		Path.clear();
		for (int N = K; N >= 0 && static_cast<std::size_t>(N) != J; N = TgtParents[static_cast<std::size_t>(N)])
		{
			Path.push_back(N);
		}
		Transform T(TposeRot[J], TposePos[J]);
		for (auto It = Path.rbegin(); It != Path.rend(); ++It)
		{
			T = Compose(T, TposeLocal[static_cast<std::size_t>(*It)]);
		}
		return T.translation;
	};

	for (std::size_t J = 0; J < Nt; ++J)
	{
		const int P = TgtParents[J];
		if (P < 0)
		{
			TposeRot[J] = TposeLocal[J].rotation;
			TposePos[J] = TposeLocal[J].translation;
		}
		else
		{
			const std::size_t Pi = static_cast<std::size_t>(P);
			TposeRot[J] = Normalized(TposeRot[Pi] * TposeLocal[J].rotation);
			TposePos[J] = TposePos[Pi] + Rotate(TposeRot[Pi], TposeLocal[J].translation);
		}

		const int SI = TgtToSrc[J];
		if (SI < 0)
		{
			continue;
		}
		const std::size_t I = static_cast<std::size_t>(SI);
		Setup[I].target = static_cast<int>(J);
		if (SrcParents[I] < 0 || Keep[I] != 0u)
		{
			continue;  // never swing roots (their child offset is root motion, not a rest direction)
		}

		int End = -1;
		for (int E : Candidates(I))
		{
			const int TE = SrcToTgt[static_cast<std::size_t>(E)];
			if (TE < 0 || !IsStrictDescendant(TgtParents, TE, static_cast<int>(J)) ||
				!IsStrictDescendant(SrcParents, E, static_cast<int>(I)))
			{
				continue;
			}
			if (Length(RestPos[static_cast<std::size_t>(E)] - RestPos[I]) < 1e-3 || Length(PosBelow(J, TE) - TposePos[J]) < 1e-3)
			{
				continue;
			}
			End = E;
			break;
		}
		if (End < 0)
		{
			continue;
		}

		const Vec3 Desired = Normalized(Rotate(FacingRotation, RestPos[static_cast<std::size_t>(End)] - RestPos[I]));
		const Vec3 Current = PosBelow(J, SrcToTgt[static_cast<std::size_t>(End)]) - TposePos[J];
		TposeRot[J] = Normalized(FromTo(Current, Desired) * TposeRot[J]);
		Setup[I].direction_end = End;
		Setup[I].swing_deg = AngleBetween(Current, Desired) * kRadToDeg;

		if (Opt.align_twist)
		{
			for (const TwistHint& Hint : Opt.twist_hints)
			{
				if (!wire::AsciiIEquals(Hint.bone, Source.names[I]))
				{
					continue;
				}
				const int A = Src(Hint.from);
				const int B = Src(Hint.to);
				if (A < 0 || B < 0)
				{
					continue;
				}
				const int TA = SrcToTgt[static_cast<std::size_t>(A)];
				const int TB = SrcToTgt[static_cast<std::size_t>(B)];
				if (TA < 0 || TB < 0 || !IsStrictDescendant(TgtParents, TA, static_cast<int>(J)) ||
					!IsStrictDescendant(TgtParents, TB, static_cast<int>(J)))
				{
					continue;
				}
				const Vec3 AcrossTgt = PosBelow(J, TB) - PosBelow(J, TA);
				const Vec3 AcrossSrc = Rotate(FacingRotation, RestPos[static_cast<std::size_t>(B)] - RestPos[static_cast<std::size_t>(A)]);
				const Vec3 PerpTgt = RejectFrom(AcrossTgt, Desired);
				const Vec3 PerpSrc = RejectFrom(AcrossSrc, Desired);
				// Only meaningful when the across vectors are far from parallel to the bone axis.
				if (Length(AcrossTgt) < 1e-3 || Length(AcrossSrc) < 1e-3 || Length(PerpTgt) < 0.25 * Length(AcrossTgt) ||
					Length(PerpSrc) < 0.25 * Length(AcrossSrc))
				{
					continue;
				}
				const double Angle = SignedAngleAbout(PerpTgt, PerpSrc, Desired);
				TposeRot[J] = Normalized(FromAxisAngle(Desired, Angle) * TposeRot[J]);
				Setup[I].twisted = true;
				Setup[I].twist_deg = Angle * kRadToDeg;
				break;
			}
		}

		TposeLocal[J].rotation = P < 0 ? TposeRot[J] : Normalized(Conjugate(TposeRot[static_cast<std::size_t>(P)]) * TposeRot[J]);
	}

	// ---- pelvis translation scale (hip-height ratio, measured in the T-pose) --------------------
	if (SourcePelvisIndex >= 0)
	{
		TargetPelvisIndex = SrcToTgt[static_cast<std::size_t>(SourcePelvisIndex)];
	}
	SourceHip = 0.0;
	TargetHip = 0.0;
	if (SourcePelvisIndex >= 0 && TargetPelvisIndex >= 0)
	{
		bool bAny = false;
		double MinSrc = 0.0;
		double MinTgt = 0.0;
		for (const char* Leg : kLegBones)
		{
			const int I = Src(Leg);
			if (I < 0 || SrcToTgt[static_cast<std::size_t>(I)] < 0)
			{
				continue;
			}
			const double Zs = RestPos[static_cast<std::size_t>(I)].z;
			const double Zt = TposePos[static_cast<std::size_t>(SrcToTgt[static_cast<std::size_t>(I)])].z;
			MinSrc = bAny ? std::fmin(MinSrc, Zs) : Zs;
			MinTgt = bAny ? std::fmin(MinTgt, Zt) : Zt;
			bAny = true;
		}
		if (bAny)
		{
			SourceHip = RestPos[static_cast<std::size_t>(SourcePelvisIndex)].z - MinSrc;
			TargetHip = TposePos[static_cast<std::size_t>(TargetPelvisIndex)].z - MinTgt;
		}
	}
	if (Opt.pelvis_scale_override > 0.0)
	{
		PelvisTranslationScale = Opt.pelvis_scale_override;
	}
	else if (SourceHip > 1.0 && TargetHip > 1.0)
	{
		PelvisTranslationScale = TargetHip / SourceHip;
	}
	else
	{
		PelvisTranslationScale = 1.0;
		if (Opt.translate_pelvis)
		{
			ConfigWarnings.push_back("hip height: legs not mapped; pelvis translation is not scaled");
		}
	}
	bTranslatePelvis = Opt.translate_pelvis && SourcePelvisIndex >= 0 && TargetPelvisIndex >= 0;

	ScratchSrcRot.resize(Ns);
	ScratchSrcPos.resize(Ns);
	ScratchTgtRot.resize(Nt);
	ScratchTgtPos.resize(Nt);
	bConfigured = true;
	return true;
}

bool HumanoidRetargeter::Solve(const std::vector<Transform>& SourceLocal, const std::vector<Transform>* TargetInputLocal,
	std::vector<Transform>& OutLocal, std::vector<std::uint8_t>* OutWritten)
{
	const std::size_t Ns = SrcParents.size();
	const std::size_t Nt = TgtParents.size();
	if (!bConfigured || SourceLocal.size() != Ns || (TargetInputLocal != nullptr && TargetInputLocal->size() != Nt))
	{
		return false;
	}

	// KiFive forward kinematics: component rotations G (= rotation from rest) and positions.
	for (std::size_t I = 0; I < Ns; ++I)
	{
		const Quat Q = Normalized(SourceLocal[I].rotation);
		const int P = SrcParents[I];
		if (P < 0)
		{
			ScratchSrcRot[I] = Q;
			ScratchSrcPos[I] = SourceLocal[I].translation;
		}
		else
		{
			const std::size_t Pi = static_cast<std::size_t>(P);
			ScratchSrcRot[I] = Normalized(ScratchSrcRot[Pi] * Q);
			ScratchSrcPos[I] = ScratchSrcPos[Pi] + Rotate(ScratchSrcRot[Pi], SourceLocal[I].translation);
		}
	}

	const Quat FacingInv = Conjugate(FacingRotation);
	OutLocal.resize(Nt);
	if (OutWritten != nullptr)
	{
		OutWritten->assign(Nt, kWroteNothing);
	}
	for (std::size_t J = 0; J < Nt; ++J)
	{
		const int P = TgtParents[J];
		const Transform& In = TargetInputLocal != nullptr ? (*TargetInputLocal)[J] : TgtRefLocal[J];
		Transform Out = In;
		std::uint8_t Flags = kWroteNothing;
		const Quat ParentRot = P < 0 ? Quat::Identity() : ScratchTgtRot[static_cast<std::size_t>(P)];
		const Vec3 ParentPos = P < 0 ? Vec3() : ScratchTgtPos[static_cast<std::size_t>(P)];

		Quat Component;
		const int I = TgtToSrc[J];
		if (I >= 0)
		{
			// component_rot(target) = (F * G_kifive * F^-1) * Tposed component rotation
			Component = Normalized(FacingRotation * ScratchSrcRot[static_cast<std::size_t>(I)] * FacingInv * TposeRot[J]);
			Out.rotation = Normalized(Conjugate(ParentRot) * Component);
			Flags = static_cast<std::uint8_t>(Flags | kWroteRotation);
		}
		else
		{
			Component = Normalized(ParentRot * In.rotation);
		}

		if (bTranslatePelvis && static_cast<int>(J) == TargetPelvisIndex)
		{
			const Vec3 Desired =
				Rotate(FacingRotation, ScratchSrcPos[static_cast<std::size_t>(SourcePelvisIndex)] * PelvisTranslationScale);
			Out.translation = InverseRotate(ParentRot, Desired - ParentPos);
			Flags = static_cast<std::uint8_t>(Flags | kWroteTranslation);
		}

		ScratchTgtRot[J] = Component;
		ScratchTgtPos[J] = ParentPos + Rotate(ParentRot, Out.translation);
		OutLocal[J] = Out;
		if (OutWritten != nullptr)
		{
			(*OutWritten)[J] = Flags;
		}
	}
	return true;
}

bool HumanoidRetargeter::RestTranslationsChanged(const std::vector<Transform>& SourceLocal, double ToleranceCm) const
{
	if (!bConfigured || SourceLocal.size() != RestTranslationsUsed.size())
	{
		return true;
	}
	for (std::size_t I = 0; I < SourceLocal.size(); ++I)
	{
		if (SrcLiveTranslation[I] != 0u)
		{
			continue;
		}
		if (Length(SourceLocal[I].translation - RestTranslationsUsed[I]) > ToleranceCm)
		{
			return true;
		}
	}
	return false;
}

}  // namespace retarget
}  // namespace kifive
