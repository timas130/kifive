// KiFiveHumanoidRetargetAsset.cpp - Unreal glue around kifive::retarget::HumanoidRetargeter.
//
// Engine APIs (docs/research/ue-livelink.md 6.2), checked against the engine source of 5.5, 5.6 and
// 5.7: the ULiveLinkRetargetAsset virtuals; FBoneContainer::GetReferenceSkeleton /
// MakeCompactPoseIndex; FReferenceSkeleton::GetNum / GetBoneName / GetParentIndex / GetRefBonePose;
// FCompactPose::operator[]; FCompactPoseBoneIndex::GetInt (AnimationCore, BoneIndices.h);
// HashCombine / GetTypeHash. ULiveLinkRemapAsset::BuildPoseAndCurveFromBaseData is
// LIVELINKANIMATIONCORE_API, and UHT exports the generated constructors of MinimalAPI classes, so the
// subclass links from this module. FAnimNode_LiveLinkPose creates one retarget asset object per node
// (NewObject in PreUpdate), so the per-instance cache below is never shared between nodes.
#include "KiFiveHumanoidRetargetAsset.h"

#include "KiFiveLiveLinkModule.h"

#include "BoneContainer.h"
#include "BonePose.h"
#include "LiveLinkTypes.h"
#include "ReferenceSkeleton.h"
#include "Roles/LiveLinkAnimationTypes.h"
#include "Templates/TypeHash.h"

#include "KiFiveRetarget.h"
#include "KiFiveSkeleton.h"

#include <cstring>
#include <string>
#include <vector>

/** Per-instance state; Live Link Pose evaluates one asset instance on one thread at a time. */
struct FKiFiveRetargetCache
{
	kifive::retarget::HumanoidRetargeter Retargeter;
	bool bConfigured = false;
	bool bHasLayout = false;

	// What the current configuration was built from.
	TArray<FName> SourceNames;
	TArray<int32> SourceParents;
	TArray<FName> TargetNames;
	uint32 OptionsHash = 0;

	// Scratch buffers reused every evaluation.
	std::vector<kifive::Transform> SourceLocal;
	std::vector<kifive::Transform> TargetInput;
	std::vector<kifive::Transform> TargetOutput;
	std::vector<std::uint8_t> Written;
	std::vector<int32> CompactIndices;
};

namespace KiFiveRetargetAssetPrivate
{
/** Rest translations may drift by interpolation noise; rebuild only on a real change (cm). */
constexpr double RestTranslationToleranceCm = 0.05;

std::string ToStd(const FName& Name) { return std::string(TCHAR_TO_UTF8(*Name.ToString())); }

kifive::Transform ToCore(const FTransform& T)
{
	const FQuat Q = T.GetRotation();
	const FVector P = T.GetTranslation();
	return kifive::Transform(kifive::Quat(Q.X, Q.Y, Q.Z, Q.W), kifive::Vec3(P.X, P.Y, P.Z));
}

FQuat ToFQuat(const kifive::Quat& Q) { return FQuat(Q.x, Q.y, Q.z, Q.w); }
FVector ToFVector(const kifive::Vec3& V) { return FVector(V.x, V.y, V.z); }

/** Yaw (deg, +X towards +Y) from KiFive's facing (+Y) to the target facing (kifive::retarget::Options). */
double FacingYawDegrees(EKiFiveTargetFacing Facing)
{
	switch (Facing)
	{
	case EKiFiveTargetFacing::PlusX: return -90.0;
	case EKiFiveTargetFacing::MinusX: return 90.0;
	case EKiFiveTargetFacing::MinusY: return 180.0;
	case EKiFiveTargetFacing::PlusY:
	case EKiFiveTargetFacing::Auto:
	default: return 0.0;
	}
}

uint32 HashFloat(float Value)
{
	uint32 Bits = 0;
	std::memcpy(&Bits, &Value, sizeof(Bits));
	return Bits;
}
}  // namespace KiFiveRetargetAssetPrivate

UKiFiveHumanoidRetargetAsset::UKiFiveHumanoidRetargetAsset(const FObjectInitializer& ObjectInitializer)
	: Super(ObjectInitializer)
{
	// Identity map for the 64 KiFive bones: UE5 Mannequin and MetaHuman bodies use the same names.
	for (const std::string& Name : kifive::skeleton::BoneNames())
	{
		const FName BoneName(UTF8_TO_TCHAR(Name.c_str()));
		BoneMap.Add(BoneName, BoneName);
	}
	for (const std::string& Name : kifive::retarget::DefaultKeepReferenceDirection())
	{
		BonesKeepingReferenceDirection.Add(FName(UTF8_TO_TCHAR(Name.c_str())));
	}
}

uint32 UKiFiveHumanoidRetargetAsset::ComputeOptionsHash() const
{
	uint32 Hash = GetTypeHash(BoneMap.Num());
	for (const TPair<FName, FName>& Pair : BoneMap)
	{
		Hash = HashCombine(Hash, GetTypeHash(Pair.Key));
		Hash = HashCombine(Hash, GetTypeHash(Pair.Value));
	}
	for (const FName& Name : BonesKeepingReferenceDirection)
	{
		Hash = HashCombine(Hash, GetTypeHash(Name));
	}
	Hash = HashCombine(Hash, static_cast<uint32>(bMapUnlistedBonesByName ? 1u : 0u));
	Hash = HashCombine(Hash, static_cast<uint32>(TargetFacing));
	Hash = HashCombine(Hash, static_cast<uint32>(bAlignPalms ? 2u : 0u) | static_cast<uint32>(bTranslatePelvis ? 4u : 0u));
	Hash = HashCombine(Hash, KiFiveRetargetAssetPrivate::HashFloat(PelvisScaleOverride));
	return Hash;
}

void UKiFiveHumanoidRetargetAsset::BuildPoseFromAnimationData(float DeltaTime, const FLiveLinkSkeletonStaticData* InSkeletonData,
	const FLiveLinkAnimationFrameData* InFrameData, FCompactPose& OutPose)
{
	using namespace KiFiveRetargetAssetPrivate;
	if (InSkeletonData == nullptr || InFrameData == nullptr)
	{
		return;
	}
	const TArray<FName>& SourceNames = InSkeletonData->GetBoneNames();
	const TArray<int32>& SourceParents = InSkeletonData->GetBoneParents();
	const int32 NumSource = SourceNames.Num();
	if (NumSource == 0 || SourceParents.Num() != NumSource || InFrameData->Transforms.Num() != NumSource)
	{
		return;
	}

	const FBoneContainer& BoneContainer = OutPose.GetBoneContainer();
	const FReferenceSkeleton& RefSkeleton = BoneContainer.GetReferenceSkeleton();
	const TArray<FTransform>& RefPose = RefSkeleton.GetRefBonePose();
	const int32 NumTarget = RefSkeleton.GetNum();
	if (NumTarget == 0 || RefPose.Num() != NumTarget)
	{
		return;
	}

	if (!Cache.IsValid())
	{
		Cache = MakeShared<FKiFiveRetargetCache>();
	}
	FKiFiveRetargetCache& C = *Cache;

	C.SourceLocal.resize(static_cast<std::size_t>(NumSource));
	for (int32 I = 0; I < NumSource; ++I)
	{
		C.SourceLocal[static_cast<std::size_t>(I)] = ToCore(InFrameData->Transforms[I]);
	}

	// ---- (re)configure when the source layout, the target skeleton, the options or the KiFive rest
	//      translations changed --------------------------------------------------------------------
	bool bLayoutChanged = !C.bHasLayout || C.SourceNames != SourceNames || C.SourceParents != SourceParents || C.TargetNames.Num() != NumTarget;
	for (int32 J = 0; !bLayoutChanged && J < NumTarget; ++J)
	{
		bLayoutChanged = C.TargetNames[J] != RefSkeleton.GetBoneName(J);
	}
	const uint32 OptionsHash = ComputeOptionsHash();
	const bool bOptionsChanged = OptionsHash != C.OptionsHash;
	const bool bRestChanged = C.bConfigured && C.Retargeter.RestTranslationsChanged(C.SourceLocal, RestTranslationToleranceCm);
	if (bLayoutChanged || bOptionsChanged || bRestChanged)
	{
		C.bHasLayout = true;
		C.SourceNames = SourceNames;
		C.SourceParents = SourceParents;
		C.TargetNames.SetNum(NumTarget);
		for (int32 J = 0; J < NumTarget; ++J)
		{
			C.TargetNames[J] = RefSkeleton.GetBoneName(J);
		}
		C.OptionsHash = OptionsHash;

		kifive::retarget::SourceSkeleton Source;
		Source.names.reserve(static_cast<std::size_t>(NumSource));
		Source.parents.reserve(static_cast<std::size_t>(NumSource));
		std::vector<kifive::Vec3> RestTranslations;
		RestTranslations.reserve(static_cast<std::size_t>(NumSource));
		for (int32 I = 0; I < NumSource; ++I)
		{
			Source.names.push_back(ToStd(SourceNames[I]));
			Source.parents.push_back(SourceParents[I]);
			RestTranslations.push_back(C.SourceLocal[static_cast<std::size_t>(I)].translation);
		}

		kifive::retarget::TargetSkeleton Target;
		Target.names.reserve(static_cast<std::size_t>(NumTarget));
		Target.parents.reserve(static_cast<std::size_t>(NumTarget));
		Target.ref_local.reserve(static_cast<std::size_t>(NumTarget));
		for (int32 J = 0; J < NumTarget; ++J)
		{
			Target.names.push_back(ToStd(RefSkeleton.GetBoneName(J)));
			Target.parents.push_back(RefSkeleton.GetParentIndex(J));
			Target.ref_local.push_back(ToCore(RefPose[J]));
		}

		std::vector<kifive::retarget::BoneMapEntry> Entries;
		Entries.reserve(static_cast<std::size_t>(BoneMap.Num()));
		for (const TPair<FName, FName>& Pair : BoneMap)
		{
			Entries.push_back({ToStd(Pair.Key), Pair.Value.IsNone() ? std::string() : ToStd(Pair.Value)});
		}
		std::vector<std::string> Warnings;
		const std::vector<int> Mapping = kifive::retarget::ResolveBoneMap(Source.names, Target.names, Entries, bMapUnlistedBonesByName, &Warnings);

		kifive::retarget::Options Options;
		Options.translate_pelvis = bTranslatePelvis;
		Options.pelvis_scale_override = static_cast<double>(PelvisScaleOverride);
		Options.facing_mode = TargetFacing == EKiFiveTargetFacing::Auto ? kifive::retarget::FacingMode::Auto : kifive::retarget::FacingMode::Fixed;
		Options.facing_yaw_deg = FacingYawDegrees(TargetFacing);
		Options.align_twist = bAlignPalms;
		Options.keep_reference_direction.clear();
		for (const FName& Name : BonesKeepingReferenceDirection)
		{
			Options.keep_reference_direction.push_back(ToStd(Name));
		}

		std::string Error;
		C.bConfigured = C.Retargeter.Configure(Source, RestTranslations, Target, Mapping, Options, &Error);
		if (!C.bConfigured)
		{
			const FString TargetRoot = RefSkeleton.GetBoneName(0).ToString();
			UE_LOG(LogKiFiveLiveLink, Warning, TEXT("KiFive retarget: cannot configure for the skeleton rooted at '%s': %s"), *TargetRoot,
				UTF8_TO_TCHAR(Error.c_str()));
		}
		else
		{
			int32 NumMapped = 0;
			for (int Index : Mapping)
			{
				NumMapped += Index >= 0 ? 1 : 0;
			}
			if (bLayoutChanged || bOptionsChanged)
			{
				UE_LOG(LogKiFiveLiveLink, Log, TEXT("KiFive retarget: %d/%d bones mapped onto %d target bones, facing yaw %.0f deg, pelvis scale %.3f."),
					NumMapped, NumSource, NumTarget, C.Retargeter.FacingYawDeg(), C.Retargeter.PelvisScale());
			}
			else
			{
				UE_LOG(LogKiFiveLiveLink, Verbose, TEXT("KiFive retarget: rest translations changed, T-pose rebuilt (pelvis scale %.3f)."),
					C.Retargeter.PelvisScale());
			}
			for (const std::string& Warning : Warnings)
			{
				UE_LOG(LogKiFiveLiveLink, Warning, TEXT("KiFive retarget: %s"), UTF8_TO_TCHAR(Warning.c_str()));
			}
			for (const std::string& Warning : C.Retargeter.Warnings())
			{
				UE_LOG(LogKiFiveLiveLink, Log, TEXT("KiFive retarget: %s"), UTF8_TO_TCHAR(Warning.c_str()));
			}
		}
	}
	if (!C.bConfigured)
	{
		return;  // leave the input pose untouched
	}

	// ---- current input pose of the target (unmapped bones keep it) ------------------------------
	C.TargetInput.resize(static_cast<std::size_t>(NumTarget));
	C.CompactIndices.resize(static_cast<std::size_t>(NumTarget));
	for (int32 J = 0; J < NumTarget; ++J)
	{
		const FCompactPoseBoneIndex CompactIndex = BoneContainer.MakeCompactPoseIndex(FMeshPoseBoneIndex(J));
		const int32 Compact = CompactIndex.GetInt();
		C.CompactIndices[static_cast<std::size_t>(J)] = Compact;
		// Bones outside the required set (LOD) are not in the compact pose: use the reference pose.
		C.TargetInput[static_cast<std::size_t>(J)] = ToCore(Compact != INDEX_NONE ? OutPose[CompactIndex] : RefPose[J]);
	}

	if (!C.Retargeter.Solve(C.SourceLocal, &C.TargetInput, C.TargetOutput, &C.Written))
	{
		return;
	}

	for (int32 J = 0; J < NumTarget; ++J)
	{
		const std::size_t Index = static_cast<std::size_t>(J);
		const std::uint8_t Flags = C.Written[Index];
		const int32 Compact = C.CompactIndices[Index];
		if (Flags == kifive::retarget::kWroteNothing || Compact == INDEX_NONE)
		{
			continue;
		}
		FTransform& Bone = OutPose[FCompactPoseBoneIndex(Compact)];
		if ((Flags & kifive::retarget::kWroteRotation) != 0)
		{
			Bone.SetRotation(ToFQuat(C.TargetOutput[Index].rotation));
		}
		if ((Flags & kifive::retarget::kWroteTranslation) != 0)
		{
			Bone.SetTranslation(ToFVector(C.TargetOutput[Index].translation));
		}
	}
}

void UKiFiveHumanoidRetargetAsset::BuildPoseAndCurveFromBaseData(float DeltaTime, const FLiveLinkBaseStaticData* InBaseStaticData,
	const FLiveLinkBaseFrameData* InBaseFrameData, FCompactPose& OutPose, FBlendedCurve& OutCurve)
{
	// Curves pass through ULiveLinkRemapAsset (non-finite values skipped, names via
	// GetRemappedCurveName, identity by default), which is what MetaHuman / ARKit pose assets expect.
	if (bApplyCurves)
	{
		Super::BuildPoseAndCurveFromBaseData(DeltaTime, InBaseStaticData, InBaseFrameData, OutPose, OutCurve);
	}
}
