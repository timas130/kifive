// KiFiveHumanoidRetargetAsset.h - drive any humanoid skeleton directly from the KiFive Live Link subject.
#pragma once

#include "CoreMinimal.h"
#include "LiveLinkRemapAsset.h"

#include "KiFiveHumanoidRetargetAsset.generated.h"

struct FKiFiveRetargetCache;

/** Which way the target skeleton faces in its component space. */
UENUM(BlueprintType)
enum class EKiFiveTargetFacing : uint8
{
	Auto UMETA(DisplayName = "Auto (from the thighs)"),
	PlusY UMETA(DisplayName = "+Y (UE5 Mannequin, MetaHuman)"),
	PlusX UMETA(DisplayName = "+X"),
	MinusY UMETA(DisplayName = "-Y"),
	MinusX UMETA(DisplayName = "-X"),
};

/**
 * Retarget asset for the Live Link Pose node (and ULiveLinkInstance) that maps the KiFive skeleton
 * (64 UE5 Mannequin-named bones, T-pose rest with identity bone frames) onto an arbitrary humanoid
 * skeleton - UE5 Mannequin, MetaHuman body, or any rig through the bone map - without an IK Retargeter
 * (docs/SPEC.md 13). The math lives in the pure C++ core (Private/Core/KiFiveRetarget.h):
 *  - KiFive bones map to target bones by BoneMap (default: identical names);
 *  - the target's facing is detected from its thighs (or set explicitly);
 *  - the target's reference pose is T-posed by swinging each mapped bone toward the KiFive rest
 *    direction (parents first; palms aligned down), giving per-bone T-pose rotations;
 *  - every frame: component rotation(target) = G_kifive(bone) * T-posed component rotation(target),
 *    conjugated by the facing; unmapped bones keep their input (reference) local transform;
 *  - the pelvis moves with the KiFive pelvis, scaled by target/KiFive hip height;
 *  - curves (ARKit face curves, kf_* curves) pass through unchanged (optional).
 *
 * Usage: Live Link Pose node -> Retarget Asset = this class, or a Blueprint subclass of it whose class
 * defaults customise the bone map and options (the node instantiates the class it is given).
 * This replaces ULiveLinkRemapAsset's pose building: GetRemappedBoneName is not used for bones (use
 * BoneMap); curve names still go through GetRemappedCurveName.
 */
UCLASS(Blueprintable, BlueprintType, meta = (DisplayName = "KiFive Humanoid Retarget Asset"))
class KIFIVELIVELINK_API UKiFiveHumanoidRetargetAsset : public ULiveLinkRemapAsset
{
	GENERATED_BODY()

public:
	UKiFiveHumanoidRetargetAsset(const FObjectInitializer& ObjectInitializer);

	/**
	 * KiFive bone name -> target bone name. Defaults to the identity for all 64 KiFive bones (UE5
	 * Mannequin and MetaHuman use the same names). Map a bone to None to leave it unmapped.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "KiFive|Bones")
	TMap<FName, FName> BoneMap;

	/** KiFive bones missing from BoneMap map to the target bone of the same name. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "KiFive|Bones")
	bool bMapUnlistedBonesByName = true;

	/**
	 * KiFive bones that are not swung toward the KiFive T-pose: they keep the target's reference
	 * direction relative to their parent. Default: the metacarpals (rigid with the hand in KiFive), so
	 * the character keeps its own palm shape. Add clavicle_l/_r to keep a character's shoulder angle.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "KiFive|Bones", AdvancedDisplay)
	TArray<FName> BonesKeepingReferenceDirection;

	/** Facing of the target skeleton in component space; Auto measures it from thigh_l/thigh_r. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "KiFive|Pose")
	EKiFiveTargetFacing TargetFacing = EKiFiveTargetFacing::Auto;

	/** Twist forearms and hands so the target's palms face down in the T-pose, like KiFive's rest pose. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "KiFive|Pose")
	bool bAlignPalms = true;

	/** Move the pelvis with the KiFive pelvis (root motion in component space). Off = keep it in place. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "KiFive|Pelvis")
	bool bTranslatePelvis = true;

	/** Scale applied to the KiFive pelvis translation; 0 = automatic (target hip height / KiFive hip height). */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "KiFive|Pelvis", meta = (ClampMin = "0.0", UIMin = "0.0", UIMax = "3.0", EditCondition = "bTranslatePelvis"))
	float PelvisScaleOverride = 0.0f;

	/** Pass the subject's curves (ARKit face curves, kf_contact_l/_r, kf_confidence) to the pose. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "KiFive|Curves")
	bool bApplyCurves = true;

	//~ Begin ULiveLinkRetargetAsset interface
	virtual void BuildPoseFromAnimationData(float DeltaTime, const FLiveLinkSkeletonStaticData* InSkeletonData,
		const FLiveLinkAnimationFrameData* InFrameData, FCompactPose& OutPose) override;
	virtual void BuildPoseAndCurveFromBaseData(float DeltaTime, const FLiveLinkBaseStaticData* InBaseStaticData,
		const FLiveLinkBaseFrameData* InBaseFrameData, FCompactPose& OutPose, FBlendedCurve& OutCurve) override;
	//~ End ULiveLinkRetargetAsset interface

private:
	/**
	 * Per-instance retarget state (T-posed target, scratch buffers). Rebuilt automatically when the
	 * Live Link skeleton, the target skeleton, the options (hashed every evaluation, so edits apply
	 * immediately) or the KiFive rest translations change.
	 */
	TSharedPtr<FKiFiveRetargetCache> Cache;

	uint32 ComputeOptionsHash() const;
};
