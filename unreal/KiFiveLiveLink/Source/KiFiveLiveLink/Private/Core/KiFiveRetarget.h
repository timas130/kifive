// KiFiveRetarget.h - humanoid retarget of the KiFive skeleton onto an arbitrary humanoid skeleton
// (docs/SPEC.md section 13, UKiFiveHumanoidRetargetAsset). Pure C++17, no Unreal headers.
//
// Problem. The KiFive stream carries local (parent-relative) bone transforms of the KiFive skeleton,
// whose rest pose is a T-pose with every bone frame aligned to the component axes (rest local and
// global rotations are identity; the character faces +Y, its left is +X, Unreal frame, cm). A target
// skeleton (UE5 Mannequin, MetaHuman, a Mixamo-style rig, ...) has its own reference pose (often an
// A-pose), its own bone axes (non-identity reference rotations), maybe another facing direction and
// other proportions. Copying local rotations would be wrong for all of those.
//
// Method (all in Unreal component space; Z is up).
//  1. Mapping m: KiFive bone i -> target bone j (default: same name, ASCII case-insensitive).
//  2. Facing F: a yaw about +Z that turns the KiFive character into the target's facing. Auto mode
//     measures the lateral vector thigh_l - thigh_r (fallbacks: upperarm, clavicle, foot) of both
//     skeletons in the horizontal plane; F = shortest yaw from the KiFive one to the target one
//     (snapped to a multiple of 90 degrees when within FacingSnapDeg).
//  3. T-pose-ification of the target reference pose, parents first. For each mapped bone j (from
//     KiFive bone i) choose a "direction end" e: a mapped KiFive descendant (the only child, or a
//     preferred one for branching bones: pelvis -> spine_01, spine_05 -> neck_01, hand -> middle_01;
//     chains skip unmapped bones; metacarpals are not swung by default, see Options). The KiFive
//     rest direction is d = P_rest(e) - P_rest(i), where the rest positions P_rest come from the
//     INCOMING rest translations (identity rotations, so P_rest is the running sum of local
//     translations). The target's current direction t is computed from
//     its pose-so-far (ancestors already T-posed, bone j and below still at reference). The bone is
//     swung by the shortest arc FromTo(t, F d), which rotates its whole subtree rigidly.
//     Optionally (default on) the twist about that direction is aligned too, using a pair of
//     reference points (index_01 -> pinky_01 across the palm for lowerarm and hand), so the target
//     reaches KiFive's "palms down" T-pose. Bones without a mapped descendant (head, finger tips,
//     ball) are not swung; they keep their reference local rotation relative to the swung parent.
//     Result: T-posed component rotations Tq_j (and positions Tp_j) of every target bone.
//  4. Per frame, with G_i the KiFive component-space rotation of bone i (= rotation from its rest,
//     because the rest rotation is identity):
//         component_rot(j) = (F * G_i * F^-1) * Tq_j            for mapped bones
//         component_rot(j) = component_rot(parent(j)) * L_in(j)   for unmapped bones
//     where L_in(j) is the target's input local rotation (its reference pose when the Live Link
//     Pose node has no input pose). Locals are recovered as inverse(component_rot(parent)) *
//     component_rot(j). Translations keep the target's input/reference values (target proportions),
//     except the pelvis, whose component position becomes F * (s * p_kifive_pelvis), with
//     s = H_target / H_kifive the ratio of hip heights (pelvis height above the lowest leg joint,
//     both measured in the T-pose; overridable).
//
// Properties (unit-tested in Tests/test_retarget.cpp):
//  (a) a target identical to KiFive reproduces the input local rotations exactly;
//  (b) at the KiFive rest pose any (A-posed, re-axed, re-faced) humanoid target is in a T-pose with
//      its facing preserved;
//  (c) rotating a KiFive bone's component orientation by q rotates the mapped target bone's component
//      orientation by F q F^-1;
//  (d) the pelvis translation is the KiFive pelvis translation scaled by the hip-height ratio.
#pragma once

#include "KiFiveMath.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kifive
{
namespace retarget
{

struct SourceSkeleton
{
	std::vector<std::string> names;
	std::vector<int> parents;  ///< -1 for roots; a parent must precede its children
};

struct TargetSkeleton
{
	std::vector<std::string> names;
	std::vector<int> parents;            ///< -1 for roots; a parent must precede its children
	std::vector<Transform> ref_local;    ///< reference pose, local (parent-relative), cm
};

enum class FacingMode : std::uint8_t
{
	Auto,   ///< detect from the thighs (fallbacks: upperarms, clavicles, feet)
	Fixed,  ///< use Options::facing_yaw_deg
};

/** Align the twist of KiFive bone `bone` about its direction using the vector from -> to (KiFive names). */
struct TwistHint
{
	std::string bone;
	std::string from;
	std::string to;
};

/** Default twist hints: lowerarm_l/r and hand_l/r aligned with index_01 -> pinky_01 (palm across). */
std::vector<TwistHint> DefaultTwistHints();

/** Default KiFive bones that keep the target's reference direction: the 8 metacarpals. */
std::vector<std::string> DefaultKeepReferenceDirection();

struct Options
{
	bool translate_pelvis = true;
	/** > 0 replaces the automatic hip-height ratio as pelvis translation scale. */
	double pelvis_scale_override = 0.0;
	FacingMode facing_mode = FacingMode::Auto;
	/** Fixed mode: yaw (degrees, about +Z, +X towards +Y) from KiFive's facing (+Y) to the target's
	 *  facing. +Y (UE5 Mannequin / MetaHuman) = 0, +X = -90, -X = +90, -Y = 180. */
	double facing_yaw_deg = 0.0;
	/** Auto mode: snap to the nearest multiple of 90 degrees when within this many degrees (0 = off). */
	double facing_snap_deg = 10.0;
	/** Align twist with the hints below (makes the target's palms face down in the T-pose). */
	bool align_twist = true;
	std::vector<TwistHint> twist_hints = DefaultTwistHints();
	/** KiFive bone names that are NOT swung towards the KiFive rest direction: they keep the target's
	 *  reference direction relative to their (T-posed) parent. Default: the metacarpals, which the
	 *  KiFive solver keeps rigid with the hand (SPEC 7.6), so the target keeps its own palm shape.
	 *  Add e.g. the clavicles to keep a character's natural shoulder angle. */
	std::vector<std::string> keep_reference_direction = DefaultKeepReferenceDirection();
	/** KiFive bone that carries the root motion. */
	std::string pelvis_bone = "pelvis";
};

struct BoneMapEntry
{
	std::string source;  ///< KiFive bone name
	std::string target;  ///< target bone name; empty = explicitly unmapped
};

/**
 * Resolves names to indices: result[i] = target index of source bone i, or -1.
 * Explicit entries win; other source bones map to the target bone of the same name when
 * bMapUnlistedByName. Names compare ASCII-case-insensitively (FName semantics). The mapping is
 * made injective: a target bone claimed twice keeps its first source (a warning is added).
 */
std::vector<int> ResolveBoneMap(const std::vector<std::string>& SourceNames, const std::vector<std::string>& TargetNames,
	const std::vector<BoneMapEntry>& Map, bool bMapUnlistedByName, std::vector<std::string>* Warnings = nullptr);

/** Global (component-space) transforms from local transforms; parents must precede children. */
void ComputeComponentSpace(const std::vector<int>& Parents, const std::vector<Transform>& Local, std::vector<Transform>& OutComponent);

/** Bit flags returned per target bone by HumanoidRetargeter::Solve. */
enum WrittenFlags : std::uint8_t
{
	kWroteNothing = 0,
	kWroteRotation = 1,
	kWroteTranslation = 2,
};

/** Per-KiFive-bone diagnostics of the T-pose step. */
struct BoneSetupInfo
{
	int target = -1;          ///< mapped target bone or -1
	int direction_end = -1;   ///< KiFive bone used as direction end, -1 = not swung
	double swing_deg = 0.0;   ///< swing applied to reach the KiFive rest direction
	bool twisted = false;
	double twist_deg = 0.0;   ///< twist applied by a twist hint
};

class HumanoidRetargeter
{
public:
	/**
	 * Prepares the retarget: mapping, facing, T-posed target reference, hip heights.
	 * SourceRestLocalTranslations are the KiFive local translations (cm, Unreal frame) of a frame
	 * - they define the KiFive rest directions; the translations of roots and of the pelvis are live
	 * (root motion) and are not used as rest data. Returns false (with Error) on invalid input
	 * (size mismatches, parents not preceding children, mapping out of range).
	 */
	bool Configure(const SourceSkeleton& Source, const std::vector<Vec3>& SourceRestLocalTranslations, const TargetSkeleton& Target,
		const std::vector<int>& SourceToTargetMap, const Options& Opt, std::string* Error = nullptr);

	bool IsConfigured() const { return bConfigured; }
	void Reset();

	/**
	 * Retargets one frame. SourceLocal: KiFive local transforms (size = source bones).
	 * TargetInputLocal: current local transforms of the target (e.g. the anim graph's input pose), or
	 * nullptr to use the reference pose; unmapped bones keep these. OutLocal receives the local
	 * transform of every target bone; OutWritten (optional) the WrittenFlags per target bone.
	 * Returns false (OutLocal untouched) if not configured or sizes mismatch.
	 * Not thread-safe (uses internal scratch buffers).
	 */
	bool Solve(const std::vector<Transform>& SourceLocal, const std::vector<Transform>* TargetInputLocal,
		std::vector<Transform>& OutLocal, std::vector<std::uint8_t>* OutWritten = nullptr);

	/**
	 * True when the non-live source translations of this frame differ from the rest translations used
	 * by Configure by more than ToleranceCm (e.g. the hub switched proportions) - time to reconfigure.
	 */
	bool RestTranslationsChanged(const std::vector<Transform>& SourceLocal, double ToleranceCm) const;

	// ---- introspection (valid after a successful Configure) ----
	const Quat& Facing() const { return FacingRotation; }
	double FacingYawDeg() const { return FacingYaw; }
	double PelvisScale() const { return PelvisTranslationScale; }
	double SourceHipHeight() const { return SourceHip; }
	double TargetHipHeight() const { return TargetHip; }
	int SourcePelvis() const { return SourcePelvisIndex; }
	int TargetPelvis() const { return TargetPelvisIndex; }
	const std::vector<int>& SourceToTarget() const { return SrcToTgt; }
	const std::vector<int>& TargetToSource() const { return TgtToSrc; }
	/** T-posed target pose: local transforms and component-space rotations / positions. */
	const std::vector<Transform>& TposedLocal() const { return TposeLocal; }
	const std::vector<Quat>& TposedComponentRotations() const { return TposeRot; }
	const std::vector<Vec3>& TposedComponentPositions() const { return TposePos; }
	const std::vector<BoneSetupInfo>& SetupInfo() const { return Setup; }
	const std::vector<std::string>& Warnings() const { return ConfigWarnings; }
	std::size_t NumSourceBones() const { return SrcParents.size(); }
	std::size_t NumTargetBones() const { return TgtParents.size(); }

private:
	bool bConfigured = false;
	std::vector<int> SrcParents;
	std::vector<int> TgtParents;
	std::vector<Transform> TgtRefLocal;
	std::vector<int> SrcToTgt;
	std::vector<int> TgtToSrc;
	std::vector<Vec3> RestTranslationsUsed;
	std::vector<std::uint8_t> SrcLiveTranslation;  ///< 1 for roots and the pelvis (not rest data)
	Quat FacingRotation;
	double FacingYaw = 0.0;
	double PelvisTranslationScale = 1.0;
	double SourceHip = 0.0;
	double TargetHip = 0.0;
	int SourcePelvisIndex = -1;
	int TargetPelvisIndex = -1;
	bool bTranslatePelvis = true;
	std::vector<Transform> TposeLocal;
	std::vector<Quat> TposeRot;
	std::vector<Vec3> TposePos;
	std::vector<BoneSetupInfo> Setup;
	std::vector<std::string> ConfigWarnings;

	// Solve scratch buffers.
	std::vector<Quat> ScratchSrcRot;
	std::vector<Vec3> ScratchSrcPos;
	std::vector<Quat> ScratchTgtRot;
	std::vector<Vec3> ScratchTgtPos;
};

}  // namespace retarget
}  // namespace kifive
