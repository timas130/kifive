// KiFiveSkeleton.h - the KiFive skeleton of docs/SPEC.md section 8 (64 bones, UE5 Mannequin names).
//
// The plugin never depends on this table at runtime for decoding (bone names and parents always come
// from the STATIC packet); it is used for the default humanoid bone map (identity for UE5 Mannequin /
// MetaHuman names) and by the unit tests to build the KiFive rest pose.
//
// Rest pose (SPEC 8): T-pose, palms down, thumbs forward, every bone frame world-aligned (rest local
// rotation = identity). Rest positions are given in hub world metres (right-handed, +Z up, the
// character faces -Y, its left is +X). In Unreal (SPEC 2.1: p_U = 100 * (x, -y, z)) the character
// faces +Y with its left at +X, exactly like the UE5 Mannequin.
//
// Bone order: the UE5 Mannequin template order (docs/research/ue-livelink.md section 7.4); parents
// always precede children and root is index 0. The hub may stream another order (the plugin does
// not care: it uses the names and parents of the STATIC packet).
#pragma once

#include "KiFiveMath.h"

#include <cstddef>
#include <string>
#include <vector>

namespace kifive
{
namespace skeleton
{

constexpr std::size_t kNumBones = 64;

/** Bone names in table order. */
const std::vector<std::string>& BoneNames();

/** Parent index per bone (-1 for root). */
const std::vector<int>& BoneParents();

/** Rest global positions in hub world metres (SPEC 8 table; right side mirrors the left, x -> -x). */
const std::vector<Vec3>& RestPositionsWorld();

/** Index of a bone by exact name, or -1. */
int FindBone(const std::string& Name);

/** SPEC 2.1 W -> U for positions: metres, right-handed Z-up  ->  centimetres, Unreal frame. */
inline Vec3 WorldToUnrealPosition(const Vec3& P) { return Vec3(100.0 * P.x, -100.0 * P.y, 100.0 * P.z); }

/** SPEC 2.1 W -> U for rotations: (w, x, y, z)_W -> (w, -x, y, -z)_U. */
inline Quat WorldToUnrealRotation(const Quat& Q) { return Quat(-Q.x, Q.y, -Q.z, Q.w); }

/** Rest local (parent-relative) translations in Unreal centimetres, as the hub streams them at rest. */
std::vector<Vec3> RestLocalTranslationsUnreal();

}  // namespace skeleton
}  // namespace kifive
