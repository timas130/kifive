// KiFiveSkeleton.cpp - SPEC 8 rest skeleton table.
#include "KiFiveSkeleton.h"

namespace kifive
{
namespace skeleton
{
namespace skeleton_detail
{

struct BoneRow
{
	const char* Name;
	const char* Parent;  // nullptr for root
	double X;            // hub world metres (SPEC 8)
	double Y;
	double Z;
};

// SPEC 8 rest positions. Right-side rows mirror the left ones (x -> -x).
const BoneRow kRows[kNumBones] = {
	{"root", nullptr, 0.0, 0.0, 0.0},
	{"pelvis", "root", 0.0, 0.0, 0.95},
	{"spine_01", "pelvis", 0.0, 0.0, 1.00},
	{"spine_02", "spine_01", 0.0, 0.0, 1.08},
	{"spine_03", "spine_02", 0.0, 0.0, 1.17},
	{"spine_04", "spine_03", 0.0, 0.0, 1.27},
	{"spine_05", "spine_04", 0.0, 0.0, 1.37},
	{"neck_01", "spine_05", 0.0, 0.0, 1.47},
	{"neck_02", "neck_01", 0.0, 0.0, 1.53},
	{"head", "neck_02", 0.0, 0.0, 1.60},
	// left arm
	{"clavicle_l", "spine_05", 0.03, 0.0, 1.42},
	{"upperarm_l", "clavicle_l", 0.18, 0.0, 1.42},
	{"lowerarm_l", "upperarm_l", 0.46, 0.0, 1.42},
	{"hand_l", "lowerarm_l", 0.72, 0.0, 1.42},
	{"index_metacarpal_l", "hand_l", 0.73, -0.02, 1.42},
	{"index_01_l", "index_metacarpal_l", 0.81, -0.025, 1.42},
	{"index_02_l", "index_01_l", 0.85, -0.025, 1.42},
	{"index_03_l", "index_02_l", 0.875, -0.025, 1.42},
	{"middle_metacarpal_l", "hand_l", 0.73, -0.005, 1.42},
	{"middle_01_l", "middle_metacarpal_l", 0.815, -0.005, 1.42},
	{"middle_02_l", "middle_01_l", 0.86, -0.005, 1.42},
	{"middle_03_l", "middle_02_l", 0.888, -0.005, 1.42},
	{"thumb_01_l", "hand_l", 0.735, -0.025, 1.41},
	{"thumb_02_l", "thumb_01_l", 0.765, -0.055, 1.405},
	{"thumb_03_l", "thumb_02_l", 0.79, -0.075, 1.40},
	{"pinky_metacarpal_l", "hand_l", 0.73, 0.022, 1.42},
	{"pinky_01_l", "pinky_metacarpal_l", 0.80, 0.028, 1.42},
	{"pinky_02_l", "pinky_01_l", 0.83, 0.028, 1.42},
	{"pinky_03_l", "pinky_02_l", 0.85, 0.028, 1.42},
	{"ring_metacarpal_l", "hand_l", 0.73, 0.01, 1.42},
	{"ring_01_l", "ring_metacarpal_l", 0.81, 0.012, 1.42},
	{"ring_02_l", "ring_01_l", 0.85, 0.012, 1.42},
	{"ring_03_l", "ring_02_l", 0.877, 0.012, 1.42},
	// right arm (mirror)
	{"clavicle_r", "spine_05", -0.03, 0.0, 1.42},
	{"upperarm_r", "clavicle_r", -0.18, 0.0, 1.42},
	{"lowerarm_r", "upperarm_r", -0.46, 0.0, 1.42},
	{"hand_r", "lowerarm_r", -0.72, 0.0, 1.42},
	{"pinky_metacarpal_r", "hand_r", -0.73, 0.022, 1.42},
	{"pinky_01_r", "pinky_metacarpal_r", -0.80, 0.028, 1.42},
	{"pinky_02_r", "pinky_01_r", -0.83, 0.028, 1.42},
	{"pinky_03_r", "pinky_02_r", -0.85, 0.028, 1.42},
	{"ring_metacarpal_r", "hand_r", -0.73, 0.01, 1.42},
	{"ring_01_r", "ring_metacarpal_r", -0.81, 0.012, 1.42},
	{"ring_02_r", "ring_01_r", -0.85, 0.012, 1.42},
	{"ring_03_r", "ring_02_r", -0.877, 0.012, 1.42},
	{"middle_metacarpal_r", "hand_r", -0.73, -0.005, 1.42},
	{"middle_01_r", "middle_metacarpal_r", -0.815, -0.005, 1.42},
	{"middle_02_r", "middle_01_r", -0.86, -0.005, 1.42},
	{"middle_03_r", "middle_02_r", -0.888, -0.005, 1.42},
	{"index_metacarpal_r", "hand_r", -0.73, -0.02, 1.42},
	{"index_01_r", "index_metacarpal_r", -0.81, -0.025, 1.42},
	{"index_02_r", "index_01_r", -0.85, -0.025, 1.42},
	{"index_03_r", "index_02_r", -0.875, -0.025, 1.42},
	{"thumb_01_r", "hand_r", -0.735, -0.025, 1.41},
	{"thumb_02_r", "thumb_01_r", -0.765, -0.055, 1.405},
	{"thumb_03_r", "thumb_02_r", -0.79, -0.075, 1.40},
	// legs
	{"thigh_r", "pelvis", -0.09, 0.0, 0.95},
	{"calf_r", "thigh_r", -0.09, 0.0, 0.52},
	{"foot_r", "calf_r", -0.09, 0.0, 0.09},
	{"ball_r", "foot_r", -0.09, -0.13, 0.02},
	{"thigh_l", "pelvis", 0.09, 0.0, 0.95},
	{"calf_l", "thigh_l", 0.09, 0.0, 0.52},
	{"foot_l", "calf_l", 0.09, 0.0, 0.09},
	{"ball_l", "foot_l", 0.09, -0.13, 0.02},
};

struct Tables
{
	std::vector<std::string> Names;
	std::vector<int> Parents;
	std::vector<Vec3> Positions;

	Tables()
	{
		Names.reserve(kNumBones);
		Parents.reserve(kNumBones);
		Positions.reserve(kNumBones);
		for (const BoneRow& Row : kRows)
		{
			int Parent = -1;
			if (Row.Parent != nullptr)
			{
				for (std::size_t I = 0; I < Names.size(); ++I)
				{
					if (Names[I] == Row.Parent)
					{
						Parent = static_cast<int>(I);
						break;
					}
				}
			}
			Names.emplace_back(Row.Name);
			Parents.push_back(Parent);
			Positions.emplace_back(Row.X, Row.Y, Row.Z);
		}
	}
};

const Tables& GetTables()
{
	static const Tables Instance;
	return Instance;
}

}  // namespace skeleton_detail

const std::vector<std::string>& BoneNames() { return skeleton_detail::GetTables().Names; }
const std::vector<int>& BoneParents() { return skeleton_detail::GetTables().Parents; }
const std::vector<Vec3>& RestPositionsWorld() { return skeleton_detail::GetTables().Positions; }

int FindBone(const std::string& Name)
{
	const std::vector<std::string>& Names = BoneNames();
	for (std::size_t I = 0; I < Names.size(); ++I)
	{
		if (Names[I] == Name)
		{
			return static_cast<int>(I);
		}
	}
	return -1;
}

std::vector<Vec3> RestLocalTranslationsUnreal()
{
	const std::vector<int>& Parents = BoneParents();
	const std::vector<Vec3>& Positions = RestPositionsWorld();
	std::vector<Vec3> Out(Positions.size());
	for (std::size_t I = 0; I < Positions.size(); ++I)
	{
		const Vec3 Global = WorldToUnrealPosition(Positions[I]);
		const int P = Parents[I];
		// Rest rotations are identity, so the local offset is simply the difference of globals.
		Out[I] = P < 0 ? Global : Global - WorldToUnrealPosition(Positions[static_cast<std::size_t>(P)]);
	}
	return Out;
}

}  // namespace skeleton
}  // namespace kifive
