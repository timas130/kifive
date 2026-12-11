// kf_util.h - helpers shared by the test files: file IO, deterministic PRNG, math comparisons.
#pragma once

#include "KiFiveMath.h"
#include "kf_json.h"
#include "kf_test.h"

#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace kftest
{

inline bool ReadFile(const std::string& Path, std::vector<std::uint8_t>& Out)
{
	std::ifstream F(Path, std::ios::binary);
	if (!F)
	{
		return false;
	}
	Out.assign(std::istreambuf_iterator<char>(F), std::istreambuf_iterator<char>());
	return true;
}

inline bool ReadText(const std::string& Path, std::string& Out)
{
	std::ifstream F(Path, std::ios::binary);
	if (!F)
	{
		return false;
	}
	Out.assign(std::istreambuf_iterator<char>(F), std::istreambuf_iterator<char>());
	return true;
}

/** Loads vectors.json from the vectors directory. */
inline bool LoadVectors(kfjson::Value& Out)
{
	std::string Text;
	if (VectorsDir().empty() || !ReadText(VectorsDir() + "/vectors.json", Text))
	{
		return false;
	}
	return kfjson::Parse(Text, Out);
}

/** xorshift64* - deterministic, platform-independent pseudo random numbers for fuzzing. */
class Rng
{
public:
	explicit Rng(std::uint64_t Seed) : State(Seed != 0u ? Seed : 0x9E3779B97F4A7C15ull) {}

	std::uint64_t Next()
	{
		State ^= State >> 12u;
		State ^= State << 25u;
		State ^= State >> 27u;
		return State * 0x2545F4914F6CDD1Dull;
	}
	std::uint32_t Below(std::uint32_t N) { return N == 0u ? 0u : static_cast<std::uint32_t>(Next() % N); }
	double Uniform() { return static_cast<double>(Next() >> 11u) * (1.0 / 9007199254740992.0); }
	double Range(double Lo, double Hi) { return Lo + (Hi - Lo) * Uniform(); }
	std::uint8_t Byte() { return static_cast<std::uint8_t>(Next() & 0xFFu); }

	kifive::Quat RandomRotation()
	{
		// Uniform random rotation (Shoemake).
		const double U1 = Uniform();
		const double U2 = Range(0.0, 2.0 * kifive::kPi);
		const double U3 = Range(0.0, 2.0 * kifive::kPi);
		const double A = std::sqrt(1.0 - U1);
		const double B = std::sqrt(U1);
		return kifive::Quat(A * std::sin(U2), A * std::cos(U2), B * std::sin(U3), B * std::cos(U3));
	}

	/** Random rotation with angle at most MaxDeg (useful for "plausible" poses). */
	kifive::Quat SmallRotation(double MaxDeg)
	{
		const kifive::Vec3 Axis(Range(-1, 1), Range(-1, 1), Range(-1, 1));
		return kifive::FromAxisAngle(Axis, Range(-MaxDeg, MaxDeg) * kifive::kDegToRad);
	}

private:
	std::uint64_t State;
};

/** Rotation distance in degrees (sign-insensitive). */
inline double RotDiffDeg(const kifive::Quat& A, const kifive::Quat& B)
{
	return kifive::AngleBetween(A, B) * kifive::kRadToDeg;
}

inline double VecDiff(const kifive::Vec3& A, const kifive::Vec3& B) { return kifive::Length(A - B); }

inline std::string VecStr(const kifive::Vec3& V)
{
	return "(" + Str(V.x) + ", " + Str(V.y) + ", " + Str(V.z) + ")";
}

}  // namespace kftest
