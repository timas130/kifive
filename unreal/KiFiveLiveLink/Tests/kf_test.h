// kf_test.h - a tiny dependency-free test framework for the KiFive pure C++ core.
//
//   TEST_CASE(Name) { CHECK(cond); CHECK_EQ(a, b); CHECK_NEAR(a, b, tol); REQUIRE(cond); }
//
// CHECK* record a failure and continue; REQUIRE* record a failure and return from the test.
// Exceptions are not used (the core is built with -fno-exceptions, like Unreal modules).
#pragma once

#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace kftest
{

struct TestCase
{
	const char* Name;
	void (*Fn)();
	const char* File;
	int Line;
};

std::vector<TestCase>& Registry();
void ReportFailure(const char* File, int Line, const std::string& Message);
/** Directory holding protocol/testvectors (set by test_main from argv / compile definition). */
const std::string& VectorsDir();

struct Registrar
{
	Registrar(const char* Name, void (*Fn)(), const char* File, int Line) { Registry().push_back({Name, Fn, File, Line}); }
};

template <typename T>
std::string Str(const T& V)
{
	if constexpr (std::is_same_v<T, bool>)
	{
		return V ? "true" : "false";
	}
	else if constexpr (std::is_enum_v<T>)
	{
		return std::to_string(static_cast<long long>(V));
	}
	else if constexpr (std::is_arithmetic_v<T>)
	{
		std::ostringstream S;
		S.precision(17);
		S << +V;
		return S.str();
	}
	else if constexpr (std::is_convertible_v<T, std::string>)
	{
		return "\"" + std::string(V) + "\"";
	}
	else
	{
		return "<value>";
	}
}

}  // namespace kftest

#define KF_CAT_(A, B) A##B
#define KF_CAT(A, B) KF_CAT_(A, B)

#define TEST_CASE(Name)                                                                   \
	static void Name();                                                                   \
	static ::kftest::Registrar KF_CAT(Name, _registrar)(#Name, &Name, __FILE__, __LINE__); \
	static void Name()

#define CHECK(Cond)                                                          \
	do                                                                       \
	{                                                                        \
		if (!(Cond))                                                         \
		{                                                                    \
			::kftest::ReportFailure(__FILE__, __LINE__, "CHECK(" #Cond ")"); \
		}                                                                    \
	} while (0)

#define CHECK_MSG(Cond, Msg)                                                                         \
	do                                                                                               \
	{                                                                                                \
		if (!(Cond))                                                                                 \
		{                                                                                            \
			::kftest::ReportFailure(__FILE__, __LINE__, std::string("CHECK(" #Cond "): ") + (Msg)); \
		}                                                                                            \
	} while (0)

#define REQUIRE(Cond)                                                          \
	do                                                                         \
	{                                                                          \
		if (!(Cond))                                                           \
		{                                                                      \
			::kftest::ReportFailure(__FILE__, __LINE__, "REQUIRE(" #Cond ")"); \
			return;                                                            \
		}                                                                      \
	} while (0)

#define CHECK_EQ(A, B)                                                                                                  \
	do                                                                                                                  \
	{                                                                                                                   \
		const auto& KfA_ = (A);                                                                                         \
		const auto& KfB_ = (B);                                                                                         \
		if (!(KfA_ == KfB_))                                                                                            \
		{                                                                                                               \
			::kftest::ReportFailure(__FILE__, __LINE__,                                                                 \
				"CHECK_EQ(" #A ", " #B "): " + ::kftest::Str(KfA_) + " != " + ::kftest::Str(KfB_));                    \
		}                                                                                                               \
	} while (0)

#define REQUIRE_EQ(A, B)                                                                                                \
	do                                                                                                                  \
	{                                                                                                                   \
		const auto& KfA_ = (A);                                                                                         \
		const auto& KfB_ = (B);                                                                                         \
		if (!(KfA_ == KfB_))                                                                                            \
		{                                                                                                               \
			::kftest::ReportFailure(__FILE__, __LINE__,                                                                 \
				"REQUIRE_EQ(" #A ", " #B "): " + ::kftest::Str(KfA_) + " != " + ::kftest::Str(KfB_));                  \
			return;                                                                                                     \
		}                                                                                                               \
	} while (0)

#define CHECK_NEAR(A, B, Tol)                                                                                           \
	do                                                                                                                  \
	{                                                                                                                   \
		const double KfA_ = static_cast<double>(A);                                                                     \
		const double KfB_ = static_cast<double>(B);                                                                     \
		if (!(std::fabs(KfA_ - KfB_) <= static_cast<double>(Tol)))                                                      \
		{                                                                                                               \
			::kftest::ReportFailure(__FILE__, __LINE__, "CHECK_NEAR(" #A ", " #B ", " #Tol "): " + ::kftest::Str(KfA_) + \
				" vs " + ::kftest::Str(KfB_));                                                                          \
		}                                                                                                               \
	} while (0)
