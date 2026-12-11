// test_main.cpp - runner for the KiFive core tests.
//
// Usage: kifive_core_tests [--vectors <protocol/testvectors dir>] [name-filter ...]
// The vectors directory defaults to the compile definition KIFIVE_TESTVECTORS_DIR, then to the
// environment variable KIFIVE_TESTVECTORS_DIR.
#include "kf_test.h"

#include <cstdlib>
#include <cstring>

#ifndef KIFIVE_TESTVECTORS_DIR
#define KIFIVE_TESTVECTORS_DIR ""
#endif

namespace kftest
{

namespace
{
int GFailures = 0;
int GCurrentFailures = 0;
std::string GVectorsDir;
}  // namespace

std::vector<TestCase>& Registry()
{
	static std::vector<TestCase> Tests;
	return Tests;
}

void ReportFailure(const char* File, int Line, const std::string& Message)
{
	++GFailures;
	++GCurrentFailures;
	std::printf("    FAIL %s:%d: %s\n", File, Line, Message.c_str());
}

const std::string& VectorsDir() { return GVectorsDir; }

}  // namespace kftest

int main(int Argc, char** Argv)
{
	std::vector<std::string> Filters;
	kftest::GVectorsDir = KIFIVE_TESTVECTORS_DIR;
	if (const char* Env = std::getenv("KIFIVE_TESTVECTORS_DIR"))
	{
		if (*Env != '\0')
		{
			kftest::GVectorsDir = Env;
		}
	}
	for (int I = 1; I < Argc; ++I)
	{
		if (std::strcmp(Argv[I], "--vectors") == 0 && I + 1 < Argc)
		{
			kftest::GVectorsDir = Argv[++I];
		}
		else
		{
			Filters.emplace_back(Argv[I]);
		}
	}

	int Run = 0;
	int Failed = 0;
	for (const kftest::TestCase& T : kftest::Registry())
	{
		if (!Filters.empty())
		{
			bool bMatch = false;
			for (const std::string& F : Filters)
			{
				bMatch = bMatch || std::string(T.Name).find(F) != std::string::npos;
			}
			if (!bMatch)
			{
				continue;
			}
		}
		kftest::GCurrentFailures = 0;
		T.Fn();
		++Run;
		if (kftest::GCurrentFailures != 0)
		{
			++Failed;
			std::printf("[FAIL] %s (%s:%d)\n", T.Name, T.File, T.Line);
		}
		else
		{
			std::printf("[ OK ] %s\n", T.Name);
		}
	}
	std::printf("\n%d test cases, %d passed, %d failed, %d failed checks\n", Run, Run - Failed, Failed, kftest::GFailures);
	return (Failed == 0 && Run > 0) ? 0 : 1;
}
