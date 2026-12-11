// test_connection.cpp - ConnectionString parsing/formatting (what Live Link presets store).
#include "KiFiveConnection.h"
#include "kf_util.h"

using namespace kifive::connection;

TEST_CASE(Connection_FormatAndParseRoundTrip)
{
	ConnectionConfig C;
	CHECK_EQ(FormatConnectionString(C), std::string("Port=39600;BindAddress=0.0.0.0"));
	C.port = 40000;
	C.bind_address = "192.168.1.20";
	const std::string S = FormatConnectionString(C);
	ConnectionConfig D;
	REQUIRE(ParseConnectionString(S, D));
	CHECK_EQ(D.port, static_cast<std::uint16_t>(40000));
	CHECK_EQ(D.bind_address, std::string("192.168.1.20"));
}

TEST_CASE(Connection_AcceptedForms)
{
	ConnectionConfig C;
	std::string Err;
	REQUIRE(ParseConnectionString("", C, &Err));
	CHECK_EQ(C.port, kDefaultPort);
	CHECK_EQ(C.bind_address, std::string(kDefaultBindAddress));

	REQUIRE(ParseConnectionString("  port = 39700 ; bind=127.0.0.1 ; ", C, &Err));
	CHECK_EQ(C.port, static_cast<std::uint16_t>(39700));
	CHECK_EQ(C.bind_address, std::string("127.0.0.1"));

	// Unreal struct ExportText form.
	REQUIRE(ParseConnectionString("(BindAddress=\"10.0.0.5\",Port=39601)", C, &Err));
	CHECK_EQ(C.port, static_cast<std::uint16_t>(39601));
	CHECK_EQ(C.bind_address, std::string("10.0.0.5"));

	// Only one key: the other keeps its default.
	REQUIRE(ParseConnectionString("Port=40001", C, &Err));
	CHECK_EQ(C.port, static_cast<std::uint16_t>(40001));
	CHECK_EQ(C.bind_address, std::string("0.0.0.0"));

	// Unknown keys are ignored (forward compatibility).
	REQUIRE(ParseConnectionString("Port=40002;Future=yes", C, &Err));
	CHECK_EQ(C.port, static_cast<std::uint16_t>(40002));

	// Shorthands.
	REQUIRE(ParseConnectionString("39650", C, &Err));
	CHECK_EQ(C.port, static_cast<std::uint16_t>(39650));
	REQUIRE(ParseConnectionString("192.168.0.7", C, &Err));
	CHECK_EQ(C.bind_address, std::string("192.168.0.7"));
	CHECK_EQ(C.port, kDefaultPort);
	REQUIRE(ParseConnectionString("192.168.0.7:39651", C, &Err));
	CHECK_EQ(C.bind_address, std::string("192.168.0.7"));
	CHECK_EQ(C.port, static_cast<std::uint16_t>(39651));
}

TEST_CASE(Connection_RejectedForms)
{
	ConnectionConfig C;
	std::string Err;
	CHECK(!ParseConnectionString("Port=0", C, &Err));
	CHECK(!Err.empty());
	CHECK(!ParseConnectionString("Port=65536", C, &Err));
	CHECK(!ParseConnectionString("Port=12ab", C, &Err));
	CHECK(!ParseConnectionString("Port=-5", C, &Err));
	CHECK(!ParseConnectionString("BindAddress=256.0.0.1", C, &Err));
	CHECK(!ParseConnectionString("BindAddress=localhost", C, &Err));
	CHECK(!ParseConnectionString("Port", C, &Err));
	CHECK(!ParseConnectionString("hello", C, &Err));
	CHECK(!ParseConnectionString("1.2.3.4:", C, &Err));
	// Failure leaves the defaults.
	CHECK_EQ(C.port, kDefaultPort);
	CHECK_EQ(C.bind_address, std::string(kDefaultBindAddress));
}

TEST_CASE(Connection_IPv4Validation)
{
	CHECK(IsValidIPv4("0.0.0.0"));
	CHECK(IsValidIPv4("127.0.0.1"));
	CHECK(IsValidIPv4("255.255.255.255"));
	CHECK(!IsValidIPv4(""));
	CHECK(!IsValidIPv4("1.2.3"));
	CHECK(!IsValidIPv4("1.2.3.4.5"));
	CHECK(!IsValidIPv4("1..3.4"));
	CHECK(!IsValidIPv4("1.2.3.4."));
	CHECK(!IsValidIPv4("1.2.3.1000"));
	CHECK(!IsValidIPv4("1.2.3.256"));
	CHECK(!IsValidIPv4(" 1.2.3.4"));
	CHECK(!IsValidIPv4("::1"));
}

TEST_CASE(Connection_CanonicalIPv4AndSameEndpoint)
{
	CHECK_EQ(CanonicalIPv4("0.0.0.0"), std::string("0.0.0.0"));
	CHECK_EQ(CanonicalIPv4("000.000.000.000"), std::string("0.0.0.0"));
	CHECK_EQ(CanonicalIPv4("010.0.0.001"), std::string("10.0.0.1"));
	CHECK_EQ(CanonicalIPv4("192.168.001.020"), std::string("192.168.1.20"));
	CHECK_EQ(CanonicalIPv4("255.255.255.255"), std::string("255.255.255.255"));
	CHECK(CanonicalIPv4("").empty());
	CHECK(CanonicalIPv4("1.2.3").empty());
	CHECK(CanonicalIPv4("localhost").empty());

	ConnectionConfig A;
	ConnectionConfig B;
	CHECK(SameEndpoint(A, B));
	B.bind_address = "000.0.0.0";
	CHECK(SameEndpoint(A, B));
	B.bind_address = "127.0.0.1";
	CHECK(!SameEndpoint(A, B));
	B = ConnectionConfig();
	B.port = 39601;
	CHECK(!SameEndpoint(A, B));
	// An invalid bind address matches nothing, not even itself.
	A.bind_address = "localhost";
	CHECK(!SameEndpoint(A, A));
}

namespace
{
// What UKiFiveLiveLinkBlueprintLibrary::AddKiFiveSource does with the client's KiFive sources:
// returns the index of the source whose handle it hands out, adding a source only when none can be
// reused.
std::size_t AddKiFiveSourceModel(std::vector<ExistingSource>& Sources, const ConnectionConfig& Wanted)
{
	const int Reused = FindReusableSource(Sources, Wanted);
	if (Reused >= 0)
	{
		return static_cast<std::size_t>(Reused);
	}
	ExistingSource Added;
	Added.endpoint = Wanted;
	Added.active = true;
	Sources.push_back(Added);
	return Sources.size() - 1u;
}
}  // namespace

TEST_CASE(Connection_AddKiFiveSourceReusesTheSourceOnTheSameEndpoint)
{
	std::vector<ExistingSource> Sources;
	const ConnectionConfig Default;
	CHECK_EQ(FindReusableSource(Sources, Default), -1);

	// BeginPlay calls the node on every PIE run / level load: one source, the same handle every time.
	const std::size_t First = AddKiFiveSourceModel(Sources, Default);
	for (int Run = 0; Run < 5; ++Run)
	{
		CHECK_EQ(AddKiFiveSourceModel(Sources, Default), First);
	}
	CHECK_EQ(Sources.size(), static_cast<std::size_t>(1));

	// The same endpoint written differently is the same endpoint.
	ConnectionConfig Padded;
	Padded.bind_address = "000.000.000.000";
	CHECK_EQ(AddKiFiveSourceModel(Sources, Padded), First);

	// Another endpoint gets its own source.
	ConnectionConfig OtherPort;
	OtherPort.port = 39601;
	const std::size_t Second = AddKiFiveSourceModel(Sources, OtherPort);
	CHECK(Second != First);
	ConnectionConfig Loopback;
	Loopback.bind_address = "127.0.0.1";
	const std::size_t Third = AddKiFiveSourceModel(Sources, Loopback);
	CHECK(Third != First && Third != Second);
	CHECK_EQ(Sources.size(), static_cast<std::size_t>(3));
	CHECK_EQ(AddKiFiveSourceModel(Sources, OtherPort), Second);
	CHECK_EQ(AddKiFiveSourceModel(Sources, Loopback), Third);
}

TEST_CASE(Connection_AddKiFiveSourceIgnoresRemovedAndMovedSources)
{
	std::vector<ExistingSource> Sources;
	const ConnectionConfig Default;
	const std::size_t First = AddKiFiveSourceModel(Sources, Default);

	// Removed with "Remove Source" (pending kill) or shutting down: a new source is added and then
	// reused from then on.
	Sources[First].active = false;
	const std::size_t Replacement = AddKiFiveSourceModel(Sources, Default);
	CHECK(Replacement != First);
	CHECK_EQ(AddKiFiveSourceModel(Sources, Default), Replacement);

	// A source whose settings moved it to another port matches its new endpoint, not its old one.
	Sources[Replacement].endpoint.port = 39602;
	ConnectionConfig Moved;
	Moved.port = 39602;
	CHECK_EQ(AddKiFiveSourceModel(Sources, Moved), Replacement);
	const std::size_t Fresh = AddKiFiveSourceModel(Sources, Default);
	CHECK(Fresh != First && Fresh != Replacement);
	CHECK_EQ(Sources.size(), static_cast<std::size_t>(3));

	// With several candidates the first active one wins.
	std::vector<ExistingSource> Two(2);
	Two[0].active = false;
	Two[1].active = true;
	CHECK_EQ(FindReusableSource(Two, Default), 1);
	Two[0].active = true;
	CHECK_EQ(FindReusableSource(Two, Default), 0);
}
