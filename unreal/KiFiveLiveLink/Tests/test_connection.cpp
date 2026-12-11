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
