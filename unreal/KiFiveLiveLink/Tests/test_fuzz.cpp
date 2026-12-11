// test_fuzz.cpp - robustness of the KFLL parser against truncated, garbled and hostile datagrams.
//
// Every input must be either rejected or decoded into a packet that re-encodes to exactly the same
// bytes (apart from the ignored flags field). Build with -DKIFIVE_SANITIZE=ON (the default in
// Tests/CMakeLists.txt) so AddressSanitizer/UBSan catch any out-of-bounds read.
#include "KiFiveWire.h"
#include "kf_util.h"

using namespace kifive;
using namespace kifive::wire;

namespace
{

/** Parses Bytes with the parser matching its header; checks the round-trip property when accepted. */
ParseStatus ParseAndCheckRoundTrip(const std::vector<std::uint8_t>& Bytes, bool* bAccepted = nullptr)
{
	Header H;
	ParseStatus S = ParseHeader(Bytes.data(), Bytes.size(), H);
	if (bAccepted != nullptr)
	{
		*bAccepted = false;
	}
	if (S != ParseStatus::Ok)
	{
		return S;
	}
	std::vector<std::uint8_t> Reencoded;
	if (H.type == PacketType::Static)
	{
		StaticPacket P;
		S = ParseStatic(Bytes.data(), Bytes.size(), P);
		if (S == ParseStatus::Ok)
		{
			CHECK(EncodeStatic(P, Reencoded));
		}
	}
	else
	{
		FramePacket P;
		S = ParseFrame(Bytes.data(), Bytes.size(), P);
		if (S == ParseStatus::Ok)
		{
			CHECK(EncodeFrame(P, Reencoded));
		}
	}
	if (S == ParseStatus::Ok)
	{
		if (bAccepted != nullptr)
		{
			*bAccepted = true;
		}
		std::vector<std::uint8_t> Expected = Bytes;
		Expected[6] = 0;  // flags are ignored and re-encoded as 0
		Expected[7] = 0;
		CHECK_MSG(Reencoded == Expected, "accepted packet does not round-trip");
	}
	return S;
}

std::vector<std::vector<std::uint8_t>> LoadGoldenKfll()
{
	std::vector<std::vector<std::uint8_t>> Out;
	for (const char* Name : {"kfll_static.bin", "kfll_frame.bin", "kfll_static_basic.bin"})
	{
		std::vector<std::uint8_t> B;
		if (kftest::ReadFile(kftest::VectorsDir() + "/" + Name, B))
		{
			Out.push_back(B);
		}
	}
	return Out;
}

std::string RandomName(kftest::Rng& R, std::size_t MaxLen)
{
	const std::size_t Len = 1u + R.Below(static_cast<std::uint32_t>(MaxLen));
	std::string S;
	for (std::size_t I = 0; I < Len; ++I)
	{
		const std::uint32_t K = R.Below(40u);
		if (K < 26u)
		{
			S.push_back(static_cast<char>('a' + K));
		}
		else if (K < 36u)
		{
			S.push_back(static_cast<char>('0' + (K - 26u)));
		}
		else if (K < 38u)
		{
			S.push_back('_');
		}
		else
		{
			S += "\xC3\xA9";  // multi-byte UTF-8 now and then
		}
	}
	return S;
}

}  // namespace

TEST_CASE(Fuzz_EveryTruncationIsRejected)
{
	const auto Goldens = LoadGoldenKfll();
	REQUIRE_EQ(Goldens.size(), static_cast<std::size_t>(3));
	for (const auto& G : Goldens)
	{
		REQUIRE_EQ(ParseAndCheckRoundTrip(G), ParseStatus::Ok);
		for (std::size_t Len = 0; Len < G.size(); ++Len)
		{
			const std::vector<std::uint8_t> Cut(G.begin(), G.begin() + static_cast<std::ptrdiff_t>(Len));
			bool bAccepted = true;
			ParseAndCheckRoundTrip(Cut, &bAccepted);
			CHECK_MSG(!bAccepted, "truncated to " + std::to_string(Len) + " bytes was accepted");
		}
		// Every extra trailing byte is rejected too.
		for (int Extra = 1; Extra <= 8; ++Extra)
		{
			std::vector<std::uint8_t> Long = G;
			Long.resize(G.size() + static_cast<std::size_t>(Extra), 0xAB);
			bool bAccepted = true;
			ParseAndCheckRoundTrip(Long, &bAccepted);
			CHECK(!bAccepted);
		}
	}
}

TEST_CASE(Fuzz_SingleBitFlips)
{
	const auto Goldens = LoadGoldenKfll();
	REQUIRE_EQ(Goldens.size(), static_cast<std::size_t>(3));
	for (const auto& G : Goldens)
	{
		Header H;
		REQUIRE_EQ(ParseHeader(G.data(), G.size(), H), ParseStatus::Ok);
		const std::size_t SubjectLen = static_cast<std::size_t>(G[8]) | (static_cast<std::size_t>(G[9]) << 8u);
		const std::size_t BodyStart = 10u + SubjectLen + 4u;  // after static_id (STATIC only)
		for (std::size_t Byte = 0; Byte < G.size(); ++Byte)
		{
			for (unsigned Bit = 0; Bit < 8u; ++Bit)
			{
				std::vector<std::uint8_t> B = G;
				B[Byte] = static_cast<std::uint8_t>(B[Byte] ^ (1u << Bit));
				bool bAccepted = false;
				ParseAndCheckRoundTrip(B, &bAccepted);
				if (H.type == PacketType::Static && bAccepted)
				{
					// The CRC covers the STATIC body and the static_id itself: a single flipped bit there
					// is always detected. Only the (ignored) flags and the subject name are unprotected.
					const bool bFlags = Byte == 6u || Byte == 7u;
					const bool bSubject = Byte >= 10u && Byte < 10u + SubjectLen;
					CHECK_MSG(bFlags || bSubject, "STATIC bit flip at byte " + std::to_string(Byte) + " accepted");
					CHECK(Byte < BodyStart - 4u);
				}
			}
		}
	}
}

TEST_CASE(Fuzz_HostileLengthFields)
{
	std::vector<std::uint8_t> Frame;
	std::vector<std::uint8_t> Static;
	REQUIRE(kftest::ReadFile(kftest::VectorsDir() + "/kfll_frame.bin", Frame));
	REQUIRE(kftest::ReadFile(kftest::VectorsDir() + "/kfll_static.bin", Static));
	FramePacket F;
	StaticPacket S;
	{
		// subject length 0xFFFF
		std::vector<std::uint8_t> B = Frame;
		B[8] = 0xFF;
		B[9] = 0xFF;
		CHECK_EQ(ParseFrame(B.data(), B.size(), F), ParseStatus::Truncated);
	}
	{
		// num_bones 0xFFFF (offset: 8 + 2 + 6 + 4 + 4 + 8 = 32)
		std::vector<std::uint8_t> B = Frame;
		B[32] = 0xFF;
		B[33] = 0xFF;
		CHECK_EQ(ParseFrame(B.data(), B.size(), F), ParseStatus::Truncated);
		B[32] = 4;  // one more bone than present
		B[33] = 0;
		CHECK_EQ(ParseFrame(B.data(), B.size(), F), ParseStatus::Truncated);
		B[32] = 2;  // one fewer bone: the rest no longer lines up
		CHECK(ParseFrame(B.data(), B.size(), F) != ParseStatus::Ok);
	}
	{
		// num_curves 0xFFFF (offset 34 + 3 * 28 = 118)
		std::vector<std::uint8_t> B = Frame;
		B[118] = 0xFF;
		B[119] = 0xFF;
		CHECK_EQ(ParseFrame(B.data(), B.size(), F), ParseStatus::Truncated);
	}
	{
		// STATIC num_bones 0xFFFF (offset 8 + 2 + 6 + 4 + 1 = 21)
		std::vector<std::uint8_t> B = Static;
		B[21] = 0xFF;
		B[22] = 0xFF;
		CHECK_EQ(ParseStatic(B.data(), B.size(), S), ParseStatus::Truncated);
	}
	{
		// A bone name length running past the end.
		std::vector<std::uint8_t> B = Static;
		B[23] = 0xFF;
		CHECK_EQ(ParseStatic(B.data(), B.size(), S), ParseStatus::Truncated);
		B[23] = 0;
		CHECK_EQ(ParseStatic(B.data(), B.size(), S), ParseStatus::EmptyName);
	}
	{
		// Header-only datagrams of both types.
		std::vector<std::uint8_t> B(Frame.begin(), Frame.begin() + 8);
		CHECK_EQ(ParseFrame(B.data(), B.size(), F), ParseStatus::Truncated);
		B[4] = 1;
		CHECK_EQ(ParseStatic(B.data(), B.size(), S), ParseStatus::Truncated);
	}
}

TEST_CASE(Fuzz_RandomGarbage)
{
	kftest::Rng R(0xC0FFEEu);
	int Accepted = 0;
	for (int Iter = 0; Iter < 200000; ++Iter)
	{
		const std::size_t Len = R.Below(160u);
		std::vector<std::uint8_t> B(Len);
		for (std::uint8_t& V : B)
		{
			V = R.Byte();
		}
		// Most iterations carry a valid header so the body parsers get exercised.
		if (Len >= 8u && R.Below(10u) != 0u)
		{
			B[0] = 'K';
			B[1] = 'F';
			B[2] = 'L';
			B[3] = 'L';
			B[4] = static_cast<std::uint8_t>(1u + R.Below(2u));
			B[5] = 1;
			if (Len >= 10u && R.Below(2u) == 0u)
			{
				// plausible subject length
				B[8] = static_cast<std::uint8_t>(R.Below(12u));
				B[9] = 0;
			}
		}
		bool bAccepted = false;
		ParseAndCheckRoundTrip(B, &bAccepted);
		Accepted += bAccepted ? 1 : 0;
	}
	// Random bytes essentially never form a valid STATIC (CRC); some tiny FRAMEs can be valid.
	CHECK(Accepted < 200000);
}

TEST_CASE(Fuzz_StructuredRandomPacketsRoundTripAndMutate)
{
	kftest::Rng R(12345u);
	for (int Iter = 0; Iter < 3000; ++Iter)
	{
		StaticPacket P;
		P.subject = RandomName(R, 24u);
		P.role = R.Below(4u) == 0u ? SubjectRole::Basic : SubjectRole::Animation;
		const std::size_t NumBones = P.role == SubjectRole::Basic ? 0u : R.Below(70u);
		for (std::size_t I = 0; I < NumBones; ++I)
		{
			const std::int16_t Parent = I == 0u ? static_cast<std::int16_t>(-1)
			                                    : static_cast<std::int16_t>(static_cast<int>(R.Below(static_cast<std::uint32_t>(I + 1u))) - 1);
			P.bones.push_back({"b" + std::to_string(I) + "_" + RandomName(R, 8u), Parent});
		}
		const std::size_t NumCurves = R.Below(30u);
		for (std::size_t I = 0; I < NumCurves; ++I)
		{
			P.curves.push_back("c" + std::to_string(I) + RandomName(R, 10u));
		}
		std::vector<std::uint8_t> B;
		std::uint32_t Id = 0;
		REQUIRE(EncodeStatic(P, B, &Id));
		StaticPacket Q;
		REQUIRE_EQ(ParseStatic(B.data(), B.size(), Q), ParseStatus::Ok);
		CHECK_EQ(Q.static_id, Id);
		CHECK_EQ(Q.subject, P.subject);
		CHECK_EQ(Q.bones.size(), P.bones.size());
		CHECK_EQ(Q.curves.size(), P.curves.size());

		FramePacket F;
		F.subject = P.subject;
		F.static_id = Id;
		F.frame_seq = static_cast<std::uint32_t>(R.Next());
		F.timestamp_s = R.Range(-1e6, 1e6);
		F.transforms.resize(NumBones);
		for (BoneTransform& T : F.transforms)
		{
			T.tx = static_cast<float>(R.Range(-500, 500));
			T.qw = static_cast<float>(R.Range(-1, 1));
		}
		F.curves.resize(NumCurves);
		for (float& V : F.curves)
		{
			V = static_cast<float>(R.Uniform());
		}
		std::vector<std::uint8_t> FB;
		REQUIRE(EncodeFrame(F, FB));
		FramePacket G;
		REQUIRE_EQ(ParseFrame(FB.data(), FB.size(), G), ParseStatus::Ok);
		CHECK_EQ(G.transforms.size(), NumBones);
		CHECK_EQ(G.timestamp_s, F.timestamp_s);

		// Random mutations of the valid packets: never crash, accepted ones round-trip.
		for (int M = 0; M < 8; ++M)
		{
			std::vector<std::uint8_t> X = (M % 2 == 0) ? B : FB;
			const int Kind = static_cast<int>(R.Below(3u));
			if (Kind == 0 && !X.empty())
			{
				X[R.Below(static_cast<std::uint32_t>(X.size()))] = R.Byte();
			}
			else if (Kind == 1 && !X.empty())
			{
				X.resize(R.Below(static_cast<std::uint32_t>(X.size())));
			}
			else
			{
				X.insert(X.begin() + static_cast<std::ptrdiff_t>(R.Below(static_cast<std::uint32_t>(X.size() + 1u))), R.Byte());
			}
			ParseAndCheckRoundTrip(X);
		}
	}
}
