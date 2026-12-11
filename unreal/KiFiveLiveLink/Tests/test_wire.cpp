// test_wire.cpp - KFLL decoding/encoding against the golden vectors in protocol/testvectors/.
#include "KiFiveWire.h"
#include "kf_util.h"

#include <cstring>
#include <limits>

using namespace kifive;
using namespace kifive::wire;
using kftest::LoadVectors;
using kftest::ReadFile;
using kftest::VectorsDir;

namespace
{

/** Compares a decoded STATIC with the "fields" object of vectors.json. */
void CheckStaticFields(const std::string& Key, const StaticPacket& P, const kfjson::Value& F)
{
	CHECK_MSG(P.subject == F["subject"].text, Key);
	CHECK_EQ(static_cast<int>(P.role), static_cast<int>(F["role"].number));
	CHECK_EQ(static_cast<double>(P.static_id), F["static_id"].number);
	const kfjson::Value& Bones = F["bones"];
	REQUIRE_EQ(P.bones.size(), Bones.Size());
	for (std::size_t I = 0; I < P.bones.size(); ++I)
	{
		CHECK_EQ(P.bones[I].name, Bones[I][0].text);
		CHECK_EQ(static_cast<double>(P.bones[I].parent), Bones[I][1].number);
	}
	const kfjson::Value& Curves = F["curves"];
	REQUIRE_EQ(P.curves.size(), Curves.Size());
	for (std::size_t I = 0; I < P.curves.size(); ++I)
	{
		CHECK_EQ(P.curves[I], Curves[I].text);
	}
}

/** Compares a decoded FRAME with the "fields" object: floats bit-exact after float32 rounding. */
void CheckFrameFields(const std::string& Key, const FramePacket& P, const kfjson::Value& F)
{
	CHECK_MSG(P.subject == F["subject"].text, Key);
	CHECK_EQ(static_cast<double>(P.static_id), F["static_id"].number);
	CHECK_EQ(static_cast<double>(P.frame_seq), F["frame_seq"].number);
	CHECK_EQ(P.timestamp_s, F["timestamp_s"].number);  // f64 on the wire: exact
	const kfjson::Value& Transforms = F["transforms"];
	REQUIRE_EQ(P.transforms.size(), Transforms.Size());
	for (std::size_t I = 0; I < P.transforms.size(); ++I)
	{
		const BoneTransform& T = P.transforms[I];
		const float Got[7] = {T.tx, T.ty, T.tz, T.qx, T.qy, T.qz, T.qw};
		REQUIRE_EQ(Transforms[I].Size(), static_cast<std::size_t>(7));
		for (std::size_t K = 0; K < 7u; ++K)
		{
			// The generator packs struct '<7f' of the JSON doubles: the wire value is float(json).
			CHECK_EQ(Got[K], static_cast<float>(Transforms[I][K].number));
		}
	}
	const kfjson::Value& Curves = F["curves"];
	REQUIRE_EQ(P.curves.size(), Curves.Size());
	for (std::size_t I = 0; I < P.curves.size(); ++I)
	{
		CHECK_EQ(P.curves[I], static_cast<float>(Curves[I].number));
	}
}

}  // namespace

TEST_CASE(Wire_Crc32KnownAnswers)
{
	const char* Check = "123456789";
	CHECK_EQ(Crc32(reinterpret_cast<const std::uint8_t*>(Check), 9u), 0xCBF43926u);
	CHECK_EQ(Crc32(nullptr, 0u), 0u);
	// Chaining equals one pass.
	const std::uint32_t Part = Crc32(reinterpret_cast<const std::uint8_t*>(Check), 4u);
	CHECK_EQ(Crc32(reinterpret_cast<const std::uint8_t*>(Check) + 4, 5u, Part), 0xCBF43926u);
}

TEST_CASE(Wire_GoldenVectorsDecodeAndReencode)
{
	kfjson::Value Vectors;
	REQUIRE(LoadVectors(Vectors));
	int NumKfll = 0;
	for (std::size_t Index = 0; Index < Vectors.keys.size(); ++Index)
	{
		const std::string& Key = Vectors.keys[Index];
		if (Key.rfind("kfll_", 0) != 0)
		{
			continue;
		}
		++NumKfll;
		const kfjson::Value& V = Vectors.values[Index];
		std::vector<std::uint8_t> Bytes;
		REQUIRE(ReadFile(VectorsDir() + "/" + V["file"].text, Bytes));
		CHECK_EQ(static_cast<double>(Bytes.size()), V["size"].number);

		Header H;
		REQUIRE_EQ(ParseHeader(Bytes.data(), Bytes.size(), H), ParseStatus::Ok);
		CHECK_EQ(H.version, kVersion);
		CHECK_EQ(H.flags, static_cast<std::uint16_t>(0));
		const kfjson::Value& F = V["fields"];
		std::vector<std::uint8_t> Encoded;
		if (H.type == PacketType::Static)
		{
			StaticPacket P;
			REQUIRE_EQ(ParseStatic(Bytes.data(), Bytes.size(), P), ParseStatus::Ok);
			CheckStaticFields(Key, P, F);
			// The other parser must refuse it.
			FramePacket Wrong;
			CHECK_EQ(ParseFrame(Bytes.data(), Bytes.size(), Wrong), ParseStatus::WrongType);
			std::uint32_t Id = 0;
			REQUIRE(EncodeStatic(P, Encoded, &Id));
			CHECK_EQ(Id, P.static_id);
		}
		else
		{
			FramePacket P;
			REQUIRE_EQ(ParseFrame(Bytes.data(), Bytes.size(), P), ParseStatus::Ok);
			CheckFrameFields(Key, P, F);
			StaticPacket Wrong;
			CHECK_EQ(ParseStatic(Bytes.data(), Bytes.size(), Wrong), ParseStatus::WrongType);
			REQUIRE(EncodeFrame(P, Encoded));
		}
		CHECK_MSG(Encoded == Bytes, Key + ": re-encoding is not byte-identical");
	}
	CHECK(NumKfll >= 3);  // kfll_static, kfll_frame, kfll_static_basic
}

TEST_CASE(Wire_GoldenEncodeFromJsonFields)
{
	// Build the packets from vectors.json alone (independently of the .bin) and compare bytes.
	kfjson::Value Vectors;
	REQUIRE(LoadVectors(Vectors));
	for (const char* Key : {"kfll_static", "kfll_static_basic"})
	{
		const kfjson::Value& F = Vectors[Key]["fields"];
		StaticPacket P;
		P.subject = F["subject"].text;
		P.role = static_cast<SubjectRole>(static_cast<int>(F["role"].number));
		for (const kfjson::Value& B : F["bones"].items)
		{
			P.bones.push_back({B[0].text, static_cast<std::int16_t>(B[1].number)});
		}
		for (const kfjson::Value& C : F["curves"].items)
		{
			P.curves.push_back(C.text);
		}
		std::vector<std::uint8_t> Encoded;
		std::vector<std::uint8_t> Golden;
		std::uint32_t Id = 0;
		REQUIRE(EncodeStatic(P, Encoded, &Id));
		REQUIRE(ReadFile(VectorsDir() + "/" + Vectors[Key]["file"].text, Golden));
		CHECK_EQ(static_cast<double>(Id), F["static_id"].number);
		CHECK_MSG(Encoded == Golden, Key);
	}
	{
		const kfjson::Value& F = Vectors["kfll_frame"]["fields"];
		FramePacket P;
		P.subject = F["subject"].text;
		P.static_id = static_cast<std::uint32_t>(F["static_id"].number);
		P.frame_seq = static_cast<std::uint32_t>(F["frame_seq"].number);
		P.timestamp_s = F["timestamp_s"].number;
		for (const kfjson::Value& T : F["transforms"].items)
		{
			BoneTransform B;
			B.tx = static_cast<float>(T[0].number);
			B.ty = static_cast<float>(T[1].number);
			B.tz = static_cast<float>(T[2].number);
			B.qx = static_cast<float>(T[3].number);
			B.qy = static_cast<float>(T[4].number);
			B.qz = static_cast<float>(T[5].number);
			B.qw = static_cast<float>(T[6].number);
			P.transforms.push_back(B);
		}
		for (const kfjson::Value& C : F["curves"].items)
		{
			P.curves.push_back(static_cast<float>(C.number));
		}
		std::vector<std::uint8_t> Encoded;
		std::vector<std::uint8_t> Golden;
		REQUIRE(EncodeFrame(P, Encoded));
		REQUIRE(ReadFile(VectorsDir() + "/" + Vectors["kfll_frame"]["file"].text, Golden));
		CHECK(Encoded == Golden);
	}
}

TEST_CASE(Wire_GoldenFrameMatchesGoldenStatic)
{
	kfjson::Value Vectors;
	REQUIRE(LoadVectors(Vectors));
	std::vector<std::uint8_t> S;
	std::vector<std::uint8_t> F;
	REQUIRE(ReadFile(VectorsDir() + "/kfll_static.bin", S));
	REQUIRE(ReadFile(VectorsDir() + "/kfll_frame.bin", F));
	StaticPacket Static;
	FramePacket Frame;
	REQUIRE_EQ(ParseStatic(S.data(), S.size(), Static), ParseStatus::Ok);
	REQUIRE_EQ(ParseFrame(F.data(), F.size(), Frame), ParseStatus::Ok);
	CHECK_EQ(Frame.static_id, Static.static_id);
	CHECK_EQ(Frame.transforms.size(), Static.bones.size());
	CHECK_EQ(Frame.curves.size(), Static.curves.size());
	CHECK_EQ(Frame.subject, Static.subject);
}

TEST_CASE(Wire_RejectsOtherProtocolsAndHeaders)
{
	// A KFV1 (phone -> hub) packet sent to the Live Link port must be rejected by magic.
	std::vector<std::uint8_t> Kfv1;
	REQUIRE(ReadFile(VectorsDir() + "/kfv1_frame.bin", Kfv1));
	Header H;
	StaticPacket S;
	FramePacket F;
	CHECK_EQ(ParseHeader(Kfv1.data(), Kfv1.size(), H), ParseStatus::BadMagic);
	CHECK_EQ(ParseStatic(Kfv1.data(), Kfv1.size(), S), ParseStatus::BadMagic);
	CHECK_EQ(ParseFrame(Kfv1.data(), Kfv1.size(), F), ParseStatus::BadMagic);

	std::vector<std::uint8_t> Golden;
	REQUIRE(ReadFile(VectorsDir() + "/kfll_frame.bin", Golden));
	{
		std::vector<std::uint8_t> B = Golden;
		B[5] = 2;  // version 2
		CHECK_EQ(ParseHeader(B.data(), B.size(), H), ParseStatus::UnsupportedVersion);
		CHECK_EQ(ParseFrame(B.data(), B.size(), F), ParseStatus::UnsupportedVersion);
		B[5] = 0;  // version 0
		CHECK_EQ(ParseFrame(B.data(), B.size(), F), ParseStatus::UnsupportedVersion);
	}
	{
		std::vector<std::uint8_t> B = Golden;
		B[4] = 3;  // unknown type
		CHECK_EQ(ParseHeader(B.data(), B.size(), H), ParseStatus::UnknownType);
		CHECK_EQ(ParseFrame(B.data(), B.size(), F), ParseStatus::UnknownType);
	}
	{
		std::vector<std::uint8_t> B = Golden;
		B[6] = 0xFF;  // flags are ignored in version 1
		B[7] = 0x01;
		CHECK_EQ(ParseFrame(B.data(), B.size(), F), ParseStatus::Ok);
	}
	CHECK_EQ(ParseHeader(nullptr, 0u, H), ParseStatus::TooShort);
	CHECK_EQ(ParseStatic(nullptr, 100u, S), ParseStatus::TooShort);
	CHECK_EQ(ParseFrame(Golden.data(), 7u, F), ParseStatus::TooShort);
}

TEST_CASE(Wire_StaticValidationRules)
{
	auto Encode = [](const StaticPacket& P) {
		std::vector<std::uint8_t> B;
		EncodeStatic(P, B, nullptr);
		return B;
	};
	// Re-computes the CRC after a manual mutation of the body.
	auto FixCrc = [](std::vector<std::uint8_t>& B, std::size_t SubjectLen) {
		const std::size_t IdPos = 8u + 2u + SubjectLen;
		const std::uint32_t Crc = Crc32(B.data() + IdPos + 4u, B.size() - IdPos - 4u);
		for (unsigned K = 0; K < 4u; ++K)
		{
			B[IdPos + K] = static_cast<std::uint8_t>((Crc >> (8u * K)) & 0xFFu);
		}
	};
	StaticPacket Base;
	Base.subject = "S";
	Base.role = SubjectRole::Animation;
	Base.bones = {{"root", -1}, {"pelvis", 0}, {"spine", 1}};
	Base.curves = {"A", "B"};
	StaticPacket Out;
	{
		const std::vector<std::uint8_t> B = Encode(Base);
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::Ok);
	}
	{
		// Corrupt the static_id.
		std::vector<std::uint8_t> B = Encode(Base);
		B[11] ^= 0x01u;
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::StaticIdMismatch);
	}
	{
		// Forward parent reference (bone 1 -> parent 2): byte offset of bone 1's parent field.
		std::vector<std::uint8_t> B = Encode(Base);
		const std::size_t Bone1Parent = 8u + 2u + 1u + 4u + 1u + 2u + (1u + 4u + 2u) + (1u + 6u);
		B[Bone1Parent] = 2;
		FixCrc(B, 1u);
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::InvalidParent);
		B[Bone1Parent] = 1;  // self reference
		FixCrc(B, 1u);
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::InvalidParent);
		B[Bone1Parent] = 0xFE;  // -2
		B[Bone1Parent + 1u] = 0xFF;
		FixCrc(B, 1u);
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::InvalidParent);
	}
	{
		// Role 2.
		std::vector<std::uint8_t> B = Encode(Base);
		B[15] = 2;
		FixCrc(B, 1u);
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::InvalidRole);
	}
	{
		// Basic role with bones.
		std::vector<std::uint8_t> B = Encode(Base);
		B[15] = 1;
		FixCrc(B, 1u);
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::BasicRoleWithBones);
		StaticPacket P = Base;
		P.role = SubjectRole::Basic;
		std::vector<std::uint8_t> Dummy;
		CHECK(!EncodeStatic(P, Dummy));
	}
	{
		// Duplicate bone names (case-insensitive, like FName).
		StaticPacket P = Base;
		P.bones[2].name = "PELVIS";
		const std::vector<std::uint8_t> B = Encode(P);
		REQUIRE(!B.empty());
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::DuplicateName);
		P = Base;
		P.curves = {"JawOpen", "jawopen"};
		const std::vector<std::uint8_t> C = Encode(P);
		CHECK_EQ(ParseStatic(C.data(), C.size(), Out), ParseStatus::DuplicateName);
		// Same name as a bone and as a curve is fine.
		P = Base;
		P.curves = {"pelvis"};
		const std::vector<std::uint8_t> D = Encode(P);
		CHECK_EQ(ParseStatic(D.data(), D.size(), Out), ParseStatus::Ok);
	}
	{
		// Invalid UTF-8 / NUL in names.
		StaticPacket P = Base;
		std::vector<std::uint8_t> Dummy;
		P.bones[1].name = std::string("pel\0vis", 7);
		CHECK(!EncodeStatic(P, Dummy));
		std::vector<std::uint8_t> B = Encode(Base);
		B[8u + 2u + 1u + 4u + 1u + 2u + 1u] = 0xC0;  // first byte of "root" -> invalid lead byte
		FixCrc(B, 1u);
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::InvalidUtf8);
	}
	{
		// Empty subject.
		std::vector<std::uint8_t> B = {'K', 'F', 'L', 'L', 1, 1, 0, 0, 0, 0};
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::EmptyName);
		FramePacket Frame;
		CHECK_EQ(ParseFrame(B.data(), B.size(), Frame), ParseStatus::WrongType);
	}
	{
		// Trailing byte.
		std::vector<std::uint8_t> B = Encode(Base);
		B.push_back(0);
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::TrailingBytes);
	}
	{
		// Subject longer than the FName limit.
		StaticPacket P = Base;
		P.subject.assign(kMaxSubjectNameBytes + 1u, 'x');
		std::vector<std::uint8_t> Dummy;
		CHECK(!EncodeStatic(P, Dummy));
		P.subject.assign(kMaxSubjectNameBytes, 'x');
		const std::vector<std::uint8_t> B = Encode(P);
		CHECK_EQ(ParseStatic(B.data(), B.size(), Out), ParseStatus::Ok);
		std::vector<std::uint8_t> Long = B;
		// Patch the subject length to 1024 and insert one more byte: rejected as too long.
		Long[8] = 0x00;
		Long[9] = 0x04;
		Long.insert(Long.begin() + 10, 'x');
		CHECK_EQ(ParseStatic(Long.data(), Long.size(), Out), ParseStatus::NameTooLong);
	}
}

TEST_CASE(Wire_Utf8Validation)
{
	auto V = [](const std::string& S) { return IsValidUtf8(S.data(), S.size()); };
	CHECK(V("pelvis"));
	CHECK(V("\xC3\xA9"));          // e acute
	CHECK(V("\xE2\x82\xAC"));      // euro
	CHECK(V("\xF0\x9F\x98\x80"));  // emoji
	CHECK(!V(std::string("a\0b", 3)));
	CHECK(!V("\xC0\xAF"));          // overlong '/'
	CHECK(!V("\xE0\x80\xAF"));      // overlong
	CHECK(!V("\xED\xA0\x80"));      // surrogate
	CHECK(!V("\xF4\x90\x80\x80"));  // > U+10FFFF
	CHECK(!V("\x80"));              // lone continuation
	CHECK(!V("\xE2\x82"));          // truncated
	CHECK(!V("\xFF"));
	CHECK(AsciiIEquals("Pelvis", "pELVIS"));
	CHECK(!AsciiIEquals("pelvis", "pelvi"));
	CHECK_EQ(AsciiLower("KiFive_Face"), std::string("kifive_face"));
}

TEST_CASE(Wire_SanitizeFrame)
{
	FramePacket F;
	F.subject = "S";
	BoneTransform Good;
	Good.qx = 0.0f;
	Good.qy = 0.0f;
	Good.qz = 2.0f;  // not normalised
	Good.qw = 0.0f;
	BoneTransform Nan;
	Nan.tx = std::nanf("");
	Nan.qx = std::nanf("");
	BoneTransform Zero;
	Zero.qw = 0.0f;
	F.transforms = {Good, Nan, Zero};
	F.curves = {0.5f, std::numeric_limits<float>::infinity()};
	F.timestamp_s = std::nan("");
	const SanitizeReport R = SanitizeFrame(F);
	CHECK_EQ(R.transforms_fixed, static_cast<std::size_t>(2));
	CHECK_EQ(R.curves_fixed, static_cast<std::size_t>(1));
	CHECK(R.timestamp_fixed);
	CHECK_EQ(F.transforms[0].qz, 1.0f);
	CHECK_EQ(F.transforms[1].tx, 0.0f);
	CHECK_EQ(F.transforms[1].qw, 1.0f);
	CHECK_EQ(F.transforms[2].qw, 1.0f);
	CHECK_EQ(F.curves[0], 0.5f);
	CHECK_EQ(F.curves[1], 0.0f);
	CHECK_EQ(F.timestamp_s, 0.0);
}
