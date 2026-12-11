// KiFiveWire.cpp - KFLL decoding/encoding, see KiFiveWire.h and docs/SPEC.md section 10.
#include "KiFiveWire.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace kifive
{
namespace wire
{
// Named (not anonymous) detail namespace: this file is also compiled in Unreal unity builds,
// where anonymous namespaces of different .cpp files end up in one translation unit.
namespace wire_detail
{

constexpr std::uint8_t kMagic[4] = {0x4B, 0x46, 0x4C, 0x4C};  // "KFLL"

struct CrcTable
{
	std::uint32_t Entries[256];
};

constexpr CrcTable MakeCrcTable()
{
	CrcTable Table{};
	for (std::uint32_t I = 0; I < 256u; ++I)
	{
		std::uint32_t C = I;
		for (int K = 0; K < 8; ++K)
		{
			C = (C & 1u) != 0u ? (0xEDB88320u ^ (C >> 1)) : (C >> 1);
		}
		Table.Entries[I] = C;
	}
	return Table;
}

constexpr CrcTable kCrcTable = MakeCrcTable();

/** Bounds-checked little-endian reader over one datagram. Every accessor fails instead of overrunning. */
class Reader
{
public:
	Reader(const std::uint8_t* InData, std::size_t InSize) : Data(InData), Size(InSize) {}

	std::size_t Remaining() const { return Size - Pos; }
	std::size_t Position() const { return Pos; }

	bool ReadU8(std::uint8_t& V)
	{
		if (Remaining() < 1u)
		{
			return false;
		}
		V = Data[Pos];
		Pos += 1u;
		return true;
	}

	bool ReadU16(std::uint16_t& V)
	{
		if (Remaining() < 2u)
		{
			return false;
		}
		V = static_cast<std::uint16_t>(static_cast<unsigned>(Data[Pos]) | (static_cast<unsigned>(Data[Pos + 1u]) << 8u));
		Pos += 2u;
		return true;
	}

	bool ReadI16(std::int16_t& V)
	{
		std::uint16_t U = 0;
		if (!ReadU16(U))
		{
			return false;
		}
		// Two's complement without relying on implementation-defined narrowing.
		const std::int32_t S = U >= 0x8000u ? static_cast<std::int32_t>(U) - 0x10000 : static_cast<std::int32_t>(U);
		V = static_cast<std::int16_t>(S);
		return true;
	}

	bool ReadU32(std::uint32_t& V)
	{
		if (Remaining() < 4u)
		{
			return false;
		}
		V = static_cast<std::uint32_t>(Data[Pos]) | (static_cast<std::uint32_t>(Data[Pos + 1u]) << 8u) |
			(static_cast<std::uint32_t>(Data[Pos + 2u]) << 16u) | (static_cast<std::uint32_t>(Data[Pos + 3u]) << 24u);
		Pos += 4u;
		return true;
	}

	bool ReadU64(std::uint64_t& V)
	{
		std::uint32_t Lo = 0;
		std::uint32_t Hi = 0;
		if (Remaining() < 8u || !ReadU32(Lo) || !ReadU32(Hi))
		{
			return false;
		}
		V = static_cast<std::uint64_t>(Lo) | (static_cast<std::uint64_t>(Hi) << 32u);
		return true;
	}

	bool ReadF32(float& V)
	{
		std::uint32_t Bits = 0;
		if (!ReadU32(Bits))
		{
			return false;
		}
		static_assert(sizeof(float) == 4, "IEEE-754 binary32 expected");
		std::memcpy(&V, &Bits, sizeof(V));
		return true;
	}

	bool ReadF64(double& V)
	{
		std::uint64_t Bits = 0;
		if (!ReadU64(Bits))
		{
			return false;
		}
		static_assert(sizeof(double) == 8, "IEEE-754 binary64 expected");
		std::memcpy(&V, &Bits, sizeof(V));
		return true;
	}

	bool ReadBytes(std::size_t Count, const std::uint8_t*& Out)
	{
		if (Remaining() < Count)
		{
			return false;
		}
		Out = Data + Pos;
		Pos += Count;
		return true;
	}

private:
	const std::uint8_t* Data;
	std::size_t Size;
	std::size_t Pos = 0;
};

class Writer
{
public:
	explicit Writer(std::vector<std::uint8_t>& InOut) : Out(InOut) {}

	void U8(std::uint8_t V) { Out.push_back(V); }
	void U16(std::uint16_t V)
	{
		Out.push_back(static_cast<std::uint8_t>(V & 0xFFu));
		Out.push_back(static_cast<std::uint8_t>((V >> 8u) & 0xFFu));
	}
	void I16(std::int16_t V)
	{
		const std::int32_t S = V;
		U16(static_cast<std::uint16_t>(S < 0 ? S + 0x10000 : S));
	}
	void U32(std::uint32_t V)
	{
		for (unsigned Shift = 0; Shift < 32u; Shift += 8u)
		{
			Out.push_back(static_cast<std::uint8_t>((V >> Shift) & 0xFFu));
		}
	}
	void U64(std::uint64_t V)
	{
		U32(static_cast<std::uint32_t>(V & 0xFFFFFFFFull));
		U32(static_cast<std::uint32_t>(V >> 32u));
	}
	void F32(float V)
	{
		std::uint32_t Bits = 0;
		std::memcpy(&Bits, &V, sizeof(Bits));
		U32(Bits);
	}
	void F64(double V)
	{
		std::uint64_t Bits = 0;
		std::memcpy(&Bits, &V, sizeof(Bits));
		U64(Bits);
	}
	void Bytes(const std::string& S) { Out.insert(Out.end(), S.begin(), S.end()); }

private:
	std::vector<std::uint8_t>& Out;
};

/** Reads a u8- or u16-length-prefixed UTF-8 name into Out, validating it. */
ParseStatus ReadName(Reader& R, bool bWideLength, std::size_t MaxBytes, std::string& Out)
{
	std::size_t Length = 0;
	if (bWideLength)
	{
		std::uint16_t L = 0;
		if (!R.ReadU16(L))
		{
			return ParseStatus::Truncated;
		}
		Length = L;
	}
	else
	{
		std::uint8_t L = 0;
		if (!R.ReadU8(L))
		{
			return ParseStatus::Truncated;
		}
		Length = L;
	}
	if (Length == 0u)
	{
		return ParseStatus::EmptyName;
	}
	const std::uint8_t* Bytes = nullptr;
	if (!R.ReadBytes(Length, Bytes))
	{
		return ParseStatus::Truncated;
	}
	if (Length > MaxBytes)
	{
		return ParseStatus::NameTooLong;
	}
	const char* Chars = reinterpret_cast<const char*>(Bytes);
	if (!IsValidUtf8(Chars, Length))
	{
		return ParseStatus::InvalidUtf8;
	}
	Out.assign(Chars, Length);
	return ParseStatus::Ok;
}

/** Reads and checks the 8-byte header and the expected type. */
ParseStatus ReadHeader(Reader& R, PacketType Expected)
{
	Header H;
	const std::uint8_t* Magic = nullptr;
	std::uint8_t Type = 0;
	if (!R.ReadBytes(4u, Magic) || !R.ReadU8(Type) || !R.ReadU8(H.version) || !R.ReadU16(H.flags))
	{
		return ParseStatus::TooShort;
	}
	if (std::memcmp(Magic, kMagic, 4u) != 0)
	{
		return ParseStatus::BadMagic;
	}
	if (H.version != kVersion)
	{
		return ParseStatus::UnsupportedVersion;
	}
	if (Type != static_cast<std::uint8_t>(PacketType::Static) && Type != static_cast<std::uint8_t>(PacketType::Frame))
	{
		return ParseStatus::UnknownType;
	}
	if (Type != static_cast<std::uint8_t>(Expected))
	{
		return ParseStatus::WrongType;
	}
	return ParseStatus::Ok;
}

/** True when all names are distinct under ASCII case folding (FName semantics). */
bool AllUniqueCaseInsensitive(std::vector<std::string>& LoweredScratch)
{
	std::sort(LoweredScratch.begin(), LoweredScratch.end());
	return std::adjacent_find(LoweredScratch.begin(), LoweredScratch.end()) == LoweredScratch.end();
}

bool IsEncodableName(const std::string& Name, std::size_t MaxBytes)
{
	return !Name.empty() && Name.size() <= MaxBytes && IsValidUtf8(Name.data(), Name.size());
}

}  // namespace wire_detail

const char* ParseStatusName(ParseStatus Status)
{
	switch (Status)
	{
	case ParseStatus::Ok: return "ok";
	case ParseStatus::TooShort: return "too short";
	case ParseStatus::BadMagic: return "bad magic";
	case ParseStatus::UnsupportedVersion: return "unsupported version";
	case ParseStatus::UnknownType: return "unknown type";
	case ParseStatus::WrongType: return "wrong type";
	case ParseStatus::Truncated: return "truncated";
	case ParseStatus::TrailingBytes: return "trailing bytes";
	case ParseStatus::EmptyName: return "empty name";
	case ParseStatus::NameTooLong: return "name too long";
	case ParseStatus::InvalidUtf8: return "invalid UTF-8";
	case ParseStatus::InvalidRole: return "invalid role";
	case ParseStatus::BasicRoleWithBones: return "basic role with bones";
	case ParseStatus::InvalidParent: return "invalid parent";
	case ParseStatus::DuplicateName: return "duplicate name";
	case ParseStatus::StaticIdMismatch: return "static_id mismatch";
	}
	return "unknown status";
}

std::uint32_t Crc32(const std::uint8_t* Data, std::size_t Size, std::uint32_t Crc)
{
	std::uint32_t C = Crc ^ 0xFFFFFFFFu;
	for (std::size_t I = 0; I < Size; ++I)
	{
		C = wire_detail::kCrcTable.Entries[(C ^ Data[I]) & 0xFFu] ^ (C >> 8u);
	}
	return C ^ 0xFFFFFFFFu;
}

ParseStatus ParseHeader(const std::uint8_t* Data, std::size_t Size, Header& Out)
{
	if (Data == nullptr || Size < kHeaderSize)
	{
		return ParseStatus::TooShort;
	}
	if (std::memcmp(Data, wire_detail::kMagic, 4u) != 0)
	{
		return ParseStatus::BadMagic;
	}
	const std::uint8_t Type = Data[4];
	Out.version = Data[5];
	Out.flags = static_cast<std::uint16_t>(static_cast<unsigned>(Data[6]) | (static_cast<unsigned>(Data[7]) << 8u));
	if (Out.version != kVersion)
	{
		return ParseStatus::UnsupportedVersion;
	}
	if (Type == static_cast<std::uint8_t>(PacketType::Static))
	{
		Out.type = PacketType::Static;
	}
	else if (Type == static_cast<std::uint8_t>(PacketType::Frame))
	{
		Out.type = PacketType::Frame;
	}
	else
	{
		return ParseStatus::UnknownType;
	}
	return ParseStatus::Ok;
}

ParseStatus ParseStatic(const std::uint8_t* Data, std::size_t Size, StaticPacket& Out)
{
	using namespace wire_detail;
	if (Data == nullptr)
	{
		return ParseStatus::TooShort;
	}
	Reader R(Data, Size);
	ParseStatus S = ReadHeader(R, PacketType::Static);
	if (S != ParseStatus::Ok)
	{
		return S;
	}
	S = ReadName(R, /*bWideLength=*/true, kMaxSubjectNameBytes, Out.subject);
	if (S != ParseStatus::Ok)
	{
		return S;
	}
	if (!R.ReadU32(Out.static_id))
	{
		return ParseStatus::Truncated;
	}
	const std::size_t BodyStart = R.Position();

	std::uint8_t Role = 0;
	if (!R.ReadU8(Role))
	{
		return ParseStatus::Truncated;
	}
	if (Role > static_cast<std::uint8_t>(SubjectRole::Basic))
	{
		return ParseStatus::InvalidRole;
	}
	Out.role = static_cast<SubjectRole>(Role);

	std::uint16_t NumBones = 0;
	if (!R.ReadU16(NumBones))
	{
		return ParseStatus::Truncated;
	}
	if (Out.role == SubjectRole::Basic && NumBones != 0u)
	{
		return ParseStatus::BasicRoleWithBones;
	}
	// Each bone needs at least 1 (len) + 1 (name) + 2 (parent) bytes, plus 2 for num_curves after
	// the list: reject impossible counts before allocating anything.
	if (static_cast<std::size_t>(NumBones) * 4u + 2u > R.Remaining())
	{
		return ParseStatus::Truncated;
	}
	Out.bones.resize(NumBones);
	for (std::size_t I = 0; I < NumBones; ++I)
	{
		BoneDef& Bone = Out.bones[I];
		S = ReadName(R, /*bWideLength=*/false, 255u, Bone.name);
		if (S != ParseStatus::Ok)
		{
			return S;
		}
		if (!R.ReadI16(Bone.parent))
		{
			return ParseStatus::Truncated;
		}
		if (Bone.parent < -1 || (Bone.parent >= 0 && static_cast<std::size_t>(Bone.parent) >= I))
		{
			return ParseStatus::InvalidParent;
		}
	}

	std::uint16_t NumCurves = 0;
	if (!R.ReadU16(NumCurves))
	{
		return ParseStatus::Truncated;
	}
	if (static_cast<std::size_t>(NumCurves) * 2u > R.Remaining())
	{
		return ParseStatus::Truncated;
	}
	Out.curves.resize(NumCurves);
	for (std::size_t I = 0; I < NumCurves; ++I)
	{
		S = ReadName(R, /*bWideLength=*/false, 255u, Out.curves[I]);
		if (S != ParseStatus::Ok)
		{
			return S;
		}
	}
	if (R.Remaining() != 0u)
	{
		return ParseStatus::TrailingBytes;
	}

	std::vector<std::string> Lowered;
	Lowered.reserve(Out.bones.size());
	for (const BoneDef& Bone : Out.bones)
	{
		Lowered.push_back(AsciiLower(Bone.name));
	}
	if (!AllUniqueCaseInsensitive(Lowered))
	{
		return ParseStatus::DuplicateName;
	}
	Lowered.clear();
	for (const std::string& Curve : Out.curves)
	{
		Lowered.push_back(AsciiLower(Curve));
	}
	if (!AllUniqueCaseInsensitive(Lowered))
	{
		return ParseStatus::DuplicateName;
	}

	if (Crc32(Data + BodyStart, Size - BodyStart) != Out.static_id)
	{
		return ParseStatus::StaticIdMismatch;
	}
	return ParseStatus::Ok;
}

ParseStatus ParseFrame(const std::uint8_t* Data, std::size_t Size, FramePacket& Out)
{
	using namespace wire_detail;
	if (Data == nullptr)
	{
		return ParseStatus::TooShort;
	}
	Reader R(Data, Size);
	ParseStatus S = ReadHeader(R, PacketType::Frame);
	if (S != ParseStatus::Ok)
	{
		return S;
	}
	S = ReadName(R, /*bWideLength=*/true, kMaxSubjectNameBytes, Out.subject);
	if (S != ParseStatus::Ok)
	{
		return S;
	}
	std::uint16_t NumBones = 0;
	if (!R.ReadU32(Out.static_id) || !R.ReadU32(Out.frame_seq) || !R.ReadF64(Out.timestamp_s) || !R.ReadU16(NumBones))
	{
		return ParseStatus::Truncated;
	}
	// transforms + the u16 num_curves that follows them must fit.
	if (static_cast<std::size_t>(NumBones) * kTransformRecordBytes + 2u > R.Remaining())
	{
		return ParseStatus::Truncated;
	}
	Out.transforms.resize(NumBones);
	for (BoneTransform& T : Out.transforms)
	{
		// Cannot fail: the size was checked above. Still evaluated for safety.
		if (!R.ReadF32(T.tx) || !R.ReadF32(T.ty) || !R.ReadF32(T.tz) || !R.ReadF32(T.qx) || !R.ReadF32(T.qy) ||
			!R.ReadF32(T.qz) || !R.ReadF32(T.qw))
		{
			return ParseStatus::Truncated;
		}
	}
	std::uint16_t NumCurves = 0;
	if (!R.ReadU16(NumCurves))
	{
		return ParseStatus::Truncated;
	}
	if (static_cast<std::size_t>(NumCurves) * 4u > R.Remaining())
	{
		return ParseStatus::Truncated;
	}
	Out.curves.resize(NumCurves);
	for (float& V : Out.curves)
	{
		if (!R.ReadF32(V))
		{
			return ParseStatus::Truncated;
		}
	}
	if (R.Remaining() != 0u)
	{
		return ParseStatus::TrailingBytes;
	}
	return ParseStatus::Ok;
}

bool EncodeStatic(const StaticPacket& In, std::vector<std::uint8_t>& Out, std::uint32_t* OutStaticId)
{
	using namespace wire_detail;
	Out.clear();
	if (!IsEncodableName(In.subject, kMaxSubjectNameBytes) || In.bones.size() > 0xFFFFu || In.curves.size() > 0xFFFFu)
	{
		return false;
	}
	if (In.role != SubjectRole::Animation && In.role != SubjectRole::Basic)
	{
		return false;
	}
	if (In.role == SubjectRole::Basic && !In.bones.empty())
	{
		return false;
	}
	std::vector<std::uint8_t> Body;
	Writer B(Body);
	B.U8(static_cast<std::uint8_t>(In.role));
	B.U16(static_cast<std::uint16_t>(In.bones.size()));
	for (std::size_t I = 0; I < In.bones.size(); ++I)
	{
		const BoneDef& Bone = In.bones[I];
		if (!IsEncodableName(Bone.name, 255u) ||
			Bone.parent < -1 || (Bone.parent >= 0 && static_cast<std::size_t>(Bone.parent) >= I))
		{
			return false;
		}
		B.U8(static_cast<std::uint8_t>(Bone.name.size()));
		B.Bytes(Bone.name);
		B.I16(Bone.parent);
	}
	B.U16(static_cast<std::uint16_t>(In.curves.size()));
	for (const std::string& Curve : In.curves)
	{
		if (!IsEncodableName(Curve, 255u))
		{
			return false;
		}
		B.U8(static_cast<std::uint8_t>(Curve.size()));
		B.Bytes(Curve);
	}
	const std::uint32_t StaticId = Crc32(Body.data(), Body.size());

	Out.reserve(kHeaderSize + 2u + In.subject.size() + 4u + Body.size());
	Writer W(Out);
	W.Bytes(std::string(reinterpret_cast<const char*>(kMagic), 4u));
	W.U8(static_cast<std::uint8_t>(PacketType::Static));
	W.U8(kVersion);
	W.U16(0u);
	W.U16(static_cast<std::uint16_t>(In.subject.size()));
	W.Bytes(In.subject);
	W.U32(StaticId);
	Out.insert(Out.end(), Body.begin(), Body.end());
	if (OutStaticId != nullptr)
	{
		*OutStaticId = StaticId;
	}
	return true;
}

bool EncodeFrame(const FramePacket& In, std::vector<std::uint8_t>& Out)
{
	using namespace wire_detail;
	Out.clear();
	if (!IsEncodableName(In.subject, kMaxSubjectNameBytes) || In.transforms.size() > 0xFFFFu || In.curves.size() > 0xFFFFu)
	{
		return false;
	}
	Out.reserve(kHeaderSize + 2u + In.subject.size() + 18u + In.transforms.size() * kTransformRecordBytes + 2u +
		In.curves.size() * 4u);
	Writer W(Out);
	W.Bytes(std::string(reinterpret_cast<const char*>(kMagic), 4u));
	W.U8(static_cast<std::uint8_t>(PacketType::Frame));
	W.U8(kVersion);
	W.U16(0u);
	W.U16(static_cast<std::uint16_t>(In.subject.size()));
	W.Bytes(In.subject);
	W.U32(In.static_id);
	W.U32(In.frame_seq);
	W.F64(In.timestamp_s);
	W.U16(static_cast<std::uint16_t>(In.transforms.size()));
	for (const BoneTransform& T : In.transforms)
	{
		W.F32(T.tx);
		W.F32(T.ty);
		W.F32(T.tz);
		W.F32(T.qx);
		W.F32(T.qy);
		W.F32(T.qz);
		W.F32(T.qw);
	}
	W.U16(static_cast<std::uint16_t>(In.curves.size()));
	for (float V : In.curves)
	{
		W.F32(V);
	}
	return true;
}

SanitizeReport SanitizeFrame(FramePacket& Frame)
{
	SanitizeReport Report;
	for (BoneTransform& T : Frame.transforms)
	{
		bool bFixed = false;
		float* Translation[3] = {&T.tx, &T.ty, &T.tz};
		for (float* C : Translation)
		{
			if (!std::isfinite(*C))
			{
				*C = 0.0f;
				bFixed = true;
			}
		}
		const double X = T.qx;
		const double Y = T.qy;
		const double Z = T.qz;
		const double W = T.qw;
		const double N = std::sqrt(X * X + Y * Y + Z * Z + W * W);
		if (!std::isfinite(N) || N < 1e-6)
		{
			T.qx = 0.0f;
			T.qy = 0.0f;
			T.qz = 0.0f;
			T.qw = 1.0f;
			bFixed = true;
		}
		else if (std::fabs(N - 1.0) > 1e-6)
		{
			T.qx = static_cast<float>(X / N);
			T.qy = static_cast<float>(Y / N);
			T.qz = static_cast<float>(Z / N);
			T.qw = static_cast<float>(W / N);
		}
		if (bFixed)
		{
			++Report.transforms_fixed;
		}
	}
	for (float& V : Frame.curves)
	{
		if (!std::isfinite(V))
		{
			V = 0.0f;
			++Report.curves_fixed;
		}
	}
	if (!std::isfinite(Frame.timestamp_s))
	{
		Frame.timestamp_s = 0.0;
		Report.timestamp_fixed = true;
	}
	return Report;
}

bool IsValidUtf8(const char* Text, std::size_t Size)
{
	if (Text == nullptr)
	{
		return Size == 0u;
	}
	const unsigned char* S = reinterpret_cast<const unsigned char*>(Text);
	std::size_t I = 0;
	while (I < Size)
	{
		const unsigned C = S[I];
		if (C == 0u)
		{
			return false;  // NUL would truncate C strings / FNames
		}
		if (C < 0x80u)
		{
			++I;
			continue;
		}
		std::size_t Extra = 0;
		std::uint32_t CodePoint = 0;
		std::uint32_t Min = 0;
		if ((C & 0xE0u) == 0xC0u)
		{
			Extra = 1;
			CodePoint = C & 0x1Fu;
			Min = 0x80u;
		}
		else if ((C & 0xF0u) == 0xE0u)
		{
			Extra = 2;
			CodePoint = C & 0x0Fu;
			Min = 0x800u;
		}
		else if ((C & 0xF8u) == 0xF0u)
		{
			Extra = 3;
			CodePoint = C & 0x07u;
			Min = 0x10000u;
		}
		else
		{
			return false;  // continuation byte or invalid lead byte
		}
		if (Size - I <= Extra)
		{
			return false;  // sequence runs past the end
		}
		for (std::size_t K = 1; K <= Extra; ++K)
		{
			const unsigned Cont = S[I + K];
			if ((Cont & 0xC0u) != 0x80u)
			{
				return false;
			}
			CodePoint = (CodePoint << 6u) | (Cont & 0x3Fu);
		}
		if (CodePoint < Min || CodePoint > 0x10FFFFu || (CodePoint >= 0xD800u && CodePoint <= 0xDFFFu))
		{
			return false;  // overlong, out of range or UTF-16 surrogate
		}
		I += Extra + 1u;
	}
	return true;
}

std::string AsciiLower(const std::string& Text)
{
	std::string Out(Text);
	for (char& C : Out)
	{
		if (C >= 'A' && C <= 'Z')
		{
			C = static_cast<char>(C - 'A' + 'a');
		}
	}
	return Out;
}

bool AsciiIEquals(const std::string& A, const std::string& B)
{
	if (A.size() != B.size())
	{
		return false;
	}
	for (std::size_t I = 0; I < A.size(); ++I)
	{
		char Ca = A[I];
		char Cb = B[I];
		if (Ca >= 'A' && Ca <= 'Z')
		{
			Ca = static_cast<char>(Ca - 'A' + 'a');
		}
		if (Cb >= 'A' && Cb <= 'Z')
		{
			Cb = static_cast<char>(Cb - 'A' + 'a');
		}
		if (Ca != Cb)
		{
			return false;
		}
	}
	return true;
}

}  // namespace wire
}  // namespace kifive
