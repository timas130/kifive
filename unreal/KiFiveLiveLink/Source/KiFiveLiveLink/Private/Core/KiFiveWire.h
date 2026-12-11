// KiFiveWire.h - KFLL wire protocol (hub -> Unreal, UDP 39600), docs/SPEC.md section 10.
//
// Pure C++17, no Unreal headers. Decoding never trusts a length field: every read is bounds-checked
// against the datagram size, counts are checked against the bytes that remain before anything is
// allocated, and a packet must be consumed exactly (no trailing bytes). Any violation rejects the
// whole datagram with a ParseStatus; nothing is partially applied.
//
// Packet layout (little-endian):
//   header       : magic "KFLL" (4B 46 4C 4C), type u8, version u8 (= 1), flags u16 (= 0, ignored)
//   STATIC  (1)  : subject (u16 len + UTF-8), static_id u32, role u8, num_bones u16,
//                  bones[num_bones] = (name: u8 len + UTF-8, parent i16), num_curves u16,
//                  curves[num_curves] = (name: u8 len + UTF-8)
//                  static_id = CRC-32/ISO-HDLC (zlib.crc32) of every byte after the static_id field.
//   FRAME   (2)  : subject (u16 len + UTF-8), static_id u32, frame_seq u32, timestamp_s f64,
//                  num_bones u16, transforms[num_bones] = 7 x f32 (tx ty tz qx qy qz qw;
//                  parent-relative, Unreal frame, cm), num_curves u16, values[num_curves] f32
//
// Validation rules beyond the byte layout (documented in the plugin README):
//  * version must be exactly 1 (a higher version is ignored, as for KFV1);
//  * names are non-empty, valid UTF-8 without NUL; subject names are at most kMaxSubjectNameBytes
//    (Unreal's FName limit is 1023 characters);
//  * bone parents are -1 or the index of an EARLIER bone (parents precede children, SPEC 8);
//  * bone names are unique and curve names are unique, compared ASCII-case-insensitively because
//    Unreal FNames compare case-insensitively;
//  * role is 0 (Animation) or 1 (Basic); a Basic STATIC has no bones;
//  * the static_id must equal the CRC of the STATIC body (detects corrupted / garbled packets).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kifive
{
namespace wire
{

constexpr std::size_t kHeaderSize = 8;
constexpr std::uint8_t kVersion = 1;
/** Longest accepted subject name in UTF-8 bytes (<= Unreal's 1023-character FName limit). */
constexpr std::size_t kMaxSubjectNameBytes = 1023;
/** Largest possible UDP payload; receive buffers should be at least this big. */
constexpr std::size_t kMaxDatagramBytes = 65507;
/** Size of one transform record in a FRAME (7 x f32). */
constexpr std::size_t kTransformRecordBytes = 28;

enum class PacketType : std::uint8_t
{
	Static = 1,
	Frame = 2,
};

enum class SubjectRole : std::uint8_t
{
	Animation = 0,  ///< skeleton + curves -> FLiveLinkSkeletonStaticData / FLiveLinkAnimationFrameData
	Basic = 1,      ///< curves only       -> FLiveLinkBaseStaticData / FLiveLinkBaseFrameData
};

enum class ParseStatus : std::uint8_t
{
	Ok = 0,
	TooShort,            ///< shorter than the 8-byte header
	BadMagic,            ///< not "KFLL"
	UnsupportedVersion,  ///< version != 1
	UnknownType,         ///< type is neither STATIC nor FRAME
	WrongType,           ///< ParseStatic called on a FRAME or vice versa
	Truncated,           ///< a field or a declared count runs past the end of the datagram
	TrailingBytes,       ///< bytes left over after the last field
	EmptyName,           ///< zero-length subject, bone or curve name
	NameTooLong,         ///< subject name longer than kMaxSubjectNameBytes
	InvalidUtf8,         ///< malformed UTF-8 or an embedded NUL
	InvalidRole,         ///< role not 0 or 1
	BasicRoleWithBones,  ///< role 1 with num_bones != 0
	InvalidParent,       ///< parent not -1 and not an earlier bone index
	DuplicateName,       ///< two bones (or two curves) with the same name (case-insensitive)
	StaticIdMismatch,    ///< static_id is not the CRC-32 of the STATIC body
};

/** Stable, human-readable name of a status (for logs and the source tooltip). */
const char* ParseStatusName(ParseStatus Status);

struct Header
{
	PacketType type = PacketType::Static;
	std::uint8_t version = 0;
	std::uint16_t flags = 0;
};

struct BoneDef
{
	std::string name;
	std::int16_t parent = -1;  ///< -1 = no parent, otherwise index of an earlier bone
};

struct StaticPacket
{
	std::string subject;
	std::uint32_t static_id = 0;
	SubjectRole role = SubjectRole::Animation;
	std::vector<BoneDef> bones;
	std::vector<std::string> curves;
};

/** One bone transform exactly as on the wire: parent-relative, Unreal frame, cm; quaternion x y z w. */
struct BoneTransform
{
	float tx = 0.0f;
	float ty = 0.0f;
	float tz = 0.0f;
	float qx = 0.0f;
	float qy = 0.0f;
	float qz = 0.0f;
	float qw = 1.0f;
};

struct FramePacket
{
	std::string subject;
	std::uint32_t static_id = 0;
	std::uint32_t frame_seq = 0;
	double timestamp_s = 0.0;  ///< hub monotonic seconds of the pose
	std::vector<BoneTransform> transforms;
	std::vector<float> curves;
};

/** Validates magic and version and reads type/flags. Unknown types are reported as UnknownType. */
ParseStatus ParseHeader(const std::uint8_t* Data, std::size_t Size, Header& Out);

/**
 * Decodes a STATIC datagram. On failure Out is left in a valid but unspecified state.
 * Out's vectors/strings are reused (no reallocation once warmed up).
 */
ParseStatus ParseStatic(const std::uint8_t* Data, std::size_t Size, StaticPacket& Out);

/** Decodes a FRAME datagram. On failure Out is left in a valid but unspecified state. */
ParseStatus ParseFrame(const std::uint8_t* Data, std::size_t Size, FramePacket& Out);

/** CRC-32/ISO-HDLC (zlib.crc32): reflected poly 0xEDB88320, init/xorout 0xFFFFFFFF. Chainable. */
std::uint32_t Crc32(const std::uint8_t* Data, std::size_t Size, std::uint32_t Crc = 0);

/**
 * Encodes a STATIC. The static_id is computed from the content (In.static_id is ignored) and
 * returned through OutStaticId when non-null. Returns false (and leaves Out empty) if a field
 * does not fit the wire format (empty or over-long name, too many bones/curves, bad parent, role).
 */
bool EncodeStatic(const StaticPacket& In, std::vector<std::uint8_t>& Out, std::uint32_t* OutStaticId = nullptr);

/** Encodes a FRAME. Returns false if the subject is empty/too long or a count exceeds 65535. */
bool EncodeFrame(const FramePacket& In, std::vector<std::uint8_t>& Out);

struct SanitizeReport
{
	std::size_t transforms_fixed = 0;  ///< transforms with a non-finite or degenerate component
	std::size_t curves_fixed = 0;      ///< non-finite curve values replaced by 0
	bool timestamp_fixed = false;      ///< non-finite timestamp replaced by 0
};

/**
 * Makes a decoded frame safe to hand to an engine: quaternions are normalised (a non-finite or
 * near-zero quaternion becomes identity), non-finite translation components become 0, non-finite
 * curve values become 0, a non-finite timestamp becomes 0. Finite data is only normalised.
 */
SanitizeReport SanitizeFrame(FramePacket& Frame);

/** Strict UTF-8 check (no overlongs, no surrogates, <= U+10FFFF) that also rejects NUL bytes. */
bool IsValidUtf8(const char* Text, std::size_t Size);

/** ASCII lower-case copy (bytes >= 0x80 unchanged). */
std::string AsciiLower(const std::string& Text);

/** ASCII case-insensitive equality (matches FName semantics for ASCII names). */
bool AsciiIEquals(const std::string& A, const std::string& B);

}  // namespace wire
}  // namespace kifive
