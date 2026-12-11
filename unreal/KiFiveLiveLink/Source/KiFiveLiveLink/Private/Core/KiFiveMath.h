// KiFiveMath.h - minimal vector / quaternion / rigid-transform math for the KiFive pure C++ core.
//
// Part of the pure C++17 core of the KiFive Live Link plugin: no Unreal headers, compiled and
// unit-tested with g++/clang++ outside the engine (see Tests/), and compiled unchanged by UBT
// inside the plugin module.
//
// Conventions (identical to Unreal's FVector / FQuat / FTransform so data can be copied 1:1):
//  * Quat stores (x, y, z, w); w is the scalar part.
//  * a * b is the Hamilton product. As with FQuat, (a * b) applied to a vector first applies b,
//    then a:  Rotate(a * b, v) == Rotate(a, Rotate(b, v)).
//  * Rotate(q, v) = q v q^-1 (same formula as FQuat::RotateVector).
//  * A rotation by +angle about +Z turns +X towards +Y (positive yaw in Unreal).
//  * Transform = rotation + translation (no scale). Compose(parent, local) maps a point p of the
//    child space to parent.rotation * (local.rotation * p + local.translation) + parent.translation,
//    i.e. the usual "global = parent * local" of a skeleton hierarchy. Note this is the math
//    order; Unreal's FTransform operator* uses the reversed order (Local * Parent).
//
// Everything is double precision. Functions never throw and are safe for degenerate input
// (zero vectors, non-unit quaternions): they fall back to identity / zero instead of producing NaN.
//
// Unity-build note: this header is also compiled inside Unreal unity translation units, so it
// avoids identifiers that collide with Unreal macros (check, verify, PI, ...).
#pragma once

#include <cmath>

namespace kifive
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

// ------------------------------------------------------------------------------------------------
// Vec3
// ------------------------------------------------------------------------------------------------
struct Vec3
{
	double x = 0.0;
	double y = 0.0;
	double z = 0.0;

	constexpr Vec3() = default;
	constexpr Vec3(double InX, double InY, double InZ) : x(InX), y(InY), z(InZ) {}
};

constexpr Vec3 operator+(const Vec3& a, const Vec3& b) { return Vec3(a.x + b.x, a.y + b.y, a.z + b.z); }
constexpr Vec3 operator-(const Vec3& a, const Vec3& b) { return Vec3(a.x - b.x, a.y - b.y, a.z - b.z); }
constexpr Vec3 operator-(const Vec3& a) { return Vec3(-a.x, -a.y, -a.z); }
constexpr Vec3 operator*(const Vec3& a, double s) { return Vec3(a.x * s, a.y * s, a.z * s); }
constexpr Vec3 operator*(double s, const Vec3& a) { return Vec3(a.x * s, a.y * s, a.z * s); }
constexpr Vec3 operator/(const Vec3& a, double s) { return Vec3(a.x / s, a.y / s, a.z / s); }
inline Vec3& operator+=(Vec3& a, const Vec3& b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
inline Vec3& operator-=(Vec3& a, const Vec3& b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }

constexpr double Dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
constexpr Vec3 Cross(const Vec3& a, const Vec3& b)
{
	return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
inline double LengthSquared(const Vec3& a) { return Dot(a, a); }
inline double Length(const Vec3& a) { return std::sqrt(Dot(a, a)); }
inline bool IsFinite(const Vec3& a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }

/** Unit vector along a, or Fallback when |a| <= Eps (or a is not finite). */
inline Vec3 Normalized(const Vec3& a, const Vec3& Fallback = Vec3(), double Eps = 1e-12)
{
	const double L = Length(a);
	if (!(L > Eps) || !std::isfinite(L))
	{
		return Fallback;
	}
	return a / L;
}

/** Component of v perpendicular to the unit vector Axis. */
inline Vec3 RejectFrom(const Vec3& v, const Vec3& UnitAxis) { return v - UnitAxis * Dot(v, UnitAxis); }

/** Angle in radians between two non-zero vectors (0 if either is degenerate). */
inline double AngleBetween(const Vec3& a, const Vec3& b)
{
	const double La = Length(a);
	const double Lb = Length(b);
	if (!(La > 1e-15) || !(Lb > 1e-15))
	{
		return 0.0;
	}
	// atan2(|a x b|, a.b) is accurate for both small and near-pi angles (acos is not).
	return std::atan2(Length(Cross(a, b)), Dot(a, b));
}

/** Signed angle (radians) that rotates u onto v about UnitAxis; u and v should be perpendicular to it. */
inline double SignedAngleAbout(const Vec3& u, const Vec3& v, const Vec3& UnitAxis)
{
	return std::atan2(Dot(Cross(u, v), UnitAxis), Dot(u, v));
}

// ------------------------------------------------------------------------------------------------
// Quat
// ------------------------------------------------------------------------------------------------
struct Quat
{
	double x = 0.0;
	double y = 0.0;
	double z = 0.0;
	double w = 1.0;

	constexpr Quat() = default;
	constexpr Quat(double InX, double InY, double InZ, double InW) : x(InX), y(InY), z(InZ), w(InW) {}

	static constexpr Quat Identity() { return Quat(0.0, 0.0, 0.0, 1.0); }
};

/** Hamilton product: (a * b) applies b first, then a (same as FQuat). */
constexpr Quat operator*(const Quat& a, const Quat& b)
{
	return Quat(
		a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
		a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
		a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
		a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

constexpr double Dot(const Quat& a, const Quat& b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
constexpr Quat Conjugate(const Quat& q) { return Quat(-q.x, -q.y, -q.z, q.w); }
inline double Norm(const Quat& q) { return std::sqrt(Dot(q, q)); }
inline bool IsFinite(const Quat& q)
{
	return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}

/** Unit quaternion along q, or identity when q is degenerate (zero length or not finite). */
inline Quat Normalized(const Quat& q)
{
	const double N = Norm(q);
	if (!(N > 1e-12) || !std::isfinite(N))
	{
		return Quat::Identity();
	}
	return Quat(q.x / N, q.y / N, q.z / N, q.w / N);
}

/** Inverse of a (not necessarily unit) quaternion; identity for degenerate input. */
inline Quat Inverse(const Quat& q)
{
	const double N2 = Dot(q, q);
	if (!(N2 > 1e-24) || !std::isfinite(N2))
	{
		return Quat::Identity();
	}
	return Quat(-q.x / N2, -q.y / N2, -q.z / N2, q.w / N2);
}

/** Rotate v by unit quaternion q: q v q^-1 (FQuat::RotateVector formula). */
inline Vec3 Rotate(const Quat& q, const Vec3& v)
{
	const Vec3 u(q.x, q.y, q.z);
	const Vec3 t = 2.0 * Cross(u, v);
	return v + q.w * t + Cross(u, t);
}

/** Rotate v by the inverse of unit quaternion q. */
inline Vec3 InverseRotate(const Quat& q, const Vec3& v) { return Rotate(Conjugate(q), v); }

/** Rotation of Angle radians about Axis (normalised internally; identity for a zero axis). */
inline Quat FromAxisAngle(const Vec3& Axis, double AngleRad)
{
	const Vec3 A = Normalized(Axis);
	if (LengthSquared(A) == 0.0)
	{
		return Quat::Identity();
	}
	const double S = std::sin(0.5 * AngleRad);
	return Quat(A.x * S, A.y * S, A.z * S, std::cos(0.5 * AngleRad));
}

/** Any unit vector perpendicular to v (v need not be unit, must be non-zero). */
inline Vec3 AnyPerpendicular(const Vec3& v)
{
	// Cross with the basis axis least aligned with v.
	const double Ax = std::fabs(v.x);
	const double Ay = std::fabs(v.y);
	const double Az = std::fabs(v.z);
	Vec3 Other(1.0, 0.0, 0.0);
	if (Ay <= Ax && Ay <= Az)
	{
		Other = Vec3(0.0, 1.0, 0.0);
	}
	else if (Az <= Ax && Az <= Ay)
	{
		Other = Vec3(0.0, 0.0, 1.0);
	}
	return Normalized(Cross(v, Other), Vec3(1.0, 0.0, 0.0));
}

/**
 * Shortest-arc rotation taking direction From onto direction To (neither needs to be unit).
 * Uses the half-vector construction, which is accurate up to (but excluding) exactly opposite
 * vectors; for opposite vectors it returns a 180 degree turn about an arbitrary perpendicular axis.
 * Degenerate (zero) input returns identity.
 */
inline Quat FromTo(const Vec3& From, const Vec3& To)
{
	const Vec3 A = Normalized(From);
	const Vec3 B = Normalized(To);
	if (LengthSquared(A) == 0.0 || LengthSquared(B) == 0.0)
	{
		return Quat::Identity();
	}
	const Vec3 H = A + B;
	const double HL = Length(H);
	if (HL < 1e-9)
	{
		const Vec3 P = AnyPerpendicular(A);
		return Quat(P.x, P.y, P.z, 0.0);
	}
	const Vec3 Hn = H / HL;
	const Vec3 C = Cross(A, Hn);
	return Normalized(Quat(C.x, C.y, C.z, Dot(A, Hn)));
}

/** Rotation angle (radians, in [0, pi]) of the relative rotation between two quaternions. */
inline double AngleBetween(const Quat& a, const Quat& b)
{
	// 2 atan2(|v|, |w|) of the relative rotation is accurate for tiny angles, unlike 2 acos(|a.b|).
	const Quat D = Conjugate(Normalized(a)) * Normalized(b);
	const double V = std::sqrt(D.x * D.x + D.y * D.y + D.z * D.z);
	return 2.0 * std::atan2(V, std::fabs(D.w));
}

/** Spherical linear interpolation along the shortest path, t in [0, 1]. */
inline Quat Slerp(const Quat& a, const Quat& InB, double t)
{
	Quat B = InB;
	double CosTheta = Dot(a, B);
	if (CosTheta < 0.0)
	{
		B = Quat(-B.x, -B.y, -B.z, -B.w);
		CosTheta = -CosTheta;
	}
	double Wa = 1.0 - t;
	double Wb = t;
	if (CosTheta < 0.9999995)
	{
		const double Theta = std::acos(CosTheta);
		const double SinTheta = std::sin(Theta);
		Wa = std::sin((1.0 - t) * Theta) / SinTheta;
		Wb = std::sin(t * Theta) / SinTheta;
	}
	return Normalized(Quat(Wa * a.x + Wb * B.x, Wa * a.y + Wb * B.y, Wa * a.z + Wb * B.z, Wa * a.w + Wb * B.w));
}

/** Pure yaw (rotation about +Z), positive turns +X towards +Y. */
inline Quat YawRotation(double YawRad) { return FromAxisAngle(Vec3(0.0, 0.0, 1.0), YawRad); }

/** q with the sign chosen so that w >= 0 (q and -q are the same rotation). */
inline Quat Canonical(const Quat& q) { return q.w < 0.0 ? Quat(-q.x, -q.y, -q.z, -q.w) : q; }

// ------------------------------------------------------------------------------------------------
// Transform (rotation + translation)
// ------------------------------------------------------------------------------------------------
struct Transform
{
	Quat rotation;
	Vec3 translation;

	constexpr Transform() = default;
	constexpr Transform(const Quat& R, const Vec3& T) : rotation(R), translation(T) {}
	static constexpr Transform Identity() { return Transform(); }
};

/** Child transform expressed in its parent's space -> expressed in the grand-parent space. */
inline Transform Compose(const Transform& Parent, const Transform& Local)
{
	return Transform(Parent.rotation * Local.rotation, Parent.translation + Rotate(Parent.rotation, Local.translation));
}

inline Transform InverseTransform(const Transform& T)
{
	const Quat Inv = Conjugate(Normalized(T.rotation));
	return Transform(Inv, -Rotate(Inv, T.translation));
}

inline Vec3 TransformPoint(const Transform& T, const Vec3& P) { return T.translation + Rotate(T.rotation, P); }
inline Vec3 InverseTransformPoint(const Transform& T, const Vec3& P) { return InverseRotate(T.rotation, P - T.translation); }

/** Local transform of Child relative to Parent, both given in the same (e.g. component) space. */
inline Transform RelativeTo(const Transform& Parent, const Transform& Child)
{
	const Quat InvParent = Conjugate(Normalized(Parent.rotation));
	return Transform(InvParent * Child.rotation, Rotate(InvParent, Child.translation - Parent.translation));
}

}  // namespace kifive
