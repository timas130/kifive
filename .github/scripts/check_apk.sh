#!/usr/bin/env bash
# Checks a built kifive capture APK before CI publishes it:
#   check_apk.sh APK EXPECTED_VERSION_CODE
# - signed (APK Signature Scheme v2 or newer) with exactly one certificate, the committed public
#   key's (android/signing/kifive-public.cert-sha256), so CI APKs install over each other;
# - package app.kifive.capture with the expected versionCode;
# - not debuggable (a debuggable app runs its per-frame Kotlin code several times slower);
# - Qualcomm's licence and notices for the QNN runtime inside (assets/licenses/qnn-runtime/).
# Needs ANDROID_HOME with build-tools (apksigner, aapt2). Prints the reason and exits 1 on failure.
set -euo pipefail

apk=$1
version_code=$2
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
bt="$ANDROID_HOME/build-tools/$(ls "$ANDROID_HOME/build-tools" | sort -V | tail -1)"
expected_cert=$(tr -d '[:space:]' < "$repo/android/signing/kifive-public.cert-sha256")

fail() { echo "::error title=APK check failed::$(basename "$apk"): $*"; exit 1; }

[[ -f "$apk" ]] || fail "no such file"

sig=$("$bt/apksigner" verify --verbose --print-certs --min-sdk-version 31 "$apk" 2>&1) \
  || fail "apksigner verify failed: $(echo "$sig" | grep -v '^Picked up' | head -5)"
echo "$sig" | grep -Eq '^Verified using v(2|3|3\.1) scheme .*: true' \
  || fail "not signed with APK Signature Scheme v2 or newer"
certs=$(echo "$sig" | sed -n 's/^.*Signer.*: certificate SHA-256 digest: //p' | sort -u)
[[ "$certs" == "$expected_cert" ]] \
  || fail "signed with certificate(s) [$certs], expected the committed public key $expected_cert (android/signing/)"

badging=$("$bt/aapt2" dump badging "$apk")
pkg=$(echo "$badging" | sed -n "s/^package: name='\([^']*\)'.*/\1/p")
code=$(echo "$badging" | sed -n "s/^package: .* versionCode='\([^']*\)'.*/\1/p")
name=$(echo "$badging" | sed -n "s/^package: .* versionName='\([^']*\)'.*/\1/p")
[[ "$pkg" == "app.kifive.capture" ]] || fail "package is '$pkg', expected app.kifive.capture"
[[ "$code" == "$version_code" ]] || fail "versionCode is '$code', expected $version_code"
if echo "$badging" | grep -q '^application-debuggable'; then
  fail "the APK is debuggable"
fi

contents=$(unzip -Z1 "$apk")
for f in assets/licenses/qnn-runtime/LICENSE.pdf assets/licenses/qnn-runtime/NOTICE.txt; do
  echo "$contents" | grep -qx "$f" || fail "$f is missing (THIRD_PARTY_NOTICES.md section 1)"
done

echo "$(basename "$apk"): OK: $pkg $name (versionCode $code), signed with the kifive public key, not debuggable"
