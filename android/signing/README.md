# The kifive public signing key

`kifive-public.p12` signs every kifive capture APK: the release and debug builds, from CI and
from any computer. It is committed on purpose, with its passwords in `app/build.gradle.kts`.

**It is not a secret, so a signature proves nothing about who built an APK.** Anyone with this
repository can sign an APK that Android accepts as an update to kifive capture. That is fine for
sideloading onto your own phones. Do not use this key for an app you publish in a store or hand
to people who must be able to trust where it came from.

| | |
|---|---|
| File | `kifive-public.p12` (PKCS12) |
| Alias | `kifive` |
| Store and key password | `kifive-public` |
| Certificate | `CN=kifive public signing key (not secret), O=kifive`, RSA 4096, SHA256withRSA, valid 2026-12-11 to 2049-11-30 |
| Certificate SHA-256 | `f0a34a14a4aad2bc23cf07e56ef6eba70c6ad29b6d7c295f536324b83d82d831` (also in `kifive-public.cert-sha256`) |

CI (`.github/scripts/check_apk.sh`) refuses to publish an APK whose signing certificate is not
the one in `kifive-public.cert-sha256`.

## Why one fixed key

Android installs an update only if it is signed with the same key as the installed app. Before
this key existed, each build was signed with the debug key of the computer that built it, and
every CI runner made a new one. So each CI APK could only be installed after uninstalling the
previous one. Now any kifive APK installs over any other, as long as its `versionCode` is not
lower. CI uses the run number as the `versionCode`; local builds use 1.

Once, when you move from an APK signed with an older key (any kifive APK built before 2026-12-11),
Android refuses the update with `INSTALL_FAILED_UPDATE_INCOMPATIBLE` ("App not installed").
Uninstall kifive capture first. This removes the phone's settings (hub address, camera choice)
and its compiled-model cache, which is rebuilt on the next start. Calibrations are kept on the
hub.

## Check an APK's signer

```bash
$ANDROID_HOME/build-tools/37.0.0/apksigner verify --print-certs kifive-capture-*.apk
```

## Using your own key instead

Create a key (`keytool -genkeypair -keystore my.p12 -storetype PKCS12 -alias kifive -keyalg RSA
-keysize 4096 -validity 10000`) and keep it out of the repository. Then point the
`kifivePublic` signing config in `app/build.gradle.kts` at that key, and update
`kifive-public.cert-sha256` for CI. Changing keys means uninstalling the app on every phone once.
