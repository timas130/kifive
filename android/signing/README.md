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
lower, and an update keeps the app's settings and its `device_id`. CI uses the run number as the
`versionCode`; local builds use 1 (`-Pkifive.versionCode=N` sets another).

**Once**, when you move from an APK signed with another key, Android refuses the update with
`INSTALL_FAILED_UPDATE_INCOMPATIBLE` ("App not installed"). That is every kifive APK built before
this key was added: the old `kifive-capture-debug-apk` CI artifacts and any APK you built
yourself before then (`apksigner verify --print-certs` shows a certificate other than
`f0a34a14...`). Uninstall kifive capture first. The uninstall deletes the app's data:

* its settings (hub address, phone name, camera, focus lock, exposure, model choice): set them
  again;
* its `device_id`, a random number made on first start, so the hub sees **a new phone**. The hub
  keeps calibrations, dashboard names and `[phones.overrides."<device_id>"]` entries in
  `hub.toml` by `device_id`, so they no longer apply. Calibrate again (docs/SETUP.md section 8).
  When every phone was reinstalled, run the full calibration, not section 8.7, which needs
  unmoved, calibrated phones. Move any per-phone overrides to the new ids (the app's Settings
  show the full id);
* its downloaded models and compiled-model cache: they come back from the hub on their own (the
  first NPU start compiles again, which takes a while).

## Check an APK's signer

```bash
$ANDROID_HOME/build-tools/37.0.0/apksigner verify --print-certs kifive-capture-*.apk
```

## Using your own key instead

The build and CI expect this key. To sign with a private key instead:

* Keep the key out of the repository. Give it to CI as a repository secret (for example the
  keystore in base64), decode it in the Android job before Gradle runs, and have
  `app/build.gradle.kts` read its path and passwords from Gradle properties or environment
  variables. Without that, the APK steps fail on CI (Gradle: "Keystore file ... not found").
  Pull requests from forks get no secrets: let them fall back to this public key.
* Put the new certificate's SHA-256 into `kifive-public.cert-sha256`, or make
  `.github/scripts/check_apk.sh` accept the key that was actually used.
* Every phone needs one uninstall, with everything listed above: new `device_id`s and a full
  calibration.
