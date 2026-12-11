# Custom Live Link SOURCE plugin (UDP -> Animation-role subject) for UE 5.5 / 5.6 / 5.7

Implementation-ready facts for the kifive UE plugin. Every fact is tagged:

- **[V: src]** VERIFIED by reading the named file in the named engine/plugin source (or by running code).
- **[U]** UNVERIFIED (from memory / inference). Treat as a hint, test it.
- **[REC]** Recommendation/design decision for kifive (not an engine fact).

## 0. Sources used and their limits

`dev.epicgames.com` (the official docs and API reference) was **blocked** by this environment's proxy (curl CONNECT 403, WebFetch ENOTFOUND). I did not try to get around the block. All engine facts below come from **public GitHub mirrors of Epic's engine source**, read file by file:

| Tag | Mirror (git clone / raw.githubusercontent) | Version proof |
|---|---|---|
| **5.5** | `Cyberyb/KuUE5.5` | Build.version 5.5.4 |
| **5.6** | `orgitcog/u9n` | Version.h 5.6.1 |
| **5.7** | `F-Fumino/UE5.7` | 5.7.0, but it holds **only `Engine/Source`** (no `Engine/Plugins`) |
| **5.8/main** | `454812511/UnrealEngine-5.8.4` | Build.version 5.8.4, BranchName "UE5" |

So for 5.7, the **runtime modules** (`LiveLinkInterface`, `LiveLinkAnimationCore`, `Networking`, `Sockets`, `Core`) are VERIFIED against real 5.7. The **plugin-side** code (`Engine/Plugins/Animation/LiveLink`, `IKRig`, `VirtualProduction/*`) was checked in 5.5 and 5.6, plus the 5.8 mirror as a stand-in for "5.7 and later". Those facts are marked "5.6 (+5.8)".

Paths below are relative to the engine root. Open-source plugins read (git clones): `lifelike-and-believable/VMCLiveLink` (UE 5.6–5.8), Sony mocopi receiver (copy in `mouriman2/putikon24_test3`, plugin v1.0.5.3, EngineVersion 5.6.0), `Rokoko/rokoko-studio-live-unreal-engine` (v1.13.6), and `pnmocap`/`stereolabs zed-livelink`/`sideeffects HoudiniLiveLink` (only skimmed).

---

## 1. `ILiveLinkSource` (the interface your source implements)

Header: `Engine/Source/Runtime/LiveLinkInterface/Public/ILiveLinkSource.h`. Module: **LiveLinkInterface** (an engine runtime module, not part of the plugin). **[V: 5.5, 5.6, 5.7, 5.8]**

```cpp
class ILiveLinkSource
{
public:
    virtual ~ILiveLinkSource() {}                       // 5.8: = default

    virtual void ReceiveClient(ILiveLinkClient* InClient, FGuid InSourceGuid) = 0;          // PURE
    virtual void InitializeSettings(ULiveLinkSourceSettings* Settings) {}                   // called right after ReceiveClient
    virtual void Update() {}                                                                // game thread, every Live Link tick; "critical path, return quickly"
    virtual bool CanBeDisplayedInUI() const { return true; }
    virtual bool IsSourceStillValid() const = 0;                                            // PURE
    virtual bool RequestSourceShutdown() = 0;                                               // PURE; may be called repeatedly until it returns true
    virtual FText GetSourceType() const = 0;                                                // PURE
    virtual FText GetSourceMachineName() const = 0;                                         // PURE
    virtual FText GetSourceStatus() const = 0;                                              // PURE ("Active", "Not responding", "Connecting", ...)
    virtual FText GetSourceToolTip() const { return FText::GetEmpty(); }                    // **5.6+ ONLY** (missing in 5.5)
    virtual TSubclassOf<ULiveLinkSourceSettings> GetSettingsClass() const { return ULiveLinkSourceSettings::StaticClass(); }
    UE_DEPRECATED(4.24, "...") virtual UClass* GetCustomSettingsClass() const;             // do not use
    virtual void OnSettingsChanged(ULiveLinkSourceSettings* Settings, const FPropertyChangedEvent& PropertyChangedEvent) {}
};

USTRUCT(BlueprintType) struct FLiveLinkSourceHandle { void SetSourcePointer(TSharedPtr<ILiveLinkSource>); TSharedPtr<ILiveLinkSource> SourcePointer; };
```

**Pure virtuals you must implement (6):** `ReceiveClient`, `IsSourceStillValid`, `RequestSourceShutdown`, `GetSourceType`, `GetSourceMachineName`, `GetSourceStatus`.

There is **no** `UE_API`/`LIVELINKINTERFACE_API` on the class. It is a plain C++ interface. Sources are `TSharedPtr<ILiveLinkSource>`, not UObjects.

### 1.1 Who calls what, and on which thread

All of this is in `Engine/Plugins/Animation/LiveLink/Source/LiveLink/Private/LiveLinkClient.cpp` and `LiveLinkSourceCollection.cpp`. **[V: 5.6]**

- **`FLiveLinkClient::AddSource(TSharedPtr<ILiveLinkSource>)`** runs on the game thread. It creates a settings object of class `Source->GetSettingsClass()`, then calls `Source->ReceiveClient(this, NewGuid)`, then `Source->InitializeSettings(Settings)`. It returns the GUID.
  - The editor's "+ Source" menu calls it from `OnSourceCreated`. Right after that, the editor sets `Settings->ConnectionString` and `Settings->Factory`.
  - The editor menu code is in `LiveLinkEditor/Private/LiveLinkClientPanelToolbar.cpp`.
- **`FLiveLinkClient::Tick()`** is bound to `FCoreDelegates::OnSamplingInput`, on the game thread once per engine frame. It runs these steps in order:
  1. `DoPendingWork()`. This takes `FScopeLock PendingFramesLock(&PendingFramesCriticalSection)` and, while holding it, does three things:
     - `Collection->RemovePendingKill()`. This calls `RequestSourceShutdown()` on sources marked pending-kill, and destroys them (`RemoveSource` → `Sources.RemoveAtSwap` → your destructor) when it returns true.
     - It applies all pending **static** data.
     - It applies all pending **frame** data.
  2. `CacheValues()`.
  3. `UpdateSources()`, which calls **`Source->Update()`**. This runs outside the pending-frames lock.
  4. `BuildThisTicksSubjectSnapshot()`, which evaluates subjects.
  5. `OnLiveLinkTicked().Broadcast()`.
- **`PushSubjectFrameData_AnyThread`** takes `PendingFramesCriticalSection` twice: once to check the queue cap, once to `Add`. **`PushSubjectStaticData_AnyThread`** also enqueues under the same lock. **[V: 5.6 LiveLinkClient.cpp ~L948–981]**
- **`OnSettingsChanged`** is editor-only. The Live Link panel details view calls `FLiveLinkSourcesView::OnPropertyChanged` → `Client->OnPropertyChanged(Guid, Event)` → `Source->OnSettingsChanged(...)`. **[V: 5.6 LiveLinkClient.cpp L1911, LiveLinkClientPanelViews.cpp L582]**
- **`IsSourceStillValid()`** only feeds UI and status: the panel icon (`FLiveLinkClient::IsSourceStillValid(FGuid)`), `ULiveLinkBlueprintLibrary::IsSourceStillValid`, and Sequencer. **Returning false does not remove the source.** **[V: 5.6]**
- **Engine exit:** `FLiveLinkClient::Shutdown()` is bound to `FCoreDelegates::OnPreExit`. It loops `Collection->RequestShutdown()`, calling `RequestSourceShutdown()` on every source, until all return true or until `[LiveLink] ClientShutdownTimeout` (GGameIni, default **2.0 s**) runs out. On timeout it logs "Force shutdown LiveLink after %f seconds...". **This loop does NOT call `Update()`**, and it does **not** hold `PendingFramesCriticalSection`. **[V: 5.6 LiveLinkClient.cpp L284–316, LiveLinkSourceCollection.cpp L384–403]**

### 1.2 DEADLOCK HAZARD (important). Do not block in `RequestSourceShutdown()` or in the destructor

Two facts combine here:
- `RequestSourceShutdown()` and the source **destructor** run inside `DoPendingWork()`, while the game thread holds `PendingFramesCriticalSection`.
- Your receiver thread takes that same lock inside `PushSubjectFrameData_AnyThread`.

So if `RequestSourceShutdown()` or the destructor joins the receiver thread (`WaitForCompletion`, `Kill(true)`, deleting an `FUdpSocketReceiver`, …) while that thread is blocked in a Push, **the game thread deadlocks**.

Epic's own `LiveLinkOpenTrackIOSource.cpp` (5.6) says so: **[V: 5.6 `Engine/Plugins/VirtualProduction/LiveLinkOpenTrackIO/Source/LiveLinkOpenTrackIO/Private/LiveLinkOpenTrackIOSource.cpp` L167–188]**

```cpp
bool FLiveLinkOpenTrackIOSource::RequestSourceShutdown()
{
    if (ConnectionState == ELiveLinkOpenTrackIOState::ShutDown) { return true; }
    // We do a latent shutdown because of a possible deadlock due to a mutex shared between:
    // * PushSubjectFrameData_AnyThread and
    // * RequestSourceShutdown
    // Since PushSubjectFrameData_AnyThread is called in the Udp receiver thread, it means we can't wait for that thread
    // to stop here, because it may be waiting for the lock we're currently in.
    StopUdpReceivers();            // only sets the stop flag, does not join
    bShutdownRequested = true;
    return false;                  // Live Link will call us again next tick
}
void FLiveLinkOpenTrackIOSource::Update()   // game thread, NOT under the pending lock
{
    if (bShutdownRequested && (ConnectionState != ELiveLinkOpenTrackIOState::ShutDown))
    {
        CloseSockets();            // Reset() the FUdpSocketReceivers (joins) + DestroySocket
        SetConnectionState(ELiveLinkOpenTrackIOState::ShutDown);
    }
    ...
}
// Fallback because Update() is not called during engine exit:
FCoreDelegates::OnEnginePreExit.AddRaw(this, &FLiveLinkOpenTrackIOSource::OnEnginePreExit); // in ctor
void FLiveLinkOpenTrackIOSource::OnEnginePreExit() { RequestSourceShutdown(); Update(); }
```

Here are three safe patterns. Pick one.

- **(A) Poll a "thread finished" flag.** This is the simplest and is what Sony mocopi does. **[V: mocopi `MocopiLiveLinkSource.cpp` L339–364]**
  - `RequestSourceShutdown()` sets `bStopping = true`. If `!bThreadFinished`, it **returns false**.
  - Otherwise it deletes or joins the thread (which returns immediately) and destroys the socket, then returns true.
  - Why this works: the receiver thread finishes its in-flight Push once the game thread releases the lock, then exits its loop and sets `bThreadFinished`. The next tick returns true.
  - It also works during engine exit, because that loop holds no pending lock.
- **(B) Latent shutdown in `Update()`, plus an `OnEnginePreExit` fallback.** This is the OpenTrackIO pattern shown above.
- **(C) Push only from the game thread.** This is the VMCLiveLink pattern **[V: VMCLiveLink `VMCLiveLinkSource.cpp` L169–184]**.
  - The receiver thread only parses and queues.
  - Pushing happens in an `FTSTicker`, in `OnLiveLinkTicked`, or in `Update()`.
  - `RequestSourceShutdown()` can then join the receiver synchronously and return true.
  - Cost: about one extra engine frame of latency, because frames pushed in `Update()` are consumed by the next `DoPendingWork()`.

Note: Epic's own **LiveLinkFreeD** has `RequestSourceShutdown(){ Stop(); return true; }` and joins in the destructor (`Thread->WaitForCompletion()`). That is exactly the risky pattern. **Do not copy it.** **[V: 5.6 `LiveLinkFreeD/Private/LiveLinkFreeDSource.cpp` L65–114]**

---

## 2. `ULiveLinkSourceFactory` (menu entry + creating sources from presets)

Header: `Engine/Source/Runtime/LiveLinkInterface/Public/LiveLinkSourceFactory.h`. **[V: 5.5, 5.6, 5.7, 5.8]**

```cpp
UCLASS(Abstract, MinimalAPI)
class ULiveLinkSourceFactory : public UObject
{
    GENERATED_BODY()
public:
    virtual FText GetSourceDisplayName() const PURE_VIRTUAL(ULiveLinkSourceFactory::GetSourceDisplayName, return FText(); );
    virtual FText GetSourceTooltip() const     PURE_VIRTUAL(ULiveLinkSourceFactory::GetSourceTooltip, return FText(); );

    UE_DEPRECATED(4.23, "CreateSourceCreationPanel is deprecated. LiveLinkSourceFactory can now be used at runtime. This factory won't work until it's been updated.")
    LIVELINKINTERFACE_API virtual TSharedPtr<SWidget> CreateSourceCreationPanel();
    UE_DEPRECATED(4.23, "OnSourceCreationPanelClosed is deprecated. ...")
    LIVELINKINTERFACE_API virtual TSharedPtr<ILiveLinkSource> OnSourceCreationPanelClosed(bool bMakeSource);

    enum class EMenuType { SubPanel, MenuEntry, Disabled };
    virtual EMenuType GetMenuType() const { return EMenuType::Disabled; }      // DEFAULT IS Disabled!

    DECLARE_DELEGATE_TwoParams(FOnLiveLinkSourceCreated, TSharedPtr<ILiveLinkSource> /*Created source*/, FString /*ConnectionString*/);
    LIVELINKINTERFACE_API virtual TSharedPtr<SWidget> BuildCreationPanel(FOnLiveLinkSourceCreated OnLiveLinkSourceCreated) const;  // "If SubPanel, BuildCreationPanel should be implemented."
    virtual TSharedPtr<ILiveLinkSource> CreateSource(const FString& ConnectionString) const PURE_VIRTUAL(ULiveLinkSourceFactory::CreateSource, return TSharedPtr<ILiveLinkSource>(); );
    virtual bool IsEnabled() const { return true; }

    // 5.8/main ONLY (not in 5.5/5.6/5.7 headers):
    // LIVELINKINTERFACE_API virtual TSharedPtr<ILiveLinkSource> CreateSource(const FLiveLinkSourcePreset& SourcePreset);  // non-const; default -> CreateSource(Settings->ConnectionString)
};
```

- **Version differences** (all VERIFIED):
  - In 5.5 and 5.6, `GetSourceDisplayName`, `GetSourceTooltip` and `CreateSource(const FString&)` carry `LIVELINKINTERFACE_API`. In 5.7 they don't. This makes no difference to overrides.
  - `IsEnabled` carries `LIVELINKINTERFACE_API` in 5.5 only.
  - 5.8/main adds the `CreateSource(const FLiveLinkSourcePreset&)` overload. If you override only the FString one, the new overload is name-hidden in your class. That is harmless because the client calls through the base. Optional fix: add `using ULiveLinkSourceFactory::CreateSource;` under `#if !UE_VERSION_OLDER_THAN(5,8,0)`. **[U]** whether a warning appears.
- **`CreateSourceCreationPanel` / `OnSourceCreationPanelClosed`** still exist (deprecated since 4.23), but **the 5.x editor never calls them**. Implement **`BuildCreationPanel(FOnLiveLinkSourceCreated) const`** instead. **[V: 5.6 LiveLinkClientPanelToolbar.cpp]**
- **`SWidget` is only forward-declared** in the header. Declaring `BuildCreationPanel` therefore needs no Slate dependency; only *implementing* it does. **[V: MasterLockit runtime module has no Slate dep and declares BuildCreationPanel]**

### 2.1 How the editor discovers factories

Source: `Engine/Plugins/Animation/LiveLink/Source/LiveLinkEditor/Private/LiveLinkClientPanelToolbar.cpp`. **[V: 5.6]**

- Discovery is automatic through UCLASS reflection: `GetDerivedClasses(ULiveLinkSourceFactory::StaticClass(), Results, true)`. It skips `CLASS_Abstract | CLASS_Deprecated | CLASS_NewerVersionExists`, and any factory whose CDO returns `!IsEnabled()`.
  - So a non-abstract `UCLASS()` subclass in **any loaded module** appears in "+ Source". No registration call is needed.
- Each factory is instantiated with `NewObject<ULiveLinkSourceFactory>(GetTransientPackage(), Class)`. Entries are sorted by `GetSourceDisplayName()`.
- What each menu type does:
  - `SubPanel` → submenu whose content is `Factory->BuildCreationPanel(FOnLiveLinkSourceCreated::CreateSP(this, &...::OnSourceCreated, FactoryClass))`.
  - `MenuEntry` → clicking calls `Factory->CreateSource(FString())` directly.
  - `Disabled` → greyed entry.
- `OnSourceCreated(TSharedPtr<ILiveLinkSource> NewSource, FString ConnectionString, TSubclassOf<ULiveLinkSourceFactory> Factory)` does three things:
  1. `Client->AddSource(NewSource)`.
  2. Sets `Settings->ConnectionString = ConnectionString; Settings->Factory = Factory;`.
  3. `FSlateApplication::Get().DismissAllMenus()`.

  So **your panel must call the delegate**: `OnCreated.ExecuteIfBound(MakeShared<FYourSource>(...), ConnectionString)`.

### 2.2 Presets and runtime creation, and why the factory must live in a RUNTIME module

- `FLiveLinkClient::CreateSource(const FLiveLinkSourcePreset&)` recreates a source from a saved preset with `SourcePreset.Settings->Factory.GetDefaultObject()->CreateSource(SourcePreset.Settings->ConnectionString)`. **[V: 5.6 LiveLinkClient.cpp]**
- `ULiveLinkPreset` (`LiveLink/Public/LiveLinkPreset.h`) provides `ApplyToClient()`, `ApplyToClientLatent(...)`, `AddToClient(bool bRecreatePresets = true)` and `BuildFromClient()`. **[V: 5.6]**
- Project setting `ULiveLinkSettings::DefaultLiveLinkPreset` is applied at `FCoreDelegates::OnFEngineLoopInitComplete`. You can also apply one from the command line: `-ExecCmds="LiveLink.Preset.Apply Preset=/Game/Path/MyPreset.MyPreset"`. **[V: 5.6 LiveLink module]**
- ⇒ For presets to work in **-game / packaged builds**, the factory UCLASS must be in a **Runtime** module. The ConnectionString must contain everything needed to rebuild the source.
  - Counter-example: Rokoko puts its factory in an `UncookedOnly` editor module, so its presets cannot recreate sources in a packaged game. **[V: Rokoko uplugin]**
- Ways to keep Slate out of the runtime factory module:
  1. **Editor module binds a static delegate.** This is the Epic **LiveLinkMasterLockit** pattern and the kifive recommendation **[REC]**. **[V: 5.6 `VirtualProduction/LiveLinkMasterLockit`]**

     ```cpp
     // Runtime module header (no Slate dependency needed):
     UCLASS()
     class LIVELINKMASTERLOCKIT_API ULiveLinkMasterLockitSourceFactory : public ULiveLinkSourceFactory
     {
     public:
         DECLARE_DELEGATE_RetVal_TwoParams(TSharedPtr<SWidget>, FBuildCreationPanelDelegate, const ULiveLinkMasterLockitSourceFactory*, FOnLiveLinkSourceCreated);
         static FBuildCreationPanelDelegate OnBuildCreationPanel;
     public:
         GENERATED_BODY()
         virtual FText GetSourceDisplayName() const;
         virtual FText GetSourceTooltip() const;
         virtual EMenuType GetMenuType() const override { return EMenuType::SubPanel; }
         virtual TSharedPtr<SWidget> BuildCreationPanel(FOnLiveLinkSourceCreated OnLiveLinkSourceCreated) const override;
         virtual TSharedPtr<ILiveLinkSource> CreateSource(const FString& ConnectionString) const override;
     };
     // .cpp
     ULiveLinkMasterLockitSourceFactory::FBuildCreationPanelDelegate ULiveLinkMasterLockitSourceFactory::OnBuildCreationPanel;
     TSharedPtr<SWidget> ULiveLinkMasterLockitSourceFactory::BuildCreationPanel(FOnLiveLinkSourceCreated InOnLiveLinkSourceCreated) const
     {
         if (OnBuildCreationPanel.IsBound()) { return OnBuildCreationPanel.Execute(this, InOnLiveLinkSourceCreated); }
         return TSharedPtr<SWidget>();
     }
     // Editor module (Type "Editor"):
     void FLiveLinkMasterLockitEditorModule::StartupModule()
     {
         auto BuildCreationPanel = [](const ULiveLinkMasterLockitSourceFactory* Factory, ULiveLinkSourceFactory::FOnLiveLinkSourceCreated OnSourceCreated) -> TSharedPtr<SWidget>
         {
             return SNew(SLiveLinkMasterLockitSourcePanel).Factory(Factory).OnSourceCreated(OnSourceCreated);
         };
         ULiveLinkMasterLockitSourceFactory::OnBuildCreationPanel.BindLambda(BuildCreationPanel);
     }
     void FLiveLinkMasterLockitEditorModule::ShutdownModule() { ULiveLinkMasterLockitSourceFactory::OnBuildCreationPanel.Unbind(); }
     ```

     Build.cs files:
     - Runtime: Public `LiveLinkInterface`; Private `Core, CoreUObject, Json, Networking, Sockets`.
     - Editor: Private `Core, CoreUObject, LiveLinkMasterLockit, PropertyEditor, Slate, SlateCore`.

     `.uplugin`: `LiveLinkMasterLockit` with `Type: Runtime`, and `LiveLinkMasterLockitEditor` with `Type: Editor`, both `LoadingPhase: Default`.
  2. Put Slate and SlateCore as private dependencies of the runtime module and build the panel there. **FreeD and mocopi** do this. Slate exists at runtime, so this works, but it drags Slate into game builds.
  3. Guard the panel with `#if WITH_EDITOR` and add Slate deps only `if (Target.bBuildEditor)`. **VMCLiveLink** does this (see §5.4).

---

## 3. Data structures and pushing data

### 3.1 Getting the client

```cpp
#include "Features/IModularFeatures.h"
#include "ILiveLinkClient.h"
IModularFeatures& MF = IModularFeatures::Get();
if (MF.IsModularFeatureAvailable(ILiveLinkClient::ModularFeatureName))
{
    ILiveLinkClient& Client = MF.GetModularFeature<ILiveLinkClient>(ILiveLinkClient::ModularFeatureName);
    FGuid Guid = Client.AddSource(MakeShared<FKifiveLiveLinkSource>(Settings));   // game thread
    if (ULiveLinkSourceSettings* S = Client.GetSourceSettings(Guid))              // so presets can recreate it
    {
        S->ConnectionString = ConnStr;
        S->Factory = UKifiveLiveLinkSourceFactory::StaticClass();
    }
}
```

- `ILiveLinkClient::ModularFeatureName` is defined as `static FName ModularFeatureName;`, with value `"ModularFeature_LiveLinkClient"`. **[V: 5.6 `LiveLinkInterface/Private/LiveLinkModule.cpp` L8]**
- The feature is registered only when the **LiveLink plugin** (module `LiveLink`) is loaded. **[V]**
- `ULiveLinkBlueprintLibrary` has **no** "create/add source" function. If you want Blueprint creation, expose your own `UFUNCTION(BlueprintCallable)` that does the above and returns an `FLiveLinkSourceHandle`. **[V: 5.6 `LiveLink/Public/LiveLinkBlueprintLibrary.h`]** The library does have `IsSourceStillValid(FLiveLinkSourceHandle&)` and `RemoveSource(FLiveLinkSourceHandle&)`.
- Sources live until they are removed (the client is shut down only at engine pre-exit), so a BlueprintCallable add-source helper called from BeginPlay must return an already existing source for the same endpoint, or it adds one more source on every PIE run / level load. **[V: 5.5/5.6 LiveLinkClient.cpp]**

### 3.2 `ILiveLinkClient` push API

Header: `Engine/Source/Runtime/LiveLinkInterface/Public/ILiveLinkClient.h`. **[V: 5.5–5.7]**

```cpp
virtual FGuid AddSource(TSharedPtr<ILiveLinkSource> Source) = 0;
virtual void  RemoveSource(TSharedPtr<ILiveLinkSource> Source) = 0;     // also: virtual void RemoveSource(FGuid SourceGuid) = 0;
virtual ULiveLinkSourceSettings* GetSourceSettings(const FGuid& SourceKey) const = 0;
virtual void PushSubjectStaticData_AnyThread(const FLiveLinkSubjectKey& SubjectKey, TSubclassOf<ULiveLinkRole> Role, FLiveLinkStaticDataStruct&& StaticData) = 0;   // "This will clear all buffered frames"
virtual void PushSubjectFrameData_AnyThread(const FLiveLinkSubjectKey& SubjectKey, FLiveLinkFrameDataStruct&& FrameData) = 0;
virtual void RemoveSubject_AnyThread(const FLiveLinkSubjectKey& SubjectName) = 0;          // marks subject pending-kill
virtual void ClearSubjectsFrames_AnyThread(const FLiveLinkSubjectKey& SubjectKey) = 0;     // also (FLiveLinkSubjectName SubjectName) overload
virtual bool HasSourceBeenAdded(TSharedPtr<ILiveLinkSource> Source) const = 0;   // false once the source is pending kill
virtual TArray<FGuid> GetSources(bool bEvenIfPendingKill = false) const = 0;
```

- `FLiveLinkClient::HasSourceBeenAdded` returns `!bPendingKill` for a source it holds (it compares `TSharedPtr` object pointers). `AddSource` only rejects the identical pointer, never a second source with the same endpoint. **[V: interface 5.5, 5.6, 5.7, 5.8 ILiveLinkClient.h; implementation 5.5/5.6/5.8 LiveLinkClient.cpp]** `ILiveLinkClient` exposes no way to get a source's `TSharedPtr` from its GUID: a plugin that wants to hand out handles to existing sources must keep its own (weak) list. `ULiveLinkBlueprintLibrary::RemoveSource(Handle)` only marks the source pending kill and does not reset the handle. **[V: 5.5/5.6/5.8 LiveLinkBlueprintLibrary.cpp]**

Version differences:
- 5.5: `ILiveLinkClient` derives from `ILiveLinkClient_Base_DEPRECATED`. That base was removed in 5.6, and 5.6 switched to `#define UE_API LIVELINKINTERFACE_API`.
- 5.6 adds `ELiveLinkSubjectState::Paused` and `PauseSubject_AnyThread`/`UnpauseSubject_AnyThread`.
- 5.7 adds `GetSubjectTranslatedRole_AnyThread` and `OnLiveLinkSubjectEnabledChanged`.
- None of these matter for a source. **[V]**

### 3.3 Keys, time, metadata

Header: `Engine/Source/Runtime/LiveLinkInterface/Public/LiveLinkTypes.h`. **[V: 5.6; same layout in 5.5 and 5.7]**

- `FLiveLinkSubjectKey(FGuid InSource, FName InSubjectName)`. Members are `FGuid Source` and `FLiveLinkSubjectName SubjectName` (`SubjectName.Name` is an `FName`). Brace init `{SourceGuid, SubjectFName}` is common.
- **`FLiveLinkWorldTime`** has three constructors:
  - Default: `Time = FPlatformTime::Seconds()`, `Offset = 0`.
  - `FLiveLinkWorldTime(const double InTime)` sets `Offset = FPlatformTime::Seconds() - InTime`.
  - `(double InTime, double InOffset)`.

  Methods: `GetSourceTime()`, `GetOffset()`, `GetOffsettedTime()`, `SetClockOffset(double)`.
- `FLiveLinkMetaData { TMap<FName, FString> StringMetaData; FQualifiedFrameTime SceneTime; }`.
  - SceneTime is the timecode, used by **Timecode** evaluation mode and the Timecode clock-offset estimator.
  - `StringMetaData` key **`"ForceSync"`** forces Latest-like behaviour and drops the buffer for that frame. **[V: 5.6 LiveLinkSubject.cpp]**
- `FLiveLinkBaseFrameData` has these members:
  - `FLiveLinkWorldTime WorldTime;`
  - `FLiveLinkMetaData MetaData;`
  - `TArray<float> PropertyValues;`
  - `FLiveLinkTime ArrivalTime;` — filled by the client: `ArrivalTime.WorldTime = FPlatformTime::Seconds()` at processing.
  - `int32 FrameId;` — internal.
  - 5.6+: an editor-only `TMap<FName,double> Timestamps`.
- `FLiveLinkBaseStaticData { TArray<FName> PropertyNames; FindPropertyValue(...) }`.
- `FLiveLinkBaseDataStruct<T>` is aliased as `FLiveLinkStaticDataStruct`, `FLiveLinkFrameDataStruct` and `FLiveLinkBlueprintDataStruct`:
  - **Construct with a `UScriptStruct*`**: `FLiveLinkFrameDataStruct F(FLiveLinkAnimationFrameData::StaticStruct());`.
  - It is **move-only**: no copy ctor or assignment. To copy, use `InitializeWith(const FLiveLinkBaseDataStruct&)`.
  - Access with `T* Cast<T>()`, which is IsChildOf-checked and returns nullptr on mismatch. Also `GetBaseData()`, `IsValid()`, `Reset()`, `GetStruct()`.

### 3.4 Animation role types

Headers: `LiveLinkInterface/Public/Roles/LiveLinkAnimationTypes.h` and `Roles/LiveLinkAnimationRole.h`. **[V: 5.5–5.7]**

```cpp
USTRUCT(BlueprintType)
struct FLiveLinkSkeletonStaticData : public FLiveLinkBaseStaticData
{
    void SetBoneNames(const TArray<FName>& InBoneNames);
    const TArray<FName>& GetBoneNames() const;
    void SetBoneParents(const TArray<int32> InBoneParents);       // note: by value
    const TArray<int32>& GetBoneParents() const;
    int32 FindRootBone() const;                                    // first index with parent < 0
    UPROPERTY() TArray<FName>  BoneNames;
    UPROPERTY() TArray<int32>  BoneParents;                        // -1 = root
    // inherited: TArray<FName> PropertyNames  (curve names)
};
USTRUCT(BlueprintType)
struct FLiveLinkAnimationFrameData : public FLiveLinkBaseFrameData
{
    UPROPERTY() TArray<FTransform> Transforms;                     // one per bone, LOCAL (parent-relative), UE units (cm)
    // inherited: WorldTime, MetaData, PropertyValues (curve values, same order as PropertyNames)
};
// 5.6+: FLiveLinkFloatAnimationFrameData (TArray<FTransform3f>) also exists; not needed.

UCLASS(BlueprintType, meta = (DisplayName = "Animation Role"), MinimalAPI)
class ULiveLinkAnimationRole : public ULiveLinkBasicRole { ... };
// static data struct  = FLiveLinkSkeletonStaticData
// frame data struct   = FLiveLinkAnimationFrameData
// blueprint data      = FSubjectFrameHandle
```

**Validation rules.** If any check fails, the push is rejected and Live Link logs "... is not formatted properly". **[V: 5.6 `LiveLinkAnimationRole.cpp`, `LiveLinkBasicRole.cpp`, `LiveLinkClient.cpp`]**
- Static data: `BoneParents.Num() == BoneNames.Num()`.
- Frame data: `Transforms.Num() == BoneNames.Num()` (of the current static data).
- Basic role (applies to the Animation role too): `PropertyValues.Num() == PropertyNames.Num()`. **If the curve count mismatches, the whole frame is dropped, transforms included.**

**Transforms are local (parent-relative) bone-space transforms in centimetres.** `ULiveLinkRemapAsset` copies each one straight into `FCompactPose` (local space). See §6.2. **[V]**

### 3.5 Pushing: exact code

```cpp
#include "ILiveLinkClient.h"
#include "LiveLinkTypes.h"
#include "Roles/LiveLinkAnimationRole.h"
#include "Roles/LiveLinkAnimationTypes.h"

// --- static data (once per skeleton layout change) ---
FLiveLinkStaticDataStruct StaticData(FLiveLinkSkeletonStaticData::StaticStruct());
FLiveLinkSkeletonStaticData& Skel = *StaticData.Cast<FLiveLinkSkeletonStaticData>();
Skel.SetBoneNames(BoneNames);            // TArray<FName>
Skel.SetBoneParents(BoneParents);        // TArray<int32>, -1 for root, parents BEFORE children
Skel.PropertyNames = CurveNames;         // TArray<FName>, e.g. ARKit "jawOpen", ...
Client->PushSubjectStaticData_AnyThread(FLiveLinkSubjectKey(SourceGuid, SubjectName),
                                        ULiveLinkAnimationRole::StaticClass(), MoveTemp(StaticData));

// --- frame data (every packet) ---
FLiveLinkFrameDataStruct FrameData(FLiveLinkAnimationFrameData::StaticStruct());
FLiveLinkAnimationFrameData& Anim = *FrameData.Cast<FLiveLinkAnimationFrameData>();
Anim.Transforms.SetNumUninitialized(NumBones);
for (int32 i = 0; i < NumBones; ++i)
{
    Anim.Transforms[i] = FTransform(FQuat(Qx[i], Qy[i], Qz[i], Qw[i]), FVector(Tx[i], Ty[i], Tz[i]), FVector::OneVector);
}
Anim.PropertyValues = MoveTemp(CurveValues);                 // Num() == PropertyNames.Num()
Anim.WorldTime = FLiveLinkWorldTime(HubCaptureTimeSeconds);   // source clock (see 3.6); or FLiveLinkWorldTime() = now
Anim.MetaData.SceneTime = FQualifiedFrameTime(FFrameTime(FFrameNumber(FrameNo)), FFrameRate(60, 1)); // optional, Timecode mode only
Client->PushSubjectFrameData_AnyThread(FLiveLinkSubjectKey(SourceGuid, SubjectName), MoveTemp(FrameData));
```

- `FQuat` constructor is `TQuat(T InX, T InY, T InZ, T InW)`. `FTransform` constructor is `TTransform(const TQuat<T>& InRotation, const TVector<T>& InTranslation, const TVector<T>& InScale3D = TVector<T>::OneVector)`. **[V: 5.7 Quat.h, TransformNonVectorized.h]**
- `FVector`/`FQuat` are double precision in UE5. Convert floats explicitly.
- The VMCLiveLink equivalents are `Base.WorldTime = FLiveLinkWorldTime(FrameSeconds);` and `Base.MetaData.SceneTime = FQualifiedFrameTime(FFrameTime::FromDecimal(double(*SenderTime) * SenderTimeRate.AsDecimal()), SenderTimeRate);`. **[V: VMCLiveLinkSource.cpp L791–796]**

**What the client does with pushes** (in `DoPendingWork`, game thread). **[V: 5.6 LiveLinkClient.cpp]**
- **Static push, subject unknown:** the subject is created with the role's default settings from `ULiveLinkSettings::DefaultRoleSettings`.
- **Static push, same role:** the static data is replaced and **all buffered frames are cleared** (`ClearFrames`).
  - ⇒ **Do NOT re-push identical static data every packet.** Push only when the layout changes. Keep a hash per subject.
- **Static push, different role:** the subject is **removed and recreated** (warning logged).
- **Frame push:** dropped silently if the source is pending-kill, the subject doesn't exist, it has no static data yet, or it is disabled.
  - ⇒ Always push static data **before** the first frame. After any (re)creation, push static again before frames.
- Per-tick caps (cvars): `LiveLink.Client.MaxNewStaticDataPerUpdate` = 256 and `LiveLink.Client.MaxNewFrameDataPerUpdate` = 2048. Above the cap the **oldest** queued frames are discarded, logged once as "Trying to add more than %d frames in the same frame...".
- Frames are inserted into the subject buffer **sorted by `WorldTime.GetSourceTime()`**, so out-of-order UDP frames are placed correctly. The buffer holds `MaxNumberOfFrameToBuffered`, default 10. **[V: 5.6 LiveLinkSubject.cpp L570–573]**
- **Bones or curves change** (new bone list or new curve list): push new static data (frames get cleared), then frames with matching counts.
- **Removing a subject** (e.g. a performer left): `RemoveSubject_AnyThread(Key)`.
- **Subject freshness:** the subject is shown as **unresponsive (yellow)** when no frame has been pushed for `ULiveLinkSettings::TimeWithoutFrameToBeConsiderAsInvalid` (default 0.5 s). **[V: 5.6 LiveLinkSubject.cpp L1095, LiveLinkSettings.h]**

### 3.6 Timing: what `WorldTime` should be

Sources: `LiveLink/Private/LiveLinkSubject.cpp` and `LiveLinkTimedDataInput.cpp`. **[V: 5.6; cvars identical in 5.5]**

- For every new frame, `FLiveLinkTimedDataInput::ProcessNewFrameTimingInfo` runs `EngineClockOffset.UpdateEstimation(WorldTime.GetSourceTime(), ArrivalTime.WorldTime)` (`FClockOffsetEstimatorRamp`), then `WorldTime.SetClockOffset(estimate)`.
  - So **only `WorldTime.Time` (the source time) matters**. The offset you set is overwritten.
  - **You may stamp frames in any monotonic seconds clock, e.g. the hub's capture clock.** Live Link estimates the clock offset itself.
  - Details: `ULiveLinkSettings::ClockOffsetCorrectionStep` defaults to 100e-6 s per frame. Max allowed error is 0.25 s, after which it snaps following repeated big errors.
  - cvar `LiveLink.TimedDataInput.UpdateClockOffset` (default true).
- **EngineTime mode** (the default, `ULiveLinkSourceSettings::Mode = EngineTime`) reads at `ReadTime = FApp::GetCurrentTime() - EngineTimeOffset - EngineTimeClockOffset - SmoothEngineTimeOffset` and **interpolates** between the two surrounding frames, using the role's interpolation processor.
- **`SmoothEngineTimeOffset = average source frame interval × LiveLink.TimedDataInput.NumFramesForSmoothOffset`** (default **1.5**).
  - ⇒ By default Live Link deliberately **lags by about 1.5 source frames** (≈50 ms at 30 Hz, 25 ms at 60 Hz) so it always has two frames to interpolate between. **[V: LiveLinkTimedDataInput.cpp L245–320]**
  - To trade smoothness for latency: set the cvar to 0, lower `EngineTimeOffset`, or use **Latest** mode, which takes the newest frame minus `LatestOffset` frames with no interpolation.
- Stamping with capture time, not arrival time, gives Live Link jitter-free spacing between frames, so interpolation is smooth even with Wi-Fi jitter. **[REC]**
- Timecode mode needs `FApp::GetCurrentFrameTime()` to be set, i.e. a timecode provider. Otherwise it warns "The engine doesn't have a timecode value set". **[V]** Not needed for kifive.

### 3.7 `ULiveLinkSourceSettings` (shown in the Live Link panel per source)

Header: `LiveLinkInterface/Public/LiveLinkSourceSettings.h`. **[V: 5.5–5.7]**

- `UENUM() enum class ELiveLinkSourceMode : uint8 { Latest, EngineTime, Timecode };`
- `UCLASS() class ULiveLinkSourceSettings : public UObject` has these members:
  - `ELiveLinkSourceMode Mode = ELiveLinkSourceMode::EngineTime;` — DisplayName "Evaluation Mode".
  - `FLiveLinkSourceBufferManagementSettings BufferSettings;`
  - `FString ConnectionString;`
  - `TSubclassOf<ULiveLinkSourceFactory> Factory;`
  - `FLiveLinkSubjectName ParentSubject;` — "Sync Subject".
  - `bool bTransmitEvaluatedData` — **5.7+ only**.
- `FLiveLinkSourceBufferManagementSettings` defaults:
  - `bValidEngineTimeEnabled=false`, `ValidEngineTime=1.0`
  - `EngineTimeOffset=0.0` — user offset, seconds.
  - `EngineTimeClockOffset` and `SmoothEngineTimeOffset` — visible, computed.
  - `bGenerateSubFrame`, `DetectedFrameRate`, `bUseTimecodeSmoothLatest`, `SourceTimecodeFrameRate`, `bValidTimecodeFrameEnabled`, `ValidTimecodeFrame=30`, `TimecodeFrameOffset`, `TimecodeClockOffset`
  - `LatestOffset=0`
  - `MaxNumberOfFrameToBuffered=10` — "Buffer Size (Frames)".
  - `bKeepAtLeastOneFrame=true`
- `ULiveLinkDefaultSourceSettings::DefaultSourceFrameBufferSize` = 10. It is 64 on 5.8/main.
- Custom settings: subclass `ULiveLinkSourceSettings` (`UCLASS()`, `UPROPERTY(EditAnywhere)` port etc.) and return it from `GetSettingsClass()`. In the editor, edits arrive via `OnSettingsChanged`. FreeD does this with `ULiveLinkFreeDSourceSettings`.

### 3.8 Per-subject settings, processors, remappers

- `ULiveLinkSubjectSettings` (`LiveLinkInterface/Public/LiveLinkSubjectSettings.h`) holds `PreProcessors`, `InterpolationProcessor`, `Translators`, `Remapper`, `FrameRate` and `bRebroadcastSubject`. **[V: 5.6]**
- Default interpolation comes from BaseGame.ini (5.6). **[V]**

  ```ini
  [/Script/LiveLink.LiveLinkSettings]
  FrameInterpolationProcessor=/Script/LiveLink.LiveLinkBasicFrameInterpolationProcessor
  +DefaultRoleSettings=(Role=/Script/LiveLinkInterface.LiveLinkAnimationRole, FrameInterpolationProcessor=/Script/LiveLink.LiveLinkAnimationFrameInterpolationProcessor)
  ```

  `ULiveLinkAnimationFrameInterpolationProcessor` ("Animation Interpolation") has `UPROPERTY bool bInterpolatePropertyValues = true`, so curves are interpolated too. **[V: 5.6 `LiveLink/Public/InterpolationProcessor/*.h`]**
- Built-in pre-processors **[V: 5.6 `LiveLink/Public/PreProcessor/`]**:
  - `ULiveLinkAnimationAxisSwitchPreProcessor` ("Animation Axis Switch"): `FrontAxis`, `RightAxis`, `UpAxis` (`ELiveLinkAxis`), plus optional offsets.
  - `ULiveLinkTransformAxisSwitchPreProcessor`.
  - Deadband (`TranslationDeadband`, `RotationDeadbandInDegrees`).

  You can avoid all of these by converting axes in the hub (§9). **[REC]**
- Subject **Remapper** (bone renaming on the client side, 5.4+):
  - `ULiveLinkSubjectRemapper` (`LiveLinkInterface/Public/LiveLinkSubjectRemapper.h`) has `UPROPERTY TMap<FName,FName> BoneNameMap`.
  - `ULiveLinkSkeletonRemapper` (`LiveLink/Public/Remapper/LiveLinkSkeletonRemapper.h`) adds `TSoftObjectPtr<USkeletalMesh> ReferenceSkeleton`, which lets you pick target names from a mesh.
  - Exists in 5.5 and 5.6. **[V]** The alternative is a Remap asset on the anim node (§6.2).

---

## 4. Build setup

### 4.1 `.uplugin`

LiveLink's own `.uplugin` (5.6) **[V]**:
- Modules: `LiveLink` (Runtime), `LiveLinkComponents` (Runtime), `LiveLinkEditor` (Editor), **`LiveLinkGraphNode` (UncookedOnly; holds the "Live Link Pose" anim graph node)**, `LiveLinkMovieScene`, `LiveLinkSequencer`, `LiveLinkMultiUser`.
- `"EnabledByDefault": false`, `"SupportedPrograms": ["LiveLinkHub"]`.
- 5.8/main also depends on the `LiveLinkDevice` plugin.

Epic's FreeD and MasterLockit don't list LiveLink as a plugin dependency, because they compile only against the engine module `LiveLinkInterface`. A source still needs the **LiveLink plugin enabled** to have a client. **[V]** So add the dependency **[REC]**:

```json
{
  "FileVersion": 3,
  "Version": 1,
  "VersionName": "0.1.0",
  "FriendlyName": "kifive Live Link",
  "Description": "Receives kifive solved skeletons (bones + curves) over UDP as a Live Link source.",
  "Category": "Animation",
  "CreatedBy": "kifive",
  "CanContainContent": false,
  "EnabledByDefault": false,
  "Modules": [
    { "Name": "KifiveLiveLink",       "Type": "Runtime", "LoadingPhase": "Default" },
    { "Name": "KifiveLiveLinkEditor", "Type": "Editor",  "LoadingPhase": "Default" }
  ],
  "Plugins": [
    { "Name": "LiveLink", "Enabled": true }
  ]
}
```

- `LoadingPhase: Default` is fine. Factories are looked up when the "+ Source" menu opens, and DefaultLiveLinkPreset is applied at `OnFEngineLoopInitComplete`, after Default-phase modules load. **[V: timing order from LiveLink module]** **[U]** exact phase ordering for exotic setups.
- To make the source usable inside the **Live Link Hub** app, add `"SupportedPrograms": ["LiveLinkHub"]` and, on the module, `"ProgramAllowList": ["LiveLinkHub"]`, as FreeD does. **[V: FreeD uplugin]** Optional.

### 4.2 `Build.cs`

```csharp
// Source/KifiveLiveLink/KifiveLiveLink.Build.cs
using UnrealBuildTool;
public class KifiveLiveLink : ModuleRules
{
    public KifiveLiveLink(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "LiveLinkInterface" });
        PrivateDependencyModuleNames.AddRange(new string[] { "Sockets", "Networking" });
        // add "LiveLinkAnimationCore" if you write a ULiveLinkRetargetAsset/ULiveLinkRemapAsset subclass
        // add "LiveLink" only if you use plugin types (ULiveLinkPreset, ULiveLinkSettings, FLiveLinkClient, remappers)
    }
}
// Source/KifiveLiveLinkEditor/KifiveLiveLinkEditor.Build.cs
public class KifiveLiveLinkEditor : ModuleRules
{
    public KifiveLiveLinkEditor(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Slate", "SlateCore", "InputCore", "LiveLinkInterface", "KifiveLiveLink" });
    }
}
```

What each module is for:

| Module | Why | Fact |
|---|---|---|
| `LiveLinkInterface` | `ILiveLinkSource`, `ILiveLinkClient`, factory, roles, settings. Deps only Core + CoreUObject | [V: LiveLinkInterface.Build.cs] |
| `LiveLink` | Plugin module: `FLiveLinkClient`, `ULiveLinkPreset`, `ULiveLinkSettings`, pre-processors, skeleton remapper. **Not needed** for a plain source | [V] |
| `LiveLinkAnimationCore` | `ULiveLinkRetargetAsset`, `ULiveLinkRemapAsset`, `FAnimNode_LiveLinkPose`, `ULiveLinkInstance`. Now an engine module at `Engine/Source/Runtime/LiveLinkAnimationCore` (deps Core, CoreUObject, Engine, LiveLinkInterface) | [V: 5.5–5.7] |
| `Networking` | `FUdpSocketBuilder`, `FUdpSocketReceiver`, `FIPv4Address`/`Endpoint`. Publicly depends on Core + Sockets | [V] |
| `Sockets` | `FSocket`, `ISocketSubsystem`, `PLATFORM_SOCKETSUBSYSTEM` | [V] |
| `Slate`, `SlateCore` | Panel widgets. Slate publicly depends on Core, CoreUObject, InputCore, Json, SlateCore, ImageWrapper, so **InputCore is transitive** | [V: Slate.Build.cs] |
| `Engine` | Only if you use `UBlueprintFunctionLibrary` etc. MasterLockit's runtime module doesn't need it | [V] |

Include paths **[V: 5.7 file locations]**:

| Include | Lives in |
|---|---|
| `"ILiveLinkSource.h"`, `"ILiveLinkClient.h"`, `"LiveLinkSourceFactory.h"`, `"LiveLinkSourceSettings.h"`, `"LiveLinkTypes.h"` | LiveLinkInterface/Public |
| `"Roles/LiveLinkAnimationRole.h"`, `"Roles/LiveLinkAnimationTypes.h"` | LiveLinkInterface/Public/Roles |
| `"Common/UdpSocketBuilder.h"`, `"Common/UdpSocketReceiver.h"` | Networking/Public/Common |
| `"Interfaces/IPv4/IPv4Address.h"`, `"Interfaces/IPv4/IPv4Endpoint.h"` | Networking/Public |
| `"Sockets.h"`, `"SocketSubsystem.h"` | Sockets/Public |
| `"Widgets/Input/SEditableTextBox.h"`, `"Widgets/Input/SNumericEntryBox.h"`, `"Widgets/Input/SButton.h"`, `"Widgets/Text/STextBlock.h"`, `"Widgets/Layout/SBox.h"`, `"Widgets/Layout/SGridPanel.h"` | Slate/Public |
| `"Widgets/SBoxPanel.h"`, `"Widgets/SCompoundWidget.h"` | SlateCore/Public |
| `"Misc/EngineVersionComparison.h"` | Core |

**Version macros.** `UE_VERSION_NEWER_THAN(Ma,Mi,Pa)` and `UE_VERSION_OLDER_THAN(Ma,Mi,Pa)` exist in 5.5. **`UE_VERSION_NEWER_THAN_OR_EQUAL` exists only from 5.6.** **[V: 5.5 vs 5.6 EngineVersionComparison.h]** For portable code write `#if !UE_VERSION_OLDER_THAN(5, 6, 0)`.

### 4.3 UDP receiving

**`FUdpSocketBuilder`**, `Networking/Public/Common/UdpSocketBuilder.h`. **[V: 5.5 & 5.7 identical API]**

```cpp
FUdpSocketBuilder(const FString& InDescription);
FUdpSocketBuilder& AsBlocking(); AsNonBlocking(); AsReusable();
FUdpSocketBuilder& BoundToAddress(const FIPv4Address& Address);
FUdpSocketBuilder& BoundToEndpoint(const FIPv4Endpoint& Endpoint);
FUdpSocketBuilder& BoundToPort(uint16 Port);
FUdpSocketBuilder& JoinedToGroup(const FIPv4Address& GroupAddress);           // + (Group, InterfaceAddress) overload
FUdpSocketBuilder& WithBroadcast(); WithMulticastLoopback(); WithMulticastTtl(uint8); WithMulticastInterface(const FIPv4Address&);
FUdpSocketBuilder& WithReceiveBufferSize(int32 SizeInBytes);
FUdpSocketBuilder& WithSendBufferSize(int32 SizeInBytes);
operator FSocket*() const;   FSocket* Build() const;     // nullptr + log on failure; default bind = Any:0
```

**`FUdpSocketReceiver`**, `Networking/Public/Common/UdpSocketReceiver.h`. **[V: 5.5–5.7]**

```cpp
typedef TSharedPtr<FArrayReader, ESPMode::ThreadSafe> FArrayReaderPtr;
DECLARE_DELEGATE_TwoParams(FOnSocketDataReceived, const FArrayReaderPtr&, const FIPv4Endpoint&);
class FUdpSocketReceiver : public FRunnable, private FSingleThreadRunnable
{
public:
    FUdpSocketReceiver(FSocket* InSocket, const FTimespan& InWaitTime, const TCHAR* InThreadName);
    virtual ~FUdpSocketReceiver();               // Thread->Kill(true)  (joins)
    void SetMaxReadBufferSize(uint32 InMaxReadBufferSize);   // default 65507
    void SetThreadStackSize(uint32 InStackSize);             // 5.6+ ONLY
    void Start();                                // creates the thread
    FOnSocketDataReceived& OnDataReceived();     // bind BEFORE Start (check(Thread == nullptr))
    // FRunnable: Run() loops Socket->Wait(WaitForRead, WaitTime) -> HasPendingData -> RecvFrom -> delegate (on the receiver thread)
    virtual void Stop() override;                // sets stop flag (5.5: bool Stopping; 5.6+: std::atomic<bool> bStopping)
};
```

This is how Epic's OpenTrackIO uses it (5.6). **[V]**

```cpp
UnicastReceiver = MakeUnique<FUdpSocketReceiver>(UnicastSocket, FTimespan::FromMilliseconds(100), TEXT("OpenTrackIO Unicast Receiver"));
UnicastReceiver->OnDataReceived().BindRaw(this, &FLiveLinkOpenTrackIOSource::HandleInboundData);
UnicastReceiver->SetMaxReadBufferSize(2048);
UnicastReceiver->SetThreadStackSize(512 * 1024);      // 5.6+
UnicastReceiver->Start();
void HandleInboundData(const TSharedPtr<FArrayReader, ESPMode::ThreadSafe>& InData, const FIPv4Endpoint& InSender);
```

**Teardown order** (any approach):
1. Stop or join the receiver thread. Delete the `FUdpSocketReceiver` or `delete` the `FRunnableThread` after `WaitForCompletion()`. **Not while holding the Live Link lock (§1.2).**
2. `Socket->Close()`.
3. `ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM)->DestroySocket(Socket)`.

**[V: FreeD, mocopi, OpenTrackIO, VMCLiveLink all follow this order]**

**Raw `FRunnable` alternative** (used by FreeD, mocopi and VMCLiveLink). Socket APIs **[V: 5.7 Sockets.h / SocketSubsystem.h]**:
- `bool Wait(ESocketWaitConditions::Type Condition, FTimespan WaitTime)` (pure)
- `bool HasPendingData(uint32& PendingDataSize)` (pure)
- `bool RecvFrom(uint8* Data, int32 BufferSize, int32& BytesRead, FInternetAddr& Source, ESocketReceiveFlags::Type Flags = ESocketReceiveFlags::None)`
- `bool Close()`
- `static ISocketSubsystem* ISocketSubsystem::Get(const FName& SubsystemName = NAME_None)`
- `TSharedRef<FInternetAddr> CreateInternetAddr()`
- `void DestroySocket(FSocket*)`
- `bool FIPv4Address::Parse(const FString&, FIPv4Address&)`
- `FIPv4Address::Any`
- `FIPv4Endpoint(const FIPv4Address&, uint16)`

Thread creation as FreeD does it: `FRunnableThread::Create(this, *ThreadName, 128 * 1024, TPri_AboveNormal, FPlatformAffinity::GetPoolThreadMask())`. **[V]**

`AsReusable()` sets SO_REUSEADDR. On Windows this lets **two sockets bind the same UDP port**, and datagrams then go to an arbitrary one. A duplicate kifive source would silently steal packets. **[U]** (general Winsock behaviour). **[REC]** Don't call `AsReusable()` for the unicast listener, so a second source on the same port fails visibly with "port in use".

---

## 5. Real implementations (patterns to copy)

### 5.1 Epic LiveLinkFreeD (5.5 = 5.6; 5.8 adds a SubjectName setting, default IP 0.0.0.0)

Path `Engine/Plugins/VirtualProduction/LiveLinkFreeD/`. **[V]**
- uplugin: a single module `LiveLinkFreeD`, `Type: Runtime`, `LoadingPhase: Default`, with `ProgramAllowList: ["LiveLinkHub"]`. Plugin dependency `UdpMessaging`.
- Build.cs: Public `Core, Networking, Sockets, LiveLinkInterface, Messaging, UdpMessaging`; Private `CoreUObject, Engine, Slate, SlateCore`.
- Factory: `UCLASS() class ULiveLinkFreeDSourceFactory : public ULiveLinkSourceFactory` with `GetMenuType() → EMenuType::SubPanel`.

```cpp
TSharedPtr<SWidget> ULiveLinkFreeDSourceFactory::BuildCreationPanel(FOnLiveLinkSourceCreated InOnLiveLinkSourceCreated) const
{
    return SNew(SLiveLinkFreeDSourceFactory)
        .OnConnectionSettingsAccepted(FOnLiveLinkFreeDConnectionSettingsAccepted::CreateUObject(this, &ULiveLinkFreeDSourceFactory::CreateSourceFromSettings, InOnLiveLinkSourceCreated));
}
TSharedPtr<ILiveLinkSource> ULiveLinkFreeDSourceFactory::CreateSource(const FString& ConnectionString) const
{
    FLiveLinkFreeDConnectionSettings ConnectionSettings;
    if (!ConnectionString.IsEmpty())
    {
        FLiveLinkFreeDConnectionSettings::StaticStruct()->ImportText(*ConnectionString, &ConnectionSettings, nullptr, PPF_None, GLog, TEXT("ULiveLinkFreeDSourceFactory"));
    }
    return MakeShared<FLiveLinkFreeDSource>(ConnectionSettings);
}
void ULiveLinkFreeDSourceFactory::CreateSourceFromSettings(FLiveLinkFreeDConnectionSettings InConnectionSettings, FOnLiveLinkSourceCreated OnSourceCreated) const
{
    FString ConnectionString;
    FLiveLinkFreeDConnectionSettings::StaticStruct()->ExportText(ConnectionString, &InConnectionSettings, nullptr, nullptr, PPF_None, nullptr);
    TSharedPtr<FLiveLinkFreeDSource> SharedPtr = MakeShared<FLiveLinkFreeDSource>(InConnectionSettings);
    OnSourceCreated.ExecuteIfBound(SharedPtr, MoveTemp(ConnectionString));
}
```

Source class and socket:

```cpp
class LIVELINKFREED_API FLiveLinkFreeDSource : public ILiveLinkSource, public FRunnable, public TSharedFromThis<FLiveLinkFreeDSource>
Socket = FUdpSocketBuilder(TEXT("FreeDListenerSocket")).AsNonBlocking().AsReusable().BoundToEndpoint(DeviceEndpoint).WithReceiveBufferSize(ReceiveBufferSize /*16 KB*/);
DeferredStartDelegateHandle = FCoreDelegates::OnEndFrame.AddRaw(this, &FLiveLinkFreeDSource::Start);   // thread starts after InitializeSettings
// Run(): while(!Stopping){ if (Socket->Wait(ESocketWaitConditions::WaitForRead, FTimespan::FromMilliseconds(10))) { while (Socket->HasPendingData(Size)) { Socket->Recv(...); ... Send(&FrameData, SubjectName); } } }
void FLiveLinkFreeDSource::Send(FLiveLinkFrameDataStruct* FrameDataToSend, FName SubjectName)
{
    if (Stopping || (Client == nullptr)) { return; }
    if (!EncounteredSubjects.Contains(SubjectName))      // static data once per subject
    {
        FLiveLinkStaticDataStruct StaticData(FLiveLinkCameraStaticData::StaticStruct());
        ...
        Client->PushSubjectStaticData_AnyThread({ SourceGuid, SubjectName }, ULiveLinkCameraRole::StaticClass(), MoveTemp(StaticData));
        EncounteredSubjects.Add(SubjectName);
    }
    Client->PushSubjectFrameData_AnyThread({ SourceGuid, SubjectName }, MoveTemp(*FrameDataToSend));
}
```

The panel `SLiveLinkFreeDSourceFactory` uses an `IStructureDetailsView` of the settings struct under `#if WITH_EDITOR`.

### 5.2 Epic LiveLinkMasterLockit

Runtime factory plus an Editor-module panel bound through a static delegate. Full code is in §2.2. **[V]**

### 5.3 Epic LiveLinkOpenTrackIO (5.6)

`FUdpSocketReceiver`, latent shutdown, and an `OnEnginePreExit` fallback. See §1.2 and §4.3. **[V]**

### 5.4 VMCLiveLink (lifelike-and-believable, targets UE 5.6–5.8)

**[V: repo files]**
- uplugin modules: `VMCLiveLink` (Runtime) and `VMCLiveLinkEditor` (Editor). Plugins `LiveLink` and `OSC`.
- Build.cs:
  - Public: `Core, CoreUObject, Engine, LiveLinkInterface, LiveLink, OSC, Json, JsonUtilities, DeveloperSettings, LiveLinkAnimationCore`.
  - Private: `AssetRegistry, Networking, Sockets, Projects`.
  - `Slate, SlateCore, PropertyEditor` only `if (Target.bBuildEditor)`.

Factory header:

```cpp
UCLASS()
class VMCLIVELINK_API UVMCLiveLinkSourceFactory : public ULiveLinkSourceFactory
{
    GENERATED_BODY()
public:
    virtual FText GetSourceDisplayName() const override { return NSLOCTEXT("VMCLiveLink", "DisplayName", "VMC Live Link Source"); }
    virtual FText GetSourceTooltip() const override { return NSLOCTEXT("VMCLiveLink", "Tooltip", "Receive VMC (OSC) motion/curves"); }
#if WITH_EDITOR
    virtual EMenuType GetMenuType() const override { return EMenuType::SubPanel; }
    virtual TSharedPtr<SWidget> BuildCreationPanel(FOnLiveLinkSourceCreated OnLiveLinkSourceCreated) const override;
#endif
    virtual TSharedPtr<ILiveLinkSource> CreateSource(const FString& ConnectionString) const override;   // runtime-capable
};
```

Panel:
- `FPropertyEditorModule::CreateDetailView` of a transient `UVMCLiveLinkSourceSettings` held in `TStrongObjectPtr`.
- An `SButton` whose lambda calls `OnCreated.Execute(MakeShared<FVMCLiveLinkSource>(Settings), Settings.ToString())`.

Receiver:
- `FUdpSocketBuilder(Desc).AsNonBlocking().BoundToAddress(Address).BoundToPort(uint16(Port)).WithReceiveBufferSize(4*1024*1024).Build()`.
- Its own `FRunnable` with a `Wait(100 ms)` loop and `while (!bStopping && Socket->RecvFrom(Buffer, 65536, BytesRead, *Sender))`.
- The destructor does `Thread->Kill(true)`, `Close`, `DestroySocket`.

Pushing happens from the **game thread** (`FTSTicker` / `OnLiveLinkTicked`). That is why its `RequestSourceShutdown()` can just stop and `return true`. The static push is `Client->PushSubjectStaticData_AnyThread({ SourceGuid, Name }, ULiveLinkAnimationRole::StaticClass(), MoveTemp(Static));`.

### 5.5 Sony mocopi receiver (v1.0.5.3, EngineVersion 5.6.0)

**[V: copy in `mouriman2/putikon24_test3`]**
- A single Runtime module. The uplugin depends on `LiveLink`.
- Build.cs: Public `Core, LiveLinkInterface, LiveLink, LiveLinkAnimationCore`; Private `CoreUObject, Engine, Slate, SlateCore, Sockets, Networking, Projects`.
- Slate panel: `SEditableTextBox` for the port and the subject name, plus an `SButton`. Connection string is `"port\nsubject"`.
- Socket: `FUdpSocketBuilder(TEXT("Mocopi UDP Socket")).AsBlocking().AsReusable().BoundToAddress(FIPv4Address::Any).BoundToPort(mInputPort).WithReceiveBufferSize(MAX_BUFFER_SIZE)`.
- Shutdown: `bool RequestSourceShutdown(){ if(!mIsStopping) Stop(); if(!mIsThreadFinished) return false; delete mUdpThread; mSocket->Close(); mSocketSubSystem->DestroySocket(mSocket); ... return true; }`. This is pattern (A).
- Ships `UMocopiRemapAsset : ULiveLinkRemapAsset`, which overrides `BuildPoseFromAnimationData`. This is the custom retarget-asset approach.

### 5.6 Rokoko (v1.13.6)

**[V: repo]**
- The factory lives in an **UncookedOnly** module (`SmartsuitEditor`). `GetMenuType` returns SubPanel or Disabled.
- The face subject uses the **Animation role with zero bones and 52 ARKit `PropertyNames`**. Curve-only subjects are fine.
- Frames: `FLiveLinkFrameDataStruct(FLiveLinkAnimationFrameData::StaticStruct())` with `WorldTime = FLiveLinkWorldTime()` (arrival-time stamping).

---

## 6. Anim Blueprint side

### 6.1 Live Link Pose node (`FAnimNode_LiveLinkPose`)

Header: `Engine/Source/Runtime/LiveLinkAnimationCore/Public/AnimNode_LiveLinkPose.h`. The editor node is in plugin module `LiveLinkGraphNode` (UncookedOnly). **[V: 5.7]**

- Properties:
  - `FPoseLink InputPose`
  - `FLiveLinkSubjectName LiveLinkSubjectName` (pin; dropdown of subjects)
  - `bool bDoLiveLinkEvaluation` (pin)
  - `TSubclassOf<ULiveLinkRetargetAsset> RetargetAsset` (default `ULiveLinkRemapAsset`)
- `Evaluate_AnyThread` steps:
  1. Evaluates `InputPose` first.
  2. If the subject supports the **Animation** role, calls `EvaluateFrame_AnyThread(Subject, ULiveLinkAnimationRole)` → `RetargetAsset->BuildPoseFromAnimationData(...)` and `RetargetAsset->BuildPoseAndCurveFromBaseData(...)`.
  3. Otherwise (Basic role), curves only.
- Typical graph: `Live Link Pose (Subject = "kifive_actor0") → Output Pose`.
- If InputPose is unconnected, the base is the ref pose. **[U]** (FPoseLink with no linked node resets to ref pose.)
- No-Blueprint alternative: set the SkeletalMeshComponent's AnimClass to **`ULiveLinkInstance`** (`LiveLinkAnimationCore/Public/LiveLinkInstance.h`). Then call `SetSubject(FLiveLinkSubjectName)`, `SetRetargetAsset(TSubclassOf<ULiveLinkRetargetAsset>)` and `EnableLiveLinkEvaluation(bool)`. **[V]**

### 6.2 `ULiveLinkRemapAsset` (rename bones/curves) and what it actually writes

Header: `LiveLinkAnimationCore/Public/LiveLinkRemapAsset.h`. **[V: 5.5, 5.6, 5.7, 5.8 identical]**

```cpp
UCLASS(Blueprintable, MinimalAPI)
class ULiveLinkRemapAsset : public ULiveLinkRetargetAsset
{
    UFUNCTION(BlueprintNativeEvent, Category = "Live Link Remap") FName GetRemappedBoneName(FName BoneName) const;
    UFUNCTION(BlueprintNativeEvent, Category = "Live Link Remap") FName GetRemappedCurveName(FName CurveName) const;   // singular (no "GetRemappedCurveNames")
    UFUNCTION(BlueprintNativeEvent, Category = "Live Link Remap") void  RemapCurveElements(UPARAM(ref) TMap<FName, float>& CurveItems) const;  // runs after GetRemappedCurveName
};
```

- Usage: create a Blueprint class with parent **LiveLinkRemapAsset**, override "Get Remapped Bone Name" (e.g. a `Map<Name,Name>` lookup), and set it as the node's **Retarget Asset**. Results are cached in `BoneNameMap`/`CurveNameMap`, and the cache resets when the BP is recompiled. **[V]**
- **Exact pose write** (5.6 `LiveLinkRemapAsset.cpp` L67–105) **[V]**:

  ```cpp
  for each streamed bone i:
      BoneName = GetRemappedBoneName(SourceBoneNames[i]);
      MeshIndex = OutPose.GetBoneContainer().GetPoseBoneIndexForBoneName(BoneName);
      if found: OutPose[CompactIndex] = InFrameData->Transforms[i];      // FULL local transform (rot + trans + scale) REPLACES the mesh bone
  ```

  Consequences:
  1. Only **names** matter. `BoneParents` is **not used** by the remap asset. The local transforms are applied in the **mesh's own** hierarchy, so the stream must be parent-relative **to the same parent the mesh has**.
  2. Mesh bones that are not streamed keep the InputPose / ref-pose local transform.
  3. Streamed **translations replace the mesh's bone offsets**. If you stream your own measured bone lengths onto Manny, Manny takes those proportions. Either stream the target's ref-pose translations for non-root bones, or subclass and write rotation only (below).
  4. Rotations must be expressed in the **mesh's bone-local axes**. UE5 Mannequin bones have non-identity reference orientations. See §9.
- Curves: in `BuildPoseAndCurveFromBaseData`, non-finite values are skipped and names are remapped. Then `BuildCurveData` → `UE::Anim::FCurveUtils::BuildUnsorted(OutCurve, ...)` and `OutCurve.Combine(...)`. **[V]**
- **Rotation-only custom retarget asset [REC]**. Uses virtuals from `LiveLinkAnimationCore/Public/LiveLinkRetargetAsset.h`; signatures **[V]**:

  ```cpp
  UCLASS()
  class UKifiveRotationOnlyRemapAsset : public ULiveLinkRemapAsset
  {
      GENERATED_BODY()
  public:
      virtual void BuildPoseFromAnimationData(float DeltaTime, const FLiveLinkSkeletonStaticData* InSkeletonData,
          const FLiveLinkAnimationFrameData* InFrameData, FCompactPose& OutPose) override
      {
          const FBoneContainer& BC = OutPose.GetBoneContainer();
          for (int32 i = 0; i < InSkeletonData->BoneNames.Num(); ++i)
          {
              const int32 MeshIndex = BC.GetPoseBoneIndexForBoneName(GetRemappedBoneName(InSkeletonData->BoneNames[i]));
              if (MeshIndex == INDEX_NONE) continue;
              const FCompactPoseBoneIndex CP = BC.MakeCompactPoseIndex(FMeshPoseBoneIndex(MeshIndex));
              if (CP == INDEX_NONE) continue;
              FTransform& T = OutPose[CP];
              T.SetRotation(InFrameData->Transforms[i].GetRotation());
              if (i == 0 || InSkeletonData->BoneNames[i] == TEXT("pelvis")) { T.SetTranslation(InFrameData->Transforms[i].GetTranslation()); }
          }
      }
  };
  ```

  - This needs `LiveLinkAnimationCore` in Build.cs.
  - `GetRemappedBoneName` is a BlueprintNativeEvent. Calling it from C++ dispatches to `_Implementation` or the BP override. **[U]** whether calling it from the anim worker thread is OK for BP overrides. The engine itself does it in the same function. **[V]**
  - Base `ULiveLinkRetargetAsset` other virtuals: `Initialize()`, and `BuildPoseAndCurveFromBaseData(float DeltaTime, const FLiveLinkBaseStaticData*, const FLiveLinkBaseFrameData*, FCompactPose&, FBlendedCurve&)`. **[V]**

### 6.3 Curves → "Get Curve Value" and morph targets

- Live Link curves end up in the anim pose's `FBlendedCurve`. `FAnimInstanceProxy` copies every curve of the evaluated pose into the instance curve maps.
- **`UAnimInstance::GetCurveValue(FName)`** reads the attribute-curve map. ⇒ any streamed `PropertyName` is readable in the AnimBP Event Graph via **Get Curve Value**, without registering it on the Skeleton. **[V: 5.6 AnimInstanceProxy.cpp / AnimInstance.cpp]**
- Curves drive **morph targets / materials** only if the curve's metadata has the MorphTarget/Material flag (Skeleton or mesh curve metadata). **[V: 5.6 AnimInstance curve split by flags]**
  - On meshes imported with morph targets, curves with the same name as a morph target are usually flagged automatically. **[U]**
  - To be safe, check the curve in the Skeleton "Anim Curves" tab, or use a Pose Asset / "Modify Curve" for mapping.
- Curve names for faces: use exact ARKit names (`eyeBlinkLeft`, `jawOpen`, …) so the stream can feed MetaHuman/ARKit pipelines. Rokoko and Live Link Face do this. **[REC]**

### 6.4 Live Link presets

- In the Live Link panel, "Presets → Save As Preset" creates a `ULiveLinkPreset` asset. It stores source presets (settings + `ConnectionString` + `Factory`) and subject presets.
- Load it via panel "Load", Project Settings → Plugins → Live Link → **Default Live Link Preset**, the command line `-ExecCmds="LiveLink.Preset.Apply Preset=/Game/..."`, or BP/C++ `Preset->ApplyToClientLatent()`. **[V: 5.6 LiveLinkPreset.h, LiveLink module]**
- This only works if `CreateSource(ConnectionString)` can fully rebuild the source (§2.2).

### 6.5 Evaluation / interpolation / buffering cheat sheet

| Setting | Where | Default | Effect |
|---|---|---|---|
| Evaluation Mode | Source settings `Mode` | EngineTime | EngineTime = interpolate at now − offsets; Latest = newest frame; Timecode = by SceneTime |
| Engine Time Offset | `BufferSettings.EngineTimeOffset` | 0 s | extra user delay |
| Smooth offset | computed; cvar `LiveLink.TimedDataInput.NumFramesForSmoothOffset` | 1.5 frames | built-in delay so interpolation has data |
| Buffer Size (Frames) | `BufferSettings.MaxNumberOfFrameToBuffered` | 10 | ring buffer per subject |
| Latest Offset | `BufferSettings.LatestOffset` | 0 | Latest mode: use N-th newest |
| Interpolation | Subject settings `InterpolationProcessor` | Animation Interpolation (`bInterpolatePropertyValues=true`) | slerp/lerp transforms and curves |
| Invalid-after | `ULiveLinkSettings::TimeWithoutFrameToBeConsiderAsInvalid` | 0.5 s | subject shown unresponsive |

All **[V: 5.6 sources cited above]**.

---

## 7. Driving Manny / MetaHuman: Retarget Pose From Mesh + IK Retargeter

### 7.1 `FAnimNode_RetargetPoseFromMesh`

Header: `Engine/Plugins/Animation/IKRig/Source/IKRig/Public/AnimNodes/AnimNode_RetargetPoseFromMesh.h`. **[V]**

- **5.6 (+5.8):**
  - `ERetargetSourceMode RetargetFrom { ParentSkeletalMeshComponent, CustomSkeletalMeshComponent, SourcePosePin }`, default **ParentSkeletalMeshComponent**
  - `FPoseLink Source` (used with SourcePosePin)
  - `TWeakObjectPtr<USkeletalMeshComponent> SourceMeshComponent` (pin)
  - `TObjectPtr<UIKRetargeter> IKRetargeterAsset`
  - `FRetargetProfile CustomRetargetProfile`
  - `int32 LODThreshold`, `int32 LODThresholdForIK`
  - `bool bSuppressWarnings`
  - `bUseAttachedParent_DEPRECATED`
- **5.5:** no `RetargetFrom` enum. Instead `bool bUseAttachedParent = true`, the `SourceMeshComponent` pin, `IKRetargeterAsset`, `CustomRetargetProfile`, `bSuppressWarnings`, **`bool bCopyCurves = true`** (removed in 5.6), and `LODThreshold`/`LODThresholdForIK` (= -1).
- `SourcePosePin` mode assumes the source pose comes from the **same skeleton** as the target. ⇒ for cross-skeleton retargeting use the **two-component** setup. **[V: node code]**

### 7.2 Two-component workflow [REC, each step based on V facts]

1. **Source mesh.** A skeletal mesh whose bone names equal the streamed names.
   - If you stream UE5 Mannequin names (table in §7.4), the source mesh can be **SKM_Manny/SKM_Quinn** itself.
   - Its AnimBP is just `Live Link Pose → Output`.
   - Set `VisibilityBasedAnimTickOption = AlwaysTickPoseAndRefreshBones` (it is hidden: `SetVisibility(false)` or `bHiddenInGame`). Otherwise a hidden mesh stops updating bones. **[U]** exact enum default for hidden components; setting it explicitly is safe.
2. **Target mesh** (MetaHuman body, a custom character, …) on the same actor. Its AnimBP uses **Retarget Pose From Mesh**:
   - 5.6+: `RetargetFrom = ParentSkeletalMeshComponent` (target attached to the source component) or `CustomSkeletalMeshComponent` with the `SourceMeshComponent` pin.
   - 5.5: `bUseAttachedParent = true`, or the pin.
   - Set `IKRetargeterAsset = RTG_...`.
3. **Tick order.** Call `TargetMesh->AddTickPrerequisiteComponent(SourceMesh)` so the source pose is current. **[U]** whether the node or attachment already enforces this. Adding it is harmless.
4. If you stream directly onto Manny with Manny names and the remap rules in §6.2, **no retargeter is needed for Manny**. Retargeting is only for other skeletons.

### 7.3 IK Rig auto-characterization (5.5+) and creating the retarget assets

Code: `Engine/Plugins/Animation/IKRig/Source/IKRigEditor/Private/RigEditor/IKRigAutoCharacterizer.cpp` (`FAutoCharacterizer`, `FKnownTemplateHierarchies`). **[V: 5.5 & 5.6]**

**Built-in templates (5.5 and 5.6):** "UE4 Mannequin", **"UE5 Mannequin"**, "Daz_3d", "Mixamo", "Reallusion Character Creator 4", "Xsens", "mGear", "HumanIK / Motionbuilder", "Vicon", "OptiTrack / Motive", "Sony Mocopi", "Advanced Skeleton", "Move One", "Qualisys", "Fortnite Humanoid", Fortnite Quadruped/Raptor/Amphibian/Buttercake, "Fortnite Biped", "Rokoko". 5.8/main adds "Meshcapade" and "Blender Rigify".

**Matching** **[V: L200–345, L1523–1583]**:
1. Bone names are "cleaned" by stripping the **largest common prefix** of all names (e.g. `mixamorig:`).
2. For each template: `NumMatchingBones` = template bones that exist in the mesh **with the same parent name**. Score = `(BoneMatch% + ParentMatch%) / 2`.
3. The template with the **highest NumMatchingBones** wins. It is used only if its score exceeds `MinScoreThreshold = 0.1f`. Chains are trimmed to bones that exist.

FName comparison is case-insensitive.

**Ways to apply it:**
- **IK Rig editor toolbar:** "Auto Create Retarget Chains" (`FIKRigEditorController::AutoGenerateRetargetChains`) and "Auto Create IK" (`AutoGenerateFBIK`). It is **not** run automatically when an IK Rig asset is created (no call from the factory). **[V: 5.6 grep]**
- **Scripting** (Python/BP, `UIKRigController`, 5.5 & 5.6):
  - `UIKRigController::GetController(const UIKRigDefinition*)`
  - `bool SetSkeletalMesh(USkeletalMesh*)`
  - **`bool ApplyAutoGeneratedRetargetDefinition()`** — true if a template matched.
  - **`bool ApplyAutoFBIK()`**
  - `FName GetRetargetRoot()`.
- **Retargeter** (`UIKRetargeterController`):
  - 5.6: `SetIKRig(ERetargetSourceOrTarget, UIKRigDefinition*)`, `SetPreviewMesh(...)`, **`AddDefaultOps()`** ("Pelvis Motion, FK Chains, IK Chains, IK Solve and Root Motion"), `AutoMapChains(EAutoMapChainType, bool bForceRemap, FName OpName=NAME_None)`, `CreateRetargetPose(...)`, `AutoAlignAllBones(SourceOrTarget, ERetargetAutoAlignMethod = ChainToChain)`.
  - 5.5 differences: `AddRetargetOp(TSubclassOf<URetargetOpBase>)` (5.6 takes a struct path `FString`), **no `AddDefaultOps`**, `AutoMapChains(Type, bForceRemap)`, `AutoAlignAllBones(SourceOrTarget)`.
  - The retargeter was reworked into an op stack in 5.6.
- **"Retarget Animations" window** (Content Browser → right-click an anim/mesh; `SRetargetAnimAssetsWindow`, 5.5 & 5.6):
  - `bAutoGenerateRetargeter = true` (default) auto-characterizes source and target, creating `IK_AutoGenerated...` rigs and an `RTG_AutoGenerated` retargeter.
  - The **"Export Retarget Assets"** button saves them. You can then use those assets in the runtime node.
  - It errors if no template is compatible.
- ⇒ **Yes: a skeleton whose bone names and parents match the UE5 Mannequin is auto-characterized with the "UE5 Mannequin" template.** This works even if it has extra bones, or is missing finger metacarpals: chains shrink, and only ≥10% match is needed. **[V]**
- Retarget-pose alignment (A-pose vs T-pose) still needs "Auto Align" or a manual retarget pose. **[U]** quality for MetaHuman. Epic ships MetaHuman retargeting assets with MetaHuman content. **[U]**

### 7.4 UE5 Mannequin template: recommended stream layout for kifive [V names/parents from the template]

The 64 bones in order, with parent indices exactly as in the template. `ik_*` bones are pinned separately (`ik_foot_root`, `ik_foot_l/r`, `ik_hand_root`, `ik_hand_gun`, `ik_hand_l/r`) and need not be streamed.

| idx | bone | parent | idx | bone | parent | idx | bone | parent | idx | bone | parent |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | root | -1 | 16 | index_02_l | 15 | 32 | ring_03_l | 31 | 48 | middle_03_r | 47 |
| 1 | pelvis | 0 | 17 | index_03_l | 16 | 33 | clavicle_r | 6 | 49 | index_metacarpal_r | 36 |
| 2 | spine_01 | 1 | 18 | middle_metacarpal_l | 13 | 34 | upperarm_r | 33 | 50 | index_01_r | 49 |
| 3 | spine_02 | 2 | 19 | middle_01_l | 18 | 35 | lowerarm_r | 34 | 51 | index_02_r | 50 |
| 4 | spine_03 | 3 | 20 | middle_02_l | 19 | 36 | hand_r | 35 | 52 | index_03_r | 51 |
| 5 | spine_04 | 4 | 21 | middle_03_l | 20 | 37 | pinky_metacarpal_r | 36 | 53 | thumb_01_r | 36 |
| 6 | spine_05 | 5 | 22 | thumb_01_l | 13 | 38 | pinky_01_r | 37 | 54 | thumb_02_r | 53 |
| 7 | neck_01 | 6 | 23 | thumb_02_l | 22 | 39 | pinky_02_r | 38 | 55 | thumb_03_r | 54 |
| 8 | neck_02 | 7 | 24 | thumb_03_l | 23 | 40 | pinky_03_r | 39 | 56 | thigh_r | 1 |
| 9 | head | 8 | 25 | pinky_metacarpal_l | 13 | 41 | ring_metacarpal_r | 36 | 57 | calf_r | 56 |
| 10 | clavicle_l | 6 | 26 | pinky_01_l | 25 | 42 | ring_01_r | 41 | 58 | foot_r | 57 |
| 11 | upperarm_l | 10 | 27 | pinky_02_l | 26 | 43 | ring_02_r | 42 | 59 | ball_r | 58 |
| 12 | lowerarm_l | 11 | 28 | pinky_03_l | 27 | 44 | ring_03_r | 43 | 60 | thigh_l | 1 |
| 13 | hand_l | 12 | 29 | ring_metacarpal_l | 13 | 45 | middle_metacarpal_r | 36 | 61 | calf_l | 60 |
| 14 | index_metacarpal_l | 13 | 30 | ring_01_l | 29 | 46 | middle_01_r | 45 | 62 | foot_l | 61 |
| 15 | index_01_l | 14 | 31 | ring_02_l | 30 | 47 | middle_02_r | 46 | 63 | ball_l | 62 |

Retarget definition in 5.6 **[V]**:
- RootBone (retarget pelvis) = `pelvis`.
- Chains: Root `root`; Spine `spine_01..spine_02`; Neck `neck_01..neck_02`; Head `head`; LeftLeg `thigh_l..ball_l` (IK goal LeftFootIKGoal); clavicles; arms `upperarm_*..hand_*` (HandIKGoal); four metacarpal chains per side; Thumb/Index/Middle/Ring/Pinky `*_01..*_03`.
- `spine_05` is excluded from IK. Feet are excluded from auto-pose. Preferred axis +Z for `calf_*` and `lowerarm_*`.
- 5.8/main: PelvisBone=`pelvis`, RootBone=`root`, and legs end at `foot_*`.

Note: in the real SKM_Manny skeleton the left-hand finger order in the hierarchy may differ from this template's array order. **Bones are matched by name + parent name, not index.** The kifive stream can use any order, as long as parents come before children. **[V: Compare() is name-based]**

---

## 8. Complete minimal kifive plugin skeleton (5.5–5.7 compatible) [REC; APIs V]

```
Plugins/KifiveLiveLink/
  KifiveLiveLink.uplugin                      (§4.1)
  Source/KifiveLiveLink/KifiveLiveLink.Build.cs           (§4.2)
  Source/KifiveLiveLink/Public/KifiveLiveLinkTypes.h
  Source/KifiveLiveLink/Public/KifiveLiveLinkSourceFactory.h
  Source/KifiveLiveLink/Private/KifiveLiveLinkSourceFactory.cpp
  Source/KifiveLiveLink/Private/KifiveLiveLinkSource.h
  Source/KifiveLiveLink/Private/KifiveLiveLinkSource.cpp
  Source/KifiveLiveLink/Private/KifiveLiveLinkModule.cpp   // IMPLEMENT_MODULE(FDefaultModuleImpl, KifiveLiveLink)
  Source/KifiveLiveLinkEditor/KifiveLiveLinkEditor.Build.cs
  Source/KifiveLiveLinkEditor/Private/KifiveLiveLinkEditorModule.cpp
  Source/KifiveLiveLinkEditor/Private/SKifiveLiveLinkSourcePanel.h
```

```cpp
// ---------- Public/KifiveLiveLinkTypes.h ----------
#pragma once
#include "CoreMinimal.h"
#include "KifiveLiveLinkTypes.generated.h"

USTRUCT()
struct KIFIVELIVELINK_API FKifiveConnectionSettings
{
    GENERATED_BODY()
    UPROPERTY(EditAnywhere, Category = "Connection") FString BindAddress = TEXT("0.0.0.0");
    UPROPERTY(EditAnywhere, Category = "Connection", meta = (ClampMin = 1, ClampMax = 65535)) int32 Port = 40200; // kifive default [REC]
};
```

```cpp
// ---------- Public/KifiveLiveLinkSourceFactory.h ----------
#pragma once
#include "LiveLinkSourceFactory.h"
#include "KifiveLiveLinkTypes.h"
#include "KifiveLiveLinkSourceFactory.generated.h"

UCLASS()
class KIFIVELIVELINK_API UKifiveLiveLinkSourceFactory : public ULiveLinkSourceFactory
{
public:
    DECLARE_DELEGATE_RetVal_TwoParams(TSharedPtr<SWidget>, FBuildCreationPanelDelegate, const UKifiveLiveLinkSourceFactory*, FOnLiveLinkSourceCreated);
    static FBuildCreationPanelDelegate OnBuildCreationPanel;   // bound by the Editor module

    GENERATED_BODY()
public:
    virtual FText GetSourceDisplayName() const override;
    virtual FText GetSourceTooltip() const override;
    virtual EMenuType GetMenuType() const override { return OnBuildCreationPanel.IsBound() ? EMenuType::SubPanel : EMenuType::Disabled; }
    virtual TSharedPtr<SWidget> BuildCreationPanel(FOnLiveLinkSourceCreated OnLiveLinkSourceCreated) const override;
    virtual TSharedPtr<ILiveLinkSource> CreateSource(const FString& ConnectionString) const override;

    static FString MakeConnectionString(const FKifiveConnectionSettings& Settings);
};
```

```cpp
// ---------- Private/KifiveLiveLinkSourceFactory.cpp ----------
#include "KifiveLiveLinkSourceFactory.h"
#include "KifiveLiveLinkSource.h"
#define LOCTEXT_NAMESPACE "KifiveLiveLink"

UKifiveLiveLinkSourceFactory::FBuildCreationPanelDelegate UKifiveLiveLinkSourceFactory::OnBuildCreationPanel;

FText UKifiveLiveLinkSourceFactory::GetSourceDisplayName() const { return LOCTEXT("DisplayName", "kifive Mocap (UDP)"); }
FText UKifiveLiveLinkSourceFactory::GetSourceTooltip() const   { return LOCTEXT("Tooltip", "Receives solved skeletons and curves from the kifive PC hub over UDP."); }

TSharedPtr<SWidget> UKifiveLiveLinkSourceFactory::BuildCreationPanel(FOnLiveLinkSourceCreated OnLiveLinkSourceCreated) const
{
    return OnBuildCreationPanel.IsBound() ? OnBuildCreationPanel.Execute(this, OnLiveLinkSourceCreated) : TSharedPtr<SWidget>();
}

TSharedPtr<ILiveLinkSource> UKifiveLiveLinkSourceFactory::CreateSource(const FString& ConnectionString) const
{
    FKifiveConnectionSettings Settings;
    if (!ConnectionString.IsEmpty())
    {
        FKifiveConnectionSettings::StaticStruct()->ImportText(*ConnectionString, &Settings, nullptr, PPF_None, GLog, TEXT("UKifiveLiveLinkSourceFactory"));
    }
    return MakeShared<FKifiveLiveLinkSource>(Settings);
}

FString UKifiveLiveLinkSourceFactory::MakeConnectionString(const FKifiveConnectionSettings& Settings)
{
    FString Out;   // e.g. (BindAddress="0.0.0.0",Port=40200)
    FKifiveConnectionSettings::StaticStruct()->ExportText(Out, &Settings, nullptr, nullptr, PPF_None, nullptr);
    return Out;
}
#undef LOCTEXT_NAMESPACE
```

```cpp
// ---------- Private/KifiveLiveLinkSource.h ----------
#pragma once
#include "CoreMinimal.h"
#include "ILiveLinkSource.h"
#include "HAL/Runnable.h"
#include "Misc/EngineVersionComparison.h"
#include "KifiveLiveLinkTypes.h"
#include <atomic>

class FRunnableThread;
class FSocket;
class ILiveLinkClient;

class FKifiveLiveLinkSource final : public ILiveLinkSource, public FRunnable
{
public:
    explicit FKifiveLiveLinkSource(const FKifiveConnectionSettings& InSettings) : ConnectionSettings(InSettings) {}
    virtual ~FKifiveLiveLinkSource() override;

    // ILiveLinkSource
    virtual void ReceiveClient(ILiveLinkClient* InClient, FGuid InSourceGuid) override;
    virtual bool IsSourceStillValid() const override { return Socket != nullptr && !bThreadFinished; }
    virtual bool RequestSourceShutdown() override;
    virtual FText GetSourceType() const override { return NSLOCTEXT("KifiveLiveLink", "Type", "kifive"); }
    virtual FText GetSourceMachineName() const override { return FText::FromString(FString::Printf(TEXT("%s:%d"), *ConnectionSettings.BindAddress, ConnectionSettings.Port)); }
    virtual FText GetSourceStatus() const override;
#if !UE_VERSION_OLDER_THAN(5, 6, 0)
    virtual FText GetSourceToolTip() const override { return GetSourceMachineName(); }   // 5.6+ only
#endif

    // FRunnable
    virtual uint32 Run() override;
    virtual void Stop() override { bStopping = true; }

private:
    void HandleDatagram(const uint8* Data, int32 Size);     // receiver thread only
    void CloseSocket();

    FKifiveConnectionSettings ConnectionSettings;
    ILiveLinkClient* Client = nullptr;
    FGuid SourceGuid;
    FSocket* Socket = nullptr;
    FRunnableThread* Thread = nullptr;
    std::atomic<bool> bStopping{false};
    std::atomic<bool> bThreadFinished{true};
    std::atomic<double> LastPacketTime{0.0};

    struct FSubjectState { uint32 SkeletonHash = 0; int32 NumBones = -1; int32 NumCurves = -1; };
    TMap<FName, FSubjectState> Subjects;     // receiver thread only
    TArray<uint8> RecvBuffer;
};
```

```cpp
// ---------- Private/KifiveLiveLinkSource.cpp ----------
#include "KifiveLiveLinkSource.h"
#include "ILiveLinkClient.h"
#include "LiveLinkTypes.h"
#include "Roles/LiveLinkAnimationRole.h"
#include "Roles/LiveLinkAnimationTypes.h"
#include "Common/UdpSocketBuilder.h"
#include "Interfaces/IPv4/IPv4Address.h"
#include "Sockets.h"
#include "SocketSubsystem.h"
#include "HAL/RunnableThread.h"
#include "HAL/PlatformTime.h"

void FKifiveLiveLinkSource::ReceiveClient(ILiveLinkClient* InClient, FGuid InSourceGuid)
{
    Client = InClient;
    SourceGuid = InSourceGuid;

    FIPv4Address Addr = FIPv4Address::Any;
    FIPv4Address::Parse(ConnectionSettings.BindAddress, Addr);
    Socket = FUdpSocketBuilder(TEXT("KifiveLiveLinkSocket"))
        .AsNonBlocking()                                   // no AsReusable(): duplicate port must fail visibly [REC]
        .BoundToAddress(Addr)
        .BoundToPort(static_cast<uint16>(ConnectionSettings.Port))
        .WithReceiveBufferSize(4 * 1024 * 1024)
        .Build();
    if (!Socket) { return; }                               // GetSourceStatus() reports it

    RecvBuffer.SetNumUninitialized(65536);
    bStopping = false;
    bThreadFinished = false;
    Thread = FRunnableThread::Create(this, TEXT("KifiveLiveLinkReceiver"), 128 * 1024, TPri_AboveNormal);
    if (!Thread) { bThreadFinished = true; CloseSocket(); }
}

uint32 FKifiveLiveLinkSource::Run()
{
    TSharedRef<FInternetAddr> Sender = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM)->CreateInternetAddr();
    while (!bStopping)
    {
        if (Socket->Wait(ESocketWaitConditions::WaitForRead, FTimespan::FromMilliseconds(20)))
        {
            int32 BytesRead = 0;
            while (!bStopping && Socket->RecvFrom(RecvBuffer.GetData(), RecvBuffer.Num(), BytesRead, *Sender) && BytesRead > 0)
            {
                LastPacketTime = FPlatformTime::Seconds();
                HandleDatagram(RecvBuffer.GetData(), BytesRead);   // may call Client->Push*_AnyThread
            }
        }
    }
    bThreadFinished = true;   // must be the last thing touching members
    return 0;
}

// Pattern (A): never block here (Live Link may hold PendingFramesCriticalSection, see 1.2).
bool FKifiveLiveLinkSource::RequestSourceShutdown()
{
    bStopping = true;
    if (!bThreadFinished) { return false; }        // called again next tick / in the exit loop
    if (Thread) { Thread->WaitForCompletion(); delete Thread; Thread = nullptr; }   // returns immediately now
    CloseSocket();
    Client = nullptr;
    return true;
}

FKifiveLiveLinkSource::~FKifiveLiveLinkSource()
{
    bStopping = true;
    if (Thread) { Thread->WaitForCompletion(); delete Thread; Thread = nullptr; }  // normally already gone
    CloseSocket();
}

void FKifiveLiveLinkSource::CloseSocket()
{
    if (Socket)
    {
        Socket->Close();
        ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM)->DestroySocket(Socket);
        Socket = nullptr;
    }
}

FText FKifiveLiveLinkSource::GetSourceStatus() const
{
    if (!Socket) { return NSLOCTEXT("KifiveLiveLink", "SocketError", "Socket error (port in use?)"); }
    return (FPlatformTime::Seconds() - LastPacketTime) < 1.0
        ? NSLOCTEXT("KifiveLiveLink", "Receiving", "Receiving")
        : NSLOCTEXT("KifiveLiveLink", "Waiting", "Waiting for data");
}

// HandleDatagram: parse the kifive packet (section 10), then
//  - SKELETON packet with a new hash -> build FLiveLinkSkeletonStaticData and PushSubjectStaticData_AnyThread (section 3.5);
//    remember {hash, NumBones, NumCurves} in Subjects[Subject]
//  - FRAME packet: drop if hash != Subjects[Subject].SkeletonHash or counts differ; otherwise
//    build FLiveLinkAnimationFrameData and PushSubjectFrameData_AnyThread (section 3.5)
//  - optional "subject gone" packet -> Client->RemoveSubject_AnyThread({SourceGuid, Subject}); Subjects.Remove(Subject)
```

```cpp
// ---------- KifiveLiveLinkEditor/Private/SKifiveLiveLinkSourcePanel.h ----------
#pragma once
#include "Widgets/SCompoundWidget.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Input/SNumericEntryBox.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Text/STextBlock.h"
#include "KifiveLiveLinkSourceFactory.h"

class SKifiveLiveLinkSourcePanel : public SCompoundWidget
{
public:
    SLATE_BEGIN_ARGS(SKifiveLiveLinkSourcePanel) {}
        SLATE_ARGUMENT(const UKifiveLiveLinkSourceFactory*, Factory)
        SLATE_ARGUMENT(ULiveLinkSourceFactory::FOnLiveLinkSourceCreated, OnSourceCreated)
    SLATE_END_ARGS()

    void Construct(const FArguments& InArgs)
    {
        Factory = InArgs._Factory;
        OnSourceCreated = InArgs._OnSourceCreated;
        ChildSlot
        [
            SNew(SBox).MinDesiredWidth(280.f)
            [
                SNew(SVerticalBox)
                + SVerticalBox::Slot().AutoHeight().Padding(4.f)
                [
                    SNew(SHorizontalBox)
                    + SHorizontalBox::Slot().FillWidth(0.4f).VAlign(VAlign_Center)[ SNew(STextBlock).Text(INVTEXT("Bind address")) ]
                    + SHorizontalBox::Slot().FillWidth(0.6f)
                    [
                        SNew(SEditableTextBox)
                        .Text_Lambda([this] { return FText::FromString(Settings.BindAddress); })
                        .OnTextCommitted_Lambda([this](const FText& InText, ETextCommit::Type) { Settings.BindAddress = InText.ToString(); })
                    ]
                ]
                + SVerticalBox::Slot().AutoHeight().Padding(4.f)
                [
                    SNew(SHorizontalBox)
                    + SHorizontalBox::Slot().FillWidth(0.4f).VAlign(VAlign_Center)[ SNew(STextBlock).Text(INVTEXT("UDP port")) ]
                    + SHorizontalBox::Slot().FillWidth(0.6f)
                    [
                        SNew(SNumericEntryBox<int32>)
                        .MinValue(1).MaxValue(65535).AllowSpin(false)
                        .Value_Lambda([this] { return TOptional<int32>(Settings.Port); })
                        .OnValueCommitted_Lambda([this](int32 InValue, ETextCommit::Type) { Settings.Port = InValue; })
                    ]
                ]
                + SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Right).Padding(4.f)
                [
                    SNew(SButton)
                    .Text(INVTEXT("Add"))
                    .OnClicked_Lambda([this]()
                    {
                        const FString ConnectionString = UKifiveLiveLinkSourceFactory::MakeConnectionString(Settings);
                        if (Factory) { OnSourceCreated.ExecuteIfBound(Factory->CreateSource(ConnectionString), ConnectionString); }
                        return FReply::Handled();
                    })
                ]
            ]
        ];
    }
private:
    const UKifiveLiveLinkSourceFactory* Factory = nullptr;
    ULiveLinkSourceFactory::FOnLiveLinkSourceCreated OnSourceCreated;
    FKifiveConnectionSettings Settings;
};
```

```cpp
// ---------- KifiveLiveLinkEditor/Private/KifiveLiveLinkEditorModule.cpp ----------
#include "Modules/ModuleManager.h"
#include "KifiveLiveLinkSourceFactory.h"
#include "SKifiveLiveLinkSourcePanel.h"

class FKifiveLiveLinkEditorModule : public IModuleInterface
{
public:
    virtual void StartupModule() override
    {
        UKifiveLiveLinkSourceFactory::OnBuildCreationPanel.BindLambda(
            [](const UKifiveLiveLinkSourceFactory* InFactory, ULiveLinkSourceFactory::FOnLiveLinkSourceCreated InOnCreated) -> TSharedPtr<SWidget>
            {
                return SNew(SKifiveLiveLinkSourcePanel).Factory(InFactory).OnSourceCreated(InOnCreated);
            });
    }
    virtual void ShutdownModule() override { UKifiveLiveLinkSourceFactory::OnBuildCreationPanel.Unbind(); }
};
IMPLEMENT_MODULE(FKifiveLiveLinkEditorModule, KifiveLiveLinkEditor)
```

Slate notes:
- `SLATE_ATTRIBUTE` and `SLATE_EVENT` generate the `_Lambda` setters used above.
- `SNumericEntryBox<T>::OnValueCommitted` takes `(T NewValue, ETextCommit::Type)`.
- `MinValue`/`MaxValue` are `TOptional<T>` attributes.
- `INVTEXT` is the non-localized FText macro.

**[U]** These are compiled-from-memory Slate details, though they match the usage seen in mocopi and VMCLiveLink. The overall pattern is **[V]**.

---

## 9. Coordinates, units, and the bone-axis problem

- UE: **left-handed, Z-up, X-forward, Y-right, centimetres**. **[V: well-known engine convention; FreeD comment "FreeD has the X and Y axes flipped from Unreal"]**
- Converting from a right-handed Z-up frame (x fwd, y left, z up, metres) by mirroring Y:
  - `p_ue = (x, -y, z) * 100`
  - `q_ue = FQuat(-qx, qy, -qz, qw)`
  - General form: `R_ue = S R S` with `S = diag(1,-1,1)`.
  - **[V: numerically checked here on 1000 random quaternions]**
- From OpenCV/ChArUco world axes (x right, y down, z forward): `ue.x = cv.z, ue.y = cv.x, ue.z = -cv.y` (matrix `M = [[0,0,1],[1,0,0],[0,-1,0]]`, det = −1), then ×100. Rotations: `R_ue = M R_cv Mᵀ`, which is a proper rotation; convert to a quaternion from that matrix. **[V: det computed]**
  - The hub should define its world frame (from the ChArUco board / floor plane) and emit **UE-convention** data, so no Live Link Axis Switch pre-processor is needed. **[REC]**
- **Local rotation per bone:** `local_i = inverse(world_parent(i)) * world_i`, as quaternions in UE axes. Translation is `inverse(world_parent).rotate(world_pos_i - world_pos_parent)`.
- **The bone-axis problem.** The Remap asset writes transforms in the mesh's local bone frames. UE5 Mannequin bones have non-identity reference orientations (e.g. limb bones point along ±X in their own frame). So the hub must output **rotations relative to the target's reference frames**. Two options **[REC]**:
  1. The hub knows the **component-space ref-pose rotation** `Ref_i` of each Manny bone. Export it once from UE (Python `unreal.SkeletalMesh`/`AnimationLibrary`, or a small editor utility) into a table. The hub then emits `World_i = Delta_i * Ref_i`, where `Delta_i` is the measured rotation of the segment from the hub's rest pose (which must equal Manny's ref pose, i.e. A-pose) to now. Then `local_i = inverse(World_parent) * World_i`.
  2. Stream onto a **kifive-owned source skeleton** whose ref pose has identity bone orientations, using Mannequin names and parents. Let the IK Retargeter (§7) map it onto Manny/MetaHuman. The axes problem moves into the retargeter's retarget-pose alignment.

---

## 10. Suggested kifive UDP wire format (hub → UE) [REC; not an engine fact]

All little-endian. One datagram per subject per frame.

**Common header:**
- `uint32 magic='K5LL'`
- `uint16 version=1`
- `uint16 type` (1 = SKELETON, 2 = FRAME, 3 = SUBJECT_GONE)
- `uint32 skeleton_hash` (FNV-1a over bone names + parents + curve names)
- `uint8 name_len` + UTF-8 subject name

**SKELETON** payload (send on change and about every 1 s, so a late-started UE picks it up):
- `uint16 num_bones`
- per bone: `uint8 len` + name, `int16 parent`, `float3 rest_translation_cm`
- `uint16 num_curves`
- per curve: `uint8 len` + name

**FRAME** payload:
- `uint32 frame_number`
- `double capture_time_s` (hub monotonic clock → `FLiveLinkWorldTime(capture_time_s)`)
- `uint16 num_bones`, `uint16 num_curves`
- `uint8 flags` (bit0: per-bone translations present; otherwise the plugin uses the SKELETON rest translations, and bone 0/pelvis translation is always present)
- per bone: `float4 quat xyzw` (UE axes, local), plus `float3 translation_cm` if flagged
- per curve: `float value`

Size budget: 64 bones × 16 B + root/pelvis 24 B + 52 curves × 4 B ≈ 1.3 KB. That fits under the **1472-byte** UDP payload of a 1500 MTU, so there is no IP fragmentation.

Plugin rules:
- Never re-push static data for an unchanged hash.
- Drop FRAMEs whose hash or counts don't match the last static data.
- Static must precede frames.

---

## 11. Pitfall checklist

1. `GetMenuType()` defaults to **Disabled**. Override it, or your entry is greyed. **[V]**
2. Implement `BuildCreationPanel`, **not** `CreateSourceCreationPanel`. The 5.x editor never calls the deprecated one. **[V]**
3. The panel must call `OnLiveLinkSourceCreated.ExecuteIfBound(Source, ConnectionString)`. The editor then does AddSource and stores ConnectionString/Factory. **[V]**
4. The factory must be in a Runtime module for presets in -game/packaged builds. **[V reasoning from CreateSource(preset) code]**
5. **Never join the receiver thread inside `RequestSourceShutdown()` or the destructor while it may be inside `Push*_AnyThread`** (deadlock). Return false until it has finished. **[V]**
6. The engine-exit loop doesn't call `Update()`. Latent shutdown that relies on `Update()` needs an `OnEnginePreExit` fallback, or it hits the 2 s timeout. **[V]**
7. Re-pushing static data **clears the frame buffer**. Push it only on layout change. **[V]**
8. Frames before static data are **silently dropped**. **[V]**
9. `PropertyValues.Num()` must equal `PropertyNames.Num()`, or the **whole frame** is rejected. **[V]**
10. Transforms are **local, in cm, in the mesh bone's axes**. Translations overwrite the mesh's bone offsets (Remap asset). **[V]**
11. `GetSourceToolTip` is 5.6+, `FUdpSocketReceiver::SetThreadStackSize` is 5.6+, `bTransmitEvaluatedData` is 5.7+, and `UE_VERSION_NEWER_THAN_OR_EQUAL` is 5.6+. Guard with `!UE_VERSION_OLDER_THAN(5,6,0)`. **[V]**
12. Default EngineTime evaluation adds about 1.5 source-frame intervals of delay (smooth offset), plus any EngineTimeOffset. **[V]**
13. Hidden source meshes need `AlwaysTickPoseAndRefreshBones` for Retarget Pose From Mesh. **[U]**
14. `IsSourceStillValid()==false` does not remove the source. It only affects UI and BP status. **[V]**
15. Live Link sources survive PIE sessions and level loads. A Blueprint "add source" node used in BeginPlay must reuse the existing source for its endpoint (`HasSourceBeenAdded` + the plugin's own weak list of its sources). **[V]**

## 12. Not verified / open items

- Official docs pages on dev.epicgames.com (blocked). Everything above comes from source mirrors instead.
- Exact 5.7 **plugin** sources (LiveLink plugin, IKRig, FreeD). These were checked in 5.6 and in a 5.8 mirror. The runtime modules **were** checked in 5.7.
- Whether Retarget Pose From Mesh or component attachment adds a tick prerequisite automatically.
- Automatic MorphTarget curve-flag setup for same-named curves on import (UE 5.3+ curve metadata).
- The `-Woverloaded-virtual` behaviour with the 5.8 `CreateSource` overload. (The Slate arguments used by the kifive panel — SNumericEntryBox AllowSpin/MinValue/MaxValue/Value/OnValueChanged/OnValueCommitted, SEditableTextBox Text/OnTextChanged/OnTextCommitted, STextBlock AutoWrapText, SButton, SBox MinDesiredWidth — were checked in the 5.5 and 5.7 headers.)
- Verified since: UHT exports the generated constructors/destructor of MinimalAPI classes with the module API macro, so `ULiveLinkRemapAsset` / `ULiveLinkSourceSettings` / `ULiveLinkSourceFactory` can be subclassed from other modules. **[V: 5.5/5.6 UhtHeaderCodeGeneratorHFile.cs]** `FInternetAddr::ToString(bool bAppendPort)` is in `Sockets/Public/IPAddress.h`. **[V: 5.5, 5.7]**
- Windows `SO_REUSEADDR` port-sharing behaviour with `AsReusable()`.
- Quality of auto-retarget poses for MetaHuman, and whether Epic ships a ready Manny→MetaHuman RTG in a given version.
