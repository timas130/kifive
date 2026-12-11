// KiFiveLiveLinkSource.cpp - see KiFiveLiveLinkSource.h.
//
// Engine APIs used here are the ones in docs/research/ue-livelink.md (ILiveLinkSource,
// ILiveLinkClient::Push*_AnyThread / RemoveSubject_AnyThread / HasSourceBeenAdded, FLiveLink*Data,
// FUdpSocketBuilder, FSocket::Wait/RecvFrom, FInternetAddr::ToString(bool), FRunnableThread::Create,
// TSharedFromThis::AsWeak / TWeakPtr::Pin), checked against the engine source of 5.5, 5.6 and 5.7.
#include "KiFiveLiveLinkSource.h"

#include "KiFiveLiveLinkModule.h"
#include "KiFiveLiveLinkSourceFactory.h"
#include "KiFiveLiveLinkSourceSettings.h"

#include "Common/UdpSocketBuilder.h"
#include "HAL/PlatformProcess.h"
#include "HAL/PlatformTime.h"
#include "HAL/RunnableThread.h"
#include "ILiveLinkClient.h"
#include "IPAddress.h"
#include "Interfaces/IPv4/IPv4Address.h"
#include "LiveLinkTypes.h"
#include "Misc/ScopeLock.h"
#include "Roles/LiveLinkAnimationRole.h"
#include "Roles/LiveLinkAnimationTypes.h"
#include "Roles/LiveLinkBasicRole.h"
#include "SocketSubsystem.h"
#include "Sockets.h"

#include "KiFiveConnection.h"

#include <vector>

#define LOCTEXT_NAMESPACE "KiFiveLiveLinkSource"

namespace KiFiveLiveLinkSourcePrivate
{
/** OS receive buffer: absorbs bursts while the game thread holds Live Link's lock. */
constexpr int32 SocketReceiveBufferBytes = 4 * 1024 * 1024;
/** Upper bound of the receiver's reaction time to a stop request. */
constexpr double SocketWaitMilliseconds = 100.0;
/** Datagrams handled per wake-up before housekeeping runs again (flood protection). */
constexpr int32 MaxDatagramsPerWake = 4096;
constexpr double HousekeepingIntervalSeconds = 0.25;
constexpr double RebindRetrySeconds = 2.0;
constexpr double MinSubjectTimeoutSeconds = 0.5;

FString ToFString(const std::string& Text) { return FString(UTF8_TO_TCHAR(Text.c_str())); }
FName ToFName(const std::string& Text) { return FName(UTF8_TO_TCHAR(Text.c_str())); }
std::string ToStdString(const FString& Text) { return std::string(TCHAR_TO_UTF8(*Text)); }

kifive::connection::ConnectionConfig MakeEndpoint(int32 Port, const FString& BindAddress)
{
	kifive::connection::ConnectionConfig Endpoint;
	Endpoint.port = static_cast<uint16>(FMath::Clamp(Port, 1, 65535));
	Endpoint.bind_address = ToStdString(BindAddress.TrimStartAndEnd());
	return Endpoint;
}

/** Every KiFive source added to a Live Link client; weak, Live Link owns them. Pruned on insertion. */
FCriticalSection AddedSourcesLock;
TArray<TWeakPtr<FKiFiveLiveLinkSource>> AddedSources;
}  // namespace KiFiveLiveLinkSourcePrivate

FKiFiveLiveLinkSource::FKiFiveLiveLinkSource(int32 InPort, const FString& InBindAddress)
	: Port(FMath::Clamp(InPort, 1, 65535))
	, BindAddress(InBindAddress.TrimStartAndEnd().IsEmpty() ? FString(TEXT("0.0.0.0")) : InBindAddress.TrimStartAndEnd())
{
	// One byte more than the largest UDP payload, so no datagram is ever truncated.
	RecvBuffer.SetNumUninitialized(static_cast<int32>(kifive::wire::kMaxDatagramBytes) + 1);
}

FKiFiveLiveLinkSource::~FKiFiveLiveLinkSource()
{
	// Live Link destroys a source only after RequestSourceShutdown() returned true, i.e. after the
	// receiver thread has finished, so this normally has nothing left to do. For a source that was
	// never added to a client there is no thread at all.
	bShutdownRequested = true;
	bStopThread = true;
	ReleaseReceiver();
}

// ------------------------------------------------------------------------------------------------
// ILiveLinkSource (game thread)
// ------------------------------------------------------------------------------------------------
void FKiFiveLiveLinkSource::ReceiveClient(ILiveLinkClient* InClient, FGuid InSourceGuid)
{
	Client = InClient;
	SourceGuid = InSourceGuid;
	{
		using namespace KiFiveLiveLinkSourcePrivate;
		FScopeLock Lock(&AddedSourcesLock);
		AddedSources.RemoveAll([](const TWeakPtr<FKiFiveLiveLinkSource>& Added) { return !Added.IsValid(); });
		AddedSources.Add(AsWeak());
	}
	StartReceiver();
}

TSharedPtr<FKiFiveLiveLinkSource> FKiFiveLiveLinkSource::FindActiveSource(const ILiveLinkClient& InClient, int32 InPort, const FString& InBindAddress)
{
	using namespace KiFiveLiveLinkSourcePrivate;
	TArray<TSharedPtr<FKiFiveLiveLinkSource>> Sources;
	{
		FScopeLock Lock(&AddedSourcesLock);
		for (const TWeakPtr<FKiFiveLiveLinkSource>& Added : AddedSources)
		{
			if (TSharedPtr<FKiFiveLiveLinkSource> Source = Added.Pin())
			{
				Sources.Add(MoveTemp(Source));
			}
		}
	}

	std::vector<kifive::connection::ExistingSource> Candidates;
	Candidates.reserve(static_cast<std::size_t>(Sources.Num()));
	for (const TSharedPtr<FKiFiveLiveLinkSource>& Source : Sources)
	{
		kifive::connection::ExistingSource Candidate;
		Candidate.endpoint = Source->bRestartPending ? MakeEndpoint(Source->PendingPort, Source->PendingBindAddress)
			: MakeEndpoint(Source->Port, Source->BindAddress);
		// HasSourceBeenAdded is false once the source was removed (pending kill) from that client.
		Candidate.active = !Source->bShutdownRequested.load() && InClient.HasSourceBeenAdded(Source);
		Candidates.push_back(Candidate);
	}
	const int Index = kifive::connection::FindReusableSource(Candidates, MakeEndpoint(InPort, InBindAddress));
	return Index >= 0 ? Sources[Index] : TSharedPtr<FKiFiveLiveLinkSource>();
}

void FKiFiveLiveLinkSource::InitializeSettings(ULiveLinkSourceSettings* Settings)
{
	if (Settings == nullptr)
	{
		return;
	}
	if (UKiFiveLiveLinkSourceSettings* KiFiveSettings = Cast<UKiFiveLiveLinkSourceSettings>(Settings))
	{
		// The ConnectionString (parsed by the factory) is authoritative for the endpoint; the other
		// options come from the settings object (defaults, or values restored from a preset).
		KiFiveSettings->Port = Port;
		KiFiveSettings->BindAddress = BindAddress;
		ApplyRuntimeSettings(*KiFiveSettings);
	}
	// Make sure presets can recreate this source even when it was not created through the panel.
	if (Settings->ConnectionString.IsEmpty())
	{
		Settings->ConnectionString = UKiFiveLiveLinkSourceFactory::MakeConnectionString(Port, BindAddress);
	}
	if (Settings->Factory.Get() == nullptr)
	{
		Settings->Factory = UKiFiveLiveLinkSourceFactory::StaticClass();
	}
}

void FKiFiveLiveLinkSource::Update()
{
	// Called by Live Link on the game thread every tick, outside its pending-frames lock, so it may
	// join a receiver thread that has already left its loop.
	if (bShutdownRequested.load())
	{
		return;
	}
	if (bRestartPending)
	{
		if (!IsReceiverRunning())
		{
			ReleaseReceiver();
			Port = PendingPort;
			BindAddress = PendingBindAddress;
			bRestartPending = false;
			bLoggedBindFailure = false;
			StartReceiver();
		}
		return;
	}
	if (Socket == nullptr && bSocketError.load() && FPlatformTime::Seconds() - LastBindAttemptTime >= KiFiveLiveLinkSourcePrivate::RebindRetrySeconds)
	{
		// The port may have been released by another application or a removed duplicate source.
		StartReceiver();
	}
}

bool FKiFiveLiveLinkSource::IsSourceStillValid() const
{
	return IsReceiverRunning() || bRestartPending;
}

bool FKiFiveLiveLinkSource::RequestSourceShutdown()
{
	// May be called while Live Link holds the lock taken by Push*_AnyThread: never wait here.
	bShutdownRequested = true;
	bStopThread = true;
	if (Thread != nullptr && !bThreadFinished.load())
	{
		return false;  // Live Link asks again next tick; the thread exits within one socket wait.
	}
	ReleaseReceiver();  // the thread has left Run(): joining returns immediately
	Client = nullptr;
	return true;
}

FText FKiFiveLiveLinkSource::GetSourceType() const
{
	return LOCTEXT("SourceType", "KiFive");
}

FText FKiFiveLiveLinkSource::GetSourceMachineName() const
{
	FScopeLock Lock(&DiagnosticsLock);
	return FText::FromString(LastSender.IsEmpty() ? EndpointString() : LastSender);
}

FText FKiFiveLiveLinkSource::GetSourceStatus() const
{
	if (bShutdownRequested.load())
	{
		return LOCTEXT("StatusShuttingDown", "Shutting down");
	}
	if (bRestartPending)
	{
		return LOCTEXT("StatusRestarting", "Restarting receiver...");
	}
	const double Now = FPlatformTime::Seconds();
	const double LastValid = LastValidPacketTime.load();
	const double LastAny = LastDatagramTime.load();
	kifive::live::StatusSnapshot Snapshot;
	Snapshot.socket_ok = !bSocketError.load();
	Snapshot.running = IsReceiverRunning();
	Snapshot.endpoint = std::string(TCHAR_TO_UTF8(*EndpointString()));
	Snapshot.num_subjects = static_cast<std::size_t>(FMath::Max(0, NumSubjects.load()));
	Snapshot.frame_rate_hz = FrameRateHz.load();
	Snapshot.seconds_since_valid = LastValid < 0.0 ? -1.0 : Now - LastValid;
	Snapshot.seconds_since_any = LastAny < 0.0 ? -1.0 : Now - LastAny;
	return FText::FromString(KiFiveLiveLinkSourcePrivate::ToFString(kifive::live::FormatStatus(Snapshot)));
}

#if !UE_VERSION_OLDER_THAN(5, 6, 0)
FText FKiFiveLiveLinkSource::GetSourceToolTip() const
{
	FString Sender;
	FString Error;
	FString Subjects;
	{
		FScopeLock Lock(&DiagnosticsLock);
		Sender = LastSender;
		Error = LastError;
		Subjects = SubjectSummary;
	}
	FString Text = FString::Printf(TEXT("Listening on %s\nHub: %s\nSubjects: %s\nDatagrams: %llu (%llu malformed), frames pushed: %llu, dropped: %llu"),
		*EndpointString(), Sender.IsEmpty() ? TEXT("-") : *Sender, Subjects.IsEmpty() ? TEXT("-") : *Subjects,
		static_cast<unsigned long long>(NumDatagrams.load()), static_cast<unsigned long long>(NumMalformed.load()),
		static_cast<unsigned long long>(NumFramesPushed.load()), static_cast<unsigned long long>(NumFramesDropped.load()));
	if (!Error.IsEmpty())
	{
		Text += FString::Printf(TEXT("\nLast problem: %s"), *Error);
	}
	return FText::FromString(Text);
}
#endif

TSubclassOf<ULiveLinkSourceSettings> FKiFiveLiveLinkSource::GetSettingsClass() const
{
	return UKiFiveLiveLinkSourceSettings::StaticClass();
}

void FKiFiveLiveLinkSource::OnSettingsChanged(ULiveLinkSourceSettings* Settings, const FPropertyChangedEvent& PropertyChangedEvent)
{
	UKiFiveLiveLinkSourceSettings* KiFiveSettings = Cast<UKiFiveLiveLinkSourceSettings>(Settings);
	if (KiFiveSettings == nullptr)
	{
		return;
	}
	ApplyRuntimeSettings(*KiFiveSettings);

	const int32 CurrentPort = bRestartPending ? PendingPort : Port;
	const FString CurrentBind = bRestartPending ? PendingBindAddress : BindAddress;
	const int32 NewPort = FMath::Clamp(KiFiveSettings->Port, 1, 65535);
	FString NewBind = KiFiveSettings->BindAddress.TrimStartAndEnd();
	if (!UKiFiveLiveLinkSourceFactory::IsValidBindAddress(NewBind))
	{
		UE_LOG(LogKiFiveLiveLink, Warning, TEXT("'%s' is not an IPv4 address; keeping %s."), *KiFiveSettings->BindAddress, *CurrentBind);
		NewBind = CurrentBind;
	}
	KiFiveSettings->Port = NewPort;
	KiFiveSettings->BindAddress = NewBind;
	if (NewPort != CurrentPort || NewBind != CurrentBind)
	{
		PendingPort = NewPort;
		PendingBindAddress = NewBind;
		bRestartPending = true;
		bStopThread = true;  // the receiver leaves its loop; Update() rebinds once it has finished
		KiFiveSettings->ConnectionString = UKiFiveLiveLinkSourceFactory::MakeConnectionString(NewPort, NewBind);
		UE_LOG(LogKiFiveLiveLink, Log, TEXT("KiFive source: moving from %s:%d to %s:%d."), *CurrentBind, CurrentPort, *NewBind, NewPort);
	}
}

// ------------------------------------------------------------------------------------------------
// Receiver lifecycle (game thread)
// ------------------------------------------------------------------------------------------------
bool FKiFiveLiveLinkSource::StartReceiver()
{
	using namespace KiFiveLiveLinkSourcePrivate;
	LastBindAttemptTime = FPlatformTime::Seconds();

	FIPv4Address Address = FIPv4Address::Any;
	if (!FIPv4Address::Parse(BindAddress, Address))
	{
		UE_LOG(LogKiFiveLiveLink, Warning, TEXT("Invalid bind address '%s'; listening on all interfaces."), *BindAddress);
		Address = FIPv4Address::Any;
	}

	// No AsReusable(): a second source on the same port must fail visibly ("port in use") instead of
	// silently sharing the datagrams (docs/research/ue-livelink.md 4.3).
	Socket = FUdpSocketBuilder(TEXT("KiFiveLiveLinkSocket"))
		.AsNonBlocking()
		.BoundToAddress(Address)
		.BoundToPort(static_cast<uint16>(Port))
		.WithReceiveBufferSize(SocketReceiveBufferBytes)
		.Build();
	if (Socket == nullptr)
	{
		bSocketError = true;
		if (!bLoggedBindFailure)
		{
			UE_LOG(LogKiFiveLiveLink, Error, TEXT("KiFive source: cannot bind UDP %s (port in use by another application or another KiFive source?). Retrying every %.0f s."),
				*EndpointString(), RebindRetrySeconds);
			bLoggedBindFailure = true;
		}
		return false;
	}

	bSocketError = false;
	bStopThread = false;
	bThreadFinished = false;
	Thread = FRunnableThread::Create(this, TEXT("KiFiveLiveLinkReceiver"), 128 * 1024, TPri_AboveNormal);
	if (Thread == nullptr)
	{
		bThreadFinished = true;
		ReleaseReceiver();
		bSocketError = true;
		UE_LOG(LogKiFiveLiveLink, Error, TEXT("KiFive source: could not create the receiver thread."));
		return false;
	}
	UE_LOG(LogKiFiveLiveLink, Log, TEXT("KiFive source listening on UDP %s."), *EndpointString());
	bLoggedBindFailure = false;
	return true;
}

void FKiFiveLiveLinkSource::ReleaseReceiver()
{
	if (Thread != nullptr)
	{
		// Callers guarantee the thread has left (or is about to leave) its loop: this does not block
		// for longer than one socket wait and never while the thread could be waiting on Live Link.
		Thread->WaitForCompletion();
		delete Thread;
		Thread = nullptr;
	}
	bThreadFinished = true;
	if (Socket != nullptr)
	{
		Socket->Close();
		if (ISocketSubsystem* SocketSubsystem = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM))
		{
			SocketSubsystem->DestroySocket(Socket);
		}
		Socket = nullptr;
	}
}

bool FKiFiveLiveLinkSource::IsReceiverRunning() const
{
	return Thread != nullptr && !bThreadFinished.load();
}

void FKiFiveLiveLinkSource::ApplyRuntimeSettings(const UKiFiveLiveLinkSourceSettings& Settings)
{
	SubjectTimeoutSeconds = FMath::Max(KiFiveLiveLinkSourcePrivate::MinSubjectTimeoutSeconds, static_cast<double>(Settings.SubjectTimeoutSeconds));
	bUseHubTimestamps = Settings.bUseHubTimestamps;
}

FString FKiFiveLiveLinkSource::EndpointString() const
{
	return FString::Printf(TEXT("%s:%d"), *BindAddress, Port);
}

// ------------------------------------------------------------------------------------------------
// Receiver thread
// ------------------------------------------------------------------------------------------------
uint32 FKiFiveLiveLinkSource::Run()
{
	using namespace KiFiveLiveLinkSourcePrivate;
	ISocketSubsystem* SocketSubsystem = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM);
	if (SocketSubsystem == nullptr || Socket == nullptr)
	{
		bThreadFinished = true;
		return 1;
	}
	TSharedRef<FInternetAddr> Sender = SocketSubsystem->CreateInternetAddr();
	const FTimespan WaitTime = FTimespan::FromMilliseconds(SocketWaitMilliseconds);

	while (!bStopThread.load())
	{
		if (Socket->Wait(ESocketWaitConditions::WaitForRead, WaitTime))
		{
			int32 NumRead = 0;
			int32 BytesRead = 0;
			while (NumRead < MaxDatagramsPerWake && !bStopThread.load() &&
				   Socket->RecvFrom(RecvBuffer.GetData(), RecvBuffer.Num(), BytesRead, *Sender))
			{
				++NumRead;
				HandleDatagram(RecvBuffer.GetData(), BytesRead, FPlatformTime::Seconds(), *Sender);
			}
			if (NumRead == 0)
			{
				// Readable but nothing could be read (pending socket error): do not spin.
				FPlatformProcess::Sleep(0.005f);
			}
		}
		Housekeeping(FPlatformTime::Seconds());
	}

	// Last write to members: RequestSourceShutdown()/Update() then join and delete the thread object.
	bThreadFinished = true;
	return 0;
}

void FKiFiveLiveLinkSource::Stop()
{
	bStopThread = true;
}

void FKiFiveLiveLinkSource::HandleDatagram(const uint8* Data, int32 Size, double Now, const FInternetAddr& Sender)
{
	using namespace kifive::wire;
	++NumDatagrams;
	LastDatagramTime = Now;
	if (Now - LastSenderUpdateTime > 1.0)
	{
		LastSenderUpdateTime = Now;
		const FString SenderText = Sender.ToString(false);  // address without the port
		FScopeLock Lock(&DiagnosticsLock);
		LastSender = SenderText;
	}
	if (Size <= 0)
	{
		RecordError(ParseStatus::TooShort);
		return;
	}

	const std::size_t Length = static_cast<std::size_t>(Size);
	Header PacketHeader;
	ParseStatus Status = ParseHeader(Data, Length, PacketHeader);
	if (Status == ParseStatus::Ok)
	{
		Status = PacketHeader.type == PacketType::Static ? ParseStatic(Data, Length, ScratchStatic) : ParseFrame(Data, Length, ScratchFrame);
	}
	if (Status != ParseStatus::Ok)
	{
		RecordError(Status);
		return;
	}
	LastValidPacketTime = Now;
	if (PacketHeader.type == PacketType::Static)
	{
		HandleStatic(Now);
	}
	else
	{
		HandleFrame(Now);
	}
}

void FKiFiveLiveLinkSource::HandleStatic(double Now)
{
	using namespace KiFiveLiveLinkSourcePrivate;
	const kifive::wire::StaticPacket& Packet = ScratchStatic;
	const kifive::live::StaticDecision Decision = Registry.OnStatic(Packet, Now);
	if (Decision == kifive::live::StaticDecision::Unchanged)
	{
		return;  // re-pushing identical static data would clear the subject's frame buffer
	}
	if (bStopThread.load() || Client == nullptr)
	{
		Registry.Remove(Packet.subject);  // not pushed: make the next STATIC push it
		return;
	}

	const FName SubjectName = SubjectFName(Packet.subject);
	const FLiveLinkSubjectKey Key(SourceGuid, SubjectName);
	if (Packet.role == kifive::wire::SubjectRole::Animation)
	{
		FLiveLinkStaticDataStruct StaticData(FLiveLinkSkeletonStaticData::StaticStruct());
		FLiveLinkSkeletonStaticData& Skeleton = *StaticData.Cast<FLiveLinkSkeletonStaticData>();
		TArray<FName> BoneNames;
		TArray<int32> BoneParents;
		BoneNames.Reserve(static_cast<int32>(Packet.bones.size()));
		BoneParents.Reserve(static_cast<int32>(Packet.bones.size()));
		for (const kifive::wire::BoneDef& Bone : Packet.bones)
		{
			BoneNames.Add(ToFName(Bone.name));
			BoneParents.Add(static_cast<int32>(Bone.parent));
		}
		Skeleton.SetBoneNames(BoneNames);
		Skeleton.SetBoneParents(BoneParents);
		Skeleton.PropertyNames.Reserve(static_cast<int32>(Packet.curves.size()));
		for (const std::string& Curve : Packet.curves)
		{
			Skeleton.PropertyNames.Add(ToFName(Curve));
		}
		Client->PushSubjectStaticData_AnyThread(Key, ULiveLinkAnimationRole::StaticClass(), MoveTemp(StaticData));
	}
	else
	{
		FLiveLinkStaticDataStruct StaticData(FLiveLinkBaseStaticData::StaticStruct());
		FLiveLinkBaseStaticData& Base = *StaticData.Cast<FLiveLinkBaseStaticData>();
		Base.PropertyNames.Reserve(static_cast<int32>(Packet.curves.size()));
		for (const std::string& Curve : Packet.curves)
		{
			Base.PropertyNames.Add(ToFName(Curve));
		}
		Client->PushSubjectStaticData_AnyThread(Key, ULiveLinkBasicRole::StaticClass(), MoveTemp(StaticData));
	}
	++NumStaticPushes;
	UE_LOG(LogKiFiveLiveLink, Log, TEXT("KiFive subject '%s': %s static data (%s role, %d bones, %d curves, static_id %08x)."), *SubjectName.ToString(),
		Decision == kifive::live::StaticDecision::PushNew ? TEXT("new") : TEXT("changed"),
		Packet.role == kifive::wire::SubjectRole::Animation ? TEXT("Animation") : TEXT("Basic"), static_cast<int32>(Packet.bones.size()),
		static_cast<int32>(Packet.curves.size()), Packet.static_id);

	FString Summary;
	for (const std::string& Name : Registry.SubjectNames())
	{
		Summary += Summary.IsEmpty() ? ToFString(Name) : TEXT(", ") + ToFString(Name);
	}
	FScopeLock Lock(&DiagnosticsLock);
	SubjectSummary = Summary;
}

void FKiFiveLiveLinkSource::HandleFrame(double Now)
{
	using namespace KiFiveLiveLinkSourcePrivate;
	kifive::wire::FramePacket& Packet = ScratchFrame;
	const kifive::live::FrameDecision Decision = Registry.OnFrame(Packet, Now);
	if (Decision != kifive::live::FrameDecision::Push)
	{
		++NumFramesDropped;
		if (Decision != kifive::live::FrameDecision::DropDuplicate && Decision != kifive::live::FrameDecision::DropStale)
		{
			// Typically: frames that arrive before the (at most 1 s old) next STATIC after the
			// source was created, or after the hub changed its skeleton/curve layout.
			const FString Reason = FString::Printf(TEXT("frame for '%s' dropped: %s"), *ToFString(Packet.subject),
				UTF8_TO_TCHAR(kifive::live::FrameDecisionName(Decision)));
			FScopeLock Lock(&DiagnosticsLock);
			LastError = Reason;
		}
		return;
	}
	if (bStopThread.load() || Client == nullptr)
	{
		return;
	}
	const kifive::live::SubjectState* State = Registry.Find(Packet.subject);
	if (State == nullptr)
	{
		return;
	}
	const kifive::wire::SanitizeReport Report = kifive::wire::SanitizeFrame(Packet);
	if (Report.transforms_fixed != 0u || Report.curves_fixed != 0u)
	{
		++NumSanitized;
	}

	// SPEC 10: WorldTime = receive time. Optionally the hub's pose time (Live Link estimates the offset).
	const double SourceTime = (bUseHubTimestamps.load() && Packet.timestamp_s > 0.0) ? Packet.timestamp_s : Now;
	const FLiveLinkSubjectKey Key(SourceGuid, SubjectFName(Packet.subject));

	auto CopyCurves = [&Packet](TArray<float>& Out) {
		Out.SetNumUninitialized(static_cast<int32>(Packet.curves.size()));
		for (int32 I = 0; I < Out.Num(); ++I)
		{
			Out[I] = Packet.curves[static_cast<std::size_t>(I)];
		}
	};

	if (State->role == kifive::wire::SubjectRole::Animation)
	{
		FLiveLinkFrameDataStruct FrameData(FLiveLinkAnimationFrameData::StaticStruct());
		FLiveLinkAnimationFrameData& Animation = *FrameData.Cast<FLiveLinkAnimationFrameData>();
		const int32 NumBones = static_cast<int32>(Packet.transforms.size());
		Animation.Transforms.SetNum(NumBones);
		for (int32 I = 0; I < NumBones; ++I)
		{
			const kifive::wire::BoneTransform& T = Packet.transforms[static_cast<std::size_t>(I)];
			// Parent-relative, Unreal frame, centimetres (SPEC 10): copied as is.
			Animation.Transforms[I] = FTransform(
				FQuat(static_cast<double>(T.qx), static_cast<double>(T.qy), static_cast<double>(T.qz), static_cast<double>(T.qw)),
				FVector(static_cast<double>(T.tx), static_cast<double>(T.ty), static_cast<double>(T.tz)),
				FVector::OneVector);
		}
		CopyCurves(Animation.PropertyValues);
		Animation.WorldTime = FLiveLinkWorldTime(SourceTime);
		Client->PushSubjectFrameData_AnyThread(Key, MoveTemp(FrameData));
	}
	else
	{
		FLiveLinkFrameDataStruct FrameData(FLiveLinkBaseFrameData::StaticStruct());
		FLiveLinkBaseFrameData& Base = *FrameData.Cast<FLiveLinkBaseFrameData>();
		CopyCurves(Base.PropertyValues);
		Base.WorldTime = FLiveLinkWorldTime(SourceTime);
		Client->PushSubjectFrameData_AnyThread(Key, MoveTemp(FrameData));
	}
	++NumFramesPushed;
}

void FKiFiveLiveLinkSource::Housekeeping(double Now)
{
	using namespace KiFiveLiveLinkSourcePrivate;
	if (Now - LastHousekeepingTime < HousekeepingIntervalSeconds)
	{
		return;
	}
	LastHousekeepingTime = Now;

	Registry.SetTimeoutSeconds(FMath::Max(MinSubjectTimeoutSeconds, SubjectTimeoutSeconds.load()));
	const std::vector<std::string> Expired = Registry.ExpireSilent(Now);
	for (const std::string& Name : Expired)
	{
		const FName SubjectName = SubjectFName(Name);
		if (Client != nullptr && !bStopThread.load())
		{
			Client->RemoveSubject_AnyThread(FLiveLinkSubjectKey(SourceGuid, SubjectName));
		}
		SubjectNames.erase(kifive::live::SubjectRegistry::KeyOf(Name));
		UE_LOG(LogKiFiveLiveLink, Log, TEXT("KiFive subject '%s' removed (nothing received for %.1f s)."), *SubjectName.ToString(),
			Registry.GetTimeoutSeconds());
	}
	NumSubjects = static_cast<int32>(Registry.NumSubjects());
	FrameRateHz = Registry.MaxFrameRateHz(Now);

	if (!Expired.empty())
	{
		FString Summary;
		for (const std::string& Name : Registry.SubjectNames())
		{
			Summary += Summary.IsEmpty() ? ToFString(Name) : TEXT(", ") + ToFString(Name);
		}
		FScopeLock Lock(&DiagnosticsLock);
		SubjectSummary = Summary;
	}
}

FName FKiFiveLiveLinkSource::SubjectFName(const std::string& Name)
{
	const std::string Key = kifive::live::SubjectRegistry::KeyOf(Name);
	const auto It = SubjectNames.find(Key);
	if (It != SubjectNames.end())
	{
		return It->second;
	}
	const FName Result = KiFiveLiveLinkSourcePrivate::ToFName(Name);
	SubjectNames.emplace(Key, Result);
	return Result;
}

void FKiFiveLiveLinkSource::RecordError(kifive::wire::ParseStatus Status)
{
	const uint64 Count = ++NumMalformed;
	const FString Message = FString::Printf(TEXT("malformed datagram: %s"), UTF8_TO_TCHAR(kifive::wire::ParseStatusName(Status)));
	if (Count == 1u)
	{
		UE_LOG(LogKiFiveLiveLink, Warning, TEXT("KiFive source on %s: %s (is something other than the KiFive hub sending to this port?)."),
			*EndpointString(), *Message);
	}
	else
	{
		UE_LOG(LogKiFiveLiveLink, Verbose, TEXT("KiFive source: %s"), *Message);
	}
	FScopeLock Lock(&DiagnosticsLock);
	LastError = Message;
}

#undef LOCTEXT_NAMESPACE
