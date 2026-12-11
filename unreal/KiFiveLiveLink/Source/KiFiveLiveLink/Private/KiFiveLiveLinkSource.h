// KiFiveLiveLinkSource.h - the KiFive Live Link source: UDP receiver of KFLL packets (docs/SPEC.md 10).
#pragma once

#include "CoreMinimal.h"
#include "HAL/CriticalSection.h"
#include "HAL/Runnable.h"
#include "ILiveLinkSource.h"
#include "LiveLinkSourceSettings.h"
#include "Misc/EngineVersionComparison.h"

#include "KiFiveSubjectRegistry.h"
#include "KiFiveWire.h"

#include <atomic>
#include <string>
#include <unordered_map>

class FInternetAddr;
class FRunnableThread;
class FSocket;
class ILiveLinkClient;
class UKiFiveLiveLinkSourceSettings;
struct FPropertyChangedEvent;

/**
 * Live Link source receiving the KiFive hub's KFLL stream.
 *
 * Threads:
 *  - Game thread: ReceiveClient / InitializeSettings / Update / RequestSourceShutdown / status getters
 *    / OnSettingsChanged (editor). Owns the socket and the thread object.
 *  - Receiver thread (FRunnable, Run()): waits on the socket (100 ms timeout), decodes every datagram
 *    with the pure core (kifive::wire), applies the subject policy (kifive::live::SubjectRegistry) and
 *    pushes static/frame data with ILiveLinkClient::Push*_AnyThread. It also removes subjects that were
 *    silent for longer than the timeout. Statistics reach the game thread through atomics.
 *
 * Shutdown (docs/research/ue-livelink.md 1.2, pattern A): Live Link calls RequestSourceShutdown()
 * while holding the lock that Push*_AnyThread takes, so it must never wait for the receiver thread.
 * It only raises the stop flag and returns false until the thread has left its loop (at most one
 * socket wait, ~100 ms); Live Link calls it again on the next tick (and in its engine-exit loop, which
 * does not hold that lock). Only then is the thread object deleted (its join returns immediately)
 * and the socket destroyed.
 *
 * Changing Port/BindAddress in the source settings restarts the receiver latently from Update(),
 * again without blocking.
 *
 * Every source registers itself (weakly) when it is added to a client, whether it came from the
 * "+ Source" menu, a preset or Blueprint, so FindActiveSource can hand an existing source to the
 * "Add KiFive Live Link Source" Blueprint node instead of adding a duplicate. It must therefore be
 * owned by a shared pointer (MakeShared), as Live Link requires anyway.
 */
class FKiFiveLiveLinkSource final : public ILiveLinkSource, public FRunnable, public TSharedFromThis<FKiFiveLiveLinkSource>
{
public:
	FKiFiveLiveLinkSource(int32 InPort, const FString& InBindAddress);
	virtual ~FKiFiveLiveLinkSource() override;

	/**
	 * Game thread. The KiFive source in InClient that listens on InPort/InBindAddress, or is moving to
	 * it after a settings change: added to the client, not removed (pending kill) and not shutting
	 * down. Null when there is none (kifive::connection::FindReusableSource).
	 */
	static TSharedPtr<FKiFiveLiveLinkSource> FindActiveSource(const ILiveLinkClient& InClient, int32 InPort, const FString& InBindAddress);

	//~ Begin ILiveLinkSource interface
	virtual void ReceiveClient(ILiveLinkClient* InClient, FGuid InSourceGuid) override;
	virtual void InitializeSettings(ULiveLinkSourceSettings* Settings) override;
	virtual void Update() override;
	virtual bool IsSourceStillValid() const override;
	virtual bool RequestSourceShutdown() override;
	virtual FText GetSourceType() const override;
	virtual FText GetSourceMachineName() const override;
	virtual FText GetSourceStatus() const override;
#if !UE_VERSION_OLDER_THAN(5, 6, 0)
	virtual FText GetSourceToolTip() const override;  // 5.6+ only
#endif
	virtual TSubclassOf<ULiveLinkSourceSettings> GetSettingsClass() const override;
	virtual void OnSettingsChanged(ULiveLinkSourceSettings* Settings, const FPropertyChangedEvent& PropertyChangedEvent) override;
	//~ End ILiveLinkSource interface

	//~ Begin FRunnable interface (receiver thread)
	virtual uint32 Run() override;
	virtual void Stop() override;
	//~ End FRunnable interface

private:
	/** Game thread: binds the socket and starts the receiver thread. False on failure (status shows it). */
	bool StartReceiver();
	/** Game thread: joins (already finished) thread and destroys the socket. */
	void ReleaseReceiver();
	bool IsReceiverRunning() const;
	void ApplyRuntimeSettings(const UKiFiveLiveLinkSourceSettings& Settings);

	// ---- receiver thread only ----
	void HandleDatagram(const uint8* Data, int32 Size, double Now, const FInternetAddr& Sender);
	void HandleStatic(double Now);
	void HandleFrame(double Now);
	void Housekeeping(double Now);
	FName SubjectFName(const std::string& Name);
	void RecordError(kifive::wire::ParseStatus Status);

	FString EndpointString() const;

	// ---- configuration (game thread) ----
	int32 Port;
	FString BindAddress;
	bool bRestartPending = false;
	int32 PendingPort = 0;
	FString PendingBindAddress;
	double LastBindAttemptTime = -1.0;
	bool bLoggedBindFailure = false;

	// ---- runtime options (written on the game thread, read by the receiver thread) ----
	std::atomic<double> SubjectTimeoutSeconds{kifive::live::kDefaultSubjectTimeoutSeconds};
	std::atomic<bool> bUseHubTimestamps{false};

	// ---- Live Link ----
	ILiveLinkClient* Client = nullptr;
	FGuid SourceGuid;

	// ---- socket + thread (created/destroyed on the game thread only) ----
	FSocket* Socket = nullptr;
	FRunnableThread* Thread = nullptr;
	std::atomic<bool> bStopThread{false};
	std::atomic<bool> bThreadFinished{true};
	std::atomic<bool> bShutdownRequested{false};
	std::atomic<bool> bSocketError{false};

	// ---- receiver-thread state ----
	TArray<uint8> RecvBuffer;
	kifive::live::SubjectRegistry Registry;
	kifive::wire::StaticPacket ScratchStatic;
	kifive::wire::FramePacket ScratchFrame;
	std::unordered_map<std::string, FName> SubjectNames;  // registry key -> FName
	double LastHousekeepingTime = 0.0;
	double LastSenderUpdateTime = -1.0;

	// ---- statistics for the game thread ----
	std::atomic<double> LastDatagramTime{-1.0};
	std::atomic<double> LastValidPacketTime{-1.0};
	std::atomic<double> FrameRateHz{0.0};
	std::atomic<int32> NumSubjects{0};
	std::atomic<uint64> NumDatagrams{0};
	std::atomic<uint64> NumMalformed{0};
	std::atomic<uint64> NumStaticPushes{0};
	std::atomic<uint64> NumFramesPushed{0};
	std::atomic<uint64> NumFramesDropped{0};
	std::atomic<uint64> NumSanitized{0};

	mutable FCriticalSection DiagnosticsLock;  // guards the strings below
	FString LastSender;                        // hub address of the last datagram
	FString LastError;                         // last decode error / drop reason
	FString SubjectSummary;                    // "KiFive, KiFive_Face"
};
