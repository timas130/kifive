// KiFiveLiveLinkSourceSettings.h - per-source settings of a KiFive Live Link source.
#pragma once

#include "CoreMinimal.h"
#include "LiveLinkSourceSettings.h"

#include "KiFiveLiveLinkSourceSettings.generated.h"

/**
 * Settings shown in the Live Link panel when a KiFive source is selected (in addition to the standard
 * Live Link buffer / evaluation-mode settings inherited from ULiveLinkSourceSettings).
 *
 * Port and BindAddress mirror the source's ConnectionString ("Port=39600;BindAddress=0.0.0.0", see
 * UKiFiveLiveLinkSourceFactory). Editing them in the panel rebinds the UDP socket (latently, on the
 * next Live Link tick) and updates the ConnectionString so saved presets use the new endpoint.
 */
UCLASS()
class KIFIVELIVELINK_API UKiFiveLiveLinkSourceSettings : public ULiveLinkSourceSettings
{
	GENERATED_BODY()

public:
	/** UDP port the KiFive hub sends KFLL packets to (hub default: 39600). */
	UPROPERTY(EditAnywhere, Category = "KiFive", meta = (ClampMin = "1", ClampMax = "65535", UIMin = "1", UIMax = "65535"))
	int32 Port = 39600;

	/** Local IPv4 address to listen on: 0.0.0.0 = all network interfaces, 127.0.0.1 = this PC only. */
	UPROPERTY(EditAnywhere, Category = "KiFive")
	FString BindAddress = TEXT("0.0.0.0");

	/** A subject that received nothing (no STATIC, no FRAME) for this many seconds is removed from Live Link. */
	UPROPERTY(EditAnywhere, Category = "KiFive", meta = (ClampMin = "0.5", UIMin = "0.5", UIMax = "60.0"))
	float SubjectTimeoutSeconds = 5.0f;

	/**
	 * Off (default, docs/SPEC.md 10): frames are stamped with their receive time.
	 * On: frames are stamped with the hub's pose timestamp; Live Link estimates the clock offset
	 * itself, so the spacing between frames is free of network jitter (useful over Wi-Fi).
	 */
	UPROPERTY(EditAnywhere, Category = "KiFive", AdvancedDisplay)
	bool bUseHubTimestamps = false;
};
