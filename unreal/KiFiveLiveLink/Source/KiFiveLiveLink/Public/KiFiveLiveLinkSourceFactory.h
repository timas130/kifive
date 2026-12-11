// KiFiveLiveLinkSourceFactory.h - "KiFive" entry of the Live Link "+ Source" menu.
#pragma once

#include "CoreMinimal.h"
#include "LiveLinkSourceFactory.h"

#include "KiFiveLiveLinkSourceFactory.generated.h"

class SWidget;

/**
 * Creates FKiFiveLiveLinkSource instances, from the Live Link panel and from saved presets.
 *
 * Lives in the RUNTIME module so presets (and ULiveLinkPreset::ApplyToClient, the project's Default
 * Live Link Preset, -ExecCmds="LiveLink.Preset.Apply ...") can recreate KiFive sources in -game and
 * packaged builds. Its Slate creation panel is built by the KiFiveLiveLinkEditor module, which binds
 * OnBuildCreationPanel at startup (Epic's LiveLinkMasterLockit pattern), so this module has no Slate
 * dependency.
 *
 * ConnectionString format (stored in presets, parsed by CreateSource):
 *     Port=39600;BindAddress=0.0.0.0
 * Keys are case-insensitive, ';' or ',' separate items, unknown keys are ignored, an empty string
 * means the defaults, and the shorthands "39600", "0.0.0.0" and "0.0.0.0:39600" are accepted.
 */
UCLASS()
class KIFIVELIVELINK_API UKiFiveLiveLinkSourceFactory : public ULiveLinkSourceFactory
{
public:
	/** Bound by the editor module: builds the creation panel shown in the "+ Source" menu. */
	DECLARE_DELEGATE_RetVal_TwoParams(TSharedPtr<SWidget>, FBuildCreationPanelDelegate, const UKiFiveLiveLinkSourceFactory*, FOnLiveLinkSourceCreated);
	static FBuildCreationPanelDelegate OnBuildCreationPanel;

	GENERATED_BODY()

public:
	//~ Begin ULiveLinkSourceFactory interface
	virtual FText GetSourceDisplayName() const override;
	virtual FText GetSourceTooltip() const override;
	/** SubPanel (port / bind address panel) when the editor module is loaded, otherwise a plain
	 *  menu entry that creates a source with the default endpoint. (The base default is Disabled.) */
	virtual EMenuType GetMenuType() const override;
	virtual TSharedPtr<SWidget> BuildCreationPanel(FOnLiveLinkSourceCreated OnLiveLinkSourceCreated) const override;
	virtual TSharedPtr<ILiveLinkSource> CreateSource(const FString& ConnectionString) const override;
	//~ End ULiveLinkSourceFactory interface

	/** Canonical ConnectionString, e.g. "Port=39600;BindAddress=0.0.0.0". */
	static FString MakeConnectionString(int32 Port, const FString& BindAddress);

	/**
	 * Parses a ConnectionString. Returns false (outputs set to the defaults 39600 / 0.0.0.0) and
	 * describes the problem in OutError when it is malformed.
	 */
	static bool ParseConnectionString(const FString& ConnectionString, int32& OutPort, FString& OutBindAddress, FString* OutError = nullptr);

	/** True for a dotted-quad IPv4 address (0.0.0.0 = all interfaces). */
	static bool IsValidBindAddress(const FString& Address);
};
