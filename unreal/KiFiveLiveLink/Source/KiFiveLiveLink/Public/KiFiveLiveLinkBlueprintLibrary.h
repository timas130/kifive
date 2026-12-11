// KiFiveLiveLinkBlueprintLibrary.h - create a KiFive Live Link source at runtime (packaged builds).
#pragma once

#include "CoreMinimal.h"
#include "ILiveLinkSource.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "KiFiveLiveLinkBlueprintLibrary.generated.h"

UCLASS()
class KIFIVELIVELINK_API UKiFiveLiveLinkBlueprintLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/**
	 * Adds a KiFive source to the Live Link client (Live Link's own Blueprint library has no "add
	 * source" function). Works without the editor, e.g. in a packaged game: call it from BeginPlay.
	 * The source settings get a ConnectionString and Factory, so the source can also be saved into a
	 * Live Link preset.
	 *
	 * Safe to call repeatedly: Live Link keeps sources until they are removed (they survive PIE
	 * sessions and level loads), so when a KiFive source on the same port and bind address already
	 * exists - added by an earlier call, the "+ Source" menu or a preset - no source is added and the
	 * handle of the existing one is returned. All callers then share that source: the Live Link
	 * library's "Remove Source" on the handle removes it for everyone (e.g. call it in EndPlay to
	 * free the port when play ends).
	 *
	 * @param Port         UDP port the KiFive hub sends to (hub default 39600).
	 * @param BindAddress  local IPv4 address to listen on ("0.0.0.0" = all interfaces).
	 * @return the source handle; invalid (no source) if the Live Link plugin is not loaded or the
	 *         arguments are invalid. A source whose port is taken by another program stays valid,
	 *         reports "Socket error" in its status and keeps retrying to bind.
	 */
	UFUNCTION(BlueprintCallable, Category = "KiFive|Live Link", meta = (DisplayName = "Add KiFive Live Link Source"))
	static FLiveLinkSourceHandle AddKiFiveSource(int32 Port = 39600, const FString& BindAddress = TEXT("0.0.0.0"));
};
