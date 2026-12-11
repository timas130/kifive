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
	 * Live Link preset. Remove it again with the Live Link library's "Remove Source".
	 *
	 * @param Port         UDP port the KiFive hub sends to (hub default 39600).
	 * @param BindAddress  local IPv4 address to listen on ("0.0.0.0" = all interfaces).
	 * @return the source handle; invalid (no source) if the Live Link plugin is not loaded or the
	 *         arguments are invalid. A source whose port is taken stays valid, reports
	 *         "Socket error" in its status and keeps retrying to bind.
	 */
	UFUNCTION(BlueprintCallable, Category = "KiFive|Live Link", meta = (DisplayName = "Add KiFive Live Link Source"))
	static FLiveLinkSourceHandle AddKiFiveSource(int32 Port = 39600, const FString& BindAddress = TEXT("0.0.0.0"));
};
