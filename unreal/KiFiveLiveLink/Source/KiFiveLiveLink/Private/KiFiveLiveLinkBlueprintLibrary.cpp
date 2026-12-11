// KiFiveLiveLinkBlueprintLibrary.cpp
#include "KiFiveLiveLinkBlueprintLibrary.h"

#include "KiFiveLiveLinkModule.h"
#include "KiFiveLiveLinkSource.h"
#include "KiFiveLiveLinkSourceFactory.h"

#include "Features/IModularFeatures.h"
#include "ILiveLinkClient.h"
#include "LiveLinkSourceSettings.h"

FLiveLinkSourceHandle UKiFiveLiveLinkBlueprintLibrary::AddKiFiveSource(int32 Port, const FString& BindAddress)
{
	FLiveLinkSourceHandle Handle;
	const FString Bind = BindAddress.TrimStartAndEnd().IsEmpty() ? FString(TEXT("0.0.0.0")) : BindAddress.TrimStartAndEnd();
	if (Port < 1 || Port > 65535 || !UKiFiveLiveLinkSourceFactory::IsValidBindAddress(Bind))
	{
		UE_LOG(LogKiFiveLiveLink, Error, TEXT("AddKiFiveSource: invalid endpoint '%s:%d' (port 1..65535, IPv4 bind address)."), *Bind, Port);
		return Handle;
	}

	// The client is a modular feature registered by the LiveLink plugin (a dependency of this plugin).
	IModularFeatures& Features = IModularFeatures::Get();
	if (!Features.IsModularFeatureAvailable(ILiveLinkClient::ModularFeatureName))
	{
		UE_LOG(LogKiFiveLiveLink, Error, TEXT("AddKiFiveSource: the Live Link client is not available (is the LiveLink plugin enabled?)."));
		return Handle;
	}
	ILiveLinkClient& Client = Features.GetModularFeature<ILiveLinkClient>(ILiveLinkClient::ModularFeatureName);

	// Live Link keeps its sources until they are removed, across PIE sessions and level loads, while
	// BeginPlay runs again each time. A second source on the same endpoint could never bind the port,
	// so hand out the one that is already there (also one from the "+ Source" menu or a preset).
	if (TSharedPtr<FKiFiveLiveLinkSource> Existing = FKiFiveLiveLinkSource::FindActiveSource(Client, Port, Bind))
	{
		UE_LOG(LogKiFiveLiveLink, Log, TEXT("AddKiFiveSource: a KiFive source on %s:%d already exists; returning it."), *Bind, Port);
		Handle.SetSourcePointer(Existing);
		return Handle;
	}

	TSharedPtr<ILiveLinkSource> Source = MakeShared<FKiFiveLiveLinkSource>(Port, Bind);
	const FGuid SourceGuid = Client.AddSource(Source);  // calls ReceiveClient + InitializeSettings
	if (!SourceGuid.IsValid())
	{
		UE_LOG(LogKiFiveLiveLink, Error, TEXT("AddKiFiveSource: Live Link refused the source."));
		return Handle;
	}
	if (ULiveLinkSourceSettings* Settings = Client.GetSourceSettings(SourceGuid))
	{
		// What the editor does for sources made from the "+ Source" menu: lets presets recreate it.
		Settings->ConnectionString = UKiFiveLiveLinkSourceFactory::MakeConnectionString(Port, Bind);
		Settings->Factory = UKiFiveLiveLinkSourceFactory::StaticClass();
	}
	Handle.SetSourcePointer(Source);
	return Handle;
}
