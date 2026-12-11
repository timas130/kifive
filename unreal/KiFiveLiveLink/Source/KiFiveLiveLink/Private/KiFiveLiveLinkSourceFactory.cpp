// KiFiveLiveLinkSourceFactory.cpp
#include "KiFiveLiveLinkSourceFactory.h"

#include "KiFiveLiveLinkModule.h"
#include "KiFiveLiveLinkSource.h"

#include "KiFiveConnection.h"

#include <string>

#define LOCTEXT_NAMESPACE "KiFiveLiveLinkSourceFactory"

UKiFiveLiveLinkSourceFactory::FBuildCreationPanelDelegate UKiFiveLiveLinkSourceFactory::OnBuildCreationPanel;

FText UKiFiveLiveLinkSourceFactory::GetSourceDisplayName() const
{
	return LOCTEXT("SourceDisplayName", "KiFive");
}

FText UKiFiveLiveLinkSourceFactory::GetSourceTooltip() const
{
	return LOCTEXT("SourceTooltip",
		"Receives KiFive markerless motion capture (64-bone skeleton + ARKit face curves) from the KiFive hub over UDP (KFLL, default port 39600).");
}

UKiFiveLiveLinkSourceFactory::EMenuType UKiFiveLiveLinkSourceFactory::GetMenuType() const
{
	return OnBuildCreationPanel.IsBound() ? EMenuType::SubPanel : EMenuType::MenuEntry;
}

TSharedPtr<SWidget> UKiFiveLiveLinkSourceFactory::BuildCreationPanel(FOnLiveLinkSourceCreated OnLiveLinkSourceCreated) const
{
	if (OnBuildCreationPanel.IsBound())
	{
		return OnBuildCreationPanel.Execute(this, OnLiveLinkSourceCreated);
	}
	return TSharedPtr<SWidget>();
}

TSharedPtr<ILiveLinkSource> UKiFiveLiveLinkSourceFactory::CreateSource(const FString& ConnectionString) const
{
	int32 Port = kifive::connection::kDefaultPort;
	FString BindAddress;
	FString Error;
	if (!ParseConnectionString(ConnectionString, Port, BindAddress, &Error))
	{
		UE_LOG(LogKiFiveLiveLink, Warning, TEXT("Invalid KiFive connection string '%s' (%s); using %s:%d."), *ConnectionString, *Error,
			*BindAddress, Port);
	}
	return MakeShared<FKiFiveLiveLinkSource>(Port, BindAddress);
}

FString UKiFiveLiveLinkSourceFactory::MakeConnectionString(int32 Port, const FString& BindAddress)
{
	kifive::connection::ConnectionConfig Config;
	Config.port = static_cast<uint16>(FMath::Clamp(Port, 1, 65535));
	Config.bind_address = std::string(TCHAR_TO_UTF8(*BindAddress));
	return FString(UTF8_TO_TCHAR(kifive::connection::FormatConnectionString(Config).c_str()));
}

bool UKiFiveLiveLinkSourceFactory::ParseConnectionString(const FString& ConnectionString, int32& OutPort, FString& OutBindAddress, FString* OutError)
{
	kifive::connection::ConnectionConfig Config;
	std::string Error;
	const bool bOk = kifive::connection::ParseConnectionString(std::string(TCHAR_TO_UTF8(*ConnectionString)), Config, &Error);
	OutPort = static_cast<int32>(Config.port);
	OutBindAddress = FString(UTF8_TO_TCHAR(Config.bind_address.c_str()));
	if (!bOk && OutError != nullptr)
	{
		*OutError = FString(UTF8_TO_TCHAR(Error.c_str()));
	}
	return bOk;
}

bool UKiFiveLiveLinkSourceFactory::IsValidBindAddress(const FString& Address)
{
	return kifive::connection::IsValidIPv4(std::string(TCHAR_TO_UTF8(*Address)));
}

#undef LOCTEXT_NAMESPACE
