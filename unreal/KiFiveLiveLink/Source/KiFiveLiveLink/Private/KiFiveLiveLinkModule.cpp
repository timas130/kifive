// KiFiveLiveLinkModule.cpp - runtime module implementation.
#include "KiFiveLiveLinkModule.h"

#include "Modules/ModuleManager.h"

DEFINE_LOG_CATEGORY(LogKiFiveLiveLink);

void FKiFiveLiveLinkModule::StartupModule()
{
	UE_LOG(LogKiFiveLiveLink, Verbose, TEXT("KiFive Live Link runtime module started."));
}

void FKiFiveLiveLinkModule::ShutdownModule()
{
	// Sources are owned and shut down by the Live Link client (RequestSourceShutdown on engine
	// pre-exit); nothing global to release here.
}

IMPLEMENT_MODULE(FKiFiveLiveLinkModule, KiFiveLiveLink)
