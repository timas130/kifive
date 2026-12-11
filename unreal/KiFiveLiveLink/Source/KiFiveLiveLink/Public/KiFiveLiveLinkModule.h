// KiFiveLiveLinkModule.h - runtime module of the KiFive Live Link plugin.
#pragma once

#include "CoreMinimal.h"
#include "Modules/ModuleInterface.h"

/** Log category of the plugin (both modules). */
KIFIVELIVELINK_API DECLARE_LOG_CATEGORY_EXTERN(LogKiFiveLiveLink, Log, All);

/**
 * The runtime module. Nothing needs registering: Live Link discovers UKiFiveLiveLinkSourceFactory
 * through UCLASS reflection (GetDerivedClasses of ULiveLinkSourceFactory), and the Live Link Pose
 * node lists UKiFiveHumanoidRetargetAsset as a ULiveLinkRetargetAsset subclass.
 */
class FKiFiveLiveLinkModule : public IModuleInterface
{
public:
	virtual void StartupModule() override;
	virtual void ShutdownModule() override;
};
