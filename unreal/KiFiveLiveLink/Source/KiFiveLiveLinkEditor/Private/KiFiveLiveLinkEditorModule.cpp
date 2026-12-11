// KiFiveLiveLinkEditorModule.cpp - binds the runtime factory's creation-panel delegate (MasterLockit pattern).
#include "KiFiveLiveLinkSourceFactory.h"
#include "Modules/ModuleInterface.h"
#include "Modules/ModuleManager.h"
#include "SKiFiveLiveLinkSourcePanel.h"
#include "Widgets/SWidget.h"

class FKiFiveLiveLinkEditorModule : public IModuleInterface
{
public:
	virtual void StartupModule() override
	{
		UKiFiveLiveLinkSourceFactory::OnBuildCreationPanel.BindLambda(
			[](const UKiFiveLiveLinkSourceFactory* Factory, ULiveLinkSourceFactory::FOnLiveLinkSourceCreated OnSourceCreated) -> TSharedPtr<SWidget>
			{
				return SNew(SKiFiveLiveLinkSourcePanel).Factory(Factory).OnSourceCreated(OnSourceCreated);
			});
	}

	virtual void ShutdownModule() override
	{
		UKiFiveLiveLinkSourceFactory::OnBuildCreationPanel.Unbind();
	}
};

IMPLEMENT_MODULE(FKiFiveLiveLinkEditorModule, KiFiveLiveLinkEditor)
