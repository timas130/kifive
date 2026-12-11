// SKiFiveLiveLinkSourcePanel.h - creation panel of the "KiFive" entry in the Live Link "+ Source" menu.
#pragma once

#include "CoreMinimal.h"
#include "Input/Reply.h"
#include "LiveLinkSourceFactory.h"
#include "Widgets/DeclarativeSyntaxSupport.h"
#include "Widgets/SCompoundWidget.h"

class UKiFiveLiveLinkSourceFactory;

/**
 * Port + bind address fields and an "Add" button. On Add it creates the source through the factory and
 * calls OnSourceCreated(Source, ConnectionString); the Live Link editor then adds the source to the
 * client and stores ConnectionString + Factory in the source settings (presets).
 */
class SKiFiveLiveLinkSourcePanel : public SCompoundWidget
{
public:
	SLATE_BEGIN_ARGS(SKiFiveLiveLinkSourcePanel)
		: _Factory(nullptr)
	{}
		SLATE_ARGUMENT(const UKiFiveLiveLinkSourceFactory*, Factory)
		SLATE_ARGUMENT(ULiveLinkSourceFactory::FOnLiveLinkSourceCreated, OnSourceCreated)
	SLATE_END_ARGS()

	void Construct(const FArguments& InArgs);

private:
	FReply OnAddClicked();
	bool CanAdd() const;
	FText GetHintText() const;

	const UKiFiveLiveLinkSourceFactory* Factory = nullptr;
	ULiveLinkSourceFactory::FOnLiveLinkSourceCreated OnSourceCreated;
	int32 Port = 39600;
	FString BindAddress = TEXT("0.0.0.0");
};
