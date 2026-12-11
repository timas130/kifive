// SKiFiveLiveLinkSourcePanel.cpp
//
// Slate usage follows docs/research/ue-livelink.md section 8. The widget arguments used here
// (SNumericEntryBox<int32> AllowSpin / MinValue / MaxValue / Value / OnValueChanged / OnValueCommitted,
// SEditableTextBox Text / OnTextChanged / OnTextCommitted, STextBlock AutoWrapText, SButton Text /
// OnClicked, SBox MinDesiredWidth, FText::AsNumber(int32, ...)) were checked against the 5.5 and 5.7
// engine headers.
#include "SKiFiveLiveLinkSourcePanel.h"

#include "ILiveLinkSource.h"
#include "KiFiveLiveLinkSourceFactory.h"
#include "UObject/UObjectGlobals.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Input/SNumericEntryBox.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"

#define LOCTEXT_NAMESPACE "SKiFiveLiveLinkSourcePanel"

void SKiFiveLiveLinkSourcePanel::Construct(const FArguments& InArgs)
{
	Factory = InArgs._Factory;
	OnSourceCreated = InArgs._OnSourceCreated;

	ChildSlot
	[
		SNew(SBox)
		.MinDesiredWidth(320.0f)
		[
			SNew(SVerticalBox)

			+ SVerticalBox::Slot()
			.AutoHeight()
			.Padding(4.0f)
			[
				SNew(SHorizontalBox)
				+ SHorizontalBox::Slot()
				.FillWidth(0.4f)
				.VAlign(VAlign_Center)
				[
					SNew(STextBlock)
					.Text(LOCTEXT("PortLabel", "UDP port"))
					.ToolTipText(LOCTEXT("PortTooltip", "Port the KiFive hub sends Live Link packets (KFLL) to. Hub default: 39600."))
				]
				+ SHorizontalBox::Slot()
				.FillWidth(0.6f)
				[
					SNew(SNumericEntryBox<int32>)
					.AllowSpin(false)
					.MinValue(1)
					.MaxValue(65535)
					.Value_Lambda([this]() { return TOptional<int32>(Port); })
					.OnValueChanged_Lambda([this](int32 NewValue) { Port = FMath::Clamp(NewValue, 1, 65535); })
					.OnValueCommitted_Lambda([this](int32 NewValue, ETextCommit::Type) { Port = FMath::Clamp(NewValue, 1, 65535); })
				]
			]

			+ SVerticalBox::Slot()
			.AutoHeight()
			.Padding(4.0f)
			[
				SNew(SHorizontalBox)
				+ SHorizontalBox::Slot()
				.FillWidth(0.4f)
				.VAlign(VAlign_Center)
				[
					SNew(STextBlock)
					.Text(LOCTEXT("BindLabel", "Bind address"))
					.ToolTipText(LOCTEXT("BindTooltip", "Local IPv4 address to listen on. 0.0.0.0 = all interfaces (hub on another PC), 127.0.0.1 = this PC only."))
				]
				+ SHorizontalBox::Slot()
				.FillWidth(0.6f)
				[
					SNew(SEditableTextBox)
					.Text_Lambda([this]() { return FText::FromString(BindAddress); })
					.OnTextChanged_Lambda([this](const FText& NewText) { BindAddress = NewText.ToString().TrimStartAndEnd(); })
					.OnTextCommitted_Lambda([this](const FText& NewText, ETextCommit::Type) { BindAddress = NewText.ToString().TrimStartAndEnd(); })
				]
			]

			+ SVerticalBox::Slot()
			.AutoHeight()
			.Padding(4.0f)
			[
				SNew(STextBlock)
				.AutoWrapText(true)
				.Text(this, &SKiFiveLiveLinkSourcePanel::GetHintText)
			]

			+ SVerticalBox::Slot()
			.AutoHeight()
			.HAlign(HAlign_Right)
			.Padding(4.0f)
			[
				SNew(SButton)
				.Text(LOCTEXT("AddButton", "Add"))
				.IsEnabled(this, &SKiFiveLiveLinkSourcePanel::CanAdd)
				.OnClicked(this, &SKiFiveLiveLinkSourcePanel::OnAddClicked)
			]
		]
	];
}

bool SKiFiveLiveLinkSourcePanel::CanAdd() const
{
	return Port >= 1 && Port <= 65535 && UKiFiveLiveLinkSourceFactory::IsValidBindAddress(BindAddress);
}

FText SKiFiveLiveLinkSourcePanel::GetHintText() const
{
	if (!UKiFiveLiveLinkSourceFactory::IsValidBindAddress(BindAddress))
	{
		return LOCTEXT("InvalidBind", "Bind address must be an IPv4 address such as 0.0.0.0 or 127.0.0.1.");
	}
	return FText::Format(LOCTEXT("Hint", "Start the hub with 'kifive-hub run'; it streams to 127.0.0.1:{0} by default. Subjects: KiFive (body), KiFive_Face (face curves)."),
		FText::AsNumber(Port, &FNumberFormattingOptions::DefaultNoGrouping()));
}

FReply SKiFiveLiveLinkSourcePanel::OnAddClicked()
{
	if (!CanAdd())
	{
		return FReply::Handled();
	}
	const UKiFiveLiveLinkSourceFactory* SourceFactory = Factory != nullptr ? Factory : GetDefault<UKiFiveLiveLinkSourceFactory>();
	const FString ConnectionString = UKiFiveLiveLinkSourceFactory::MakeConnectionString(Port, BindAddress);
	TSharedPtr<ILiveLinkSource> Source = SourceFactory->CreateSource(ConnectionString);
	OnSourceCreated.ExecuteIfBound(Source, ConnectionString);
	return FReply::Handled();
}

#undef LOCTEXT_NAMESPACE
