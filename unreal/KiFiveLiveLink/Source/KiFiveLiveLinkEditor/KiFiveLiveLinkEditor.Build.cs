// KiFiveLiveLinkEditor editor module: builds the Slate creation panel of the "KiFive" entry in the
// Live Link "+ Source" menu and hands it to the runtime factory through a static delegate (Epic's
// LiveLinkMasterLockit pattern), so the runtime module needs no Slate dependency.
using UnrealBuildTool;

public class KiFiveLiveLinkEditor : ModuleRules
{
	public KiFiveLiveLinkEditor(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"Core",
			"CoreUObject",       // GetDefault<>
			"Slate",             // SBox, SNumericEntryBox, SEditableTextBox, SButton, STextBlock
			"SlateCore",         // SCompoundWidget, SVerticalBox/SHorizontalBox
			"LiveLinkInterface", // ULiveLinkSourceFactory::FOnLiveLinkSourceCreated, ILiveLinkSource
			"KiFiveLiveLink",    // UKiFiveLiveLinkSourceFactory
		});
	}
}
