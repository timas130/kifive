// KiFiveLiveLink runtime module: Live Link source (UDP KFLL receiver), source factory and settings,
// Blueprint library, humanoid retarget asset. Runtime (not editor-only) so Live Link presets can
// recreate the source in -game / packaged builds (docs/research/ue-livelink.md 2.2).
using System.IO;
using UnrealBuildTool;

public class KiFiveLiveLink : ModuleRules
{
	public KiFiveLiveLink(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		// Pure C++17 core without Unreal headers (wire parsing, subject policy, retarget math),
		// shared verbatim with the g++/CMake unit tests in Tests/.
		PrivateIncludePaths.Add(Path.Combine(ModuleDirectory, "Private"));
		PrivateIncludePaths.Add(Path.Combine(ModuleDirectory, "Private", "Core"));

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core",
			"CoreUObject",
			"Engine",                // UBlueprintFunctionLibrary; FCompactPose, FBoneContainer, FReferenceSkeleton
			"LiveLinkInterface",     // ILiveLinkSource, ILiveLinkClient, ULiveLinkSourceFactory/Settings, roles, frame/static data
			"LiveLinkAnimationCore", // ULiveLinkRemapAsset / ULiveLinkRetargetAsset (base of UKiFiveHumanoidRetargetAsset)
		});

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"Networking",            // FUdpSocketBuilder, FIPv4Address
			"Sockets",               // FSocket, ISocketSubsystem, FInternetAddr
		});
	}
}
