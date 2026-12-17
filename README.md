# AdrenoMetal

> **Deprecated / Legacy Fallback:** Active UniXNU ports should use [UniXNU/NativeMetal](https://github.com/UniXNU/NativeMetal) (direct AIR -> NIR -> IR3 -> PM4) instead of this legacy `metal2vulkan` + Turnip bridge. This repository is kept only as an opt-in fallback (`--gpu-backend m2v`) and historical reference.

Metal frontend translating Apple Metal through `UniXNU/metal2vulkan` and Mesa Turnip (`bridge/patches/` carries 15 runtime patches `0001` through `0096`).

Build and interface details: [documentation](https://unixnu.com/drivers/adreno-metal). Component sources and dependencies: [catalog](https://unixnu.com/reference/components).
