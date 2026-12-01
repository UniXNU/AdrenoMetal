// SPDX-License-Identifier: MIT
//! Metal capability answers from the runtime floor and translator's enabled profile.
use metal2vulkan::device::OpBits;
use metal2vulkan::metal::PixelFormat;
use metal2vulkan_runtime::Device;

pub const PRIVATE_COUNTS: &[&str] = &[
    "gpuCoreCount",
    "maxVertexAmplificationCount",
    "deviceLinearTextureAlignmentBytes",
    "linearTextureAlignmentBytes",
    "iosurfaceTextureAlignmentBytes",
    "iosurfaceReadOnlyTextureAlignmentBytes",
    "maxVertexBuffers",
    "maxFragmentBuffers",
    "maxComputeBuffers",
    "maxTileBuffers",
    "maxVertexTextures",
    "maxFragmentTextures",
    "maxComputeTextures",
    "maxTileTextures",
    "maxVertexSamplers",
    "maxFragmentSamplers",
    "maxComputeSamplers",
    "maxTileSamplers",
    "maxComputeLocalMemorySizes",
    "maxComputeThreadgroupMemory",
    "maxComputeThreadgroupMemoryAlignmentBytes",
    "maxPredicatedNestingDepth",
    "maxRasterizationRateLayerCount",
    "maxTextureWidth2D",
    "maxTextureHeight2D",
    "maxTextureLayers",
    "maxTotalComputeThreadsPerThreadgroup",
    "maxViewportCount",
];
pub const PRIVATE_FLAGS: &[&str] = &[
    "isFramebufferReadSupported",
    "isLargeMRTSupported",
    "isRGB10A2GammaSupported",
    "supportsBufferWithAddressRanges",
    "supportsBufferWithIOSurface",
    "supportsCommandBufferJump",
    "supportsComputeCompressedTextureWrite",
    "supportsConditionalLoadStore",
    "supportsDynamicAttributeStride",
    "supportsExtendedXR10Formats",
    "supportsFloat16BCubicFiltering",
    "supportsHeapWithAddressRanges",
    "supportsImageBlocks",
    "supportsMemoryOrderAtomics",
    "supportsNativeHardwareFP16",
    "supportsNonSquareTileShaders",
    "supportsProgrammableSamplePositions",
    "supportsResourceDetachBacking",
    "supportsSharedTextureHandles",
    "supportsSIMDReduction",
    "supportsSIMDShuffleAndFill",
    "supportsTexture2DMultisampleArray",
    "supportsTileShaders",
];

/// The row alignment a texture over an IOSurface plane needs. Core Image (`CIMetalTextureCreateFromPaddedIOSurface`) and
/// Metal's stride check refuse a surface whose rows are not a multiple of it, and `IOSurfaceCreate` and `CGBitmapContext`
/// align 8-bit four-channel rows to 16 or 32 bytes (SF Symbol rasterization: 72x52 at 288 bytes, 36x26 and 38x38 at 160).
/// The runtime's texture over a buffer takes any row pitch that is a whole number of texels: in place where the device's
/// linear image takes it, else its copy (`check_over`). Linear textures over buffers keep the device's linear alignment.
pub const IOSURFACE_ROW_ALIGNMENT: u64 = 16;

/// Controls whether macOS GPU families (Mac1=2001, Mac2=2002, Common3=3003) are advertised.
/// Enabled by default; set `METAL2VULKAN_MAC_FAMILY=0` (boot-arg `m2v-mac-family=0`) to withhold.
pub fn mac_family_enabled() -> bool {
    !matches!(std::env::var("METAL2VULKAN_MAC_FAMILY").as_deref(), Ok("0"))
}

pub fn supports_family(arg: u64, mac_family: bool) -> bool {
    [1001, 1002, 1003, 3001, 3002].contains(&arg)
        || (mac_family && [2001, 2002, 3003].contains(&arg))
}

/// The answers that need no device.
pub fn fixed_answer(selector: &str) -> Option<u64> {
    match selector {
        "iosurfaceTextureAlignmentBytes" | "iosurfaceReadOnlyTextureAlignmentBytes" => Some(IOSURFACE_ROW_ALIGNMENT),
        _ => None,
    }
}

/// Minimum Metal linear texture alignment in bytes.
pub const METAL_MIN_LINEAR_ALIGNMENT: u64 = 16;
/// Maximum linear texture row alignment advertised on iOS.
///
/// Turnip linear images on Adreno 830 align rows to 64 texels (256 B for BGRA8Unorm,
/// 512 B for RGBA16Float). iOS 26 QuartzCore validates linear texture alignment against
/// Apple iOS GPU bounds (<= 64 B) and skips compositing 64 B-aligned surfaces whose row
/// pitch is not a multiple of the advertised alignment (e.g. 1216x2688 BGRA8Unorm
/// bytesPerRow = 4864, where 4864 % 512 = 256 != 0). Runtime v2's `Buffer::new_texture`
/// (`check_over`) still checks the real hardware linear pitch internally, binding
/// hardware-aligned pitches in place and staging copies for tighter pitches.
pub const IOS_MAX_LINEAR_ALIGNMENT: u64 = 64;

/// Clamp a runtime-reported linear texture alignment for Metal capability queries.
pub fn clamp_linear_alignment(raw: u64, is_ios: bool) -> u64 {
    if is_ios {
        raw.clamp(METAL_MIN_LINEAR_ALIGNMENT, IOS_MAX_LINEAR_ALIGNMENT)
    } else {
        raw
    }
}

/// Effective linear texture alignment advertised to Metal clients for `format`.
pub fn linear_texture_alignment(device: &Device, format: PixelFormat) -> Result<u64, String> {
    let raw = device
        .minimum_linear_texture_alignment(format)
        .map_err(|e| format!("linear alignment: {e:?}"))?;
    Ok(clamp_linear_alignment(raw, cfg!(target_os = "ios")))
}

pub fn answer(device: &Device, selector: &str, arg: u64) -> Result<u64, String> {
    if let Some(value) = fixed_answer(selector) {
        return Ok(value);
    }
    let translator = device.translator();
    let p = translator.metal_properties();
    let profile = translator.profile();
    let l = profile.limits();
    let unsupported = || format!("runtime v2 has no device answer for {selector}");
    let narrow = |v| u32::try_from(v).map_err(|_| format!("device query argument {v} exceeds u32"));
    Ok(match selector {
        "gpuCoreCount" => 1,
        "maxVertexAmplificationCount" => 1,
        "maxThreadgroupMemoryLength" | "maxComputeThreadgroupMemory" => {
            device.max_threadgroup_memory_length() as u64
        }
        "argumentBuffersSupport" => device.argument_buffers_support().as_raw() as u64,
        "readWriteTextureSupport" => device.read_write_texture_support().as_raw() as u64,
        "maxColorAttachments" => l
            .max_color_attachments
            .min(l.max_fragment_output_attachments)
            .min(8) as u64,
        "minConstantBufferAlignmentBytes" => 4,
        "minimumLinearTextureAlignmentForPixelFormat:" => {
            let pf = PixelFormat::try_from(narrow(arg)?).map_err(|_| "invalid pixel format")?;
            linear_texture_alignment(device, pf)?
        }
        "deviceLinearReadOnlyTextureAlignmentBytes"
        | "deviceLinearTextureAlignmentBytes"
        | "linearTextureAlignmentBytes" => [
            PixelFormat::BGRA8Unorm,
            PixelFormat::RGBA8Unorm,
            PixelFormat::RGBA16Float,
        ]
        .into_iter()
        .try_fold(METAL_MIN_LINEAR_ALIGNMENT, |a, pf| {
            linear_texture_alignment(device, pf).map(|b| a.max(b))
        })?,
        "maxVertexBuffers"
        | "maxFragmentBuffers"
        | "maxComputeBuffers"
        | "maxComputeLocalMemorySizes" => 31,
        "maxVertexTextures" | "maxFragmentTextures" | "maxComputeTextures" => 128,
        "maxVertexSamplers" | "maxFragmentSamplers" | "maxComputeSamplers" => 16,
        "maxTileBuffers"
        | "maxTileTextures"
        | "maxTileSamplers"
        | "maxRasterizationRateLayerCount"
        | "maxPredicatedNestingDepth" => 0,
        "maxComputeThreadgroupMemoryAlignmentBytes" => 16,
        "maxTextureWidth2D" | "maxTextureHeight2D" => p.max_texture_dimension_2d as u64,
        "maxTextureLayers" => l.max_image_array_layers.min(2048) as u64,
        "maxTotalComputeThreadsPerThreadgroup" => p.max_total_threads_per_threadgroup as u64,
        "maxViewportCount" => {
            let raw = device.raw();
            // SAFETY: the runtime holds both handles for this call.
            unsafe {
                raw.instance
                    .get_physical_device_properties(raw.physical_device)
            }
            .limits
            .max_viewports
            .min(16) as u64
        }
        "areRasterOrderGroupsSupported" | "supportsRasterOrderGroups" => {
            profile.fragment().pixel_interlock as u64
        }
        "isDepth24Stencil8PixelFormatSupported" => p.supports_depth24_stencil8 as u64,
        "supports32BitFloatFiltering" => p.supports_32bit_float_filtering as u64,
        "supportsNativeHardwareFP16" => profile
            .enabled()
            .features
            .contains(&metal2vulkan::device::VkFeature::ShaderFloat16)
            as u64,
        "supportsTextureSampleCount:" => device.supports_texture_sample_count(narrow(arg)?) as u64,
        "supportsTexture2DMultisampleArray" => [2, 4]
            .into_iter()
            .any(|n| device.supports_texture_sample_count(n))
            as u64,
        "isLargeMRTSupported" => {
            (l.max_color_attachments
                .min(l.max_fragment_output_attachments)
                >= 8) as u64
        }
        "supportsSamplerReductionMode" => profile
            .enabled()
            .features
            .contains(&metal2vulkan::device::VkFeature::SamplerFilterMinmax)
            as u64,
        "supportsSIMDGroup" => (p.simd.kernel.cross_lane != OpBits::NONE) as u64,
        "supportsSIMDReduction" => p.simd.kernel.cross_lane.contains(OpBits::ARITHMETIC) as u64,
        "supportsSIMDShuffleAndFill" => (p.simd.kernel.cross_lane.contains(OpBits::SHUFFLE)
            && p.simd.kernel.cross_lane.contains(OpBits::SHUFFLE_RELATIVE))
            as u64,
        "supportsPrimitiveType:" => (arg <= 4) as u64,
        "supportsTextureWriteRoundingMode:" => {
            metal2vulkan::metal::TextureWriteRoundingMode::from_raw(arg).is_ok() as u64
        }
        "supportsVertexAmplificationCount:" => (arg == 1) as u64,
        // Keep the frontend's existing OS compatibility families, plus Mac1/Mac2/Common3 when enabled (m2v-mac-family=1).
        "supportsFamily:" => supports_family(arg, mac_family_enabled()) as u64,
        "isFramebufferReadSupported" => 1,
        "isRGB10A2GammaSupported"
        | "supportsMemorylessRenderTargets"
        | "supportsTileShaders"
        | "supportsImageBlocks"
        | "supportsNonSquareTileShaders"
        | "supportsYCBCRFormats12"
        | "supportsYCBCRPackedFormats12"
        | "supportsExtendedXR10Formats"
        | "supportsFloat16BCubicFiltering"
        | "areProgrammableSamplePositionsSupported"
        | "supportsProgrammableSamplePositions"
        | "supportsRasterizationRateMapWithLayerCount:"
        | "supportsCommandBufferJump"
        | "supportsComputeCompressedTextureWrite"
        | "supportsConditionalLoadStore"
        | "supportsDynamicAttributeStride"
        | "supportsMemoryOrderAtomics"
        | "supportsResourceDetachBacking"
        | "supportsSharedTextureHandles"
        | "supportsBufferWithAddressRanges"
        | "supportsBufferWithIOSurface"
        | "supportsHeapWithAddressRanges" => 0,
        _ => return Err(unsupported()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iosurface_row_alignment_is_16_and_linear_alignment_stays_the_runtimes() {
        assert_eq!(fixed_answer("iosurfaceTextureAlignmentBytes"), Some(16));
        assert_eq!(fixed_answer("iosurfaceReadOnlyTextureAlignmentBytes"), Some(16));
        assert_eq!(IOSURFACE_ROW_ALIGNMENT, 16);
        for linear in [
            "linearTextureAlignmentBytes",
            "deviceLinearTextureAlignmentBytes",
            "deviceLinearReadOnlyTextureAlignmentBytes",
            "minimumLinearTextureAlignmentForPixelFormat:",
        ] {
            assert_eq!(fixed_answer(linear), None, "{linear}");
        }
    }

    #[test]
    fn mac_family_toggle_controls_mac_and_common3_families() {
        for base in [1001, 1002, 1003, 3001, 3002] {
            assert!(supports_family(base, false), "base family {base}");
            assert!(supports_family(base, true), "base family {base}");
        }
        for mac in [2001, 2002, 3003] {
            assert!(!supports_family(mac, false), "mac family {mac} withheld");
            assert!(supports_family(mac, true), "mac family {mac} enabled");
        }
        for unsupported in [1004, 1005, 1009, 5001] {
            assert!(!supports_family(unsupported, true), "family {unsupported} must stay off");
        }
    }

    #[test]
    fn every_registered_selector_has_a_match_arm_in_answer() {
        let source = include_str!("NativeMetalCapabilities.rs");
        let answer_body = source
            .split("pub fn answer(")
            .nth(1)
            .expect("answer function body");
        let answer_body = answer_body
            .split("#[cfg(test)]")
            .next()
            .expect("answer before tests");
        let mut missing = Vec::new();
        for selector in PRIVATE_COUNTS
            .iter()
            .chain(PRIVATE_FLAGS.iter())
            .copied()
            .chain(crate::objects::PUBLIC_ANSWERS.iter().map(|(s, _)| *s))
        {
            let needle = format!("\"{selector}\"");
            if fixed_answer(selector).is_none() && !answer_body.contains(&needle) {
                missing.push(selector);
            }
        }
        assert!(
            missing.is_empty(),
            "registered selectors missing from capabilities::answer: {missing:?}"
        );
    }

    #[test]
    fn ios_linear_alignment_clamps_wide_driver_pitches_while_preserving_non_ios() {
        // Non-iOS (macOS) preserves the runtime/driver pitch alignment unchanged.
        assert_eq!(clamp_linear_alignment(512, false), 512);
        assert_eq!(clamp_linear_alignment(256, false), 256);
        assert_eq!(clamp_linear_alignment(64, false), 64);
        assert_eq!(clamp_linear_alignment(16, false), 16);

        // iOS clamps into [16, 64] so 64 B-aligned surfaces (e.g. 1216x2688 BGRA8Unorm
        // bytesPerRow = 4864, where 4864 % 512 == 256 != 0) pass QuartzCore alignment checks.
        assert_eq!(clamp_linear_alignment(512, true), 64);
        assert_eq!(clamp_linear_alignment(256, true), 64);
        assert_eq!(clamp_linear_alignment(64, true), 64);
        assert_eq!(clamp_linear_alignment(32, true), 32);
        assert_eq!(clamp_linear_alignment(16, true), 16);
        assert_eq!(clamp_linear_alignment(4, true), 16);

        let display_bpr: u64 = 1216 * 4; // 4864
        assert_ne!(display_bpr % 512, 0);
        assert_eq!(display_bpr % clamp_linear_alignment(512, true), 0);
    }
}
