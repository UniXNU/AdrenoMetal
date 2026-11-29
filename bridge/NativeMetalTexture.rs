// SPDX-License-Identifier: MIT
//! Metal texture metadata and ownership over runtime-v2 images and buffer views.

use crate::resources::{Buffer, PurgeableState, ResourceOptions, StorageMode};
use metal2vulkan::metal::{PixelFormat, TextureSwizzleChannels, TextureType, TextureUsage};
use metal2vulkan_runtime as rt;
use std::ops::{Deref, Range};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

#[derive(Clone, Debug)]
pub struct TextureDescriptor {
    pub texture_type: TextureType,
    pub pixel_format: PixelFormat,
    pub width: u64,
    pub height: u64,
    pub depth: u64,
    pub mipmap_level_count: u64,
    pub sample_count: u64,
    pub array_length: u64,
    pub usage: TextureUsage,
    pub resource_options: ResourceOptions,
    pub rotation: u64,
    pub framebuffer_only: bool,
    pub is_drawable: bool,
    pub swizzle: TextureSwizzleChannels,
    pub allow_gpu_optimized_contents: bool,
}
impl Default for TextureDescriptor {
    fn default() -> Self {
        Self {
            texture_type: TextureType::Type2D,
            pixel_format: PixelFormat::RGBA8Unorm,
            width: 1,
            height: 1,
            depth: 1,
            mipmap_level_count: 1,
            sample_count: 1,
            array_length: 1,
            usage: TextureUsage::SHADER_READ,
            resource_options: ResourceOptions::shared(),
            rotation: 0,
            framebuffer_only: false,
            is_drawable: false,
            swizzle: TextureSwizzleChannels {
                red: metal2vulkan::metal::TextureSwizzle::Red,
                green: metal2vulkan::metal::TextureSwizzle::Green,
                blue: metal2vulkan::metal::TextureSwizzle::Blue,
                alpha: metal2vulkan::metal::TextureSwizzle::Alpha,
            },
            allow_gpu_optimized_contents: true,
        }
    }
}
impl TextureDescriptor {
    pub fn texture_2d(pixel_format: PixelFormat, width: u64, height: u64, mipmapped: bool) -> Self {
        let levels = if mipmapped {
            u64::BITS - width.max(height).leading_zeros()
        } else {
            1
        };
        Self {
            pixel_format,
            width,
            height,
            mipmap_level_count: levels as u64,
            ..Self::default()
        }
    }
    pub fn runtime(&self) -> Result<rt::TextureDescriptor, String> {
        if self.rotation != 0 {
            return Err("texture rotation needs the consumer's coordinate transform".into());
        }
        let narrow =
            |value| u32::try_from(value).map_err(|_| "texture dimension exceeds u32".to_owned());
        let mut d = rt::TextureDescriptor::new(
            self.texture_type,
            self.pixel_format,
            narrow(self.width)?,
            narrow(self.height)?,
        );
        d.depth = narrow(self.depth)?;
        d.mipmap_level_count = narrow(self.mipmap_level_count)?;
        d.sample_count = narrow(self.sample_count)?;
        d.array_length = narrow(self.array_length)?;
        d.usage = if metal2vulkan::metal::format::block_extent(self.pixel_format).is_some()
            && self.usage.contains(TextureUsage::SHADER_READ)
            && !self.usage.contains(TextureUsage::SHADER_WRITE) {
            // Unity's common texture allocator adds RenderTarget even to ASTC assets.
            // Keep its Metal metadata, but make only the native compressed sampling image.
            // Actual attachment use is refused by the runtime descriptor's usage check.
            self.usage & (TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW)
        } else { self.usage };
        d.swizzle = self.swizzle;
        // Upstream runtime v2 refuses StorageMode::Memoryless (Gap::MemorylessTexture).
        // Back memoryless descriptors with pooled Private storage while preserving Memoryless
        // in Metal metadata; Private still refuses CPU get_bytes/replace_region access.
        d.storage_mode = match self.resource_options.storage_mode() {
            StorageMode::Shared => rt::StorageMode::Shared,
            StorageMode::Managed => rt::StorageMode::Managed,
            StorageMode::Private | StorageMode::Memoryless => rt::StorageMode::Private,
        };
        Ok(d)
    }
}

#[derive(Clone)]
pub struct Texture {
    raw: Option<rt::Texture>,
    logical: Option<Arc<Mutex<Logical>>>,
    packed: bool,
    descriptor: TextureDescriptor,
    device: rt::Device,
    state: Arc<AtomicU64>,
    lease: Option<Arc<crate::heap::Lease>>,
    pub(crate) ownership: Arc<crate::ownership::Ownership>,
    backing_size: u64,
    backing: Arc<crate::ownership::Ownership>,
    ycbcr: Option<Arc<crate::ycbcr::YCbCrRefresh>>,
}
impl Deref for Texture {
    type Target = rt::Texture;
    fn deref(&self) -> &rt::Texture {
        self.raw.as_ref().expect("logical texture must be resolved before GPU use")
    }
}
fn shared_storage_enabled()->bool {
    static VALUE:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *VALUE.get_or_init(||std::env::var("NATIVE_METAL_DS_SHARED").as_deref()==Ok("1"))
}
struct Logical {
    current: Option<Texture>,
}
impl Texture {
    pub(crate) fn allocate_logical(device: &rt::Device, descriptor: &TextureDescriptor) -> Result<Self,String> {
        let eligible=matches!(descriptor.pixel_format,PixelFormat::Depth32Float|PixelFormat::Stencil8)
            && descriptor.texture_type==TextureType::Type2D && descriptor.depth==1
            && descriptor.array_length==1 && descriptor.mipmap_level_count==1 && descriptor.sample_count==1
            && matches!(descriptor.resource_options.storage_mode(),StorageMode::Private)
            && descriptor.usage.contains(TextureUsage::RENDER_TARGET)
            && !descriptor.usage.contains(TextureUsage::SHADER_WRITE)
            && descriptor.swizzle==TextureSwizzleChannels::DEFAULT && !descriptor.is_drawable
            && shared_storage_enabled();
        if !eligible {return Self::allocate(device,descriptor);}
        let runtime=descriptor.runtime()?;
        // Preserve newTexture's validation before returning a deferred handle. A
        // dedicated-only format retains the ordinary allocation/refusal path.
        let backing_size=match device.heap_texture_size_and_align(&runtime) {
            Ok(size)=>size.size,
            Err(_)=>return Self::allocate(device,descriptor),
        };
        Ok(Self {raw:None,logical:Some(Arc::new(Mutex::new(Logical{current:None}))),packed:false,
            descriptor:descriptor.clone(),device:device.clone(),state:Arc::new(AtomicU64::new(2)),lease:None,
            ownership:crate::ownership::Ownership::new(vec![]),backing_size,
            backing:crate::ownership::Ownership::new(vec![]),ycbcr:None})
    }
    /// An immutable physical generation for this call. Old generations and descriptor
    /// grants are retained by recorded commands. First use fixes the storage for this allocation.
    pub(crate) fn snapshot(&self)->Result<Option<Self>,String> {
        if self.raw.is_some() {return Ok(None);}
        let Some(logical)=&self.logical else{return Ok(None)};
        let mut state=logical.lock().unwrap_or_else(|e|e.into_inner());
        if state.current.is_none() {state.current=Some(Self::allocate(&self.device,&self.descriptor)?);}
        let mut current=state.current.as_ref().unwrap().clone();
        current.logical=Some(logical.clone());current.state=self.state.clone();
        Ok(Some(current))
    }
    pub(crate) fn packed_attachment(&self)->bool {self.packed}
    /// The first paired pass chooses immutable common storage. Fresh runtime images
    /// read zero, so initial Load and partial Clear also require no migration.
    /// Locks are address ordered; an existing placement is kept until the allocation is discarded.
    pub(crate) fn share_fresh_pair(depth:&Self,stencil:&Self)->Result<Option<(Self,Self)>,String> {
        let (Some(d),Some(s))=(&depth.logical,&stencil.logical) else{return Ok(None)};
        if !std::ptr::eq(depth.device.raw().device,stencil.device.raw().device) {return Err("shared depth/stencil textures belong to different devices".into());}
        if Arc::ptr_eq(d,s) || depth.pixel_format()!=PixelFormat::Depth32Float || stencil.pixel_format()!=PixelFormat::Stencil8
            || depth.width()!=stencil.width() || depth.height()!=stencil.height() {return Ok(None);}
        let install=|ds:&mut Logical,ss:&mut Logical|->Result<Option<(Self,Self)>,String> {
            let snapshots=|d:&Texture,s:&Texture| {let mut d=d.clone();let mut s=s.clone();d.logical=depth.logical.clone();s.logical=stencil.logical.clone();Some((d,s))};
            if let (Some(d),Some(s))=(&ds.current,&ss.current) {
                if d.packed && s.packed && d.backing_identity()==s.backing_identity() {return Ok(snapshots(d,s));}
            }
            // A placement becomes immutable at first GPU/descriptor use. Rebinding an
            // already recorded texture would make command-buffer submission order select
            // different logical contents, especially across queues and changed partners.
            if ds.current.is_some()||ss.current.is_some(){return Ok(None);}
            let mut desc=depth.descriptor.clone();desc.pixel_format=PixelFormat::Depth32FloatStencil8;
            desc.usage|=TextureUsage::SHADER_READ|TextureUsage::PIXEL_FORMAT_VIEW;
            let root=Self::allocate(&depth.device,&desc)?;
            let make=|logical:&Self,format|->Result<Self,String> {
                let index=crate::ownership::reserve(&depth.device,rt::IndexClass::Texture)?;
                let raw=(&*root).new_texture_view(format,TextureType::Type2D,0..1,0..1,Some(index.index()))
                    .map_err(|e|format!("shared depth/stencil aspect view: {e:?}"))?;
                Ok(Self {raw:Some(raw),logical:None,packed:true,descriptor:logical.descriptor.clone(),device:logical.device.clone(),
                    state:logical.state.clone(),lease:None,ownership:crate::ownership::Ownership::new(vec![index.owner(),root.ownership.clone()]),
                    backing_size:root.backing_size,backing:root.backing.clone(),ycbcr:None})
            };
            let d=make(depth,PixelFormat::Depth32Float)?;
            let s=make(stencil,PixelFormat::X32Stencil8)?;
            let pair=snapshots(&d,&s);ds.current=Some(d);ss.current=Some(s);Ok(pair)
        };
        if (Arc::as_ptr(d) as usize)<(Arc::as_ptr(s) as usize) {
            install(&mut d.lock().unwrap_or_else(|e|e.into_inner()),&mut s.lock().unwrap_or_else(|e|e.into_inner()))
        } else {let mut ss=s.lock().unwrap_or_else(|e|e.into_inner());let mut ds=d.lock().unwrap_or_else(|e|e.into_inner());install(&mut ds,&mut ss)}
    }

    pub(crate) fn continuation_eligible(&self) -> bool {
        // Imported/buffer-backed/heap placements can alias storage through another handle.
        // Owned images and their views are observed at the command-buffer encoder boundaries.
        self.lease.is_none() && self.backing.0.is_empty() && self.ycbcr.is_none()
    }
    pub(crate) fn backing_identity(&self) -> usize {
        Arc::as_ptr(&self.backing) as usize
    }
    pub(crate) fn device(&self) -> &rt::Device {
        &self.device
    }

    pub(crate) fn placed(
        raw: rt::Texture,
        descriptor: TextureDescriptor,
        device: rt::Device,
        lease: Arc<crate::heap::Lease>,
        index: Option<crate::ownership::Reservation>,
        backing_size: u64,
    ) -> Self {
        let backing = crate::ownership::Ownership::new(vec![lease.clone()]);
        let mut owners: Vec<crate::ownership::Owner> = vec![backing.clone()];
        if let Some(index) = index {
            owners.push(index.owner());
        }
        Self {
            raw: Some(raw), logical: None, packed: false,
            descriptor,
            device,
            state: Arc::new(AtomicU64::new(2)),
            ownership: crate::ownership::Ownership::new(owners),
            backing,
            backing_size,
            lease: Some(lease),
            ycbcr: None,
        }
    }
    pub fn make_aliasable(&self) -> Result<(), String> {
        if let Some(lease) = &self.lease {
            lease.make_aliasable();
        }
        Ok(())
    }
    pub fn is_aliasable(&self) -> bool {
        self.lease
            .as_ref()
            .is_some_and(|lease| lease.is_aliasable())
    }
    pub fn allocate(device: &rt::Device, descriptor: &TextureDescriptor) -> Result<Self, String> {
        let runtime = descriptor.runtime()?;
        let index = if texture_needs_index(runtime.pixel_format, runtime.usage) {
            Some(crate::ownership::reserve(device, rt::IndexClass::Texture)?)
        } else {
            None
        };
        let raw = device
            .new_texture(&runtime, index.as_ref().map(|r| r.index()))
            .map_err(|e| format!("texture: {e:?}"))?;
        let owners = index.into_iter().map(|r| r.owner()).collect();
        Ok(Self {
            raw: Some(raw), logical: None, packed: false,
            descriptor: descriptor.clone(),
            device: device.clone(),
            state: Arc::new(AtomicU64::new(2)),
            ownership: crate::ownership::Ownership::new(owners),
            backing: crate::ownership::Ownership::new(vec![]),
            backing_size: allocation_size(device, descriptor),
            lease: None,
            ycbcr: None,
        })
    }
    pub(crate) fn allocate_ycbcr_target(
        device: &rt::Device,
        descriptor: &TextureDescriptor,
    ) -> Result<(rt::Texture, Arc<crate::ownership::Ownership>, u64), String> {
        let mut backing_desc = TextureDescriptor::texture_2d(
            crate::ycbcr::backing_format_for(descriptor.pixel_format),
            descriptor.width,
            descriptor.height,
            false,
        );
        backing_desc.resource_options = ResourceOptions::private();
        backing_desc.usage = TextureUsage::SHADER_READ
            | TextureUsage::SHADER_WRITE
            | (descriptor.usage & TextureUsage::PIXEL_FORMAT_VIEW);
        let index = crate::ownership::reserve(device, rt::IndexClass::Texture)?;
        let raw = device
            .new_texture(&backing_desc.runtime()?, Some(index.index()))
            .map_err(|e| format!("ycbcr backing texture: {e:?}"))?;
        let backing_size = allocation_size(device, &backing_desc);
        let ownership = crate::ownership::Ownership::new(vec![index.owner()]);
        Ok((raw, ownership, backing_size))
    }

    pub(crate) fn from_ycbcr_backing(
        device: &rt::Device,
        descriptor: &TextureDescriptor,
        raw: rt::Texture,
        ownership: Arc<crate::ownership::Ownership>,
        backing_size: u64,
        ycbcr: Arc<crate::ycbcr::YCbCrRefresh>,
    ) -> Self {
        let mut reported = descriptor.clone();
        reported.swizzle = TextureSwizzleChannels::DEFAULT;
        Self {
            raw: Some(raw), logical: None, packed: false,
            descriptor: reported,
            device: device.clone(),
            state: Arc::new(AtomicU64::new(2)),
            backing: ownership.clone(),
            ownership,
            backing_size,
            lease: None,
            ycbcr: Some(ycbcr),
        }
    }

    pub fn refresh_ycbcr_for_use(&self, use_tag: u64) -> Result<(), String> {
        if let Some(ref ycbcr) = self.ycbcr {
            ycbcr.refresh_for_use(use_tag)?;
        }
        Ok(())
    }
    pub fn over_buffer(
        buffer: &Buffer,
        descriptor: &TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> Result<Self, String> {
        let device = buffer.device();
        let runtime = descriptor.runtime()?;
        let index = if texture_needs_index(runtime.pixel_format, runtime.usage) {
            Some(crate::ownership::reserve(device, rt::IndexClass::Texture)?)
        } else {
            None
        };
        let raw = (**buffer)
            .new_texture(
                &runtime,
                index.as_ref().map(|r| r.index()),
                offset,
                bytes_per_row,
            )
            .map_err(|e| format!("texture over buffer: {e:?}"))?;
        let mut owners: Vec<crate::ownership::Owner> = Vec::with_capacity(2);
        if let Some(index) = index {
            owners.push(index.owner());
        }
        owners.push(buffer.ownership.clone());
        Ok(Self {
            raw: Some(raw), logical: None, packed: false,
            descriptor: descriptor.clone(),
            device: device.clone(),
            state: Arc::new(AtomicU64::new(2)),
            ownership: crate::ownership::Ownership::new(owners),
            backing_size: buffer.length(),
            backing: crate::ownership::Ownership::new(vec![buffer.ownership.clone()]),
            lease: None,
            ycbcr: None,
        })
    }
    pub fn new_texture_view(&self, format: PixelFormat) -> Result<Self, String> {
        let d = (**self).descriptor();
        let layers = if matches!(d.texture_type, TextureType::Cube | TextureType::CubeArray) {
            d.array_length
                .checked_mul(6)
                .ok_or("texture slice count overflow")?
        } else {
            d.array_length
        };
        self.new_texture_view_with_levels_slices(
            format,
            d.texture_type,
            0..d.mipmap_level_count as u64,
            0..layers as u64,
        )
    }
    pub fn new_texture_view_with_levels_slices(
        &self,
        format: PixelFormat,
        kind: TextureType,
        levels: Range<u64>,
        slices: Range<u64>,
    ) -> Result<Self, String> {
        self.new_texture_view_with_swizzle(format, kind, levels, slices, self.descriptor.swizzle)
    }
    pub fn new_texture_view_with_swizzle(
        &self,
        format: PixelFormat,
        kind: TextureType,
        levels: Range<u64>,
        slices: Range<u64>,
        swizzle: TextureSwizzleChannels,
    ) -> Result<Self, String> {
        if let Some(ref ycbcr) = self.ycbcr {
            if format != self.descriptor.pixel_format && crate::ycbcr::is_ycbcr_pixel_format(format)
            {
                if kind != TextureType::Type2D || levels != (0..1) || slices != (0..1) {
                    return Err("YCbCr sibling views require whole single-level 2D range".into());
                }
                let mut view_desc = self.descriptor.clone();
                view_desc.pixel_format = format;
                view_desc.swizzle = swizzle;
                return ycbcr.source().convert(&view_desc);
            }
        }
        let runtime_format = if self.packed && format == PixelFormat::Stencil8 {
            PixelFormat::X32Stencil8
        } else if self.ycbcr.is_some() && format == self.descriptor.pixel_format {
            (**self).descriptor().pixel_format
        } else {
            format
        };
        let narrow = |v| u32::try_from(v).map_err(|_| "texture view range exceeds u32".to_owned());
        let index = if texture_needs_index(runtime_format, (**self).descriptor().usage) {
            Some(crate::ownership::reserve(&self.device, rt::IndexClass::Texture)?)
        } else {
            None
        };
        let raw = self
            .deref()
            .new_texture_view_with_swizzle(
                runtime_format,
                kind,
                narrow(levels.start)?..narrow(levels.end)?,
                narrow(slices.start)?..narrow(slices.end)?,
                swizzle,
                index.as_ref().map(|r| r.index()),
            )
            .map_err(|e| format!("texture view: {e:?}"))?;
        let runtime = raw.descriptor();
        let mut descriptor = self.descriptor.clone();
        descriptor.texture_type = runtime.texture_type;
        descriptor.pixel_format = if self.packed || (self.ycbcr.is_some() && format == self.descriptor.pixel_format)
        {
            format
        } else {
            runtime.pixel_format
        };
        descriptor.width = runtime.width as u64;
        descriptor.height = runtime.height as u64;
        descriptor.depth = runtime.depth as u64;
        descriptor.array_length = runtime.array_length as u64;
        descriptor.mipmap_level_count = runtime.mipmap_level_count as u64;
        descriptor.swizzle = runtime.swizzle;
        let mut owners: Vec<crate::ownership::Owner> = Vec::with_capacity(2);
        if let Some(index) = index {
            owners.push(index.owner());
        }
        owners.push(self.backing.clone());
        // Runtime views retain their parent texture. Keep the parent's consumer
        // descriptor grants too, including the common D32S8 root's hidden index.
        owners.push(self.ownership.clone());
        Ok(Self {
            raw: Some(raw), logical: None, packed: self.packed,
            descriptor,
            device: self.device.clone(),
            state: self.state.clone(),
            ownership: crate::ownership::Ownership::new(owners),
            backing: self.backing.clone(),
            backing_size: self.backing_size,
            lease: self.lease.clone(),
            ycbcr: self.ycbcr.clone(),
        })
    }
    pub fn texture_type(&self) -> TextureType {
        self.descriptor.texture_type
    }
    pub fn pixel_format(&self) -> PixelFormat {
        self.descriptor.pixel_format
    }
    pub fn width(&self) -> u64 {
        self.descriptor.width
    }
    pub fn height(&self) -> u64 {
        self.descriptor.height
    }
    pub fn depth(&self) -> u64 {
        self.descriptor.depth
    }
    pub fn mipmap_level_count(&self) -> u64 {
        self.descriptor.mipmap_level_count
    }
    pub fn sample_count(&self) -> u64 {
        self.descriptor.sample_count
    }
    pub fn array_length(&self) -> u64 {
        self.descriptor.array_length
    }
    pub fn usage(&self) -> TextureUsage {
        self.descriptor.usage
    }
    pub fn resource_options(&self) -> ResourceOptions {
        self.descriptor.resource_options
    }
    pub fn rotation(&self) -> u64 {
        self.descriptor.rotation
    }
    pub fn framebuffer_only(&self) -> bool {
        self.descriptor.framebuffer_only
    }
    pub fn is_drawable(&self) -> bool {
        self.descriptor.is_drawable
    }
    pub fn swizzle(&self) -> TextureSwizzleChannels {
        self.descriptor.swizzle
    }
    pub fn allow_gpu_optimized_contents(&self) -> bool {
        self.descriptor.allow_gpu_optimized_contents
    }
    pub fn set_purgeable_state(&self, state: PurgeableState) -> Result<PurgeableState, String> {
        let previous = self.state.load(Ordering::Relaxed);
        if state != PurgeableState::KeepCurrent {
            self.state.store(state.raw(), Ordering::Relaxed);
        }
        PurgeableState::from_raw(previous)
    }
    /// Placement requirement for purge accounting; physical pool residency comes from runtime gauges.
    pub fn backing_allocation_size(&self) -> u64 {
        self.backing_size
    }
}
impl Buffer {
    pub fn new_texture(
        &self,
        descriptor: &TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> Result<Texture, String> {
        Texture::over_buffer(self, descriptor, offset, bytes_per_row)
    }
}

fn allocation_size(device: &rt::Device, descriptor: &TextureDescriptor) -> u64 {
    if let Ok(size) = descriptor.runtime().and_then(|d| device.heap_texture_size_and_align(&d).map_err(|e| format!("{e:?}"))) { return size.size; }
    // Dedicated-only images remain supported; estimate purge bytes from public level metadata.
    let layers = descriptor.array_length.saturating_mul(if matches!(descriptor.texture_type, TextureType::Cube | TextureType::CubeArray) { 6 } else { 1 });
    (0..descriptor.mipmap_level_count).map(|level| device.texture_level_info(&rt::TextureLevelQuery {
        pixel_format: descriptor.pixel_format.as_raw() as u64, width: descriptor.width, height: descriptor.height,
        depth: descriptor.depth, array_length: layers, level, planes: 0,
    }).bytes.saturating_mul(descriptor.sample_count)).fold(0, u64::saturating_add)
}

/// Matches `metal2vulkan-runtime` texture reachability (`reached(pf, effective_usage)`):
/// empty usage (`MTLTextureUsageUnknown`) expands to `SHADER_READ | SHADER_WRITE | RENDER_TARGET | PIXEL_FORMAT_VIEW`,
/// and depth/stencil render-target-only textures take no descriptor-set index.
pub(crate) fn texture_needs_index(pixel_format: PixelFormat, usage: TextureUsage) -> bool {
    let effective = if usage.is_empty() {
        TextureUsage::SHADER_READ
            | TextureUsage::SHADER_WRITE
            | TextureUsage::RENDER_TARGET
            | TextureUsage::PIXEL_FORMAT_VIEW
    } else {
        usage
    };
    effective.intersects(TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE)
        || (effective.contains(TextureUsage::RENDER_TARGET)
            && !metal2vulkan::metal::format::is_depth_stencil(pixel_format))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressed_assets_keep_metadata_but_omit_unusable_attachment_allocation() {
        for format in [PixelFormat::ASTC6x6LDR, PixelFormat::ASTC6x6SRGB, PixelFormat::BC1RGBA] {
            let mut d = TextureDescriptor::texture_2d(format, 32, 32, false);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET | TextureUsage::PIXEL_FORMAT_VIEW;
            let runtime = d.runtime().unwrap();
            assert_eq!(runtime.usage, TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW);
            assert!(d.usage.contains(TextureUsage::RENDER_TARGET));
            d.usage |= TextureUsage::SHADER_WRITE;
            assert_eq!(d.runtime().unwrap().usage, d.usage);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device supporting BC1"]
    fn gpu_compressed_sampling_asset_preserves_block_bytes_and_refuses_real_attachment_use() {
        let cache = std::env::temp_dir().join(format!("nmb-compressed-{}", std::process::id()));
        std::fs::create_dir_all(&cache).unwrap();
        let (device, registry) = crate::open(c"libvulkan.so.1",
            &std::ffi::CString::new(cache.to_str().unwrap()).unwrap()).unwrap();
        let mut d = TextureDescriptor::texture_2d(PixelFormat::BC1RGBA, 8, 8, false);
        d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
        let texture = Texture::allocate(&device, &d).unwrap();
        assert_eq!(texture.usage(), d.usage);
        assert_eq!((&*texture).descriptor().usage, TextureUsage::SHADER_READ);
        let region = rt::Region {origin:[0;3],size:[8,8,1]};
        let bytes:Vec<u8> = (0..32).map(|i| (i*7+3) as u8).collect();
        texture.replace_region(region,0,0,rt::HostBytes::from(&bytes[..]),16,32).unwrap();
        let mut read=vec![0u8;32];
        texture.get_bytes(&mut read,16,32,region,0,0).unwrap();
        assert_eq!(read,bytes);
        let queue=device.new_command_queue(4).unwrap();
        let command=queue.command_buffer().unwrap();
        let mut pass=rt::RenderPassDescriptor::default();
        pass.color_attachments[0].texture=Some((*texture).clone());
        assert!(command.render_command_encoder(&pass).is_err());
        drop((command,pass,queue,texture,registry,device));
        let _=std::fs::remove_dir_all(cache);
    }

    #[test]
    fn memoryless_descriptor_maps_to_private_runtime_storage() {
        let mut desc = TextureDescriptor::texture_2d(PixelFormat::RG16Float, 46, 46, false);
        desc.resource_options = ResourceOptions::from_raw(3 << 4).unwrap();
        desc.usage = TextureUsage::RENDER_TARGET;
        assert_eq!(desc.resource_options.storage_mode(), StorageMode::Memoryless);
        let runtime = desc.runtime().unwrap();
        assert_eq!(runtime.storage_mode, rt::StorageMode::Private);
    }

    #[test]
    fn depth_stencil_render_target_only_takes_no_texture_index() {
        for pf in [
            PixelFormat::Depth32FloatStencil8,
            PixelFormat::Depth32Float,
            PixelFormat::Depth16Unorm,
            PixelFormat::Stencil8,
            PixelFormat::Depth24UnormStencil8,
            PixelFormat::X32Stencil8,
            PixelFormat::X24Stencil8,
        ] {
            assert!(!texture_needs_index(pf, TextureUsage::RENDER_TARGET), "{pf:?}");
            assert!(
                !texture_needs_index(pf, TextureUsage::RENDER_TARGET | TextureUsage::PIXEL_FORMAT_VIEW),
                "{pf:?}"
            );
            assert!(
                texture_needs_index(pf, TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ),
                "{pf:?}"
            );
            assert!(texture_needs_index(pf, TextureUsage::empty()), "{pf:?}");
        }
    }

    #[test]
    fn colour_render_target_and_shader_usages_require_texture_index() {
        for pf in [PixelFormat::BGRA8Unorm, PixelFormat::RGBA16Float, PixelFormat::RG16Float] {
            assert!(texture_needs_index(pf, TextureUsage::RENDER_TARGET), "{pf:?}");
            assert!(texture_needs_index(pf, TextureUsage::SHADER_READ), "{pf:?}");
            assert!(texture_needs_index(pf, TextureUsage::SHADER_WRITE), "{pf:?}");
            assert!(texture_needs_index(pf, TextureUsage::empty()), "{pf:?}");
            assert!(!texture_needs_index(pf, TextureUsage::PIXEL_FORMAT_VIEW), "{pf:?}");
        }
    }
}
