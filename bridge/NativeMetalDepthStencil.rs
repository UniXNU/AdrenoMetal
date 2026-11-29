// SPDX-License-Identifier: MIT
//! Separate Metal depth/stencil attachments over one Vulkan depth/stencil image.
//! GPU plane copies preserve the original textures; no CPU mapping or format reinterpretation.

use crate::resources::{Buffer, ResourceOptions};
use crate::texture::{Texture, TextureDescriptor};
use metal2vulkan::metal::{PixelFormat as P, TextureType, TextureUsage};
use metal2vulkan::pipeline::RenderPipelineDescriptor;
use metal2vulkan_runtime as rt;
use std::sync::{Arc, Mutex};

fn error(what: &'static str) -> impl FnOnce(rt::Error) -> String {
    move |e| format!("separate depth/stencil {what}: {e:?}")
}

fn pair(depth: P, stencil: P) -> bool {
    matches!(depth, P::Depth32Float | P::Depth32FloatStencil8)
        && matches!(stencil, P::Stencil8 | P::X32Stencil8 | P::Depth32FloatStencil8)
}

pub fn normalize_pipeline(d: &mut RenderPipelineDescriptor) {
    if matches!((d.depth_format, d.stencil_format), (Some(a), Some(b)) if a != b && pair(a,b)) {
        d.depth_format = Some(P::Depth32FloatStencil8);
        d.stencil_format = Some(P::Depth32FloatStencil8);
    }
}

#[derive(Default)]
pub struct Pool(Mutex<Vec<Arc<Scratch>>>);

struct Scratch {
    size: [u32; 2],
    packed: Texture,
    stencil_view: rt::Texture,
    _stencil_index: crate::ownership::Reservation,
    depth_bytes: Buffer,
    stencil_bytes: Buffer,
    depth_layout: rt::BufferLayout,
    stencil_layout: rt::BufferLayout,
}

impl Scratch {
    fn new(device: &rt::Device, size: [u32; 2]) -> Result<Self, String> {
        let mut d = TextureDescriptor::texture_2d(P::Depth32FloatStencil8, size[0] as u64, size[1] as u64, false);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW;
        d.resource_options = ResourceOptions::private();
        let packed = Texture::allocate(device, &d)?;
        let index = crate::ownership::reserve(device, rt::IndexClass::Texture)?;
        let stencil_view = (&*packed).new_texture_view(P::X32Stencil8, TextureType::Type2D, 0..1, 0..1, Some(index.index()))
            .map_err(error("stencil view"))?;
        let layout = |bpp: u64| rt::BufferLayout {
            bytes_per_row: ((size[0] as u64 * bpp + 255) / 256) * 256,
            ..rt::BufferLayout::default()
        };
        let depth_layout = layout(4);
        let stencil_layout = layout(1);
        let depth_bytes = Buffer::allocate(device, depth_layout.bytes_per_row * size[1] as u64, ResourceOptions::private(), None)?;
        let stencil_bytes = Buffer::allocate(device, stencil_layout.bytes_per_row * size[1] as u64, ResourceOptions::private(), None)?;
        Ok(Self { size, packed, stencil_view, _stencil_index: index,
            depth_bytes, stencil_bytes, depth_layout, stencil_layout })
    }
}

impl Pool {
    fn take(&self, device: &rt::Device, size: [u32; 2]) -> Result<Arc<Scratch>, String> {
        let mut cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = cache.iter().position(|entry| entry.size == size) {
            let entry = cache.remove(at);
            cache.push(entry.clone());
            return Ok(entry);
        }
        let entry = Arc::new(Scratch::new(device, size)?);
        // A queue executes its command buffers in order. Reuse across its passes is safe;
        // every recording keeps its own Arc until completion, including cache eviction.
        if cache.len() == 2 { cache.remove(0); }
        cache.push(entry.clone());
        Ok(entry)
    }
}

/// Per-command-buffer continuation. Only adjacent emulated render encoders share dirty
/// contents. Every other encoder, event boundary and commit materializes both sources.
#[derive(Default)]
pub struct Session {
    pending: Mutex<Option<Emulation>>,
    counts: Arc<Counts>,
}
#[derive(Default)]
struct Counts {
    copies: std::sync::atomic::AtomicU64,
    bytes: std::sync::atomic::AtomicU64,
    reuses: std::sync::atomic::AtomicU64,
}
impl Session {
    pub fn flush(&self) -> Result<(), String> {
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(pending) = pending { pending.materialize()?; }
        Ok(())
    }
    pub fn matches(&self, pass: &rt::RenderPassDescriptor, depth: &Texture, stencil: &Texture) -> bool {
        depth.continuation_eligible() && stencil.continuation_eligible()
            && self.pending.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                .is_some_and(|old| old.matches(pass, depth.backing_identity(), stencil.backing_identity(),
                    [Arc::as_ptr(&depth.ownership) as usize, Arc::as_ptr(&stencil.ownership) as usize]))
    }
    pub fn stats(&self) -> [u64; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.counts.copies.load(Relaxed), self.counts.bytes.load(Relaxed), self.counts.reuses.load(Relaxed)]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect { x: u32, y: u32, w: u32, h: u32 }
impl Rect {
    fn whole(size: [u32;2]) -> Self { Self {x:0,y:0,w:size[0],h:size[1]} }
    fn outside(self, size: [u32;2]) -> Vec<Self> {
        let mut out=Vec::new();
        if self.w<size[0] { out.push(Self {x:self.w,y:0,w:size[0]-self.w,h:self.h}); }
        if self.h<size[1] { out.push(Self {x:0,y:self.h,w:size[0],h:size[1]-self.h}); }
        out
    }
    fn covers(self, other: Self) -> bool {
        self.x<=other.x && self.y<=other.y && self.x+self.w>=other.x+other.w && self.y+self.h>=other.y+other.h
    }
}
fn dirty_add(list: &mut Vec<Rect>, rect: Rect) {
    if list.iter().any(|r| r.covers(rect)) { return; }
    list.retain(|r| !rect.covers(*r));
    list.push(rect);
}
fn kept(action: rt::StoreAction) -> bool { !matches!(action,rt::StoreAction::DontCare) }
fn prune_enabled() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("NATIVE_METAL_DS_PRUNE").as_deref()!=Ok("0"))
}
fn continuation_enabled() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("NATIVE_METAL_DS_CONTINUE").as_deref()!=Ok("0"))
}

pub struct Emulation {
    command: rt::CommandBuffer,
    scratch: Arc<Scratch>,
    depth: rt::Texture,
    stencil: rt::Texture,
    depth_place: rt::TexturePlace,
    stencil_place: rt::TexturePlace,
    depth_identity: usize,
    stencil_identity: usize,
    source_views: [usize;2],
    reach: [u32; 3],
    stores: [bool;2],
    dirty: [Vec<Rect>;2],
    session: Option<Arc<Session>>,
    counts: Arc<Counts>,
    // Keep consumer backing and descriptor indices alive along with the runtime textures.
    _source_owners: Vec<crate::ownership::Owner>,
}

impl Emulation {
    /// Standalone path for callers without an ordered continuation owner.
    pub fn prepare(pool: &Pool, device: &rt::Device, command: &rt::CommandBuffer,
        pass: &mut rt::RenderPassDescriptor, depth_identity: usize, stencil_identity: usize,
    ) -> Result<Self, String> {
        Self::prepare_inner(pool,device,command,pass,depth_identity,stencil_identity,[0;2],None,Vec::new())
    }
    pub fn prepare_cached(pool: &Pool, device: &rt::Device, command: &rt::CommandBuffer,
        pass: &mut rt::RenderPassDescriptor, depth: &Texture, stencil: &Texture, session: &Arc<Session>,
    ) -> Result<Self,String> {
        let enabled=continuation_enabled()
            && depth.continuation_eligible() && stencil.continuation_eligible();
        if !enabled { session.flush()?; }
        let mut emulation=Self::prepare_inner(pool,device,command,pass,depth.backing_identity(),stencil.backing_identity(),
            [Arc::as_ptr(&depth.ownership) as usize,Arc::as_ptr(&stencil.ownership) as usize],Some(session.clone()),vec![Arc::new(depth.clone()),Arc::new(stencil.clone())])?;
        if !enabled { emulation.session=None; }
        Ok(emulation)
    }
    fn matches(&self, pass:&rt::RenderPassDescriptor, depth:usize, stencil:usize, views:[usize;2])->bool {
        let Some(d)=&pass.depth_attachment.texture else{return false};
        let Some(s)=&pass.stencil_attachment.texture else{return false};
        views==self.source_views && depth==self.depth_identity && stencil==self.stencil_identity
            && pass.depth_attachment.level==self.depth_place.level && pass.depth_attachment.slice==self.depth_place.slice
            && pass.stencil_attachment.level==self.stencil_place.level && pass.stencil_attachment.slice==self.stencil_place.slice
            && d.descriptor()==self.depth.descriptor() && s.descriptor()==self.stencil.descriptor()
            && pass.render_target_array_length<=1 && pass.depth_attachment.resolve_texture.is_none()
            && pass.stencil_attachment.resolve_texture.is_none()
    }
    fn prepare_inner(pool: &Pool, device: &rt::Device, command: &rt::CommandBuffer,
        pass: &mut rt::RenderPassDescriptor, depth_identity: usize, stencil_identity: usize,
        source_views:[usize;2], session: Option<Arc<Session>>, source_owners:Vec<crate::ownership::Owner>,
    ) -> Result<Self,String> {
        let depth = pass.depth_attachment.texture.as_ref().ok_or("missing separate depth")?.clone();
        let stencil = pass.stencil_attachment.texture.as_ref().ok_or("missing separate stencil")?.clone();
        let (d, s) = (depth.descriptor(), stencil.descriptor());
        if !pair(d.pixel_format, s.pixel_format) {
            return Err(format!("separate depth/stencil formats {:?}/{:?} are not implemented", d.pixel_format, s.pixel_format));
        }
        if d.sample_count != 1 || s.sample_count != 1 || pass.render_target_array_length > 1
            || d.texture_type == TextureType::Type3D || s.texture_type == TextureType::Type3D
            || pass.depth_attachment.resolve_texture.is_some() || pass.stencil_attachment.resolve_texture.is_some() {
            return Err("separate depth/stencil requires single-sample, non-layered attachments without resolves".into());
        }
        let level_size = |t: &rt::Texture, level: u32| {
            let d = t.descriptor();
            [d.width.checked_shr(level).unwrap_or(0).max(1), d.height.checked_shr(level).unwrap_or(0).max(1)]
        };
        let ds = level_size(&depth, pass.depth_attachment.level);
        let ss = level_size(&stencil, pass.stencil_attachment.level);
        let size = [ds[0].min(ss[0]), ds[1].min(ss[1])];
        let mut least = size;
        for color in &pass.color_attachments {
            if let Some(t) = &color.texture {
                let own = level_size(t, color.level);
                least = [least[0].min(own[0]), least[1].min(own[1])];
            }
        }
        let area = [if pass.render_target_width == 0 { least[0] } else { least[0].min(pass.render_target_width) },
                    if pass.render_target_height == 0 { least[1] } else { least[1].min(pass.render_target_height) }];
        let reach = [((area[0] + 31) / 32 * 32).min(least[0]),
                     ((area[1] + 31) / 32 * 32).min(least[1]), 1];
        let previous=session.as_ref().and_then(|s|s.pending.lock().unwrap_or_else(|e|e.into_inner()).take());
        let (scratch,dirty,reused)=if let Some(old)=previous {
            if old.matches(pass,depth_identity,stencil_identity,source_views) {
                (old.scratch,old.dirty,true)
            } else {old.materialize()?; (pool.take(device,size)?,Default::default(),false)}
        } else {(pool.take(device,size)?,Default::default(),false)};
        let counts=session.as_ref().map(|s|s.counts.clone()).unwrap_or_default();
        let depth_place = rt::TexturePlace { level: pass.depth_attachment.level, slice: pass.depth_attachment.slice, ..Default::default() };
        let stencil_place = rt::TexturePlace { level: pass.stencil_attachment.level, slice: pass.stencil_attachment.slice, ..Default::default() };
        let this = Self { command: command.clone(), scratch, depth, stencil, depth_place, stencil_place,
            depth_identity, stencil_identity, source_views, reach,stores:[kept(pass.depth_attachment.store_action),kept(pass.stencil_attachment.store_action)],
            dirty,session,counts,_source_owners:source_owners };
        let clipped=Rect::whole([reach[0],reach[1]]);
        if reused {this.counts.reuses.fetch_add(1,std::sync::atomic::Ordering::Relaxed);}
        else {
            let prune=prune_enabled();
            for (aspect,load) in [pass.depth_attachment.load_action,pass.stencil_attachment.load_action].into_iter().enumerate() {
                let regions=if prune && !matches!(load,rt::LoadAction::Load) {clipped.outside(size)}
                    else {vec![Rect::whole(size)]};
                for rect in regions {this.copy_plane(aspect,false,rect)?;}
            }
        }
        pass.depth_attachment.texture = Some((*this.scratch.packed).clone());
        pass.stencil_attachment.texture = Some((*this.scratch.packed).clone());
        pass.depth_attachment.level = 0; pass.depth_attachment.slice = 0;
        pass.stencil_attachment.level = 0; pass.stencil_attachment.slice = 0;
        Ok(this)
    }

    pub fn owner(&self) -> crate::ownership::Owner { self.scratch.clone() }
    pub fn set_store(&mut self, aspect:usize, action:rt::StoreAction) {self.stores[aspect]=kept(action);}
    pub fn redirected(&self, texture: &Texture) -> Result<Option<&rt::Texture>, String> {
        let identity = texture.backing_identity();
        let stencil=matches!(texture.pixel_format(),P::Stencil8|P::X32Stencil8);
        // Shared backing may also expose the other logical plane, which is not an
        // attachment of this emulated pair. Redirect only the plane it actually uses.
        if identity != if stencil {self.stencil_identity}else{self.depth_identity} {return Ok(None);}
        if texture.texture_type() != TextureType::Type2D || texture.mipmap_level_count() != 1
            || texture.array_length() != 1 || texture.width() != self.scratch.size[0] as u64
            || texture.height() != self.scratch.size[1] as u64 {
            return Err("separate depth/stencil attachment feedback view range is not implemented".into());
        }
        Ok(Some(if matches!(texture.pixel_format(), P::Stencil8 | P::X32Stencil8) {
            &self.scratch.stencil_view
        } else { &self.scratch.packed }))
    }
    fn copy_plane(&self,aspect:usize,back:bool,rect:Rect)->Result<(),String> {
        let (original,place,bytes,layout,option,bpp)=if aspect==0 {
            (&self.depth,self.depth_place,&self.scratch.depth_bytes,self.scratch.depth_layout,rt::BlitOption::DepthFromDepthStencil,4)
        } else {(&self.stencil,self.stencil_place,&self.scratch.stencil_bytes,self.scratch.stencil_layout,rt::BlitOption::StencilFromDepthStencil,1)};
        let mut at=place;at.origin=[rect.x,rect.y,0];
        let zero=rt::TexturePlace {origin:[rect.x,rect.y,0],..Default::default()};
        let packed=&*self.scratch.packed;
        let (source,from,destination,to)=if back {(packed,zero,original,at)} else {(original,at,packed,zero)};
        let mut blit=self.command.blit_command_encoder().map_err(error("blit"))?;
        let size=[rect.w,rect.h,1];
        blit.copy_from_texture_to_buffer_with_options(source,from,size,bytes,layout,option).map_err(error("read plane"))?;
        blit.copy_from_buffer_with_options(bytes,layout,size,destination,to,option).map_err(error("write plane"))?;
        blit.end_encoding();
        self.counts.copies.fetch_add(2,std::sync::atomic::Ordering::Relaxed);
        self.counts.bytes.fetch_add(rect.w as u64*rect.h as u64*bpp*2,std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
    fn materialize(&self)->Result<(),String> {
        for (aspect,list) in self.dirty.iter().enumerate() {
            for &rect in list {self.copy_plane(aspect,true,rect)?;}
        }
        Ok(())
    }
    pub fn finish(mut self) -> Result<(), String> {
        let prune=prune_enabled();
        for aspect in 0..2 {
            if self.stores[aspect] || !prune {dirty_add(&mut self.dirty[aspect],Rect::whole([self.reach[0],self.reach[1]]));}
        }
        if let Some(session)=self.session.take() {
            let previous=session.pending.lock().unwrap_or_else(|e|e.into_inner()).replace(self);
            if let Some(previous)=previous {previous.materialize()?;}
            Ok(())
        } else {self.materialize()}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_compatible_depth_stencil_pairs_are_normalized() {
        assert!(pair(P::Depth32Float, P::Stencil8));
        assert!(pair(P::Depth32FloatStencil8, P::X32Stencil8));
        assert!(!pair(P::Depth16Unorm, P::Stencil8));
        assert!(!pair(P::RGBA8Unorm, P::Stencil8));
        let library = crate::library::Library::from_air(crate::FIXTURE_AIR).unwrap();
        let vertex = library.new_function_with_name("colored_vertex").unwrap();
        let mut d = RenderPipelineDescriptor::new(metal2vulkan::pipeline::StageSource::Function(vertex.function_descriptor()));
        d.depth_format = Some(P::Depth32Float);
        d.stencil_format = Some(P::Stencil8);
        normalize_pipeline(&mut d);
        assert_eq!((d.depth_format, d.stencil_format), (Some(P::Depth32FloatStencil8), Some(P::Depth32FloatStencil8)));
    }

    #[test]
    #[ignore = "requires a real Vulkan device; set VK_DRIVER_FILES for a CPU ICD"]
    fn gpu_separate_planes_preserve_load_store_render_band_and_draw_results() {
        use metal2vulkan::pipeline::{ColorAttachmentDescriptor, StageSource};
        use std::ffi::CString;
        let cache = std::env::temp_dir().join(format!("nmb-depth-stencil-{}", std::process::id()));
        std::fs::create_dir_all(&cache).unwrap();
        let (device, registry) = crate::open(c"libvulkan.so.1", &CString::new(cache.to_str().unwrap()).unwrap()).unwrap();
        let make = |format| {
            let mut d = TextureDescriptor::texture_2d(format, 64, 48, false);
            d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            d.resource_options = ResourceOptions::private();
            Texture::allocate(&device, &d).unwrap()
        };
        let depth = make(P::Depth32Float);
        let stencil = make(P::Stencil8);
        let color = make(P::RGBA8Unorm);
        let queue = device.new_command_queue(64).unwrap();
        let pool = Pool::default();
        let command = queue.command_buffer().unwrap();
        let mut pass = rt::RenderPassDescriptor::default();
        pass.depth_attachment.store_action=rt::StoreAction::Store;
        pass.stencil_attachment.store_action=rt::StoreAction::Store;
        pass.depth_attachment.texture = Some((*depth).clone());
        pass.depth_attachment.store_action = rt::StoreAction::Store;
        pass.depth_attachment.load_action = rt::LoadAction::Clear;
        pass.depth_attachment.clear_depth = 0.25;
        command.render_command_encoder(&pass).unwrap().end_encoding();
        pass.depth_attachment.texture = None;
        pass.stencil_attachment.texture = Some((*stencil).clone());
        pass.stencil_attachment.store_action = rt::StoreAction::Store;
        pass.stencil_attachment.load_action = rt::LoadAction::Clear;
        pass.stencil_attachment.clear_stencil = 0x15;
        command.render_command_encoder(&pass).unwrap().end_encoding();
        pass.depth_attachment.texture = Some((*depth).clone());
        pass.depth_attachment.load_action = rt::LoadAction::Load;
        pass.stencil_attachment.clear_stencil = 0x5a;
        pass.render_target_width = 17;
        pass.render_target_height = 7;
        let emulation = Emulation::prepare(&pool, &device, &command, &mut pass,
            depth.backing_identity(), stencil.backing_identity()).unwrap();
        assert_eq!(emulation.redirected(&depth).unwrap().unwrap().descriptor().pixel_format, P::Depth32FloatStencil8);
        assert_eq!(emulation.redirected(&stencil).unwrap().unwrap().descriptor().pixel_format, P::X32Stencil8);
        assert!(emulation.redirected(&color).unwrap().is_none());
        let owner = emulation.owner();
        command.add_completed_handler(move |_| drop(owner)).unwrap();
        command.render_command_encoder(&pass).unwrap().end_encoding();
        emulation.finish().unwrap();
        let depth_read = Buffer::allocate(&device, 256*48, ResourceOptions::shared(), None).unwrap();
        let stencil_read = Buffer::allocate(&device, 256*48, ResourceOptions::shared(), None).unwrap();
        let read = |command: &rt::CommandBuffer| {
            let mut blit = command.blit_command_encoder().unwrap();
            let layout = rt::BufferLayout { bytes_per_row: 256, ..Default::default() };
            blit.copy_from_texture_to_buffer(&depth, Default::default(), [64,48,1], &depth_read, layout).unwrap();
            blit.copy_from_texture_to_buffer(&stencil, Default::default(), [64,48,1], &stencil_read, layout).unwrap();
            blit.end_encoding();
        };
        read(&command);
        crate::finish(&command, &queue, vec![depth_read.ownership.clone(), stencil_read.ownership.clone()]).unwrap();
        let inspect = |drawn: bool| {
            // Completed shared buffers hold at least the declared 256-byte row pitch.
            let db = unsafe { std::slice::from_raw_parts(depth_read.contents().unwrap().as_ptr(), 256*48) };
            let sb = unsafe { std::slice::from_raw_parts(stencil_read.contents().unwrap().as_ptr(), 256*48) };
            for y in 0..48 {
                for x in 0..64 {
                    let at = y*256+x*4;
                    let got = f32::from_le_bytes(db[at..at+4].try_into().unwrap());
                    let expected = if drawn && x < 32 && y < 24 { 0.0f32 } else { 0.25f32 };
                    assert_eq!(got.to_bits(), expected.to_bits(), "depth {x},{y}");
                    let expected = if drawn && x < 32 && y < 24 { 0x7d }
                        else if x < 32 && y < 32 { 0x5a } else { 0x15 };
                    assert_eq!(sb[y*256+x], expected, "stencil {x},{y}");
                }
            }
        };
        inspect(false);

        let library = crate::library::Library::from_air(crate::FIXTURE_AIR).unwrap();
        let vertex = library.new_function_with_name("colored_vertex").unwrap();
        let fragment = library.new_function_with_name("colored_fragment").unwrap();
        let mut pd = RenderPipelineDescriptor::new(StageSource::Function(vertex.function_descriptor()));
        pd.fragment = Some(StageSource::Function(fragment.function_descriptor()));
        pd.color_attachments[0] = Some(ColorAttachmentDescriptor::new(P::RGBA8Unorm));
        pd.depth_format = Some(P::Depth32Float); pd.stencil_format = Some(P::Stencil8);
        normalize_pipeline(&mut pd);
        let pipeline = crate::pipelines::render(&device, &pd).unwrap();
        let positions: [[f32;2];6] = [[-1.,1.],[0.,1.],[-1.,0.],[0.,1.],[0.,0.],[-1.,0.]];
        let positions: Vec<u8> = positions.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let colors: Vec<u8> = (0..6).flat_map(|_| [1.0f32,0.2,0.,1.]).flat_map(|v| v.to_le_bytes()).collect();
        let positions = Buffer::allocate(&device, positions.len() as u64, ResourceOptions::shared(), Some(&positions)).unwrap();
        let colors = Buffer::allocate(&device, colors.len() as u64, ResourceOptions::shared(), Some(&colors)).unwrap();
        let mut state = rt::DepthStencilDescriptor::default();
        state.depth_compare_function = rt::CompareFunction::Always; state.depth_write_enabled = true;
        state.front_face_stencil.depth_stencil_pass_operation = rt::StencilOperation::Replace;
        state.back_face_stencil.depth_stencil_pass_operation = rt::StencilOperation::Replace;
        let state = device.new_depth_stencil_state(&state);
        let command = queue.command_buffer().unwrap();
        pass.depth_attachment.texture = Some((*depth).clone());
        pass.stencil_attachment.texture = Some((*stencil).clone());
        pass.stencil_attachment.load_action = rt::LoadAction::Load;
        pass.render_target_width = 0; pass.render_target_height = 0;
        pass.color_attachments[0].texture = Some((*color).clone());
        pass.color_attachments[0].load_action = rt::LoadAction::Clear;
        let emulation = Emulation::prepare(&pool, &device, &command, &mut pass,
            depth.backing_identity(), stencil.backing_identity()).unwrap();
        let owner = emulation.owner();command.add_completed_handler(move |_| drop(owner)).unwrap();
        let mut encoder = command.render_command_encoder(&pass).unwrap();
        encoder.set_render_pipeline_state(&pipeline).unwrap();
        encoder.set_depth_stencil_state(Some(&state)).unwrap();
        encoder.set_stencil_front_back_reference_value(0x7d,0x7d);
        encoder.set_vertex_buffer(Some(&positions),0,0).unwrap();
        encoder.set_vertex_buffer(Some(&colors),0,1).unwrap();
        encoder.draw_primitives(rt::PrimitiveType::Triangle,0,6,1,0).unwrap();
        encoder.end_encoding();emulation.finish().unwrap();read(&command);
        crate::finish(&command, &queue, vec![positions.ownership.clone(),colors.ownership.clone(),
            pipeline.ownership.clone(),depth_read.ownership.clone(),stencil_read.ownership.clone()]).unwrap();
        inspect(true);
        // Compare clear reads and cross-pixel reads after an attachment-writing draw.
        let fixture=cache.join("stencil-feedback.ll");
        std::fs::write(&fixture,include_str!("fixtures/stencil-feedback.ll")).unwrap();
        let air=cache.join("stencil-feedback.air");
        assert!(std::process::Command::new("llvm-as").arg(&fixture).arg("-o").arg(&air).status().unwrap().success());
        let stencil_library=crate::library::Library::from_air(&std::fs::read(air).unwrap()).unwrap();
        for stencil_feedback in [false,true] {
        let fragment = if stencil_feedback {stencil_library.new_function_with_name("stencil_feedback")} else {library.new_function_with_name("first_texel_fragment")}.unwrap();
        let mut reading = pd.clone();
        reading.fragment = Some(StageSource::Function(fragment.function_descriptor()));
        let reading = crate::pipelines::render(&device, &reading).unwrap();
        let mut writing = pd.clone();
        writing.color_attachments[0].as_mut().unwrap().write_mask = metal2vulkan::metal::ColorWriteMask::empty();
        let writing = crate::pipelines::render(&device, &writing).unwrap();
        let zero_colors = Buffer::allocate(&device, 6*16, ResourceOptions::shared(), Some(&[0;6*16])).unwrap();
        let color_read = Buffer::allocate(&device, 64*48*4, ResourceOptions::shared(), None).unwrap();
        let before_feedback = device.counters().metrics();
        let command = queue.command_buffer().unwrap();
        pass.depth_attachment.texture = Some((*depth).clone());
        pass.stencil_attachment.texture = Some((*stencil).clone());
        pass.depth_attachment.load_action = rt::LoadAction::Clear;
        pass.depth_attachment.clear_depth = 0.5;
        pass.stencil_attachment.load_action = rt::LoadAction::Clear;
        pass.stencil_attachment.clear_stencil = 0x65;
        let emulation = Emulation::prepare(&pool, &device, &command, &mut pass,
            depth.backing_identity(), stencil.backing_identity()).unwrap();
        let owner = emulation.owner();command.add_completed_handler(move |_| drop(owner)).unwrap();
        let sampled = emulation.redirected(if stencil_feedback {&stencil}else{&depth}).unwrap().unwrap();
        let mut encoder = command.render_command_encoder(&pass).unwrap();
        encoder.set_render_pipeline_state(&reading).unwrap();
        encoder.set_vertex_buffer(Some(&positions),0,0).unwrap();
        encoder.set_vertex_buffer(Some(&zero_colors),0,1).unwrap();
        encoder.set_fragment_texture(Some(sampled),0).unwrap();
        encoder.set_scissor_rect(rt::ScissorRect {x:0,y:0,width:16,height:48});
        encoder.draw_primitives(rt::PrimitiveType::Triangle,0,6,1,0).unwrap();
        encoder.set_render_pipeline_state(&writing).unwrap();
        encoder.set_depth_stencil_state(Some(&state)).unwrap();
        encoder.set_stencil_front_back_reference_value(0x7d,0x7d);
        encoder.draw_primitives(rt::PrimitiveType::Triangle,0,6,1,0).unwrap();
        encoder.memory_barrier().unwrap();
        encoder.set_render_pipeline_state(&reading).unwrap();
        encoder.set_depth_stencil_state(None).unwrap();
        encoder.set_scissor_rect(rt::ScissorRect {x:16,y:0,width:48,height:48});
        encoder.draw_primitives(rt::PrimitiveType::Triangle,0,6,1,0).unwrap();
        encoder.end_encoding();emulation.finish().unwrap();
        let mut blit = command.blit_command_encoder().unwrap();
        blit.copy_from_texture_to_buffer(&color, Default::default(), [64,48,1], &color_read,
            rt::BufferLayout {bytes_per_row:256,..Default::default()}).unwrap();
        blit.end_encoding();
        crate::finish(&command,&queue,vec![reading.ownership.clone(),writing.ownership.clone(),
            positions.ownership.clone(),zero_colors.ownership.clone(),color_read.ownership.clone()]).unwrap();
        let bytes = unsafe {std::slice::from_raw_parts(color_read.contents().unwrap().as_ptr(),64*48*4)};
        for y in 0..24 { for x in 0..32 {
            let at=(y*64+x)*4;
            let expected=if stencil_feedback {if x<16 {0x65u8}else{0x7d}} else {if x<16 {128u8} else {0}};
            assert!((bytes[at] as i16-expected as i16).abs()<=1,"depth sample {x},{y}: {}",bytes[at]);
        }}
        let after_feedback = device.counters().metrics();
        use sha2::Digest;
        let pixel_hash=sha2::Sha256::digest(bytes).iter().map(|b|format!("{b:02x}")).collect::<String>();
        println!("DS_FEEDBACK stencil={} native={} copies={} bytes={} barriers={} gpu_ns={} sha256={}",
            stencil_feedback, std::env::var("NATIVE_METAL_DS_FEEDBACK").unwrap_or_else(|_| "0".into()),
            after_feedback.attachment_read_copies-before_feedback.attachment_read_copies,
            after_feedback.attachment_read_copy_bytes-before_feedback.attachment_read_copy_bytes,
            after_feedback.barriers-before_feedback.barriers,
            command.gpu_end_time().saturating_sub(command.gpu_start_time()),pixel_hash);
        }
        drop((pass, pool, depth, stencil, color, depth_read, stencil_read, queue, registry, device));
        let _ = std::fs::remove_dir_all(cache);
    }
    #[test]
    #[ignore = "requires real Vulkan; checks copies and exact plane bytes"]
    fn gpu_continuations_prune_actions_preserve_regions_and_flush_observers() {
        let cache=std::env::temp_dir().join(format!("nmb-ds-continue-{}",std::process::id()));
        std::fs::create_dir_all(&cache).unwrap();
        let (device,registry)=crate::open(c"libvulkan.so.1",&std::ffi::CString::new(cache.to_str().unwrap()).unwrap()).unwrap();
        let make=|format| {
            let mut d=TextureDescriptor::texture_2d(format,64,48,false);
            d.resource_options=ResourceOptions::private();
            d.usage=TextureUsage::RENDER_TARGET|TextureUsage::SHADER_READ|TextureUsage::PIXEL_FORMAT_VIEW;
            Texture::allocate(&device,&d).unwrap()
        };
        let depth=make(P::Depth32Float);let stencil=make(P::Stencil8);let other=make(P::Stencil8);
        let queue=device.new_command_queue(64).unwrap();let pool=Pool::default();
        let read_depth=Buffer::allocate(&device,256*48,ResourceOptions::shared(),None).unwrap();
        let read_stencil=Buffer::allocate(&device,256*48,ResourceOptions::shared(),None).unwrap();
        let sources=|load,store| {
            let mut p=rt::RenderPassDescriptor::default();
            p.depth_attachment.texture=Some((*depth).clone());p.stencil_attachment.texture=Some((*stencil).clone());
            p.depth_attachment.load_action=load;p.stencil_attachment.load_action=load;
            p.depth_attachment.store_action=store;p.stencil_attachment.store_action=store;
            p.depth_attachment.clear_depth=0.25;p.stencil_attachment.clear_stencil=0x15;p
        };
        // Several adjacent Store->Load passes: first full clear needs no old pixels,
        // subsequent passes need no unpack/repack. Materialize once for the observer.
        let command=queue.command_buffer().unwrap();let session=Arc::new(Session::default());
        for i in 0..4 {
            let mut pass=sources(if i==0 {rt::LoadAction::Clear}else{rt::LoadAction::Load},rt::StoreAction::Store);
            let emu=Emulation::prepare_cached(&pool,&device,&command,&mut pass,&depth,&stencil,&session).unwrap();
            let owner=emu.owner();command.add_completed_handler(move |_|drop(owner)).unwrap();
            command.render_command_encoder(&pass).unwrap().end_encoding();emu.finish().unwrap();
        }
        let depth_view=depth.new_texture_view(P::Depth32Float).unwrap();
        let candidate=sources(rt::LoadAction::Load,rt::StoreAction::Store);
        assert!(!session.matches(&candidate,&depth_view,&stencil),"a distinct view cannot reuse a pending subresource");
        assert_eq!(session.stats(),[0,0,3]);
        session.flush().unwrap();assert_eq!(session.stats(),[4,64*48*5*2,3]);
        let read=|command:&rt::CommandBuffer| {
            let mut b=command.blit_command_encoder().unwrap();let layout=rt::BufferLayout {bytes_per_row:256,..Default::default()};
            b.copy_from_texture_to_buffer(&depth,Default::default(),[64,48,1],&read_depth,layout).unwrap();
            b.copy_from_texture_to_buffer(&stencil,Default::default(),[64,48,1],&read_stencil,layout).unwrap();b.end_encoding();
        };
        read(&command);crate::finish(&command,&queue,vec![read_depth.ownership.clone(),read_stencil.ownership.clone()]).unwrap();
        let inspect=|partial:bool| {
            let db=unsafe{std::slice::from_raw_parts(read_depth.contents().unwrap().as_ptr(),256*48)};
            let sb=unsafe{std::slice::from_raw_parts(read_stencil.contents().unwrap().as_ptr(),256*48)};
            for y in 0..48 {for x in 0..64 {
                let in_band=partial && x<32 && y<32;
                let z=if in_band{0.75f32}else{0.25};let st=if in_band{0x62}else{0x15};
                let at=y*256+x*4;assert_eq!(&db[at..at+4],&z.to_le_bytes(),"depth {x},{y}");
                assert_eq!(sb[y*256+x],st,"stencil {x},{y}");
            }}
        };
        inspect(false);
        // A partially cleared area copies only the surrounding two rectangles. They
        // must also be valid if a later shader samples outside the render band.
        let command=queue.command_buffer().unwrap();let session=Arc::new(Session::default());
        let mut pass=sources(rt::LoadAction::Clear,rt::StoreAction::Store);
        pass.depth_attachment.clear_depth=0.75;pass.stencil_attachment.clear_stencil=0x62;
        pass.render_target_width=17;pass.render_target_height=7;
        let emu=Emulation::prepare_cached(&pool,&device,&command,&mut pass,&depth,&stencil,&session).unwrap();
        let owner=emu.owner();command.add_completed_handler(move |_|drop(owner)).unwrap();
        command.render_command_encoder(&pass).unwrap().end_encoding();emu.finish().unwrap();session.flush().unwrap();
        read(&command);crate::finish(&command,&queue,vec![read_depth.ownership.clone(),read_stencil.ownership.clone()]).unwrap();inspect(true);
        // Both aspects of a full Clear/DontCare pass need zero transfers.
        let command=queue.command_buffer().unwrap();let session=Arc::new(Session::default());
        let mut pass=sources(rt::LoadAction::Clear,rt::StoreAction::DontCare);
        let emu=Emulation::prepare_cached(&pool,&device,&command,&mut pass,&depth,&stencil,&session).unwrap();
        let owner=emu.owner();command.add_completed_handler(move |_|drop(owner)).unwrap();
        command.render_command_encoder(&pass).unwrap().end_encoding();emu.finish().unwrap();session.flush().unwrap();
        assert_eq!(session.stats(),[0,0,0]);crate::finish(&command,&queue,vec![]).unwrap();
        // A late StoreActionUnknown -> Store only keeps depth; template is discarded.
        let command=queue.command_buffer().unwrap();let session=Arc::new(Session::default());
        let mut pass=sources(rt::LoadAction::Clear,rt::StoreAction::Unknown);
        let mut emu=Emulation::prepare_cached(&pool,&device,&command,&mut pass,&depth,&stencil,&session).unwrap();
        let owner=emu.owner();command.add_completed_handler(move |_|drop(owner)).unwrap();
        let mut encoder=command.render_command_encoder(&pass).unwrap();
        encoder.set_depth_store_action(rt::StoreAction::Store).unwrap();emu.set_store(0,rt::StoreAction::Store);
        encoder.set_stencil_store_action(rt::StoreAction::DontCare).unwrap();emu.set_store(1,rt::StoreAction::DontCare);
        encoder.end_encoding();emu.finish().unwrap();session.flush().unwrap();assert_eq!(session.stats()[0],2);
        crate::finish(&command,&queue,vec![]).unwrap();
        // Changing partner forces a flush before reusing same-size scratch storage.
        let command=queue.command_buffer().unwrap();let session=Arc::new(Session::default());
        let mut pass=sources(rt::LoadAction::Clear,rt::StoreAction::Store);
        let emu=Emulation::prepare_cached(&pool,&device,&command,&mut pass,&depth,&stencil,&session).unwrap();
        let owner=emu.owner();command.add_completed_handler(move |_|drop(owner)).unwrap();
        command.render_command_encoder(&pass).unwrap().end_encoding();emu.finish().unwrap();
        let mut changed=sources(rt::LoadAction::Load,rt::StoreAction::Store);changed.stencil_attachment.texture=Some((*other).clone());
        assert!(!session.matches(&changed,&depth,&other));session.flush().unwrap();assert_eq!(session.stats()[0],4);
        crate::finish(&command,&queue,vec![]).unwrap();
        drop((command,pass,changed,session,pool,queue,depth,stencil,other,read_depth,read_stencil,registry,device));
        let _=std::fs::remove_dir_all(cache);
    }

}
