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

pub struct Emulation {
    command: rt::CommandBuffer,
    scratch: Arc<Scratch>,
    depth: rt::Texture,
    stencil: rt::Texture,
    depth_place: rt::TexturePlace,
    stencil_place: rt::TexturePlace,
    depth_identity: usize,
    stencil_identity: usize,
    reach: [u32; 3],
}

impl Emulation {
    pub fn prepare(pool: &Pool, device: &rt::Device, command: &rt::CommandBuffer,
        pass: &mut rt::RenderPassDescriptor, depth_identity: usize, stencil_identity: usize,
    ) -> Result<Self, String> {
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
        // Match runtime Pass::reach: preserve all original texels outside the rounded render area.
        let reach = [((area[0] + 31) / 32 * 32).min(least[0]),
                     ((area[1] + 31) / 32 * 32).min(least[1]), 1];
        let scratch = pool.take(device, size)?;
        let depth_place = rt::TexturePlace { level: pass.depth_attachment.level, slice: pass.depth_attachment.slice, ..Default::default() };
        let stencil_place = rt::TexturePlace { level: pass.stencil_attachment.level, slice: pass.stencil_attachment.slice, ..Default::default() };
        let this = Self { command: command.clone(), scratch, depth, stencil, depth_place, stencil_place,
            depth_identity, stencil_identity, reach };
        // Copy complete source planes even for a Clear load: a shader may read outside the
        // render area through an attachment's texture, while only reach is cleared/stored.
        this.copy_planes(false, [size[0], size[1], 1])?;
        pass.depth_attachment.texture = Some((*this.scratch.packed).clone());
        pass.stencil_attachment.texture = Some((*this.scratch.packed).clone());
        pass.depth_attachment.level = 0; pass.depth_attachment.slice = 0;
        pass.stencil_attachment.level = 0; pass.stencil_attachment.slice = 0;
        Ok(this)
    }

    pub fn owner(&self) -> crate::ownership::Owner { self.scratch.clone() }

    pub fn redirected(&self, texture: &Texture) -> Result<Option<&rt::Texture>, String> {
        let identity = texture.backing_identity();
        if identity != self.depth_identity && identity != self.stencil_identity { return Ok(None); }
        if texture.texture_type() != TextureType::Type2D || texture.mipmap_level_count() != 1
            || texture.array_length() != 1 || texture.width() != self.scratch.size[0] as u64
            || texture.height() != self.scratch.size[1] as u64 {
            return Err("separate depth/stencil attachment feedback view range is not implemented".into());
        }
        Ok(Some(if matches!(texture.pixel_format(), P::Stencil8 | P::X32Stencil8) {
            &self.scratch.stencil_view
        } else { &self.scratch.packed }))
    }

    fn copy_planes(&self, back: bool, size: [u32; 3]) -> Result<(), String> {
        let mut blit = self.command.blit_command_encoder().map_err(error("blit"))?;
        for (original, place, bytes, layout, option) in [
            (&self.depth, self.depth_place, &self.scratch.depth_bytes, self.scratch.depth_layout, rt::BlitOption::DepthFromDepthStencil),
            (&self.stencil, self.stencil_place, &self.scratch.stencil_bytes, self.scratch.stencil_layout, rt::BlitOption::StencilFromDepthStencil),
        ] {
            let packed = &*self.scratch.packed;
            let zero = rt::TexturePlace::default();
            let (source, from, destination, to) = if back { (packed, zero, original, place) }
                else { (original, place, packed, zero) };
            blit.copy_from_texture_to_buffer_with_options(source, from, size, bytes, layout, option).map_err(error("read plane"))?;
            blit.copy_from_buffer_with_options(bytes, layout, size, destination, to, option).map_err(error("write plane"))?;
        }
        blit.end_encoding();
        Ok(())
    }

    pub fn finish(self) -> Result<(), String> { self.copy_planes(true, self.reach) }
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
        pass.depth_attachment.load_action = rt::LoadAction::Clear;
        pass.depth_attachment.clear_depth = 0.25;
        command.render_command_encoder(&pass).unwrap().end_encoding();
        pass.depth_attachment.texture = None;
        pass.stencil_attachment.texture = Some((*stencil).clone());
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
        // Read the same packed depth attachment before and after a depth-writing draw.
        // A native feedback-loop device must still use a shadow for depth/stencil,
        // splitting the combined image copy into one Vulkan region per aspect.
        let fragment = library.new_function_with_name("first_texel_fragment").unwrap();
        let mut reading = pd.clone();
        reading.fragment = Some(StageSource::Function(fragment.function_descriptor()));
        let reading = crate::pipelines::render(&device, &reading).unwrap();
        let mut writing = pd.clone();
        writing.color_attachments[0].as_mut().unwrap().write_mask = metal2vulkan::metal::ColorWriteMask::empty();
        let writing = crate::pipelines::render(&device, &writing).unwrap();
        let zero_colors = Buffer::allocate(&device, 6*16, ResourceOptions::shared(), Some(&[0;6*16])).unwrap();
        let color_read = Buffer::allocate(&device, 64*48*4, ResourceOptions::shared(), None).unwrap();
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
        let sampled = emulation.redirected(&depth).unwrap().unwrap();
        let mut encoder = command.render_command_encoder(&pass).unwrap();
        encoder.set_render_pipeline_state(&reading).unwrap();
        encoder.set_vertex_buffer(Some(&positions),0,0).unwrap();
        encoder.set_vertex_buffer(Some(&zero_colors),0,1).unwrap();
        encoder.set_fragment_texture(Some(sampled),0).unwrap();
        encoder.set_scissor_rect(rt::ScissorRect {x:0,y:0,width:16,height:48});
        encoder.draw_primitives(rt::PrimitiveType::Triangle,0,6,1,0).unwrap();
        encoder.set_render_pipeline_state(&writing).unwrap();
        encoder.set_depth_stencil_state(Some(&state)).unwrap();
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
            let expected=if x<16 {128u8} else {0};
            assert!((bytes[at] as i16-expected as i16).abs()<=1,"depth sample {x},{y}: {}",bytes[at]);
        }}
        drop((command, pass, pool, depth, stencil, color, depth_read, stencil_read, queue, registry, device));
        let _ = std::fs::remove_dir_all(cache);
    }
}
