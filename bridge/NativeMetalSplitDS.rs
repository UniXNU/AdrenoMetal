// SPDX-License-Identifier: MIT
//! Explicit hardware qualification of native split D32/S8 attachments.
use crate::resources::{Buffer,ResourceOptions};
use crate::texture::{Texture,TextureDescriptor};
use metal2vulkan::metal::{PixelFormat as P,TextureUsage,ColorWriteMask};
use metal2vulkan::pipeline::{RenderPipelineDescriptor,StageSource,ColorAttachmentDescriptor};
use metal2vulkan_runtime as rt;

/// Runs only when explicitly requested. Every source is used independently before
/// pairing; the test never constructs an Emulation or a packed scratch image.
/// Reports plane/color mismatches, actual private begin calls and shadow traffic.
pub fn probe(device:&rt::Device)->Result<[u64;5],String> {
    if !device.native_split_depth_stencil_enabled(){return Err("native split DS ABI v1 unavailable".into());}
    let before=device.counters().metrics();let starts=device.native_split_depth_stencil_begins();
    let make=|format| {
        let mut d=TextureDescriptor::texture_2d(format,64,48,false);
        d.resource_options=ResourceOptions::private();d.usage=TextureUsage::RENDER_TARGET|TextureUsage::SHADER_READ;
        Texture::allocate(device,&d)
    };
    let depth=make(P::Depth32Float)?;let stencil=make(P::Stencil8)?;let other=make(P::Stencil8)?;let color=make(P::RGBA8Unorm)?;
    let queue=device.new_command_queue(32).map_err(|e|format!("native split queue: {e:?}"))?;
    let command=queue.command_buffer().map_err(|e|format!("native split command: {e:?}"))?;
    for (t,is_depth,z,st) in [(&depth,true,0.25,0),(&stencil,false,0.0,0x15),(&other,false,0.0,0x26)] {
        let mut p=rt::RenderPassDescriptor::default();
        if is_depth {p.depth_attachment.texture=Some((**t).clone());p.depth_attachment.load_action=rt::LoadAction::Clear;p.depth_attachment.clear_depth=z;}
        else {p.stencil_attachment.texture=Some((**t).clone());p.stencil_attachment.load_action=rt::LoadAction::Clear;p.stencil_attachment.clear_stencil=st;}
        command.render_command_encoder(&p).map_err(|e|format!("native independent initialization: {e:?}"))?.end_encoding();
    }
    crate::finish(&command,&queue,vec![depth.ownership.clone(),stencil.ownership.clone(),other.ownership.clone()])?;
    let library=crate::library::Library::from_air(crate::FIXTURE_AIR).map_err(|e|format!("native probe library: {e:?}"))?;
    let vertex=library.new_function_with_name("colored_vertex").map_err(|e|format!("native probe function: {e:?}"))?;
    let fragment=library.new_function_with_name("first_texel_fragment").map_err(|e|format!("native probe function: {e:?}"))?;
    let plain=library.new_function_with_name("colored_fragment").map_err(|e|format!("native probe function: {e:?}"))?;
    let mut pd=RenderPipelineDescriptor::new(StageSource::Function(vertex.function_descriptor()));
    pd.depth_format=Some(P::Depth32FloatStencil8);pd.stencil_format=Some(P::Depth32FloatStencil8);
    pd.color_attachments[0]=Some(ColorAttachmentDescriptor::new(P::RGBA8Unorm));
    pd.fragment=Some(StageSource::Function(fragment.function_descriptor()));let reading=crate::pipelines::render(device,&pd)?;
    pd.fragment=Some(StageSource::Function(plain.function_descriptor()));
    pd.color_attachments[0].as_mut().unwrap().write_mask=ColorWriteMask::empty();let writing=crate::pipelines::render(device,&pd)?;
    let vertices:[f32;12]=[-1.,1.,1.,1.,-1.,-1.,1.,1.,1.,-1.,-1.,-1.];
    let vb:Vec<u8>=vertices.into_iter().flat_map(f32::to_le_bytes).collect();
    let vb=Buffer::allocate(device,vb.len() as u64,ResourceOptions::shared(),Some(&vb))?;
    let colors=Buffer::allocate(device,6*16,ResourceOptions::shared(),Some(&[0;6*16]))?;
    let mut state=rt::DepthStencilDescriptor::default();state.depth_write_enabled=true;state.depth_compare_function=rt::CompareFunction::Always;
    state.front_face_stencil.depth_stencil_pass_operation=rt::StencilOperation::Replace;
    state.back_face_stencil.depth_stencil_pass_operation=rt::StencilOperation::Replace;
    let state=device.new_depth_stencil_state(&state);
    let mut pass=rt::RenderPassDescriptor::default();pass.depth_attachment.texture=Some((*depth).clone());pass.stencil_attachment.texture=Some((*stencil).clone());
    pass.depth_attachment.load_action=rt::LoadAction::Load;pass.stencil_attachment.load_action=rt::LoadAction::Load;
    pass.color_attachments[0].texture=Some((*color).clone());pass.color_attachments[0].load_action=rt::LoadAction::Clear;
    let command=queue.command_buffer().map_err(|e|format!("native split draw command: {e:?}"))?;
    let mut encoder=command.render_command_encoder(&pass).map_err(|e|format!("native split pair: {e:?}"))?;
    encoder.set_render_pipeline_state(&reading).map_err(|e|format!("native split reading pipeline: {e:?}"))?;
    encoder.set_vertex_buffer(Some(&vb),0,0).map_err(|e|format!("native split vertices: {e:?}"))?;
    encoder.set_vertex_buffer(Some(&colors),0,1).map_err(|e|format!("native split colors: {e:?}"))?;
    encoder.set_fragment_texture(Some(&depth),0).map_err(|e|format!("native split depth sample: {e:?}"))?;
    encoder.set_scissor_rect(rt::ScissorRect{x:0,y:0,width:32,height:48});
    encoder.draw_primitives(rt::PrimitiveType::Triangle,0,6,1,0).map_err(|e|format!("native split first read: {e:?}"))?;
    encoder.set_render_pipeline_state(&writing).map_err(|e|format!("native split writing pipeline: {e:?}"))?;
    encoder.set_depth_stencil_state(Some(&state)).map_err(|e|format!("native split DS state: {e:?}"))?;encoder.set_stencil_front_back_reference_value(0x7d,0x7d);
    encoder.draw_primitives(rt::PrimitiveType::Triangle,0,6,1,0).map_err(|e|format!("native split write: {e:?}"))?;
    encoder.memory_barrier().map_err(|e|format!("native split barrier: {e:?}"))?;
    encoder.set_depth_stencil_state(None).map_err(|e|format!("native split state reset: {e:?}"))?;
    encoder.set_render_pipeline_state(&reading).map_err(|e|format!("native split read after write: {e:?}"))?;
    encoder.set_scissor_rect(rt::ScissorRect{x:32,y:0,width:32,height:48});
    encoder.draw_primitives(rt::PrimitiveType::Triangle,0,6,1,0).map_err(|e|format!("native split second read: {e:?}"))?;
    encoder.end_encoding();
    let buffers=[Buffer::allocate(device,256*48,ResourceOptions::shared(),None)?,Buffer::allocate(device,256*48,ResourceOptions::shared(),None)?,Buffer::allocate(device,256*48,ResourceOptions::shared(),None)?];
    let mut blit=command.blit_command_encoder().map_err(|e|format!("native split readback: {e:?}"))?;
    for(t,b) in [(&depth,&buffers[0]),(&stencil,&buffers[1]),(&color,&buffers[2])] {blit.copy_from_texture_to_buffer(t,Default::default(),[64,48,1],b,rt::BufferLayout{bytes_per_row:256,..Default::default()}).map_err(|e|format!("native split plane readback: {e:?}"))?;}
    blit.end_encoding();crate::finish(&command,&queue,vec![depth.ownership.clone(),stencil.ownership.clone(),color.ownership.clone(),vb.ownership.clone(),colors.ownership.clone(),reading.ownership.clone(),writing.ownership.clone()])?;
    let data=|b:&Buffer|->Result<Vec<u8>,String>{Ok(unsafe{std::slice::from_raw_parts(b.contents().ok_or("native split host buffer not mapped")?.as_ptr(),256*48)}.to_vec())};
    let db=data(&buffers[0])?;let sb=data(&buffers[1])?;let cb=data(&buffers[2])?;let mut bad=[0u64;3];
    for y in 0..48 {for x in 0..64 {
        let z=if x<32{0.0f32}else{0.25};if db[y*256+x*4..y*256+x*4+4]!=z.to_le_bytes(){bad[0]+=1;}
        if sb[y*256+x]!=if x<32{0x7d}else{0x15}{bad[1]+=1;}
        let want=if x<32{64i16}else{0};if (cb[y*256+x*4] as i16-want).abs()>1{bad[2]+=1;}
    }}
    let command=queue.command_buffer().map_err(|e|format!("native split repartner: {e:?}"))?;
    pass.stencil_attachment.texture=Some((*other).clone());pass.stencil_attachment.load_action=rt::LoadAction::Clear;pass.stencil_attachment.clear_stencil=0x38;
    pass.render_target_width=17;pass.render_target_height=7;pass.color_attachments[0].texture=None;
    command.render_command_encoder(&pass).map_err(|e|format!("native split changed pair: {e:?}"))?.end_encoding();
    let mut blit=command.blit_command_encoder().map_err(|e|format!("native split repartner read: {e:?}"))?;
    for(t,b) in [(&depth,&buffers[0]),(&other,&buffers[1]),(&stencil,&buffers[2])] {blit.copy_from_texture_to_buffer(t,Default::default(),[64,48,1],b,rt::BufferLayout{bytes_per_row:256,..Default::default()}).map_err(|e|format!("native split repartner copy: {e:?}"))?;}
    blit.end_encoding();crate::finish(&command,&queue,vec![depth.ownership.clone(),other.ownership.clone()])?;
    let after_db=data(&buffers[0])?;let after_sb=data(&buffers[1])?;let old_sb=data(&buffers[2])?;
    for y in 0..48 {for x in 0..64{if after_db[y*256+x*4..y*256+x*4+4]!=db[y*256+x*4..y*256+x*4+4]{bad[0]+=1;}
        if after_sb[y*256+x]!=if x<32&&y<32{0x38}else{0x26}{bad[1]+=1;}if old_sb[y*256+x]!=sb[y*256+x]{bad[1]+=1;}}}
    let after=device.counters().metrics();let begins=device.native_split_depth_stencil_begins()-starts;
    if begins<2{return Err("native split probe did not execute the private begin ABI".into());}
    Ok([bad[0],bad[1],bad[2],begins,after.attachment_read_copies-before.attachment_read_copies])
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore="requires Vulkan ICD; validates private ABI absence without recording work"]
    fn unsupported_driver_rejects_native_probe_without_recording_work() {
        let path=std::env::temp_dir().join(format!("nmb-split-absent-{}",std::process::id()));
        std::fs::create_dir_all(&path).unwrap();let cache=std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        let (device,registry)=crate::open(c"libvulkan.so.1",&cache).unwrap();
        assert!(!device.native_split_depth_stencil_enabled());
        let before=device.counters().metrics();
        assert_eq!(super::probe(&device).unwrap_err(),"native split DS ABI v1 unavailable");
        let after=device.counters().metrics();assert_eq!(before.passes,after.passes);assert_eq!(before.submissions,after.submissions);
        assert_eq!(device.native_split_depth_stencil_begins(),0);
        drop((registry,device));let _=std::fs::remove_dir_all(path);
    }
}
