; SPDX-License-Identifier: MIT
; Synthetic regression: read stencil texel (0,0) and display uint/255 in red.
target triple = "air64_v28-apple-macosx26.0.0"
define <4 x float> @stencil_feedback(<4 x float> %position, <4 x float> %color, ptr addrspace(1) %texture) {
entry:
  %sampler = call ptr addrspace(2) @air.get_read_sampler()
  %read = call { <4 x i32>, i8 } @air.read_texture_2d.u.v4i32(ptr addrspace(1) %texture, ptr addrspace(2) %sampler, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %values = extractvalue { <4 x i32>, i8 } %read, 0
  %value = extractelement <4 x i32> %values, i32 0
  %float = uitofp i32 %value to float
  %red = fdiv float %float, 2.550000e+02
  %result = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %red, i32 0
  ret <4 x float> %result
}
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x i32>, i8 } @air.read_texture_2d.u.v4i32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
!air.fragment = !{!0}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @stencil_feedback, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !5, !6}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!5 = !{i32 1, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"color", !"air.arg_unused"}
!6 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<uint, read>", !"air.arg_name", !"stencil"}
!8 = !{i32 2, i32 8, i32 0}
!9 = !{!"Metal", i32 4, i32 0, i32 0}
