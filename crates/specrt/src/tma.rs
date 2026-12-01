use anyhow::{Result, ensure};
use cudarc::driver::sys;

pub type TensorMap = [u64; 16];

const DATA_BOX: usize = 64;
const SCALE_BOX: usize = kir::gemm::F4A_TMA_SCALE_BOX;
const ALIGN: u64 = 16;

pub fn tensor_map(ptr: u64, cols: usize, rows: usize, box_cols: usize, box_rows: usize, swizzle: bool) -> Result<TensorMap> {
    ensure!(ptr.is_multiple_of(ALIGN) && cols.is_multiple_of(ALIGN as usize), "tensor map base {ptr:#x} and row pitch {cols} need 16 byte alignment");
    let mut map = std::mem::MaybeUninit::<sys::CUtensorMap>::zeroed();
    let dims = [cols as u64, rows.max(1) as u64];
    let strides = [cols as u64];
    let boxes = [box_cols as u32, box_rows as u32];
    let elem = [1u32, 1];
    let sw = if swizzle { sys::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B } else { sys::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE };
    let r = unsafe {
        sys::cuTensorMapEncodeTiled(
            map.as_mut_ptr(),
            sys::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2,
            ptr as *mut std::ffi::c_void,
            dims.as_ptr(),
            strides.as_ptr(),
            boxes.as_ptr(),
            elem.as_ptr(),
            sys::CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
            sw,
            sys::CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            sys::CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuTensorMapEncodeTiled {cols}x{rows} box {box_cols}x{box_rows}: {r:?}");
    Ok(unsafe { map.assume_init() }.opaque)
}

pub struct Fp4Operands {
    pub xq: u64,
    pub xs: u64,
    pub w: u64,
    pub ws: u64,
}

pub fn fp4_act_maps(p: &Fp4Operands, tokens: usize, n: usize, k: usize, bm: usize, bn: usize) -> Result<[TensorMap; 6]> {
    let (data, scales) = (k / 2, k / crate::nvfp4::GROUP);
    Ok([
        tensor_map(p.xq, data, tokens, DATA_BOX, bm, true)?,
        tensor_map(p.xs, scales, tokens, SCALE_BOX, bm, false)?,
        tensor_map(p.w, data, n, DATA_BOX, bn, true)?,
        tensor_map(p.ws + crate::nvfp4::SCALE_HEADER as u64, scales, n, SCALE_BOX, bn, false)?,
        tensor_map(p.xq, data, tokens, DATA_BOX, bm / 2, true)?,
        tensor_map(p.xs, scales, tokens, SCALE_BOX, bm / 2, false)?,
    ])
}
