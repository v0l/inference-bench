use super::dequant;
use super::rowmath;
use super::rows;
use crate::cuda::gemm::prim;

pub(super) fn scalar_readers() -> String {
    format!(
        "#ifndef GG_SCALAR_READERS\n#define GG_SCALAR_READERS\n{}{}{}#endif\n",
        prim::f16_to_f32("gg_f16"),
        prim::ldg_reader("gg_u16", "unsigned short"),
        prim::ldg_reader("gg_u32", "unsigned")
    )
}

pub fn body() -> String {
    [
        rows::format_ids(),
        scalar_readers(),
        rows::bytes_fn(),
        super::iq::tables(),
        super::iq::dequant8_iq(),
        prim::byte_of_words("gg_byte"),
        dequant::scale_min(),
        dequant::dequant8(),
        super::iq::table_row(),
        r##"__device__ __forceinline__ void gg_load8(const void* w, const unsigned* table, int row, int k, float* out) {
    int type;
    const unsigned char* base = gg_row(w, table, row, type);
    gg_dequant8(base + (size_t)(k / GG_SB) * gg_bytes(type), type, (k % GG_SB) / 8, out);
}

"##
        .to_string(),
        rowmath::fused_rows(),
        rowmath::fused_dots(),
        dequant::row_dot(),
        dequant::dequant_rows_kernel(),
    ]
    .concat()
}
