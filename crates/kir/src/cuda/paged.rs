use crate::layout::{self, Dialect};

pub struct PagedRows<'a> {
    pub prefix: &'a str,
    pub layers: u32,
    pub rows: u32,
    pub width: u32,
    pub raw: u32,
}

impl PagedRows<'_> {
    pub fn helpers(&self) -> String {
        let PagedRows { prefix, layers, rows, width, raw } = self;
        let within = layout::addr_regions(
            Dialect::Cuda,
            &format!("{prefix}_RAW"),
            &format!("{prefix}_RAW_BYTES"),
            &format!("{prefix}_Q_BYTES"),
            "layer",
            20,
        );
        format!(
            "constexpr int {prefix}_RAW = {raw};
constexpr size_t {prefix}_ROWS = (size_t){rows} * PAGE;
constexpr size_t {prefix}_RAW_BYTES = {prefix}_ROWS * {width} * 2;
constexpr size_t {prefix}_Q_BYTES = {prefix}_ROWS * ({width} + 4);
__device__ __forceinline__ bool {prefix}_q(int layer) {{
    return layer >= {prefix}_RAW;
}}
__device__ __forceinline__ unsigned char* {prefix}_base(const bf16_t* cache, const int* table, int layer, int pos) {{
    size_t within = {within};
    return (unsigned char*)cache + (size_t)table[pos / PAGE] * ({prefix}_RAW * {prefix}_RAW_BYTES + ({layers} - {prefix}_RAW) * {prefix}_Q_BYTES) + within;
}}
__device__ __forceinline__ bf16_t* {prefix}_row(const bf16_t* cache, const int* table, int layer, int r, int pos) {{
    return (bf16_t*)({prefix}_base(cache, table, layer, pos) + ((size_t)r * PAGE + pos % PAGE) * ({prefix}_q(layer) ? {width} : {width} * 2));
}}
__device__ __forceinline__ float* {prefix}_scale_ptr(const bf16_t* cache, const int* table, int layer, int r, int pos) {{
    return (float*)({prefix}_base(cache, table, layer, pos) + {prefix}_ROWS * {width} + ((size_t)r * PAGE + pos % PAGE) * 4);
}}
__device__ __forceinline__ float {prefix}_scale(const bf16_t* cache, const int* table, int layer, int r, int pos) {{
    return {prefix}_q(layer) ? *{prefix}_scale_ptr(cache, table, layer, r, pos) : 1.0f;
}}

"
        )
    }

    pub fn read(&self, row: &str, scale: &str, cache: &str, r: &str) -> String {
        let p = self.prefix;
        format!("const bf16_t* {row} = {p}_row({cache}, table, layer, {r}, t);\n        const float {scale} = {p}_scale({cache}, table, layer, {r}, t);")
    }

    pub fn value(&self, row: &str, scale: &str, at: &str) -> String {
        format!("kv_at({row}, {at}, {scale}, {}_q(layer))", self.prefix)
    }
}
