use super::prim::{self, St, at, delta_update, gate, gated_output, memory_read, qk_norm};

pub fn body(out_gate: &str, st: St) -> String {
    let mut o = String::new();
    o.push_str(
        &"extern \"C\" __global__ void __launch_bounds__(LA_D * LA_KSPLIT) gdn_step(const float* mix, const float* lin,
                                                                        const float* ba,
                                                                        const float* neg_a, const float* dt_bias,
                                                                        const float* norm_w, float* state,
                                                                        float* out, int slot, int seq_slots,
                                                                        const int* slots) {\n"
            .replace("float* state", &format!("{}* state", st.ty())),
    );
    o.push_str(prim::smem());
    o.push_str(&at(
        4,
        "int h = blockIdx.x;
int seq = blockIdx.y;
mix += (size_t)seq * LA_CONV_DIM;
lin += (size_t)seq * LA_IN_ROWS;
ba += (size_t)seq * LA_BA_ROWS;
out += (size_t)seq * LA_VALUE_DIM;
slot += slots[seq] * seq_slots;
int kh = la_kh(h);
int tid = threadIdx.x;
int v = tid % LA_D;
int ks = tid / LA_D;
",
    ));
    o.push_str(&qk_norm(4, "mix"));
    o.push_str(&gate(4, "ba"));
    o.push_str(&at(4, &format!("{}* S = state + ((size_t)slot * LA_VH + h) * LA_STATE;\nfloat s[KS];\n", st.ty())));
    o.push_str(&memory_read(4, &st.ld("S[k * LA_D + v]"), "mix[LA_V_OFF + h * LA_D + v]"));
    o.push_str(&delta_update(4, st, true));
    o.push_str(&at(4, "__syncthreads();\n"));
    o.push_str(&gated_output(4, "out[h * LA_D + v]", "lin[LA_Z_OFF + h * LA_D + v]", out_gate));
    o.push_str("}\n");
    o
}
