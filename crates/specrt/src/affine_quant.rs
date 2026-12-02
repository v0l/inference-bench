use crate::quant_map::Tensor;
use anyhow::{Result, bail, ensure};
use kir::Scalar;
use kir::dequant::Affine;
use safetensors::Dtype;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AffineQuant {
    pub bits: u8,
    pub group: u16,
}

impl AffineQuant {
    pub fn affine(self) -> Affine {
        Affine { bits: self.bits, group: self.group, scale: Scalar::F32, bias: Some(Scalar::F32), order: kir::dequant::Pack::Lsb }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffinePlan {
    pub global: AffineQuant,
    pub modules: BTreeMap<String, Option<AffineQuant>>,
}

fn integer(v: &serde_json::Value, key: &str) -> Result<Option<u64>> {
    match v.get(key) {
        None => Ok(None),
        Some(n) => match n.as_u64() {
            Some(n) => Ok(Some(n)),
            None => bail!("quantization {key} is {n}, not a whole number"),
        },
    }
}

fn own(rule: &crate::family::FamilyQuant, entry: &serde_json::Value) -> Result<AffineQuant> {
    let bits = integer(entry, "bits")?.unwrap_or(rule.affine_default_bits as u64);
    let group = integer(entry, "group_size")?.unwrap_or(rule.affine_default_group as u64);
    ensure!(bits <= u8::MAX as u64 && group <= u16::MAX as u64, "quantization bits {bits} group {group} are out of range");
    Ok(AffineQuant { bits: bits as u8, group: group as u16 })
}

fn is_setting(rule: &crate::family::FamilyQuant, key: &str) -> bool {
    key == "bits" || key == "group_size" || key == "mode" || key == rule.method_key
}

impl AffinePlan {
    pub fn from_config(rule: &crate::family::FamilyQuant, config: &serde_json::Value) -> Result<Option<AffinePlan>> {
        let Some(q) = rule.affine_keys.iter().find_map(|k| config.get(k.as_str()).filter(|v| v.is_object())) else { return Ok(None) };
        if q.get(rule.method_key.as_str()).is_some() || rule.affine_keys.is_empty() {
            return Ok(None);
        }
        if let Some(mode) = q.get("mode").and_then(|m| m.as_str()) {
            ensure!(rule.affine_modes.iter().any(|m| m == mode), "quantization mode {mode:?} is not supported ({} are)", rule.affine_modes.join(", "));
        }
        let global = own(rule, q)?;
        let mut modules = BTreeMap::new();
        for (name, entry) in q.as_object().into_iter().flatten().filter(|(k, _)| !is_setting(rule, k)) {
            let parsed = match entry {
                serde_json::Value::Bool(true) => Some(global),
                serde_json::Value::Bool(false) => None,
                serde_json::Value::Object(_) => Some(own(rule, entry)?),
                other => bail!("quantization entry {name} is {other}, not true, false or a table"),
            };
            modules.insert(name.clone(), parsed);
        }
        Ok(Some(AffinePlan { global, modules }))
    }

    pub fn module(&self, module: &str) -> Option<AffineQuant> {
        self.modules.get(module).copied().unwrap_or(Some(self.global))
    }

    pub fn quantized(&self, module: &str, has_scales: bool) -> Option<AffineQuant> {
        if !has_scales {
            return None;
        }
        self.module(module)
    }
}

pub fn scalar_of(dtype: Dtype) -> Result<Scalar> {
    Ok(match dtype {
        Dtype::F16 => Scalar::F16,
        Dtype::BF16 => Scalar::Bf16,
        Dtype::F32 => Scalar::F32,
        other => bail!("affine scales are {other:?}, not f16, bf16 or f32"),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineMatrix {
    pub affine: Affine,
    pub rows: usize,
    pub cols: usize,
}

pub fn read_matrix(module: &str, q: AffineQuant, weight: &Tensor, scales: &Tensor, biases: Option<&Tensor>) -> Result<AffineMatrix> {
    ensure!(weight.dtype == Dtype::U32 && weight.shape.len() == 2, "{module}.weight is {:?} {:?}, expected a U32 matrix", weight.dtype, weight.shape);
    let (rows, words) = (weight.shape[0], weight.shape[1]);
    ensure!((words * 32).is_multiple_of(q.bits as usize), "{module}.weight has {words} words, not a whole number of {}-bit values", q.bits);
    let cols = words * 32 / q.bits as usize;
    let scale = scalar_of(scales.dtype)?;
    ensure!(scales.shape == [rows, cols / q.group as usize], "{module}.scales is {:?}, expected [{rows}, {}]", scales.shape, cols / q.group as usize);
    let bias = match biases {
        Some(b) => {
            ensure!(b.dtype == scales.dtype && b.shape == scales.shape, "{module}.biases is {:?} {:?}, scales are {:?} {:?}", b.dtype, b.shape, scales.dtype, scales.shape);
            Some(scale)
        }
        None => None,
    };
    let affine = Affine { bits: q.bits, group: q.group, scale, bias, order: kir::dequant::Pack::Lsb };
    affine.validate(cols).map_err(|e| anyhow::anyhow!("{module}: {e}"))?;
    Ok(AffineMatrix { affine, rows, cols })
}

pub fn can_fuse(parts: &[AffineMatrix]) -> bool {
    let Some(first) = parts.first() else { return false };
    parts.iter().all(|p| p.affine == first.affine && p.cols == first.cols)
}

pub fn interleave_params(a: &Affine, cols: usize, scales: &[u8], biases: &[u8]) -> Vec<u8> {
    let per_row = a.groups(cols) * a.scale_bytes();
    if a.bias.is_none() {
        return scales.to_vec();
    }
    let mut out = Vec::with_capacity(scales.len() * 2);
    for (s, b) in scales.chunks(per_row).zip(biases.chunks(per_row)) {
        out.extend_from_slice(s);
        out.extend_from_slice(b);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule() -> crate::family::FamilyQuant {
        crate::family::Registry::embedded().describing().unwrap().quantization.clone()
    }

    fn plan(json: &str) -> AffinePlan {
        AffinePlan::from_config(&rule(), &serde_json::from_str(json).unwrap()).unwrap().unwrap()
    }

    #[test]
    fn the_quantization_key_is_read_before_quantization_config() {
        let p = plan(r#"{"quantization": {"group_size": 32, "bits": 3}, "quantization_config": {"group_size": 128, "bits": 8}}"#);
        assert_eq!(p.global, AffineQuant { bits: 3, group: 32 });
        let q = plan(r#"{"quantization_config": {"group_size": 128, "bits": 8}}"#);
        assert_eq!(q.global, AffineQuant { bits: 8, group: 128 });
    }

    #[test]
    fn a_method_keyed_config_is_not_mlx() {
        let r = rule();
        let c: serde_json::Value = serde_json::from_str(r#"{"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128}}"#).unwrap();
        assert_eq!(AffinePlan::from_config(&r, &c).unwrap(), None);
        assert_eq!(AffinePlan::from_config(&r, &serde_json::json!({})).unwrap(), None);
    }

    #[test]
    fn module_overrides_use_their_own_defaults_inherit_or_leave_unquantised() {
        let p = plan(
            r#"{"quantization": {"group_size": 128, "bits": 4, "model.layers.0.mlp.down_proj": {"bits": 8}, "model.layers.0.self_attn.q_proj": true, "lm_head": false, "model.layers.1.mlp.up_proj": {"group_size": 32}}}"#,
        );
        assert_eq!(p.module("model.layers.0.mlp.down_proj"), Some(AffineQuant { bits: 8, group: 64 }));
        assert_eq!(p.module("model.layers.0.self_attn.q_proj"), Some(AffineQuant { bits: 4, group: 128 }));
        assert_eq!(p.module("lm_head"), None);
        assert_eq!(p.module("model.layers.1.mlp.up_proj"), Some(AffineQuant { bits: 4, group: 32 }));
        assert_eq!(p.module("model.layers.2.mlp.up_proj"), Some(AffineQuant { bits: 4, group: 128 }));
        assert_eq!(p.quantized("model.layers.2.mlp.up_proj", false), None);
    }

    #[test]
    fn an_unknown_mode_is_refused() {
        let r = rule();
        let c: serde_json::Value = serde_json::from_str(r#"{"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}}"#).unwrap();
        assert!(AffinePlan::from_config(&r, &c).unwrap_err().to_string().contains("mxfp4"));
    }

    fn tensor(dtype: Dtype, shape: &[usize]) -> Tensor {
        Tensor { dtype, shape: shape.to_vec() }
    }

    #[test]
    fn tensors_give_the_description_and_the_width() {
        let q = AffineQuant { bits: 4, group: 64 };
        let m = read_matrix("m", q, &tensor(Dtype::U32, &[128, 112]), &tensor(Dtype::F16, &[128, 14]), Some(&tensor(Dtype::F16, &[128, 14]))).unwrap();
        assert_eq!((m.rows, m.cols), (128, 896));
        assert_eq!(m.affine, Affine::mlx(4, 64, Scalar::F16));
        let three = AffineQuant { bits: 3, group: 32 };
        let m = read_matrix("m", three, &tensor(Dtype::U32, &[8, 12]), &tensor(Dtype::BF16, &[8, 4]), Some(&tensor(Dtype::BF16, &[8, 4]))).unwrap();
        assert_eq!(m.cols, 128);
    }

    #[test]
    fn mismatched_tensors_are_refused_by_name() {
        let q = AffineQuant { bits: 4, group: 64 };
        let w = tensor(Dtype::U32, &[128, 112]);
        let e = read_matrix("m", q, &w, &tensor(Dtype::F16, &[128, 13]), None).unwrap_err().to_string();
        assert!(e.contains("m.scales"), "{e}");
        let e = read_matrix("m", q, &w, &tensor(Dtype::F16, &[128, 14]), Some(&tensor(Dtype::BF16, &[128, 14]))).unwrap_err().to_string();
        assert!(e.contains("m.biases"), "{e}");
        let e = read_matrix("m", q, &tensor(Dtype::U8, &[128, 112]), &tensor(Dtype::F16, &[128, 14]), None).unwrap_err().to_string();
        assert!(e.contains("m.weight"), "{e}");
    }

    #[test]
    fn stacks_fuse_only_when_bits_group_width_and_dtype_agree() {
        let f16 = |bits, group, cols| AffineMatrix { affine: Affine::mlx(bits, group, Scalar::F16), rows: 64, cols };
        assert!(can_fuse(&[f16(4, 64, 896), f16(4, 64, 896), f16(4, 64, 896)]));
        assert!(!can_fuse(&[f16(4, 64, 896), f16(8, 64, 896)]));
        assert!(!can_fuse(&[f16(4, 64, 896), f16(4, 32, 896)]));
        assert!(!can_fuse(&[f16(4, 64, 896), f16(4, 64, 1024)]));
        let bf = AffineMatrix { affine: Affine::mlx(4, 64, Scalar::Bf16), rows: 64, cols: 896 };
        assert!(!can_fuse(&[f16(4, 64, 896), bf]));
        assert!(!can_fuse(&[]));
    }

    #[test]
    fn scales_and_biases_interleave_per_row() {
        let a = Affine::mlx(4, 64, Scalar::F16);
        let out = interleave_params(&a, 128, &[1, 1, 2, 2, 3, 3, 4, 4], &[9, 9, 8, 8, 7, 7, 6, 6]);
        assert_eq!(out, [1, 1, 2, 2, 9, 9, 8, 8, 3, 3, 4, 4, 7, 7, 6, 6]);
    }
}
