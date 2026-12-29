use specrt::basalt::Pack;
use specrt::draft_block::Tensors;

pub fn drafter_tensors(pack: &Pack) -> Tensors {
    let drafter = pack.gguf("dspark/gguf").unwrap();
    let mut out = Tensors::empty();
    for row in pack.meta()["conversions"]["tensors"].as_array().unwrap() {
        let Some(stored) = row["name"].as_str().unwrap().strip_prefix("dspark/") else { continue };
        let info = drafter.tensor(stored).unwrap_or_else(|| panic!("{stored}"));
        let mut values = vec![0f32; info.shape.iter().product()];
        specrt::gguf::dequantize(info.kind, drafter.data(info), &mut values).unwrap();
        let from = row["from"][0].as_str().unwrap();
        match from.split_once(".experts.0.") {
            None => out.insert(from.to_string(), values),
            Some((before, after)) => {
                let one = values.len() / info.shape[0];
                for (e, expert) in values.chunks(one).enumerate() {
                    out.insert(format!("{before}.experts.{e}.{after}"), expert.to_vec());
                }
            }
        }
    }
    out
}
