import json
import math
import struct
import sys

out = sys.argv[1]
stacks = {
    "num_encoder_layers": [1, 1, 1],
    "downsampling_factor": [1, 2, 4],
    "encoder_dim": [8, 16, 12],
    "feedforward_dim": [12, 16, 12],
    "num_heads": [2, 2, 2],
    "query_head_dim": [4, 4, 4],
    "value_head_dim": [3, 3, 3],
    "pos_head_dim": [2, 2, 2],
    "cnn_module_kernel": [7, 5, 5],
}
dec, join, hidden, shared, block, langs = 16, 16, 16, 8, 12, ["en", "ru", "uk"]
vocab = shared + block * len(langs)
rc = {"shared": shared, "lang_size": block, "n_langs": len(langs), "vocab": vocab, "pos_dim": 8, "decoder_dim": dec, "joiner_dim": join, "context": 2, "blank": 0, "left_context": 16, "chunk": 4, "n_stacks": 3}
for k, v in stacks.items():
    rc.update({f"{k}.{i}": x for i, x in enumerate(v)})
tensors = {}
MASK = (1 << 64) - 1


def values(name, n, low, high):
    seed = 0xCBF29CE484222325
    for b in name.encode():
        seed = ((seed ^ b) * 0x100000001B3) & MASK
    for i in range(1, n + 1):
        z = (seed + i * 0x9E3779B97F4A7C15) & MASK
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield low + (high - low) * (((z ^ (z >> 31)) >> 40) / (1 << 24))


def spread(name, shape, low, high):
    tensors[name] = (list(shape), low, high)


def put(name, *shape, gain=1.0):
    fan = math.prod(shape[1:]) if len(shape) > 1 else 300
    top = round(gain * math.sqrt(3 / fan), 4)
    spread(name, shape, -top, top)


def linear(name, cin, cout, bias=True):
    put(f"{name}.weight", cout, cin)
    if bias:
        put(f"{name}.bias", cout)


def norm(name, d):
    put(f"{name}.bias", d)
    put(f"{name}.log_scale")


def scale(name, d):
    spread(name, (d,), 0.2, 0.9)


for i, cin, cout in [(0, 1, 8), (4, 8, 32), (7, 32, 128)]:
    put(f"encoder_embed.conv.{i}.weight", cout, cin, 3, 3)
    put(f"encoder_embed.conv.{i}.bias", cout)
put("encoder_embed.convnext.depthwise_conv.weight", 128, 1, 7, 7)
put("encoder_embed.convnext.depthwise_conv.bias", 128)
for i, cin, cout in [(1, 128, 16), (2, 16, 128)]:
    put(f"encoder_embed.convnext.pointwise_conv{i}.weight", cout, cin, 1, 1)
    put(f"encoder_embed.convnext.pointwise_conv{i}.bias", cout)
linear("encoder_embed.out", 128 * 19, stacks["encoder_dim"][0])
norm("encoder_embed.out_norm", stacks["encoder_dim"][0])
put("lang_embed.weight", 4, stacks["encoder_dim"][0])
for s in range(3):
    g = {k: v[s] for k, v in stacks.items()}
    d, h, k = g["encoder_dim"], g["num_heads"], g["cnn_module_kernel"]
    down = g["downsampling_factor"] > 1
    for l in range(g["num_encoder_layers"]):
        p = f"encoder.encoders.{s}.{'encoder.' if down else ''}layers.{l}"
        linear(f"{p}.self_attn_weights.in_proj", d, h * (2 * g["query_head_dim"] + g["pos_head_dim"]))
        linear(f"{p}.self_attn_weights.linear_pos", rc["pos_dim"], h * g["pos_head_dim"], False)
        for i in (1, 2, 3):
            linear(f"{p}.feed_forward{i}.in_proj", d, g["feedforward_dim"])
            linear(f"{p}.feed_forward{i}.out_proj", g["feedforward_dim"], d)
        linear(f"{p}.nonlin_attention.in_proj", d, 3 * (3 * d // 4))
        linear(f"{p}.nonlin_attention.out_proj", 3 * d // 4, d)
        for i in (1, 2):
            linear(f"{p}.self_attn{i}.in_proj", d, h * g["value_head_dim"])
            linear(f"{p}.self_attn{i}.out_proj", h * g["value_head_dim"], d)
            c = f"{p}.conv_module{i}"
            linear(f"{c}.in_proj", d, 2 * d)
            linear(f"{c}.out_proj", d, d)
            put(f"{c}.depthwise_conv.causal_conv.weight", d, 1, k // 2 + 1)
            put(f"{c}.depthwise_conv.causal_conv.bias", d)
            put(f"{c}.depthwise_conv.chunkwise_conv.weight", d, 1, k)
            put(f"{c}.depthwise_conv.chunkwise_conv.bias", d)
            put(f"{c}.depthwise_conv.chunkwise_conv_scale", 2, d, k)
        norm(f"{p}.norm", d)
        scale(f"{p}.bypass.bypass_scale", d)
        scale(f"{p}.bypass_mid.bypass_scale", d)
    if down:
        put(f"encoder.encoders.{s}.downsample.bias", g["downsampling_factor"])
        scale(f"encoder.encoders.{s}.out_combiner.bypass_scale", d)
put("encoder.downsample_output.bias", 2)
put("decoder.embedding.weight", vocab, dec, gain=4.0)
put("decoder.conv.weight", dec, 4, 2)
for part, cin in (("ih", dec), ("hh", hidden)):
    put(f"decoder.lstm.weight_{part}_l0", 4 * hidden, cin)
    put(f"decoder.lstm.bias_{part}_l0", 4 * hidden)
put("decoder.lstm_proj.weight", dec, hidden, gain=2.0)
spread("decoder.lstm_gate_m.g", (), 0.8, 0.8)
linear("joiner.encoder_proj", max(stacks["encoder_dim"]), join)
linear("joiner.decoder_proj", dec, join)
linear("joiner.output_linear", join, vocab)
linear("joiner.duration_linear", join, 5)

head, body = {}, bytearray()
for name, (shape, low, high) in tensors.items():
    at = len(body)
    body += struct.pack(f"<{math.prod(shape)}f", *values(name, math.prod(shape), low, high))
    head[name] = {"dtype": "F32", "shape": shape, "data_offsets": [at, len(body)]}
h = json.dumps(head).encode()
h += b" " * (-len(h) % 8)
open(f"{out}/model.safetensors", "wb").write(struct.pack("<Q", len(h)) + h + body)
json.dump([[k, *v] for k, v in tensors.items()], open(f"{out}/weights.json", "w"), separators=(",", ":"))
pieces = ["<blk>", "<sos/eos>", "<unk>", "▁", ",", ".", "?", "ґ"]
for l, letters in zip(langs, ["abcdefghijkl", "абвгдежзийкл", "іїєґабвгдежз"]):
    pieces += [("▁" if i % 3 == 0 else "") + c for i, c in enumerate(letters)]
text = {f"lang.{i}": l for i, l in enumerate(langs)} | {"lang.2.own": "ґҐ"}
json.dump({"format": "TZF3", "architecture": "zipformer", "runtime_config": rc, "text_config": text}, open(f"{out}/config.json", "w"), indent=1, ensure_ascii=False)
json.dump(pieces, open(f"{out}/tokens.json", "w"), ensure_ascii=False)
print(len(tensors), "tensors", len(body), "bytes")
