# ONNX Parsing

Parses protobuf graph to extract:

- tensor names
- external data references
- shapes
- dtype

---

# Key field

TensorProto:
- field 8 → name
- field 13 → external_data (`location`, `offset`, `length`: kept in `ExternalTensorMeta`)
- field 14 → data_location

---

# Output

Produces:
- OnnxExternalIndex

Used by LoRA system.

`readExternalTensor()` reads one indexed tensor's values from the data file as float32
(fp16 upcast). It refuses a byte range outside the file, a length that is not the shape's,
a location that is not a plain file name in the model's folder, and non-float tensors.
The LoRA system uses it for base weights that are not in the companion file
(docs/30_lora/lora_matching.md).
