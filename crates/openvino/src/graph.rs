//! OpenVINO IR v11 XML and aligned `.bin` graph builder shared by all models.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use crate::int8_weights::{Int8Weight, f32_slice_to_f16};
use crate::runtime::ElementType;
use crate::safetensors::WeightSource;
use crate::{OpenVinoError, Result, write_ir_pair_atomic};

pub const LAYER_NORM_EPS: f32 = 1e-5;
const BIN_ALIGNMENT: usize = 64;
const RUNTIME_VERSION: &str = "2026.5.1";

/// Reference to a specific output port of a layer inside an `IrGraph`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OutputPort {
    pub layer_id: usize,
    /// Zero-based output index within the layer (`0` for single-output ops).
    pub output_index: usize,
}

#[derive(Clone, Debug)]
struct PortMeta {
    element_type: ElementType,
    shape: Vec<i64>,
    names: Vec<String>,
}

#[derive(Clone, Debug)]
struct Layer {
    id: usize,
    name: String,
    op_type: String,
    version: &'static str,
    attrs: Vec<(String, String)>,
    rt_info: Vec<(String, String)>,
    inputs: Vec<OutputPort>,
    outputs: Vec<PortMeta>,
}

/// Complete serialized OpenVINO IR v11 model (`.xml` text and aligned `.bin` constants).
#[derive(Clone, Debug)]
pub struct SerializedIr {
    pub name: String,
    pub xml: String,
    pub bin: Vec<u8>,
}

impl SerializedIr {
    /// Writes `.bin` then `.xml` atomically so `.xml` lands last.
    pub fn write_to(&self, xml_path: &Path) -> Result<()> {
        write_ir_pair_atomic(xml_path, &self.xml, &self.bin)
    }
}

/// Builder for OpenVINO IR v11 graphs with automatic port numbering, shape tracking, and `.bin` packing.
#[derive(Clone, Debug)]
pub struct IrGraph {
    model_name: String,
    layers: Vec<Layer>,
    bin: Vec<u8>,
    variables: BTreeSet<String>,
}

impl IrGraph {
    pub fn new(model_name: impl Into<String>) -> Self {
        Self { model_name: model_name.into(), layers: Vec::new(), bin: Vec::new(), variables: BTreeSet::new() }
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn port_shape(&self, port: OutputPort) -> &[i64] {
        &self.layers[port.layer_id].outputs[port.output_index].shape
    }

    pub fn port_type(&self, port: OutputPort) -> ElementType {
        self.layers[port.layer_id].outputs[port.output_index].element_type
    }

    pub fn set_tensor_name(&mut self, port: OutputPort, name: impl Into<String>) {
        let names = &mut self.layers[port.layer_id].outputs[port.output_index].names;
        let name = name.into();
        if !names.contains(&name) {
            names.push(name);
        }
    }

    fn push_layer(
        &mut self,
        name: Option<String>,
        op_type: &str,
        version: &'static str,
        attrs: Vec<(String, String)>,
        inputs: Vec<OutputPort>,
        outputs: Vec<PortMeta>,
    ) -> usize {
        let id = self.layers.len();
        let name = name.unwrap_or_else(|| format!("{op_type}_{id}"));
        self.layers.push(Layer {
            id,
            name,
            op_type: op_type.to_owned(),
            version,
            attrs,
            rt_info: Vec::new(),
            inputs,
            outputs,
        });
        id
    }

    fn append_bin(&mut self, bytes: &[u8]) -> (usize, usize) {
        if bytes.is_empty() {
            return (0, 0);
        }
        let rem = self.bin.len() % BIN_ALIGNMENT;
        if rem != 0 {
            self.bin.resize(self.bin.len() + (BIN_ALIGNMENT - rem), 0);
        }
        let offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        (offset, bytes.len())
    }

    pub fn parameter(&mut self, shape: &[i64], element_type: ElementType, name: &str) -> OutputPort {
        let shape_str = format_partial_shape(shape);
        let id = self.push_layer(
            Some(name.to_owned()),
            "Parameter",
            "opset1",
            vec![("shape".to_owned(), shape_str), ("element_type".to_owned(), element_type.ir_type_name().to_owned())],
            Vec::new(),
            vec![PortMeta { element_type, shape: shape.to_vec(), names: vec![name.to_owned()] }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn constant_raw(&mut self, element_type: ElementType, shape: &[usize], bytes: &[u8]) -> OutputPort {
        let (offset, size) = self.append_bin(bytes);
        let shape_i64: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        let shape_str = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        let id = self.push_layer(
            None,
            "Const",
            "opset1",
            vec![
                ("element_type".to_owned(), element_type.ir_type_name().to_owned()),
                ("shape".to_owned(), shape_str),
                ("offset".to_owned(), offset.to_string()),
                ("size".to_owned(), size.to_string()),
            ],
            Vec::new(),
            vec![PortMeta { element_type, shape: shape_i64, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn constant_f32(&mut self, shape: &[usize], values: &[f32]) -> OutputPort {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.constant_raw(ElementType::F32, shape, &bytes)
    }

    pub fn constant_f16_from_f32(&mut self, shape: &[usize], values: &[f32]) -> OutputPort {
        let bits = f32_slice_to_f16(values);
        let mut bytes = Vec::with_capacity(bits.len() * 2);
        for b in bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        self.constant_raw(ElementType::F16, shape, &bytes)
    }

    pub fn constant_i8(&mut self, shape: &[usize], values: &[i8]) -> OutputPort {
        let bytes: Vec<u8> = values.iter().map(|&v| v as u8).collect();
        self.constant_raw(ElementType::I8, shape, &bytes)
    }

    pub fn constant_i64(&mut self, shape: &[usize], values: &[i64]) -> OutputPort {
        let mut bytes = Vec::with_capacity(values.len() * 8);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.constant_raw(ElementType::I64, shape, &bytes)
    }

    pub fn constant_i32(&mut self, shape: &[usize], values: &[i32]) -> OutputPort {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.constant_raw(ElementType::I32, shape, &bytes)
    }

    pub fn scalar_f32(&mut self, value: f32) -> OutputPort {
        self.constant_f32(&[], &[value])
    }

    pub fn scalar_i64(&mut self, value: i64) -> OutputPort {
        self.constant_i64(&[], &[value])
    }

    pub fn vec_i64(&mut self, values: &[i64]) -> OutputPort {
        self.constant_i64(&[values.len()], values)
    }

    pub fn result(&mut self, input: OutputPort) -> usize {
        self.push_layer(None, "Result", "opset1", Vec::new(), vec![input], Vec::new())
    }

    pub fn convert(&mut self, input: OutputPort, dst: ElementType) -> OutputPort {
        let shape = self.port_shape(input).to_vec();
        let id = self.push_layer(
            None,
            "Convert",
            "opset1",
            vec![("destination_type".to_owned(), dst.ir_type_name().to_owned())],
            vec![input],
            vec![PortMeta { element_type: dst, shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    /// Emits `Convert` tagged with `DisableConstantFolding` so int8 weights remain compressed.
    pub fn convert_keep_compressed(&mut self, input: OutputPort, dst: ElementType) -> OutputPort {
        let out = self.convert(input, dst);
        self.layers[out.layer_id].rt_info.push(("DisableConstantFolding".to_owned(), "0".to_owned()));
        out
    }

    /// Emits `int8 -> Convert(f32, DisableConstantFolding) -> Multiply(scale)`.
    pub fn int8_dequant(&mut self, packed: &Int8Weight) -> OutputPort {
        let q = self.constant_i8(&packed.shape, &packed.values);
        let wide = self.convert_keep_compressed(q, ElementType::F32);
        let scale = self.constant_f32(&packed.scale_shape, &packed.scales);
        self.multiply(wide, scale)
    }

    pub fn matmul(&mut self, a: OutputPort, b: OutputPort, transpose_a: bool, transpose_b: bool) -> OutputPort {
        let dtype = self.port_type(a);
        let out_shape = infer_matmul_shape(self.port_shape(a), self.port_shape(b), transpose_a, transpose_b);
        let id = self.push_layer(
            None,
            "MatMul",
            "opset1",
            vec![
                ("transpose_a".to_owned(), bool_str(transpose_a).to_owned()),
                ("transpose_b".to_owned(), bool_str(transpose_b).to_owned()),
            ],
            vec![a, b],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    fn binary_op(
        &mut self,
        op_type: &str,
        version: &'static str,
        a: OutputPort,
        b: OutputPort,
        out_type: ElementType,
    ) -> OutputPort {
        let out_shape = broadcast_shapes(self.port_shape(a), self.port_shape(b));
        let mut attrs = vec![("auto_broadcast".to_owned(), "numpy".to_owned())];
        if op_type == "Divide" {
            attrs.push(("m_pythondiv".to_owned(), "true".to_owned()));
        }
        let id = self.push_layer(
            None,
            op_type,
            version,
            attrs,
            vec![a, b],
            vec![PortMeta { element_type: out_type, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn add(&mut self, a: OutputPort, b: OutputPort) -> OutputPort {
        let t = self.port_type(a);
        self.binary_op("Add", "opset1", a, b, t)
    }

    pub fn subtract(&mut self, a: OutputPort, b: OutputPort) -> OutputPort {
        let t = self.port_type(a);
        self.binary_op("Subtract", "opset1", a, b, t)
    }

    pub fn multiply(&mut self, a: OutputPort, b: OutputPort) -> OutputPort {
        let t = self.port_type(a);
        self.binary_op("Multiply", "opset1", a, b, t)
    }

    pub fn divide(&mut self, a: OutputPort, b: OutputPort) -> OutputPort {
        let t = self.port_type(a);
        self.binary_op("Divide", "opset1", a, b, t)
    }

    pub fn less(&mut self, a: OutputPort, b: OutputPort) -> OutputPort {
        self.binary_op("Less", "opset1", a, b, ElementType::Boolean)
    }

    pub fn less_equal(&mut self, a: OutputPort, b: OutputPort) -> OutputPort {
        self.binary_op("LessEqual", "opset1", a, b, ElementType::Boolean)
    }

    pub fn greater(&mut self, a: OutputPort, b: OutputPort) -> OutputPort {
        self.binary_op("Greater", "opset1", a, b, ElementType::Boolean)
    }

    pub fn bitwise_and(&mut self, a: OutputPort, b: OutputPort) -> OutputPort {
        let t = self.port_type(a);
        self.binary_op("BitwiseAnd", "opset13", a, b, t)
    }

    pub fn select(&mut self, cond: OutputPort, then_val: OutputPort, else_val: OutputPort) -> OutputPort {
        let dtype = self.port_type(then_val);
        let s1 = broadcast_shapes(self.port_shape(cond), self.port_shape(then_val));
        let out_shape = broadcast_shapes(&s1, self.port_shape(else_val));
        let id = self.push_layer(
            None,
            "Select",
            "opset1",
            vec![("auto_broadcast".to_owned(), "numpy".to_owned())],
            vec![cond, then_val, else_val],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    fn unary_op(
        &mut self,
        op_type: &str,
        version: &'static str,
        attrs: Vec<(String, String)>,
        x: OutputPort,
    ) -> OutputPort {
        let dtype = self.port_type(x);
        let shape = self.port_shape(x).to_vec();
        let id = self.push_layer(
            None,
            op_type,
            version,
            attrs,
            vec![x],
            vec![PortMeta { element_type: dtype, shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn sqrt(&mut self, x: OutputPort) -> OutputPort {
        self.unary_op("Sqrt", "opset1", Vec::new(), x)
    }

    pub fn relu(&mut self, x: OutputPort) -> OutputPort {
        self.unary_op("ReLU", "opset1", Vec::new(), x)
    }

    pub fn sigmoid(&mut self, x: OutputPort) -> OutputPort {
        self.unary_op("Sigmoid", "opset1", Vec::new(), x)
    }

    pub fn tanh(&mut self, x: OutputPort) -> OutputPort {
        self.unary_op("Tanh", "opset1", Vec::new(), x)
    }

    pub fn swish(&mut self, x: OutputPort) -> OutputPort {
        self.unary_op("Swish", "opset4", Vec::new(), x)
    }

    pub fn gelu_erf(&mut self, x: OutputPort) -> OutputPort {
        self.unary_op("Gelu", "opset7", vec![("approximation_mode".to_owned(), "erf".to_owned())], x)
    }

    pub fn softmax(&mut self, x: OutputPort, axis: i64) -> OutputPort {
        self.unary_op("SoftMax", "opset8", vec![("axis".to_owned(), axis.to_string())], x)
    }

    pub fn reduce_mean(&mut self, x: OutputPort, axes: &[i64], keep_dims: bool) -> OutputPort {
        let dtype = self.port_type(x);
        let in_shape = self.port_shape(x).to_vec();
        let rank = in_shape.len() as i64;
        let norm_axes: BTreeSet<usize> = axes.iter().map(|&a| normalize_axis(a, rank)).collect();
        let mut out_shape = Vec::new();
        for (i, &d) in in_shape.iter().enumerate() {
            if norm_axes.contains(&i) {
                if keep_dims {
                    out_shape.push(1);
                }
            } else {
                out_shape.push(d);
            }
        }
        let axes_const = self.vec_i64(axes);
        let id = self.push_layer(
            None,
            "ReduceMean",
            "opset1",
            vec![("keep_dims".to_owned(), bool_str(keep_dims).to_owned())],
            vec![x, axes_const],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn mvn(
        &mut self,
        x: OutputPort,
        axes: &[i64],
        normalize_variance: bool,
        eps: f32,
        eps_mode: &str,
    ) -> OutputPort {
        let dtype = self.port_type(x);
        let shape = self.port_shape(x).to_vec();
        let axes_const = self.vec_i64(axes);
        let id = self.push_layer(
            None,
            "MVN",
            "opset6",
            vec![
                ("eps".to_owned(), format!("{eps:e}")),
                ("eps_mode".to_owned(), eps_mode.to_owned()),
                ("normalize_variance".to_owned(), bool_str(normalize_variance).to_owned()),
            ],
            vec![x, axes_const],
            vec![PortMeta { element_type: dtype, shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn reshape_static(&mut self, x: OutputPort, target: &[i64], special_zero: bool) -> OutputPort {
        let shape_const = self.vec_i64(target);
        let out_shape = infer_reshape(self.port_shape(x), target, special_zero);
        self.reshape_with_meta(x, shape_const, special_zero, out_shape)
    }

    pub fn reshape_dynamic(
        &mut self,
        x: OutputPort,
        shape_node: OutputPort,
        special_zero: bool,
        out_shape: Vec<i64>,
    ) -> OutputPort {
        self.reshape_with_meta(x, shape_node, special_zero, out_shape)
    }

    fn reshape_with_meta(
        &mut self,
        x: OutputPort,
        shape_node: OutputPort,
        special_zero: bool,
        out_shape: Vec<i64>,
    ) -> OutputPort {
        let dtype = self.port_type(x);
        let id = self.push_layer(
            None,
            "Reshape",
            "opset1",
            vec![("special_zero".to_owned(), bool_str(special_zero).to_owned())],
            vec![x, shape_node],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn transpose(&mut self, x: OutputPort, order: &[i64]) -> OutputPort {
        let dtype = self.port_type(x);
        let in_shape = self.port_shape(x);
        let out_shape: Vec<i64> = order.iter().map(|&idx| in_shape[idx as usize]).collect();
        let perm = self.vec_i64(order);
        let id = self.push_layer(
            None,
            "Transpose",
            "opset1",
            Vec::new(),
            vec![x, perm],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn unsqueeze(&mut self, x: OutputPort, axes: &[i64]) -> OutputPort {
        let dtype = self.port_type(x);
        let in_shape = self.port_shape(x).to_vec();
        let out_rank = in_shape.len() + axes.len();
        let mut norm_axes: Vec<usize> = axes.iter().map(|&a| normalize_axis(a, out_rank as i64)).collect();
        norm_axes.sort_unstable();
        let mut out_shape = in_shape;
        for ax in norm_axes {
            out_shape.insert(ax.min(out_shape.len()), 1);
        }
        let axes_const = self.vec_i64(axes);
        let id = self.push_layer(
            None,
            "Unsqueeze",
            "opset1",
            Vec::new(),
            vec![x, axes_const],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn squeeze(&mut self, x: OutputPort, axes: &[i64]) -> OutputPort {
        let dtype = self.port_type(x);
        let in_shape = self.port_shape(x).to_vec();
        let rank = in_shape.len() as i64;
        let remove: BTreeSet<usize> = axes.iter().map(|&a| normalize_axis(a, rank)).collect();
        let out_shape: Vec<i64> =
            in_shape.into_iter().enumerate().filter_map(|(i, d)| (!remove.contains(&i)).then_some(d)).collect();
        let axes_const = self.vec_i64(axes);
        let id = self.push_layer(
            None,
            "Squeeze",
            "opset1",
            Vec::new(),
            vec![x, axes_const],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn concat(&mut self, inputs: &[OutputPort], axis: i64) -> OutputPort {
        let dtype = self.port_type(inputs[0]);
        let first_shape = self.port_shape(inputs[0]).to_vec();
        let norm = normalize_axis(axis, first_shape.len() as i64);
        let mut out_shape = first_shape;
        let mut sum_dim: Option<i64> = Some(0);
        for &inp in inputs {
            let d = self.port_shape(inp)[norm];
            if d < 0 {
                sum_dim = None;
            } else if let Some(acc) = sum_dim {
                sum_dim = Some(acc + d);
            }
        }
        out_shape[norm] = sum_dim.unwrap_or(-1);
        let id = self.push_layer(
            None,
            "Concat",
            "opset1",
            vec![("axis".to_owned(), axis.to_string())],
            inputs.to_vec(),
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn slice(
        &mut self,
        data: OutputPort,
        start: OutputPort,
        stop: OutputPort,
        step: OutputPort,
        axes: OutputPort,
        out_shape: Vec<i64>,
    ) -> OutputPort {
        let dtype = self.port_type(data);
        let id = self.push_layer(
            None,
            "Slice",
            "opset8",
            Vec::new(),
            vec![data, start, stop, step, axes],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn slice_axis_const(&mut self, data: OutputPort, start: i64, stop: i64, step: i64, axis: i64) -> OutputPort {
        let in_shape = self.port_shape(data).to_vec();
        let norm = normalize_axis(axis, in_shape.len() as i64);
        let mut out_shape = in_shape.clone();
        if in_shape[norm] >= 0 && step > 0 {
            let len = in_shape[norm];
            let s = if start < 0 { (len + start).max(0) } else { start.min(len) };
            let e = if stop == i64::MAX {
                len
            } else if stop < 0 {
                (len + stop).max(0)
            } else {
                stop.min(len)
            };
            out_shape[norm] = if e > s { (e - s + step - 1) / step } else { 0 };
        } else {
            out_shape[norm] = -1;
        }
        let s = self.vec_i64(&[start]);
        let e = self.vec_i64(&[stop]);
        let st = self.vec_i64(&[step]);
        let ax = self.vec_i64(&[axis]);
        self.slice(data, s, e, st, ax, out_shape)
    }

    pub fn split(&mut self, data: OutputPort, axis: i64, num_splits: usize) -> Vec<OutputPort> {
        let dtype = self.port_type(data);
        let in_shape = self.port_shape(data).to_vec();
        let norm = normalize_axis(axis, in_shape.len() as i64);
        let mut out_shape = in_shape;
        if out_shape[norm] >= 0 {
            out_shape[norm] /= num_splits as i64;
        }
        let ax = self.scalar_i64(axis);
        let outputs = (0..num_splits)
            .map(|_| PortMeta { element_type: dtype, shape: out_shape.clone(), names: Vec::new() })
            .collect();
        let id = self.push_layer(
            None,
            "Split",
            "opset1",
            vec![("num_splits".to_owned(), num_splits.to_string())],
            vec![data, ax],
            outputs,
        );
        (0..num_splits).map(|output_index| OutputPort { layer_id: id, output_index }).collect()
    }

    pub fn variadic_split(&mut self, data: OutputPort, axis: i64, lengths: &[i64]) -> Vec<OutputPort> {
        let dtype = self.port_type(data);
        let in_shape = self.port_shape(data).to_vec();
        let norm = normalize_axis(axis, in_shape.len() as i64);
        let ax = self.scalar_i64(axis);
        let lens = self.vec_i64(lengths);
        let outputs = lengths
            .iter()
            .map(|&len| {
                let mut s = in_shape.clone();
                s[norm] = len;
                PortMeta { element_type: dtype, shape: s, names: Vec::new() }
            })
            .collect();
        let id = self.push_layer(None, "VariadicSplit", "opset1", Vec::new(), vec![data, ax, lens], outputs);
        (0..lengths.len()).map(|output_index| OutputPort { layer_id: id, output_index }).collect()
    }

    pub fn gather(&mut self, data: OutputPort, indices: OutputPort, axis: i64) -> OutputPort {
        let dtype = self.port_type(data);
        let data_shape = self.port_shape(data).to_vec();
        let idx_shape = self.port_shape(indices).to_vec();
        let norm = normalize_axis(axis, data_shape.len() as i64);
        let mut out_shape = Vec::with_capacity(data_shape.len() - 1 + idx_shape.len());
        out_shape.extend_from_slice(&data_shape[..norm]);
        out_shape.extend_from_slice(&idx_shape);
        out_shape.extend_from_slice(&data_shape[norm + 1..]);
        let ax = self.scalar_i64(axis);
        let id = self.push_layer(
            None,
            "Gather",
            "opset8",
            vec![("batch_dims".to_owned(), "0".to_owned())],
            vec![data, indices, ax],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn broadcast(
        &mut self,
        data: OutputPort,
        target_shape: OutputPort,
        mode: &str,
        out_shape: Vec<i64>,
    ) -> OutputPort {
        let dtype = self.port_type(data);
        let id = self.push_layer(
            None,
            "Broadcast",
            "opset3",
            vec![("mode".to_owned(), mode.to_owned())],
            vec![data, target_shape],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn pad_constant(
        &mut self,
        data: OutputPort,
        pads_begin: &[i64],
        pads_end: &[i64],
        pad_value: f32,
    ) -> OutputPort {
        let dtype = self.port_type(data);
        let in_shape = self.port_shape(data).to_vec();
        let out_shape: Vec<i64> = in_shape
            .iter()
            .enumerate()
            .map(|(i, &d)| if d < 0 { -1 } else { d + pads_begin[i] + pads_end[i] })
            .collect();
        let pb = self.vec_i64(pads_begin);
        let pe = self.vec_i64(pads_end);
        let pv = self.scalar_f32(pad_value);
        let id = self.push_layer(
            None,
            "Pad",
            "opset12",
            vec![("pad_mode".to_owned(), "constant".to_owned())],
            vec![data, pb, pe, pv],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn convolution(
        &mut self,
        data: OutputPort,
        filters: OutputPort,
        strides: &[usize],
        pads_begin: &[usize],
        pads_end: &[usize],
        dilations: &[usize],
    ) -> OutputPort {
        let dtype = self.port_type(data);
        let out_shape = infer_conv_shape(
            self.port_shape(data),
            self.port_shape(filters),
            strides,
            pads_begin,
            pads_end,
            dilations,
            false,
        );
        let id = self.push_layer(
            None,
            "Convolution",
            "opset1",
            conv_attrs(strides, pads_begin, pads_end, dilations),
            vec![data, filters],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn group_convolution(
        &mut self,
        data: OutputPort,
        filters: OutputPort,
        strides: &[usize],
        pads_begin: &[usize],
        pads_end: &[usize],
        dilations: &[usize],
    ) -> OutputPort {
        let dtype = self.port_type(data);
        let out_shape = infer_conv_shape(
            self.port_shape(data),
            self.port_shape(filters),
            strides,
            pads_begin,
            pads_end,
            dilations,
            true,
        );
        let id = self.push_layer(
            None,
            "GroupConvolution",
            "opset1",
            conv_attrs(strides, pads_begin, pads_end, dilations),
            vec![data, filters],
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn scaled_dot_product_attention(
        &mut self,
        q: OutputPort,
        k: OutputPort,
        v: OutputPort,
        mask: Option<OutputPort>,
        causal: bool,
    ) -> OutputPort {
        let dtype = self.port_type(q);
        let mut out_shape = self.port_shape(q).to_vec();
        let v_shape = self.port_shape(v);
        if let (Some(last), Some(&v_last)) = (out_shape.last_mut(), v_shape.last()) {
            *last = v_last;
        }
        let mut inputs = vec![q, k, v];
        if let Some(m) = mask {
            inputs.push(m);
        }
        let id = self.push_layer(
            None,
            "ScaledDotProductAttention",
            "opset13",
            vec![("causal".to_owned(), bool_str(causal).to_owned())],
            inputs,
            vec![PortMeta { element_type: dtype, shape: out_shape, names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn shape_of(&mut self, x: OutputPort) -> OutputPort {
        let rank = self.port_shape(x).len() as i64;
        let id = self.push_layer(
            None,
            "ShapeOf",
            "opset3",
            vec![("output_type".to_owned(), "i64".to_owned())],
            vec![x],
            vec![PortMeta { element_type: ElementType::I64, shape: vec![rank], names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn range(
        &mut self,
        start: OutputPort,
        stop: OutputPort,
        step: OutputPort,
        out_type: ElementType,
    ) -> OutputPort {
        let id = self.push_layer(
            None,
            "Range",
            "opset4",
            vec![("output_type".to_owned(), out_type.ir_type_name().to_owned())],
            vec![start, stop, step],
            vec![PortMeta { element_type: out_type, shape: vec![-1], names: Vec::new() }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn read_value(
        &mut self,
        init: OutputPort,
        variable_id: &str,
        variable_type: ElementType,
        variable_shape: &[i64],
        tensor_name: Option<&str>,
    ) -> OutputPort {
        self.variables.insert(variable_id.to_owned());
        let names = tensor_name.map(|n| vec![n.to_owned()]).unwrap_or_default();
        let id = self.push_layer(
            None,
            "ReadValue",
            "opset6",
            vec![
                ("variable_id".to_owned(), variable_id.to_owned()),
                ("variable_type".to_owned(), variable_type.ir_type_name().to_owned()),
                ("variable_shape".to_owned(), format_partial_shape(variable_shape)),
            ],
            vec![init],
            vec![PortMeta { element_type: variable_type, shape: variable_shape.to_vec(), names }],
        );
        OutputPort { layer_id: id, output_index: 0 }
    }

    pub fn assign(&mut self, value: OutputPort, variable_id: &str) -> usize {
        self.push_layer(
            None,
            "Assign",
            "opset6",
            vec![("variable_id".to_owned(), variable_id.to_owned())],
            vec![value],
            Vec::new(),
        )
    }

    /// Emits `TopK` opset11 returning `(values_port, indices_port)`.
    pub fn topk(
        &mut self,
        data: OutputPort,
        k: i64,
        axis: i64,
        mode: &str,
        sort: &str,
        index_element_type: ElementType,
    ) -> (OutputPort, OutputPort) {
        let dtype = self.port_type(data);
        let mut out_shape = self.port_shape(data).to_vec();
        let norm = normalize_axis(axis, out_shape.len() as i64);
        out_shape[norm] = k;
        let k_node = self.scalar_i64(k);
        let id = self.push_layer(
            None,
            "TopK",
            "opset11",
            vec![
                ("axis".to_owned(), axis.to_string()),
                ("mode".to_owned(), mode.to_owned()),
                ("sort".to_owned(), sort.to_owned()),
                ("index_element_type".to_owned(), index_element_type.ir_type_name().to_owned()),
                ("stable".to_owned(), "false".to_owned()),
            ],
            vec![data, k_node],
            vec![
                PortMeta { element_type: dtype, shape: out_shape.clone(), names: Vec::new() },
                PortMeta { element_type: index_element_type, shape: out_shape, names: Vec::new() },
            ],
        );
        (OutputPort { layer_id: id, output_index: 0 }, OutputPort { layer_id: id, output_index: 1 })
    }

    /// Int8 per-row quantized linear layer (`x @ w.T`) from `WeightSource`.
    pub fn int8_linear(&mut self, x: OutputPort, weights: &dyn WeightSource, weight_name: &str) -> Result<OutputPort> {
        let packed = weights.int8_rows(weight_name)?;
        let w = self.int8_dequant(&packed);
        Ok(self.matmul(x, w, false, true))
    }

    /// Dense linear layer (`x @ w.T [+ bias]`) from `WeightSource`.
    pub fn dense(
        &mut self,
        x: OutputPort,
        weights: &dyn WeightSource,
        name: &str,
        bias: bool,
        fp16_weights: bool,
    ) -> Result<OutputPort> {
        let (w_data, w_shape) = weights.tensor_f32(&format!("{name}.weight"))?;
        let w_const = if fp16_weights {
            let h = self.constant_f16_from_f32(&w_shape, &w_data);
            self.convert(h, ElementType::F32)
        } else {
            self.constant_f32(&w_shape, &w_data)
        };
        let y = self.matmul(x, w_const, false, true);
        if bias {
            let (b_data, b_shape) = weights.tensor_f32(&format!("{name}.bias"))?;
            let b_const = if fp16_weights {
                let h = self.constant_f16_from_f32(&b_shape, &b_data);
                self.convert(h, ElementType::F32)
            } else {
                self.constant_f32(&b_shape, &b_data)
            };
            Ok(self.add(y, b_const))
        } else {
            Ok(y)
        }
    }

    /// RMSNorm over the last axis, or over `groups` equal slices on its own.
    pub fn rms(
        &mut self,
        x: OutputPort,
        weights: &dyn WeightSource,
        name: &str,
        eps: f32,
        groups: usize,
    ) -> Result<OutputPort> {
        let (w_data, w_shape) = weights.tensor_f32(name)?;
        let width = w_shape[0] as i64;
        let grouped =
            if groups > 1 { self.reshape_static(x, &[0, 0, groups as i64, width / groups as i64], true) } else { x };
        let sq = self.multiply(grouped, grouped);
        let variance = self.reduce_mean(sq, &[-1], true);
        let eps_node = self.scalar_f32(eps);
        let var_eps = self.add(variance, eps_node);
        let denom = self.sqrt(var_eps);
        let mut normed = self.divide(grouped, denom);
        if groups > 1 {
            normed = self.reshape_static(normed, &[0, 0, width], true);
        }
        let w = self.constant_f32(&w_shape, &w_data);
        Ok(self.multiply(normed, w))
    }

    /// RMSNorm with an already-built weight port (used by Cohere dynamic-weight layers).
    pub fn rms_with_weight(&mut self, x: OutputPort, weight: OutputPort, eps: f32) -> OutputPort {
        let sq = self.multiply(x, x);
        let mean = self.reduce_mean(sq, &[-1], true);
        let eps_node = self.scalar_f32(eps);
        let sum = self.add(mean, eps_node);
        let denom = self.sqrt(sum);
        let normed = self.divide(x, denom);
        self.multiply(normed, weight)
    }

    /// Rotary embedding using Slice + Multiply(-1) + Concat so Intel NPU logits stay accurate.
    pub fn rotate(&mut self, t: OutputPort, cos: OutputPort, sin: OutputPort, head_dim: usize) -> OutputPort {
        let half = (head_dim / 2) as i64;
        let first = self.slice_axis_const(t, 0, half, 1, -1);
        let second = self.slice_axis_const(t, half, head_dim as i64, 1, -1);
        let neg_one = self.scalar_f32(-1.0);
        let neg_second = self.multiply(second, neg_one);
        let rotated = self.concat(&[neg_second, first], -1);
        let t_cos = self.multiply(t, cos);
        let r_sin = self.multiply(rotated, sin);
        self.add(t_cos, r_sin)
    }

    /// LayerNorm over the last axis via `MVN(inside_sqrt, eps=1e-5)` + affine scale and bias.
    pub fn layer_norm(&mut self, x: OutputPort, weights: &dyn WeightSource, name: &str) -> Result<OutputPort> {
        let normed = self.mvn(x, &[-1], true, LAYER_NORM_EPS, "inside_sqrt");
        let (w_data, w_shape) = weights.tensor_f32(&format!("{name}.weight"))?;
        let (b_data, b_shape) = weights.tensor_f32(&format!("{name}.bias"))?;
        let w = self.constant_f32(&w_shape, &w_data);
        let b = self.constant_f32(&b_shape, &b_data);
        let scaled = self.multiply(normed, w);
        Ok(self.add(scaled, b))
    }

    /// Rewires the final `logits` projection to score only the last `tail_rows` tokens along axis 1.
    pub fn score_last_rows_only(&mut self, tail_rows: i64) -> Result<()> {
        let logits_layer = self
            .layers
            .iter()
            .find(|l| l.outputs.iter().any(|p| p.names.iter().any(|n| n == "logits")))
            .map(|l| l.id)
            .ok_or_else(|| OpenVinoError::graph("Graph has no output named 'logits'"))?;
        if self.layers[logits_layer].inputs.is_empty() {
            return Err(OpenVinoError::graph("Logits layer has no inputs to slice"));
        }
        let activations = self.layers[logits_layer].inputs[0];
        let sliced = self.slice_axis_const(activations, -tail_rows, i64::MAX, 1, 1);
        self.layers[logits_layer].inputs[0] = sliced;
        Ok(())
    }

    /// Emits OpenVINO IR v11 XML and its companion `.bin` buffer.
    pub fn serialize(&self) -> SerializedIr {
        let mut xml = String::with_capacity(self.layers.len() * 256);
        xml.push_str("<?xml version=\"1.0\"?>\n");
        let _ = writeln!(xml, "<net name=\"{}\" version=\"11\">", xml_escape(&self.model_name));
        xml.push_str("\t<layers>\n");

        let mut edges: Vec<(usize, usize, usize, usize)> = Vec::new();
        for layer in &self.layers {
            let _ = writeln!(
                xml,
                "\t\t<layer id=\"{}\" name=\"{}\" type=\"{}\" version=\"{}\">",
                layer.id,
                xml_escape(&layer.name),
                xml_escape(&layer.op_type),
                layer.version
            );
            if !layer.attrs.is_empty() {
                xml.push_str("\t\t\t<data");
                for (k, v) in &layer.attrs {
                    let _ = write!(xml, " {k}=\"{}\"", xml_escape(v));
                }
                xml.push_str(" />\n");
            }
            if !layer.rt_info.is_empty() {
                xml.push_str("\t\t\t<rt_info>\n");
                for (k, v) in &layer.rt_info {
                    let _ =
                        writeln!(xml, "\t\t\t\t<attribute name=\"{}\" version=\"{}\" />", xml_escape(k), xml_escape(v));
                }
                xml.push_str("\t\t\t</rt_info>\n");
            }
            if !layer.inputs.is_empty() {
                xml.push_str("\t\t\t<input>\n");
                for (in_idx, src) in layer.inputs.iter().enumerate() {
                    let src_layer = &self.layers[src.layer_id];
                    let src_port_meta = &src_layer.outputs[src.output_index];
                    let src_port_id = src_layer.inputs.len() + src.output_index;
                    edges.push((src.layer_id, src_port_id, layer.id, in_idx));
                    let _ = writeln!(
                        xml,
                        "\t\t\t\t<port id=\"{in_idx}\" precision=\"{}\">",
                        src_port_meta.element_type.ir_precision()
                    );
                    for &d in &src_port_meta.shape {
                        let _ = writeln!(xml, "\t\t\t\t\t<dim>{d}</dim>");
                    }
                    xml.push_str("\t\t\t\t</port>\n");
                }
                xml.push_str("\t\t\t</input>\n");
            }
            if !layer.outputs.is_empty() {
                xml.push_str("\t\t\t<output>\n");
                let base_out_port = layer.inputs.len();
                for (out_idx, out_meta) in layer.outputs.iter().enumerate() {
                    let port_id = base_out_port + out_idx;
                    if out_meta.names.is_empty() {
                        let _ = writeln!(
                            xml,
                            "\t\t\t\t<port id=\"{port_id}\" precision=\"{}\">",
                            out_meta.element_type.ir_precision()
                        );
                    } else {
                        let joined = out_meta.names.join(",");
                        let _ = writeln!(
                            xml,
                            "\t\t\t\t<port id=\"{port_id}\" precision=\"{}\" names=\"{}\">",
                            out_meta.element_type.ir_precision(),
                            xml_escape(&joined)
                        );
                    }
                    for &d in &out_meta.shape {
                        let _ = writeln!(xml, "\t\t\t\t\t<dim>{d}</dim>");
                    }
                    xml.push_str("\t\t\t\t</port>\n");
                }
                xml.push_str("\t\t\t</output>\n");
            }
            xml.push_str("\t\t</layer>\n");
        }
        xml.push_str("\t</layers>\n\t<edges>\n");
        for (fl, fp, tl, tp) in edges {
            let _ =
                writeln!(xml, "\t\t<edge from-layer=\"{fl}\" from-port=\"{fp}\" to-layer=\"{tl}\" to-port=\"{tp}\" />");
        }
        xml.push_str("\t</edges>\n\t<rt_info>\n");
        let _ = writeln!(xml, "\t\t<Runtime_version value=\"{RUNTIME_VERSION}\" />");
        xml.push_str("\t</rt_info>\n</net>\n");

        SerializedIr { name: self.model_name.clone(), xml, bin: self.bin.clone() }
    }
}

/// Parsed summary returned by `validate_ir`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IrValidationSummary {
    pub layer_count: usize,
    pub edge_count: usize,
    pub parameters: BTreeMap<String, Vec<i64>>,
    pub results: usize,
    pub named_outputs: BTreeSet<String>,
    pub op_counts: BTreeMap<String, usize>,
    pub read_value_vars: BTreeSet<String>,
    pub assign_vars: BTreeSet<String>,
    pub int8_constants: usize,
    pub disabled_cf_converts: usize,
}

/// Validates IR v11 XML structure, port/edge integrity, `.bin` offset bounds, and variable pairing.
pub fn validate_ir(ir: &SerializedIr) -> Result<IrValidationSummary> {
    if !ir.xml.starts_with("<?xml version=\"1.0\"?>") || !ir.xml.contains("version=\"11\"") {
        return Err(OpenVinoError::graph("IR XML missing version 11 header"));
    }
    if !ir.xml.trim_end().ends_with("</net>") {
        return Err(OpenVinoError::graph("IR XML does not close </net>"));
    }

    let mut summary = IrValidationSummary::default();
    let mut input_ports: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut output_ports: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        Input,
        Output,
    }

    let mut current_layer: Option<(usize, String, String)> = None;
    let mut section = Section::None;
    let mut current_port_names: Vec<String> = Vec::new();
    let mut current_port_dims: Vec<i64> = Vec::new();
    let mut in_port = false;

    for raw_line in ir.xml.lines() {
        let line = raw_line.trim();
        if line.starts_with("<layer ") {
            let id: usize = xml_attr(line, "id")
                .ok_or_else(|| OpenVinoError::graph("layer missing id"))?
                .parse()
                .map_err(|_| OpenVinoError::graph("layer id not integer"))?;
            let name = xml_attr(line, "name").unwrap_or_default();
            let op_type = xml_attr(line, "type").ok_or_else(|| OpenVinoError::graph("layer missing type"))?;
            if input_ports.contains_key(&id) {
                return Err(OpenVinoError::graph(format!("Duplicate layer id {id}")));
            }
            input_ports.insert(id, BTreeSet::new());
            output_ports.insert(id, BTreeSet::new());
            *summary.op_counts.entry(op_type.clone()).or_insert(0) += 1;
            if op_type == "Result" {
                summary.results += 1;
            }
            summary.layer_count += 1;
            current_layer = Some((id, name, op_type));
            section = Section::None;
        } else if line == "</layer>" {
            current_layer = None;
            section = Section::None;
        } else if line.starts_with("<data ") {
            if let Some((_, _, ref op_type)) = current_layer {
                if op_type == "Constant" {
                    return Err(OpenVinoError::graph(
                        "IR v11 constants must use type=\"Const\", not type=\"Constant\"",
                    ));
                }
                if op_type == "Const" {
                    let offset: usize = xml_attr(line, "offset")
                        .ok_or_else(|| OpenVinoError::graph("Const missing offset"))?
                        .parse()
                        .map_err(|_| OpenVinoError::graph("Const offset invalid"))?;
                    let size: usize = xml_attr(line, "size")
                        .ok_or_else(|| OpenVinoError::graph("Const missing size"))?
                        .parse()
                        .map_err(|_| OpenVinoError::graph("Const size invalid"))?;
                    if offset.checked_add(size).is_none_or(|end| end > ir.bin.len()) {
                        return Err(OpenVinoError::graph(format!(
                            "Const offset {offset} + size {size} exceeds bin length {}",
                            ir.bin.len()
                        )));
                    }
                    if xml_attr(line, "element_type").as_deref() == Some("i8") {
                        summary.int8_constants += 1;
                    }
                } else if op_type == "ReadValue" {
                    let var = xml_attr(line, "variable_id")
                        .ok_or_else(|| OpenVinoError::graph("ReadValue missing variable_id"))?;
                    summary.read_value_vars.insert(var);
                } else if op_type == "Assign" {
                    let var = xml_attr(line, "variable_id")
                        .ok_or_else(|| OpenVinoError::graph("Assign missing variable_id"))?;
                    summary.assign_vars.insert(var);
                }
            }
        } else if line.starts_with("<attribute ") && line.contains("DisableConstantFolding") {
            summary.disabled_cf_converts += 1;
        } else if line == "<input>" {
            section = Section::Input;
        } else if line == "</input>" {
            section = Section::None;
        } else if line == "<output>" {
            section = Section::Output;
        } else if line == "</output>" {
            section = Section::None;
        } else if line.starts_with("<port ") {
            let pid: usize = xml_attr(line, "id")
                .ok_or_else(|| OpenVinoError::graph("port missing id"))?
                .parse()
                .map_err(|_| OpenVinoError::graph("port id invalid"))?;
            if let Some((lid, _, _)) = &current_layer {
                match section {
                    Section::Input => {
                        input_ports.get_mut(lid).unwrap().insert(pid);
                    }
                    Section::Output => {
                        output_ports.get_mut(lid).unwrap().insert(pid);
                    }
                    Section::None => return Err(OpenVinoError::graph("port outside input/output")),
                }
            }
            current_port_names =
                xml_attr(line, "names").map(|s| s.split(',').map(str::to_owned).collect()).unwrap_or_default();
            current_port_dims.clear();
            in_port = true;
        } else if line.starts_with("<dim>") && line.ends_with("</dim>") && in_port {
            let inner = &line[5..line.len() - 6];
            let dim: i64 = inner.parse().map_err(|_| OpenVinoError::graph(format!("Invalid dim {inner}")))?;
            current_port_dims.push(dim);
        } else if line == "</port>" {
            if let Some((_, ref name, ref op_type)) = current_layer
                && section == Section::Output
            {
                if op_type == "Parameter" {
                    summary.parameters.insert(name.clone(), current_port_dims.clone());
                }
                for n in &current_port_names {
                    summary.named_outputs.insert(n.clone());
                }
            }
            in_port = false;
        } else if line.starts_with("<edge ") {
            let fl: usize = xml_attr(line, "from-layer")
                .ok_or_else(|| OpenVinoError::graph("edge missing from-layer"))?
                .parse()
                .map_err(|_| OpenVinoError::graph("edge from-layer invalid"))?;
            let fp: usize = xml_attr(line, "from-port")
                .ok_or_else(|| OpenVinoError::graph("edge missing from-port"))?
                .parse()
                .map_err(|_| OpenVinoError::graph("edge from-port invalid"))?;
            let tl: usize = xml_attr(line, "to-layer")
                .ok_or_else(|| OpenVinoError::graph("edge missing to-layer"))?
                .parse()
                .map_err(|_| OpenVinoError::graph("edge to-layer invalid"))?;
            let tp: usize = xml_attr(line, "to-port")
                .ok_or_else(|| OpenVinoError::graph("edge missing to-port"))?
                .parse()
                .map_err(|_| OpenVinoError::graph("edge to-port invalid"))?;
            if !output_ports.get(&fl).is_some_and(|s| s.contains(&fp)) {
                return Err(OpenVinoError::graph(format!("Edge references missing output port {fl}:{fp}")));
            }
            if !input_ports.get(&tl).is_some_and(|s| s.contains(&tp)) {
                return Err(OpenVinoError::graph(format!("Edge references missing input port {tl}:{tp}")));
            }
            summary.edge_count += 1;
        }
    }

    if summary.read_value_vars != summary.assign_vars {
        return Err(OpenVinoError::graph(format!(
            "ReadValue variables {:?} do not match Assign variables {:?}",
            summary.read_value_vars, summary.assign_vars
        )));
    }
    Ok(summary)
}

fn xml_attr(line: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = line.find(&needle)? + needle.len();
    let rest = &line[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

fn format_partial_shape(shape: &[i64]) -> String {
    shape.iter().map(|&d| if d < 0 { "?".to_owned() } else { d.to_string() }).collect::<Vec<_>>().join(",")
}

fn bool_str(v: bool) -> &'static str {
    if v { "true" } else { "false" }
}

fn normalize_axis(axis: i64, rank: i64) -> usize {
    if axis < 0 { (rank + axis).max(0) as usize } else { axis as usize }
}

fn conv_attrs(
    strides: &[usize],
    pads_begin: &[usize],
    pads_end: &[usize],
    dilations: &[usize],
) -> Vec<(String, String)> {
    let join = |s: &[usize]| s.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
    vec![
        ("strides".to_owned(), join(strides)),
        ("dilations".to_owned(), join(dilations)),
        ("pads_begin".to_owned(), join(pads_begin)),
        ("pads_end".to_owned(), join(pads_end)),
        ("auto_pad".to_owned(), "explicit".to_owned()),
    ]
}

fn broadcast_shapes(a: &[i64], b: &[i64]) -> Vec<i64> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for i in 0..rank {
        let da = if i < rank - a.len() { 1 } else { a[i - (rank - a.len())] };
        let db = if i < rank - b.len() { 1 } else { b[i - (rank - b.len())] };
        out[i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            -1
        };
    }
    out
}

fn infer_matmul_shape(a: &[i64], b: &[i64], ta: bool, tb: bool) -> Vec<i64> {
    if a.len() < 2 || b.len() < 2 {
        return vec![-1];
    }
    let m = if ta { a[a.len() - 1] } else { a[a.len() - 2] };
    let n = if tb { b[b.len() - 2] } else { b[b.len() - 1] };
    let mut batch = broadcast_shapes(&a[..a.len() - 2], &b[..b.len() - 2]);
    batch.push(m);
    batch.push(n);
    batch
}

fn infer_reshape(in_shape: &[i64], target: &[i64], special_zero: bool) -> Vec<i64> {
    let in_known = in_shape.iter().all(|&d| d >= 0);
    let in_total: i64 = if in_known { in_shape.iter().product() } else { -1 };
    let mut out = Vec::with_capacity(target.len());
    let mut neg_idx = None;
    let mut known_prod = 1_i64;
    for (i, &d) in target.iter().enumerate() {
        if d == 0 && special_zero && i < in_shape.len() {
            let copied = in_shape[i];
            out.push(copied);
            if copied >= 0 {
                known_prod *= copied;
            } else {
                known_prod = -1;
            }
        } else if d == -1 {
            neg_idx = Some(i);
            out.push(-1);
        } else {
            out.push(d);
            if known_prod >= 0 {
                known_prod *= d;
            }
        }
    }
    if let Some(idx) = neg_idx
        && in_known
        && known_prod > 0
        && in_total % known_prod == 0
    {
        out[idx] = in_total / known_prod;
    }
    out
}

fn infer_conv_shape(
    data: &[i64],
    filters: &[i64],
    strides: &[usize],
    pads_begin: &[usize],
    pads_end: &[usize],
    dilations: &[usize],
    grouped: bool,
) -> Vec<i64> {
    if data.len() < 3 {
        return vec![-1; data.len()];
    }
    let batch = data[0];
    let out_ch = if grouped {
        if filters.len() >= 2 && filters[0] >= 0 && filters[1] >= 0 { filters[0] * filters[1] } else { -1 }
    } else {
        filters[0]
    };
    let kernel_offset = if grouped { 3 } else { 2 };
    let mut out = vec![batch, out_ch];
    for i in 0..strides.len() {
        let d = data[2 + i];
        let k = filters.get(kernel_offset + i).copied().unwrap_or(-1);
        if d < 0 || k < 0 {
            out.push(-1);
        } else {
            let eff_k = (k - 1) * dilations[i] as i64 + 1;
            let num = d + pads_begin[i] as i64 + pads_end[i] as i64 - eff_k;
            out.push(num / strides[i] as i64 + 1);
        }
    }
    out
}

/// Rewrites a serialized IR v11 decoder so its `logits` head only scores the last `tail_rows` tokens along axis 1.
///
/// Idempotent when a `Slice` already feeds port 0 of the `logits` producer.
pub fn rewrite_ir_score_last_rows_only(xml: &str, bin: &[u8], tail_rows: i64) -> Result<SerializedIr> {
    if tail_rows <= 0 {
        return Err(OpenVinoError::graph("tail_rows must be positive"));
    }

    let mut max_id = 0_usize;
    let mut layer_types: BTreeMap<usize, String> = BTreeMap::new();
    let mut current_id: Option<usize> = None;
    let mut in_input = false;
    let mut in_output = false;
    let mut current_port_id: Option<usize> = None;
    let mut current_port_prec = String::new();
    let mut current_port_dims: Vec<i64> = Vec::new();
    let mut current_input0: Option<(String, Vec<i64>)> = None;
    let mut logits_layer: Option<(usize, String, Vec<i64>)> = None;

    for raw_line in xml.lines() {
        let line = raw_line.trim();
        if line.starts_with("<layer ") {
            if let Some(id_str) = xml_attr(line, "id")
                && let Ok(id) = id_str.parse::<usize>()
            {
                max_id = max_id.max(id);
                if let Some(ty) = xml_attr(line, "type") {
                    layer_types.insert(id, ty);
                }
                current_id = Some(id);
                current_input0 = None;
            }
            in_input = false;
            in_output = false;
        } else if line == "</layer>" {
            current_id = None;
            in_input = false;
            in_output = false;
        } else if line == "<input>" {
            in_input = true;
        } else if line == "</input>" {
            in_input = false;
        } else if line == "<output>" {
            in_output = true;
        } else if line == "</output>" {
            in_output = false;
        } else if line.starts_with("<port ") {
            current_port_id = xml_attr(line, "id").and_then(|s| s.parse().ok());
            current_port_prec = xml_attr(line, "precision").unwrap_or_else(|| "FP32".to_owned());
            current_port_dims.clear();
            if in_output
                && let Some(id) = current_id
                && let Some(names) = xml_attr(line, "names")
                && names.split(',').any(|n| n == "logits")
            {
                let (prec, dims) = current_input0.clone().unwrap_or_else(|| ("FP32".to_owned(), vec![1, -1, -1]));
                logits_layer = Some((id, prec, dims));
            }
        } else if line.starts_with("<dim>") && line.ends_with("</dim>") {
            if let Ok(d) = line[5..line.len() - 6].parse::<i64>() {
                current_port_dims.push(d);
            }
        } else if line == "</port>" && in_input && current_port_id == Some(0) {
            current_input0 = Some((current_port_prec.clone(), current_port_dims.clone()));
        }
    }

    let (logits_id, in_prec, in_dims) =
        logits_layer.ok_or_else(|| OpenVinoError::graph("IR XML has no layer outputting 'logits'"))?;

    let mut target_edge: Option<(String, usize, usize)> = None;
    for raw_line in xml.lines() {
        let line = raw_line.trim();
        if line.starts_with("<edge ")
            && xml_attr(line, "to-layer").and_then(|s| s.parse::<usize>().ok()) == Some(logits_id)
            && xml_attr(line, "to-port").and_then(|s| s.parse::<usize>().ok()) == Some(0)
        {
            let fl: usize = xml_attr(line, "from-layer")
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| OpenVinoError::graph("Edge missing from-layer"))?;
            let fp: usize = xml_attr(line, "from-port")
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| OpenVinoError::graph("Edge missing from-port"))?;
            target_edge = Some((raw_line.to_owned(), fl, fp));
            break;
        }
    }
    let (edge_line, from_layer, from_port) =
        target_edge.ok_or_else(|| OpenVinoError::graph("IR XML missing input edge into logits layer"))?;

    if layer_types.get(&from_layer).map(String::as_str) == Some("Slice") {
        let name = xml_attr(xml, "name").unwrap_or_else(|| "sliced".to_owned());
        return Ok(SerializedIr { name, xml: xml.to_owned(), bin: bin.to_vec() });
    }

    let mut new_bin = bin.to_vec();
    let mut append_i64 = |val: i64| -> (usize, usize) {
        let rem = new_bin.len() % BIN_ALIGNMENT;
        if rem != 0 {
            new_bin.resize(new_bin.len() + (BIN_ALIGNMENT - rem), 0);
        }
        let off = new_bin.len();
        new_bin.extend_from_slice(&val.to_le_bytes());
        (off, 8)
    };
    let c_start = append_i64(-tail_rows);
    let c_stop = append_i64(i64::MAX);
    let c_step = append_i64(1);
    let c_axes = append_i64(1);

    let id_start = max_id + 1;
    let id_stop = max_id + 2;
    let id_step = max_id + 3;
    let id_axes = max_id + 4;
    let id_slice = max_id + 5;

    let mut new_layers = String::new();
    for (cid, cname, (off, sz)) in [
        (id_start, "score_tail_start", c_start),
        (id_stop, "score_tail_stop", c_stop),
        (id_step, "score_tail_step", c_step),
        (id_axes, "score_tail_axes", c_axes),
    ] {
        let _ = writeln!(new_layers, "\t\t<layer id=\"{cid}\" name=\"{cname}\" type=\"Const\" version=\"opset1\">");
        let _ = writeln!(new_layers, "\t\t\t<data element_type=\"i64\" shape=\"1\" offset=\"{off}\" size=\"{sz}\" />");
        new_layers.push_str("\t\t\t<output>\n\t\t\t\t<port id=\"0\" precision=\"I64\">\n\t\t\t\t\t<dim>1</dim>\n\t\t\t\t</port>\n\t\t\t</output>\n\t\t</layer>\n");
    }

    let mut out_dims = in_dims.clone();
    if out_dims.len() >= 2 {
        out_dims[1] = -1;
    }
    let _ = writeln!(
        new_layers,
        "\t\t<layer id=\"{id_slice}\" name=\"score_tail_slice\" type=\"Slice\" version=\"opset8\">"
    );
    new_layers.push_str("\t\t\t<input>\n");
    let _ = writeln!(new_layers, "\t\t\t\t<port id=\"0\" precision=\"{in_prec}\">");
    for &d in &in_dims {
        let _ = writeln!(new_layers, "\t\t\t\t\t<dim>{d}</dim>");
    }
    new_layers.push_str("\t\t\t\t</port>\n");
    for pid in 1..=4 {
        let _ = writeln!(
            new_layers,
            "\t\t\t\t<port id=\"{pid}\" precision=\"I64\">\n\t\t\t\t\t<dim>1</dim>\n\t\t\t\t</port>"
        );
    }
    new_layers.push_str("\t\t\t</input>\n\t\t\t<output>\n");
    let _ = writeln!(new_layers, "\t\t\t\t<port id=\"5\" precision=\"{in_prec}\">");
    for &d in &out_dims {
        let _ = writeln!(new_layers, "\t\t\t\t\t<dim>{d}</dim>");
    }
    new_layers.push_str("\t\t\t\t</port>\n\t\t\t</output>\n\t\t</layer>\n");

    let layers_end = xml
        .find("\t</layers>")
        .or_else(|| xml.find("</layers>"))
        .ok_or_else(|| OpenVinoError::graph("IR XML missing </layers>"))?;
    let mut new_xml = String::with_capacity(xml.len() + new_layers.len() + 256);
    new_xml.push_str(&xml[..layers_end]);
    new_xml.push_str(&new_layers);
    new_xml.push_str(&xml[layers_end..]);

    let replacement_edges = format!(
        "\t\t<edge from-layer=\"{from_layer}\" from-port=\"{from_port}\" to-layer=\"{id_slice}\" to-port=\"0\" />\n\
         \t\t<edge from-layer=\"{id_start}\" from-port=\"0\" to-layer=\"{id_slice}\" to-port=\"1\" />\n\
         \t\t<edge from-layer=\"{id_stop}\" from-port=\"0\" to-layer=\"{id_slice}\" to-port=\"2\" />\n\
         \t\t<edge from-layer=\"{id_step}\" from-port=\"0\" to-layer=\"{id_slice}\" to-port=\"3\" />\n\
         \t\t<edge from-layer=\"{id_axes}\" from-port=\"0\" to-layer=\"{id_slice}\" to-port=\"4\" />\n\
         \t\t<edge from-layer=\"{id_slice}\" from-port=\"5\" to-layer=\"{logits_id}\" to-port=\"0\" />"
    );
    let edge_pos = new_xml
        .find(&edge_line)
        .ok_or_else(|| OpenVinoError::graph("Failed to locate logits input edge during rewrite"))?;
    new_xml.replace_range(edge_pos..edge_pos + edge_line.len(), &replacement_edges);

    let name = xml_attr(xml, "name").unwrap_or_else(|| "sliced".to_owned());
    Ok(SerializedIr { name, xml: new_xml, bin: new_bin })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::MemoryWeights;

    #[test]
    fn ir_builder_emits_valid_v11_xml_with_aligned_constants_and_stateful_vars() {
        let mut weights = MemoryWeights::new();
        weights.insert_f32("proj.weight", vec![4, 8], vec![0.25; 32]);
        weights.insert_f32("norm.weight", vec![8], vec![1.0; 8]);
        weights.insert_f32("norm.bias", vec![8], vec![0.0; 8]);

        let mut g = IrGraph::new("tiny-check");
        let x = g.parameter(&[1, -1, 8], ElementType::F32, "x");
        let normed = g.layer_norm(x, &weights, "norm").unwrap();
        let act = g.relu(normed);
        let proj = g.int8_linear(act, &weights, "proj.weight").unwrap();
        g.set_tensor_name(proj, "logits");

        let init = g.constant_f32(&[1, 2, 0, 4], &[]);
        let rv = g.read_value(init, "kv.0", ElementType::F32, &[1, 2, -1, 4], Some("past.0"));
        g.assign(rv, "kv.0");
        g.result(proj);

        let ir = g.serialize();
        assert!(ir.xml.contains("type=\"Const\""));
        assert!(!ir.xml.contains("type=\"Constant\""));
        assert!(ir.xml.contains("type=\"ReLU\""));
        assert!(!ir.xml.contains("type=\"Relu\""));

        let summary = validate_ir(&ir).unwrap();
        assert_eq!(summary.results, 1);
        assert_eq!(summary.parameters["x"], vec![1, -1, 8]);
        assert!(summary.named_outputs.contains("logits"));
        assert!(summary.named_outputs.contains("past.0"));
        assert_eq!(summary.int8_constants, 1);
        assert_eq!(summary.disabled_cf_converts, 1);
        assert_eq!(summary.read_value_vars.len(), 1);
        assert!(summary.op_counts.get("Const").copied().unwrap_or(0) > 0);
        assert_eq!(summary.op_counts.get("ReLU").copied().unwrap_or(0), 1);

        // Legacy wrong op type "Constant" is explicitly rejected by validator.
        let bad = SerializedIr {
            name: ir.name.clone(),
            xml: ir.xml.replacen("type=\"Const\"", "type=\"Constant\"", 1),
            bin: ir.bin.clone(),
        };
        assert!(validate_ir(&bad).is_err());

        // XML-level rewrite inserts a Slice before logits and is idempotent.
        let sliced = rewrite_ir_score_last_rows_only(&ir.xml, &ir.bin, 16).unwrap();
        let sliced_summary = validate_ir(&sliced).unwrap();
        assert_eq!(sliced_summary.op_counts.get("Slice").copied().unwrap_or(0), 1);
        assert!(sliced_summary.named_outputs.contains("logits"));
        let again = rewrite_ir_score_last_rows_only(&sliced.xml, &sliced.bin, 16).unwrap();
        assert_eq!(again.xml, sliced.xml);
    }

    #[test]
    fn rotate_uses_slice_and_multiply_never_split_or_negative() {
        let mut g = IrGraph::new("rope-check");
        let t = g.parameter(&[1, 2, 4, 8], ElementType::F32, "t");
        let cos = g.constant_f32(&[1, 1, 4, 8], &[1.0; 32]);
        let sin = g.constant_f32(&[1, 1, 4, 8], &[0.0; 32]);
        let out = g.rotate(t, cos, sin, 8);
        g.result(out);

        let ir = g.serialize();
        let summary = validate_ir(&ir).unwrap();
        assert_eq!(summary.op_counts.get("Slice").copied().unwrap_or(0), 2);
        assert_eq!(summary.op_counts.get("Split").copied().unwrap_or(0), 0);
        assert_eq!(summary.op_counts.get("Negative").copied().unwrap_or(0), 0);
    }
}
