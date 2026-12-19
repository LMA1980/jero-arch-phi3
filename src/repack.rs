//! Load-time pre-splitting of fused Phi-3 / Phi-4 weight tensors into independent `128-byte`-aligned
//! `RepackedWeight` sub-matrices and cached 1D `RMSNorm` parameter vectors.
//!
//! Fused `blk.{l}.attn_qkv.weight` (`Q || K || V`) and `blk.{l}.ffn_up.weight` (`Gate || Up`)
//! tensors cannot be repacked monolithically into `8x16` hardware tiles when GQA head geometry or
//! intermediate dimensions place `K`, `V`, or `Up` rows at non-multiple-of-8 offsets. Pre-splitting
//! row-contiguous byte slices before calling `jero_kernels_rvv::RepackedWeight::from_tensor` ensures
//! every logical projection owns dedicated tiles starting cleanly at tile `0`.

use std::fmt;
use std::ops::Range;

use jero_core::{ArchRecipe, K3Error, ModelWeights, QuantType, TensorView};

#[cfg(all(feature = "with-kernels", not(miri)))]
use jero_kernels_rvv::matmul_prequant_q8_parallel;
#[cfg(feature = "with-kernels")]
use jero_kernels_rvv::{
    PreQuantizedInput, QuantizedActQ8, QuantizedActQ8View, RepackedWeight, gemm_repacked,
    gemm_repacked_rows, gemv_repacked_rows, gemv_repacked_view_rows,
};

#[cfg(feature = "with-kernels")]
use crate::quant::{
    SharedQ8Input, dequantize_row_to_f32, project_matvec_in_scope, project_matvec_shared_q8,
};
use crate::quant::{decode_1d_norm, parallel_split_rows, quant_row_bytes, resolve_2d_dims};
#[cfg(not(feature = "with-kernels"))]
use crate::quant::{dequantize_row_to_f32, project_matvec};
use crate::recipe::Phi3Recipe;

const LAYER_KEY_CAP: usize = 56;

#[derive(Clone, Copy, PartialEq, Eq)]
struct LayerKeyBuf {
    bytes: [u8; LAYER_KEY_CAP],
    len: usize,
}

impl LayerKeyBuf {
    const fn format_blk(layer: usize, suffix: &str) -> Self {
        const DIGITS: [u8; 10] = *b"0123456789";
        let mut bytes = [0_u8; LAYER_KEY_CAP];
        let mut idx = 0_usize;

        let prefix = b"blk.";
        let mut p = 0_usize;
        while p < prefix.len() && idx < LAYER_KEY_CAP {
            bytes[idx] = prefix[p];
            idx += 1;
            p += 1;
        }

        let mut rev = [0_u8; 20];
        let mut dlen = 0_usize;
        let mut n = layer;
        if n == 0 {
            rev[0] = b'0';
            dlen = 1;
        } else {
            while n > 0 && dlen < rev.len() {
                rev[dlen] = DIGITS[n % 10];
                n /= 10;
                dlen += 1;
            }
        }
        while dlen > 0 && idx < LAYER_KEY_CAP {
            dlen -= 1;
            bytes[idx] = rev[dlen];
            idx += 1;
        }

        if idx < LAYER_KEY_CAP {
            bytes[idx] = b'.';
            idx += 1;
        }

        let sb = suffix.as_bytes();
        let mut s = 0_usize;
        while s < sb.len() && idx < LAYER_KEY_CAP {
            bytes[idx] = sb[s];
            idx += 1;
            s += 1;
        }

        Self { bytes, len: idx }
    }

    const fn as_str(&self) -> &str {
        let (head, _) = self.bytes.split_at(self.len);
        match core::str::from_utf8(head) {
            Ok(s) => s,
            Err(_) => "",
        }
    }
}

impl fmt::Debug for LayerKeyBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Pre-formatted stack-allocated per-layer GGUF tensor name descriptor requiring zero heap
/// allocations or per-token `format!` formatting (`#33`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Phi3LayerDescriptor {
    layer: usize,
    attn_norm: LayerKeyBuf,
    ffn_norm: LayerKeyBuf,
    post_attention_norm: LayerKeyBuf,
    attn_qkv: LayerKeyBuf,
    attn_q: LayerKeyBuf,
    attn_k: LayerKeyBuf,
    attn_v: LayerKeyBuf,
    attn_output: LayerKeyBuf,
    ffn_up: LayerKeyBuf,
    ffn_gate: LayerKeyBuf,
    ffn_down: LayerKeyBuf,
}

impl Phi3LayerDescriptor {
    /// Builds all canonical transformer block tensor keys for `layer` directly on the stack with
    /// zero heap allocations.
    #[must_use]
    pub const fn for_layer(layer: usize) -> Self {
        Self {
            layer,
            attn_norm: LayerKeyBuf::format_blk(layer, "attn_norm.weight"),
            ffn_norm: LayerKeyBuf::format_blk(layer, "ffn_norm.weight"),
            post_attention_norm: LayerKeyBuf::format_blk(layer, "post_attention_norm.weight"),
            attn_qkv: LayerKeyBuf::format_blk(layer, "attn_qkv.weight"),
            attn_q: LayerKeyBuf::format_blk(layer, "attn_q.weight"),
            attn_k: LayerKeyBuf::format_blk(layer, "attn_k.weight"),
            attn_v: LayerKeyBuf::format_blk(layer, "attn_v.weight"),
            attn_output: LayerKeyBuf::format_blk(layer, "attn_output.weight"),
            ffn_up: LayerKeyBuf::format_blk(layer, "ffn_up.weight"),
            ffn_gate: LayerKeyBuf::format_blk(layer, "ffn_gate.weight"),
            ffn_down: LayerKeyBuf::format_blk(layer, "ffn_down.weight"),
        }
    }

    /// Zero-based transformer block index.
    #[must_use]
    pub const fn layer(&self) -> usize {
        self.layer
    }

    /// Key for `blk.<layer>.attn_norm.weight`.
    #[must_use]
    pub const fn attn_norm(&self) -> &str {
        self.attn_norm.as_str()
    }

    /// Key for `blk.<layer>.ffn_norm.weight`.
    #[must_use]
    pub const fn ffn_norm(&self) -> &str {
        self.ffn_norm.as_str()
    }

    /// Key for `blk.<layer>.post_attention_norm.weight`.
    #[must_use]
    pub const fn post_attention_norm(&self) -> &str {
        self.post_attention_norm.as_str()
    }

    /// Key for `blk.<layer>.attn_qkv.weight`.
    #[must_use]
    pub const fn attn_qkv(&self) -> &str {
        self.attn_qkv.as_str()
    }

    /// Key for `blk.<layer>.attn_q.weight`.
    #[must_use]
    pub const fn attn_q(&self) -> &str {
        self.attn_q.as_str()
    }

    /// Key for `blk.<layer>.attn_k.weight`.
    #[must_use]
    pub const fn attn_k(&self) -> &str {
        self.attn_k.as_str()
    }

    /// Key for `blk.<layer>.attn_v.weight`.
    #[must_use]
    pub const fn attn_v(&self) -> &str {
        self.attn_v.as_str()
    }

    /// Key for `blk.<layer>.attn_output.weight`.
    #[must_use]
    pub const fn attn_output(&self) -> &str {
        self.attn_output.as_str()
    }

    /// Key for `blk.<layer>.ffn_up.weight`.
    #[must_use]
    pub const fn ffn_up(&self) -> &str {
        self.ffn_up.as_str()
    }

    /// Key for `blk.<layer>.ffn_gate.weight`.
    #[must_use]
    pub const fn ffn_gate(&self) -> &str {
        self.ffn_gate.as_str()
    }

    /// Key for `blk.<layer>.ffn_down.weight`.
    #[must_use]
    pub const fn ffn_down(&self) -> &str {
        self.ffn_down.as_str()
    }
}

/// Required byte alignment of packed weight payloads on target hardware tiles.
pub const REPACK_TILE_ALIGNMENT_BYTES: usize = 128;

/// Row count packed per hardware `8x16` matrix tile.
pub const REPACK_TILE_ROWS: usize = 8;

#[cfg(feature = "with-kernels")]
#[derive(Debug, Clone)]
enum SplitWeightStorage {
    Repacked(RepackedWeight),
    Raw {
        quant: QuantType,
        rows: usize,
        cols: usize,
        data: Vec<u8>,
    },
}

#[cfg(feature = "with-kernels")]
#[inline]
const fn is_streaming_quant(quant: QuantType) -> bool {
    matches!(
        quant,
        QuantType::Q4_0
            | QuantType::Q4_1
            | QuantType::Q5_0
            | QuantType::Q5_1
            | QuantType::Q2_K
            | QuantType::Q3_K
            | QuantType::Q4_K_M
            | QuantType::Q5_K
            | QuantType::Q6_K
            | QuantType::IQ4_NL
            | QuantType::IQ2_XXS
            | QuantType::IQ2_XS
            | QuantType::IQ2_S
            | QuantType::IQ1_S
            | QuantType::IQ1_M
            | QuantType::IQ3_XXS
            | QuantType::IQ3_S
            | QuantType::IQ4_XS
    )
}

/// Independent row-sliced matrix backed by a `128-byte`-aligned `RepackedWeight` (or raw
/// streaming payload for `IQ*` formats) when `with-kernels` is enabled, or a row-contiguous
/// portable fallback buffer (under `--no-default-features`).
#[derive(Debug, Clone)]
pub struct Phi3SplitMatrix {
    name: String,
    #[cfg(feature = "with-kernels")]
    storage: SplitWeightStorage,
    #[cfg(not(feature = "with-kernels"))]
    quant: QuantType,
    #[cfg(not(feature = "with-kernels"))]
    rows: usize,
    #[cfg(not(feature = "with-kernels"))]
    cols: usize,
    #[cfg(not(feature = "with-kernels"))]
    data: Vec<u8>,
}

impl Phi3SplitMatrix {
    /// Slices `row_start..row_start + row_count` from a 2D `tensor` (`[cols, total_rows]` or
    /// `[total_rows, cols]`) and packs the resulting sub-matrix independently so it shares zero
    /// `8x16` tiles with neighboring segments.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on invalid shapes, out-of-range slices, or truncated
    /// buffers, or [`K3Error::CapabilityMismatch`] if the quantization format is unsupported.
    pub fn from_tensor_slice(
        tensor: &TensorView<'_>,
        sub_name: impl Into<String>,
        row_start: usize,
        row_count: usize,
        expected_cols: usize,
    ) -> Result<Self, K3Error> {
        let name = sub_name.into();
        if row_count == 0 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: name,
                offset: row_start,
                byte_len: 0,
                buffer_len: tensor.as_bytes().len(),
                reason: "split matrix slice row_count must be positive".to_owned(),
            });
        }

        let (total_rows, cols) = resolve_2d_dims(tensor, expected_cols)?;
        let row_end =
            row_start
                .checked_add(row_count)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: name.clone(),
                    offset: row_start,
                    byte_len: row_count,
                    buffer_len: total_rows,
                    reason: "split matrix row slice overflow".to_owned(),
                })?;
        if row_end > total_rows {
            return Err(K3Error::TensorBoundsError {
                tensor_name: name,
                offset: row_start,
                byte_len: row_count,
                buffer_len: total_rows,
                reason: format!(
                    "row slice [{row_start}..{row_end}) exceeds '{}' row count {total_rows}",
                    tensor.name()
                ),
            });
        }

        if tensor.shape().first().copied() == Some(cols) {
            let sub_view = tensor.slice_rows(row_start, row_count)?;
            return Self::pack_subview(&sub_view, name, row_count, cols);
        }

        let row_bytes = quant_row_bytes(cols, tensor.quant()).ok_or_else(|| {
            K3Error::unsupported_tensor_quant("phi3", tensor.name(), tensor.quant())
        })?;
        let byte_start = row_start * row_bytes;
        let byte_end = row_end * row_bytes;
        let sub_shape = [cols, row_count];
        let view_name = tensor.name();
        let sub_view = TensorView::from_bytes(
            view_name,
            tensor.quant(),
            &sub_shape,
            0,
            &tensor.as_bytes()[byte_start..byte_end],
        )?;
        Self::pack_subview(&sub_view, name, row_count, cols)
    }

    /// Validates that a standalone 2D `tensor` has exact dimensions `(expected_rows, expected_cols)`
    /// and packs it into an independent [`Phi3SplitMatrix`].
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if dimensions or buffer length mismatch, or
    /// [`K3Error::CapabilityMismatch`] if the quantization format is unsupported.
    pub fn from_tensor(
        tensor: &TensorView<'_>,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Self, K3Error> {
        let (rows, cols) = resolve_2d_dims(tensor, expected_cols)?;
        if rows != expected_rows {
            return Err(K3Error::TensorBoundsError {
                tensor_name: tensor.name().to_owned(),
                offset: tensor.offset(),
                byte_len: tensor.byte_len(),
                buffer_len: tensor.as_bytes().len(),
                reason: format!(
                    "expected {} rows for '{}', got {rows}",
                    expected_rows,
                    tensor.name()
                ),
            });
        }
        Self::from_tensor_slice(tensor, tensor.name(), 0, rows, cols)
    }

    fn pack_subview(
        sub_view: &TensorView<'_>,
        name: String,
        rows: usize,
        cols: usize,
    ) -> Result<Self, K3Error> {
        #[cfg(feature = "with-kernels")]
        {
            if is_streaming_quant(sub_view.quant()) {
                return Ok(Self {
                    name,
                    storage: SplitWeightStorage::Raw {
                        quant: sub_view.quant(),
                        rows,
                        cols,
                        data: sub_view.as_bytes().to_vec(),
                    },
                });
            }
            let repacked = RepackedWeight::from_tensor(sub_view, rows, cols)?;
            Ok(Self {
                name,
                storage: SplitWeightStorage::Repacked(repacked),
            })
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            if quant_row_bytes(cols, sub_view.quant()).is_none() {
                return Err(K3Error::unsupported_tensor_quant(
                    "phi3",
                    sub_view.name(),
                    sub_view.quant(),
                ));
            }
            Ok(Self {
                name,
                quant: sub_view.quant(),
                rows,
                cols,
                data: sub_view.as_bytes().to_vec(),
            })
        }
    }

    /// Returns the logical tensor name of this pre-split sub-matrix.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the number of output rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(r) => r.rows(),
                SplitWeightStorage::Raw { rows, .. } => *rows,
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            self.rows
        }
    }

    /// Returns the number of input columns (`in_features`).
    #[must_use]
    pub fn cols(&self) -> usize {
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(r) => r.cols(),
                SplitWeightStorage::Raw { cols, .. } => *cols,
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            self.cols
        }
    }

    /// Returns the source [`QuantType`] of this sub-matrix.
    #[must_use]
    pub fn quant(&self) -> QuantType {
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(r) => r.quant(),
                SplitWeightStorage::Raw { quant, .. } => *quant,
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            self.quant
        }
    }

    /// Returns the number of `8`-row hardware tiles (`rows.div_ceil(8)`) for block-quantized
    /// tensors, or `0` for unquantized dense (`F32` / `F16` / `BF16`) matrices.
    #[must_use]
    pub fn n_tiles(&self) -> usize {
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(r) => r.n_tiles(),
                SplitWeightStorage::Raw { rows, .. } => rows.div_ceil(REPACK_TILE_ROWS),
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            match self.quant {
                QuantType::F32 | QuantType::F16 | QuantType::BF16 => 0,
                _ => self.rows.div_ceil(REPACK_TILE_ROWS),
            }
        }
    }

    /// Returns the packed backing payload size in bytes.
    #[must_use]
    pub fn aligned_bytes(&self) -> usize {
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(r) => r.aligned_bytes(),
                SplitWeightStorage::Raw { data, .. } => data.len(),
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            self.data.len()
        }
    }

    /// Returns the packed payload alignment modulus check (`true` when `128`-byte aligned under
    /// `with-kernels`, or always `true` for raw/portable storage).
    #[must_use]
    pub fn is_128_byte_aligned(&self) -> bool {
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(r) => {
                    (r.payload_ptr() as usize) % REPACK_TILE_ALIGNMENT_BYTES == 0
                }
                SplitWeightStorage::Raw { .. } => true,
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            true
        }
    }

    /// Returns the underlying `jero_kernels_rvv::RepackedWeight` when repacked storage is used.
    #[cfg(feature = "with-kernels")]
    #[must_use]
    pub const fn repacked(&self) -> Option<&RepackedWeight> {
        match &self.storage {
            SplitWeightStorage::Repacked(r) => Some(r),
            SplitWeightStorage::Raw { .. } => None,
        }
    }

    #[cfg(feature = "with-kernels")]
    #[must_use]
    pub(crate) const fn is_raw_storage(&self) -> bool {
        matches!(self.storage, SplitWeightStorage::Raw { .. })
    }

    #[cfg(feature = "with-kernels")]
    pub(crate) fn gemv_raw_shared_q8(
        &self,
        out: &mut [f32],
        shared: &mut SharedQ8Input<'_>,
    ) -> Result<(), K3Error> {
        match &self.storage {
            SplitWeightStorage::Raw {
                quant,
                rows,
                cols,
                data,
            } => {
                let shape = [*cols, *rows];
                let view = TensorView::from_bytes(&self.name, *quant, &shape, 0, data)?;
                project_matvec_shared_q8(out, &view, shared)
            }
            SplitWeightStorage::Repacked(r) => {
                let q_act = QuantizedActQ8::quantize_row(shared.input())?;
                r.gemv(out, &q_act)
            }
        }
    }

    #[cfg(feature = "with-kernels")]
    pub(crate) fn gemv_raw_in_scope(
        &self,
        out: &mut [f32],
        input: &[f32],
        scope: Option<&jero_core::ScratchScope<'_>>,
    ) -> Result<(), K3Error> {
        match &self.storage {
            SplitWeightStorage::Raw {
                quant,
                rows,
                cols,
                data,
            } => {
                let shape = [*cols, *rows];
                let view = TensorView::from_bytes(&self.name, *quant, &shape, 0, data)?;
                project_matvec_in_scope(out, &view, input, scope)
            }
            SplitWeightStorage::Repacked(r) => {
                if let Some(sc) = scope {
                    let q_act = QuantizedActQ8View::quantize_row_in_scope(input, sc)?;
                    gemv_repacked_view_rows(out, r, &q_act, 0..r.rows())
                } else {
                    let q_act = QuantizedActQ8::quantize_row(input)?;
                    r.gemv(out, &q_act)
                }
            }
        }
    }

    #[cfg(feature = "with-kernels")]
    pub(crate) fn gemm_raw_with_prequant(
        &self,
        out: &mut [f32],
        input: &[f32],
        m: usize,
        prequant: &mut PreQuantizedInput,
    ) -> Result<(), K3Error> {
        match &self.storage {
            SplitWeightStorage::Raw {
                quant,
                rows,
                cols,
                data,
            } => {
                let shape = [*cols, *rows];
                let view = TensorView::from_bytes(&self.name, *quant, &shape, 0, data)?;
                #[cfg(not(miri))]
                if m > 1 {
                    return matmul_prequant_q8_parallel(out, &view, input, prequant, m);
                }
                #[cfg(miri)]
                let _ = prequant;
                for t in 0..m {
                    let in_row = &input[t * *cols..(t + 1) * *cols];
                    let out_row = &mut out[t * *rows..(t + 1) * *rows];
                    project_matvec_in_scope(out_row, &view, in_row, None)?;
                }
                Ok(())
            }
            SplitWeightStorage::Repacked(r) => {
                let mut q_act = QuantizedActQ8::new();
                q_act.quantize_into(input, m, r.cols())?;
                gemm_repacked(out, r, &q_act)
            }
        }
    }

    /// Dequantizes logical row `row` (`0..rows()`) into `out` (`cols()` elements).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `row >= rows()` or `out.len() != cols()`, or
    /// [`K3Error::CapabilityMismatch`] on unsupported scalar formats.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) -> Result<(), K3Error> {
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(r) => r.dequantize_row(row, out),
                SplitWeightStorage::Raw {
                    quant,
                    rows,
                    cols,
                    data,
                } => {
                    let shape = [*cols, *rows];
                    let view = TensorView::from_bytes(&self.name, *quant, &shape, 0, data)?;
                    dequantize_row_to_f32(&view, row, *cols, out)
                }
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            let shape = [self.cols, self.rows];
            let view = TensorView::from_bytes(&self.name, self.quant, &shape, 0, &self.data)?;
            dequantize_row_to_f32(&view, row, self.cols, out)
        }
    }

    /// Computes matrix-vector product `out = self * input` using dynamically quantized `Q8`
    /// activations when `with-kernels` is enabled, or portable scalar math under
    /// `--no-default-features`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on buffer length mismatches or
    /// [`K3Error::CapabilityMismatch`] on unsupported quantization formats.
    pub fn gemv(&self, out: &mut [f32], input: &[f32]) -> Result<(), K3Error> {
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(r) => {
                    let q_act = QuantizedActQ8::quantize_row(input)?;
                    r.gemv(out, &q_act)
                }
                SplitWeightStorage::Raw { .. } => self.gemv_raw_in_scope(out, input, None),
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            let shape = [self.cols, self.rows];
            let view = TensorView::from_bytes(&self.name, self.quant, &shape, 0, &self.data)?;
            project_matvec(out, &view, input)
        }
    }

    /// Computes matrix-vector product `out = self * q_act` reusing an already-quantized input
    /// activation buffer (`QuantizedActQ8`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch.
    #[cfg(feature = "with-kernels")]
    pub fn gemv_quantized(&self, out: &mut [f32], q_act: &QuantizedActQ8) -> Result<(), K3Error> {
        match &self.storage {
            SplitWeightStorage::Repacked(r) => r.gemv(out, q_act),
            SplitWeightStorage::Raw { quant, .. } => Err(K3Error::CapabilityMismatch {
                architecture: "phi3".to_owned(),
                reason: format!("streaming IQ format {quant:?} requires gemv_raw_in_scope"),
            }),
        }
    }

    /// Computes row-sliced single-token GEMV (`[1, cols] x [row_range, cols]^T -> [row_range.len()]`)
    /// reusing an already-quantized activation (`QuantizedActQ8`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `q_act.m() != 1`, `row_range` is out of bounds,
    /// or dimensions mismatch.
    #[cfg(feature = "with-kernels")]
    pub fn gemv_quantized_rows(
        &self,
        out: &mut [f32],
        q_act: &QuantizedActQ8,
        row_range: Range<usize>,
    ) -> Result<(), K3Error> {
        match &self.storage {
            SplitWeightStorage::Repacked(r) => gemv_repacked_rows(out, r, q_act, row_range),
            SplitWeightStorage::Raw { quant, .. } => Err(K3Error::CapabilityMismatch {
                architecture: "phi3".to_owned(),
                reason: format!("streaming IQ format {quant:?} requires gemv_raw_in_scope"),
            }),
        }
    }

    /// Computes row-sliced single-token GEMV (`out = self[row_range] * input`) with either
    /// repacked `M = 1` kernels (`with-kernels`) or portable scalar math (`--no-default-features`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `row_range` or slice lengths mismatch.
    pub fn gemv_rows(
        &self,
        out: &mut [f32],
        input: &[f32],
        row_range: Range<usize>,
    ) -> Result<(), K3Error> {
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(r) => {
                    let q_act = QuantizedActQ8::quantize_row(input)?;
                    gemv_repacked_rows(out, r, &q_act, row_range)
                }
                SplitWeightStorage::Raw {
                    quant,
                    rows,
                    cols,
                    data,
                } => {
                    if row_range.end > *rows
                        || row_range.start > row_range.end
                        || out.len() != row_range.len()
                        || input.len() != *cols
                    {
                        return Err(K3Error::TensorBoundsError {
                            tensor_name: self.name.clone(),
                            offset: row_range.start,
                            byte_len: out.len(),
                            buffer_len: *rows,
                            reason: format!(
                                "row-sliced GEMV shape mismatch (range={}..{}, rows={rows}, out={}, in={}, cols={cols})",
                                row_range.start,
                                row_range.end,
                                out.len(),
                                input.len(),
                            ),
                        });
                    }
                    let row_bytes = quant_row_bytes(*cols, *quant).ok_or_else(|| {
                        K3Error::unsupported_tensor_quant("phi3", &self.name, *quant)
                    })?;
                    let sub_shape = [*cols, row_range.len()];
                    let view = TensorView::from_bytes(
                        &self.name,
                        *quant,
                        &sub_shape,
                        0,
                        &data[row_range.start * row_bytes..row_range.end * row_bytes],
                    )?;
                    project_matvec_in_scope(out, &view, input, None)
                }
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            if row_range.end > self.rows
                || row_range.start > row_range.end
                || out.len() != row_range.len()
                || input.len() != self.cols
            {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: self.name.clone(),
                    offset: row_range.start,
                    byte_len: out.len(),
                    buffer_len: self.rows,
                    reason: format!(
                        "row-sliced GEMV shape mismatch (range={}..{}, rows={}, out={}, in={}, cols={})",
                        row_range.start,
                        row_range.end,
                        self.rows,
                        out.len(),
                        input.len(),
                        self.cols
                    ),
                });
            }
            let row_bytes = quant_row_bytes(self.cols, self.quant)
                .ok_or_else(|| K3Error::unsupported_tensor_quant("phi3", &self.name, self.quant))?;
            let byte_start = row_range.start * row_bytes;
            let byte_end = row_range.end * row_bytes;
            let shape = [self.cols, row_range.len()];
            let view = TensorView::from_bytes(
                &self.name,
                self.quant,
                &shape,
                0,
                &self.data[byte_start..byte_end],
            )?;
            project_matvec(out, &view, input)
        }
    }

    /// Dispatches `REPACK_TILE_ROWS`-aligned row-sliced `M = 1` GEMV across active `WorkerPool`
    /// threads using recursive `rayon::join` with zero intermediate vector allocations (`#34`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch.
    #[cfg(feature = "with-kernels")]
    pub fn gemv_quantized_parallel(
        &self,
        out: &mut [f32],
        q_act: &QuantizedActQ8,
    ) -> Result<(), K3Error> {
        let rows = self.rows();
        if out.len() != rows || q_act.k() != self.cols() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: self.name.clone(),
                offset: 0,
                byte_len: size_of_val(out),
                buffer_len: rows,
                reason: format!(
                    "parallel M=1 GEMV shape mismatch (rows={rows}, out={}, k={}, cols={})",
                    out.len(),
                    q_act.k(),
                    self.cols()
                ),
            });
        }
        parallel_split_rows(
            out,
            REPACK_TILE_ROWS,
            REPACK_TILE_ROWS * 2,
            &|sub_out, row_start| {
                self.gemv_quantized_rows(sub_out, q_act, row_start..row_start + sub_out.len())
            },
        )
    }

    /// Computes row-sliced single-token GEMV (`[1, cols] x [row_range, cols]^T -> [row_range.len()]`)
    /// over a zero-allocation `ScratchWorkspace`-backed [`QuantizedActQ8View`].
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `row_range` is out of bounds or dimensions mismatch.
    #[cfg(feature = "with-kernels")]
    pub fn gemv_view_rows(
        &self,
        out: &mut [f32],
        q_act: &QuantizedActQ8View<'_>,
        row_range: Range<usize>,
    ) -> Result<(), K3Error> {
        match &self.storage {
            SplitWeightStorage::Repacked(r) => gemv_repacked_view_rows(out, r, q_act, row_range),
            SplitWeightStorage::Raw { quant, .. } => Err(K3Error::CapabilityMismatch {
                architecture: "phi3".to_owned(),
                reason: format!("streaming IQ format {quant:?} requires gemv_raw_in_scope"),
            }),
        }
    }

    /// Dispatches `REPACK_TILE_ROWS`-aligned row-sliced `M = 1` GEMV over an arena-backed
    /// [`QuantizedActQ8View`] across active `WorkerPool` threads with zero heap allocations.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch.
    #[cfg(feature = "with-kernels")]
    pub fn gemv_view_parallel(
        &self,
        out: &mut [f32],
        q_act: &QuantizedActQ8View<'_>,
    ) -> Result<(), K3Error> {
        let rows = self.rows();
        if out.len() != rows || q_act.k() != self.cols() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: self.name.clone(),
                offset: 0,
                byte_len: size_of_val(out),
                buffer_len: rows,
                reason: format!(
                    "parallel M=1 view GEMV shape mismatch (rows={rows}, out={}, k={}, cols={})",
                    out.len(),
                    q_act.k(),
                    self.cols()
                ),
            });
        }
        parallel_split_rows(
            out,
            REPACK_TILE_ROWS,
            REPACK_TILE_ROWS * 2,
            &|sub_out, row_start| {
                self.gemv_view_rows(sub_out, q_act, row_start..row_start + sub_out.len())
            },
        )
    }

    /// Dispatches `REPACK_TILE_ROWS`-aligned row-sliced `M = 1` GEMV from `input` across active
    /// `WorkerPool` threads with deterministic bit-identical results across worker counts (`#34`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch.
    pub fn gemv_parallel(&self, out: &mut [f32], input: &[f32]) -> Result<(), K3Error> {
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(_) => {
                    let q_act = QuantizedActQ8::quantize_row(input)?;
                    self.gemv_quantized_parallel(out, &q_act)
                }
                SplitWeightStorage::Raw { .. } => self.gemv_raw_in_scope(out, input, None),
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            if out.len() != self.rows || input.len() != self.cols {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: self.name.clone(),
                    offset: 0,
                    byte_len: size_of_val(out),
                    buffer_len: self.rows,
                    reason: format!(
                        "parallel M=1 GEMV shape mismatch (rows={}, out={}, in={}, cols={})",
                        self.rows,
                        out.len(),
                        input.len(),
                        self.cols
                    ),
                });
            }
            parallel_split_rows(
                out,
                REPACK_TILE_ROWS,
                REPACK_TILE_ROWS * 2,
                &|sub_out, row_start| {
                    self.gemv_rows(sub_out, input, row_start..row_start + sub_out.len())
                },
            )
        }
    }

    /// Computes batched multi-token GEMM (`[M, cols] x [rows, cols]^T -> [M, rows]`) from raw
    /// `f32` activations `input` using `A100` `XSMTVDotII` / `RVV` `RepackedWeight` tiles when
    /// `with-kernels` is enabled, or portable scalar math under `--no-default-features`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on `m == 0` or buffer dimension mismatches, or
    /// [`K3Error::CapabilityMismatch`] on unsupported quantization formats.
    pub fn gemm(&self, out: &mut [f32], input: &[f32], m: usize) -> Result<(), K3Error> {
        let rows = self.rows();
        let cols = self.cols();
        let expected_in = m.checked_mul(cols);
        let expected_out = m.checked_mul(rows);
        if m == 0 || expected_in != Some(input.len()) || expected_out != Some(out.len()) {
            return Err(K3Error::TensorBoundsError {
                tensor_name: self.name.clone(),
                offset: 0,
                byte_len: size_of_val(out),
                buffer_len: size_of_val(input),
                reason: format!(
                    "batched GEMM shape mismatch (m={m}, rows={rows}, cols={cols}, in={}, out={})",
                    input.len(),
                    out.len()
                ),
            });
        }
        #[cfg(feature = "with-kernels")]
        {
            match &self.storage {
                SplitWeightStorage::Repacked(r) => {
                    let mut q_act = QuantizedActQ8::new();
                    q_act.quantize_into(input, m, r.cols())?;
                    self.gemm_quantized_parallel(out, &q_act, m)
                }
                SplitWeightStorage::Raw { .. } => {
                    let mut prequant = PreQuantizedInput::new();
                    prequant.begin_batch(m, cols);
                    self.gemm_raw_with_prequant(out, input, m, &mut prequant)
                }
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            let shape = [cols, rows];
            let view = TensorView::from_bytes(&self.name, self.quant, &shape, 0, &self.data)?;
            #[cfg(not(miri))]
            if m >= 2 && rayon::current_num_threads() > 1 {
                use rayon::prelude::*;
                return out.par_chunks_exact_mut(rows).enumerate().try_for_each(
                    |(m_idx, out_row)| {
                        let in_row = &input[m_idx * cols..(m_idx + 1) * cols];
                        project_matvec(out_row, &view, in_row)
                    },
                );
            }
            for m_idx in 0..m {
                let in_row = &input[m_idx * cols..(m_idx + 1) * cols];
                let out_row = &mut out[m_idx * rows..(m_idx + 1) * rows];
                project_matvec(out_row, &view, in_row)?;
            }
            Ok(())
        }
    }

    /// Computes full-matrix batched GEMM (`[M, cols] x [rows, cols]^T -> [M, rows]`) reusing an
    /// already-quantized `[M, cols]` activation batch (`QuantizedActQ8`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch.
    #[cfg(feature = "with-kernels")]
    pub fn gemm_quantized(&self, out: &mut [f32], q_act: &QuantizedActQ8) -> Result<(), K3Error> {
        match &self.storage {
            SplitWeightStorage::Repacked(r) => gemm_repacked(out, r, q_act),
            SplitWeightStorage::Raw { quant, .. } => Err(K3Error::CapabilityMismatch {
                architecture: "phi3".to_owned(),
                reason: format!("streaming IQ format {quant:?} requires gemm_raw_with_prequant"),
            }),
        }
    }

    /// Computes row-sliced batched GEMM (`[M, cols] x [row_range, cols]^T -> [M, row_range.len()]`)
    /// reusing an already-quantized `[M, cols]` activation batch (`QuantizedActQ8`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `row_range` is out of bounds or dimensions mismatch.
    #[cfg(feature = "with-kernels")]
    pub fn gemm_quantized_rows(
        &self,
        out: &mut [f32],
        q_act: &QuantizedActQ8,
        row_range: Range<usize>,
    ) -> Result<(), K3Error> {
        match &self.storage {
            SplitWeightStorage::Repacked(r) => gemm_repacked_rows(out, r, q_act, row_range),
            SplitWeightStorage::Raw { quant, .. } => Err(K3Error::CapabilityMismatch {
                architecture: "phi3".to_owned(),
                reason: format!("streaming IQ format {quant:?} requires gemm_raw_with_prequant"),
            }),
        }
    }

    /// Dispatches row-sliced `gemm_repacked_rows` across active `WorkerPool` threads on
    /// `REPACK_TILE_ROWS`-aligned partitions when inside a parallel Rayon pool (`not(miri)`), or
    /// sequentially otherwise.
    #[cfg(feature = "with-kernels")]
    pub(crate) fn gemm_quantized_parallel(
        &self,
        out: &mut [f32],
        q_act: &QuantizedActQ8,
        m: usize,
    ) -> Result<(), K3Error> {
        #[cfg(not(miri))]
        {
            let rows = self.rows();
            let workers = rayon::current_num_threads();
            if workers > 1 && rows > REPACK_TILE_ROWS && m.saturating_mul(rows) >= 256 {
                let ranges = partition_tile_row_ranges(rows, workers);
                if ranges.len() > 1 {
                    use rayon::prelude::*;
                    let partials: Vec<(Range<usize>, Vec<f32>)> = ranges
                        .into_par_iter()
                        .map(|range| {
                            let sub_n = range.len();
                            let mut sub_out = vec![0.0_f32; m * sub_n];
                            self.gemm_quantized_rows(&mut sub_out, q_act, range.clone())?;
                            Ok((range, sub_out))
                        })
                        .collect::<Result<Vec<_>, K3Error>>()?;
                    for (range, sub_out) in partials {
                        let sub_n = range.len();
                        for m_idx in 0..m {
                            let dst =
                                &mut out[m_idx * rows + range.start..m_idx * rows + range.end];
                            let src = &sub_out[m_idx * sub_n..(m_idx + 1) * sub_n];
                            dst.copy_from_slice(src);
                        }
                    }
                    return Ok(());
                }
            }
        }
        let _ = m;
        self.gemm_quantized(out, q_act)
    }
}

#[cfg(all(feature = "with-kernels", not(miri)))]
fn partition_tile_row_ranges(total_rows: usize, workers: usize) -> Vec<Range<usize>> {
    let tiles = total_rows.div_ceil(REPACK_TILE_ROWS);
    let active_workers = workers.min(tiles).max(1);
    let base_tiles = tiles / active_workers;
    let rem_tiles = tiles % active_workers;
    let mut ranges = Vec::with_capacity(active_workers);
    let mut start = 0_usize;
    for w in 0..active_workers {
        let tile_span = base_tiles + usize::from(w < rem_tiles);
        let end = (start + tile_span * REPACK_TILE_ROWS).min(total_rows);
        if start < end {
            ranges.push(start..end);
        }
        start = end;
        if start >= total_rows {
            break;
        }
    }
    ranges
}

/// Pre-split attention and MLP sub-matrices plus cached 1D `RMSNorm` vectors for a single layer.
#[derive(Debug, Clone)]
pub struct Phi3LayerRepack {
    layer_idx: usize,
    wq: Phi3SplitMatrix,
    wk: Phi3SplitMatrix,
    wv: Phi3SplitMatrix,
    wo: Phi3SplitMatrix,
    wgate: Phi3SplitMatrix,
    wup: Phi3SplitMatrix,
    wdown: Phi3SplitMatrix,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
}

impl Phi3LayerRepack {
    /// Constructs a [`Phi3LayerRepack`] for physical layer `layer` from `weights`, pre-splitting
    /// fused `attn_qkv.weight` (`Q || K || V`) and `ffn_up.weight` (`Gate || Up`) (or separate
    /// unfused tensors when present) and decoding `attn_norm` / `ffn_norm` once.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `layer >= recipe.num_layers()` or any tensor uses
    /// an unsupported quantization format, or [`K3Error::TensorBoundsError`] if any required tensor
    /// is missing or fails shape/slice bounds validation.
    pub fn from_weights(
        recipe: &Phi3Recipe,
        layer: usize,
        weights: &dyn ModelWeights,
    ) -> Result<Self, K3Error> {
        if layer >= recipe.num_layers {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture.to_owned(),
                reason: format!(
                    "layer index {layer} out of bounds for {} layers",
                    recipe.num_layers
                ),
            });
        }

        let hidden = recipe.hidden_dim;
        let q_dim = recipe.n_heads_q * recipe.head_dim;
        let kv_dim = recipe.n_heads_kv * recipe.head_dim;
        let ffn_dim = recipe.ffn_dim;

        let (wq, wk, wv) = split_layer_qkv(recipe, layer, weights, hidden, q_dim, kv_dim)?;
        let wo_view =
            require_supported_tensor(recipe, weights, &format!("blk.{layer}.attn_output.weight"))?;
        let wo = Phi3SplitMatrix::from_tensor(&wo_view, hidden, q_dim)?;

        let (wgate, wup) = split_layer_mlp_up(recipe, layer, weights, hidden, ffn_dim)?;
        let wdown_view =
            require_supported_tensor(recipe, weights, &format!("blk.{layer}.ffn_down.weight"))?;
        let wdown = Phi3SplitMatrix::from_tensor(&wdown_view, hidden, ffn_dim)?;

        let attn_norm_view = weights.tensor(&format!("blk.{layer}.attn_norm.weight"))?;
        let attn_norm = decode_1d_norm(&attn_norm_view, hidden)?;
        let ffn_norm = if let Ok(v) = weights.tensor(&format!("blk.{layer}.ffn_norm.weight")) {
            decode_1d_norm(&v, hidden)?
        } else if let Ok(v) = weights.tensor(&format!("blk.{layer}.post_attention_norm.weight")) {
            decode_1d_norm(&v, hidden)?
        } else {
            vec![1.0_f32; hidden]
        };

        Ok(Self {
            layer_idx: layer,
            wq,
            wk,
            wv,
            wo,
            wgate,
            wup,
            wdown,
            attn_norm,
            ffn_norm,
        })
    }

    /// Returns the 0-based physical layer index.
    #[must_use]
    pub const fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    /// Returns the pre-split query projection matrix (`[q_dim, hidden_dim]`).
    #[must_use]
    pub const fn wq(&self) -> &Phi3SplitMatrix {
        &self.wq
    }

    /// Returns the pre-split key projection matrix (`[kv_dim, hidden_dim]`).
    #[must_use]
    pub const fn wk(&self) -> &Phi3SplitMatrix {
        &self.wk
    }

    /// Returns the pre-split value projection matrix (`[kv_dim, hidden_dim]`).
    #[must_use]
    pub const fn wv(&self) -> &Phi3SplitMatrix {
        &self.wv
    }

    /// Returns the attention output projection matrix (`[hidden_dim, q_dim]`).
    #[must_use]
    pub const fn wo(&self) -> &Phi3SplitMatrix {
        &self.wo
    }

    /// Returns the pre-split MLP gate projection matrix (`[ffn_dim, hidden_dim]`).
    #[must_use]
    pub const fn wgate(&self) -> &Phi3SplitMatrix {
        &self.wgate
    }

    /// Returns the pre-split MLP up projection matrix (`[ffn_dim, hidden_dim]`).
    #[must_use]
    pub const fn wup(&self) -> &Phi3SplitMatrix {
        &self.wup
    }

    /// Returns the MLP down projection matrix (`[hidden_dim, ffn_dim]`).
    #[must_use]
    pub const fn wdown(&self) -> &Phi3SplitMatrix {
        &self.wdown
    }

    /// Returns the decoded `f32` pre-attention `RMSNorm` vector (`hidden_dim`).
    #[must_use]
    pub fn attn_norm(&self) -> &[f32] {
        &self.attn_norm
    }

    /// Returns the decoded `f32` pre-FFN `RMSNorm` vector (`hidden_dim`).
    #[must_use]
    pub fn ffn_norm(&self) -> &[f32] {
        &self.ffn_norm
    }
}

/// Model-scoped pre-split `RepackedWeight` cache covering all layers and decoded 1D norm vectors.
#[derive(Debug, Clone)]
pub struct Phi3ModelRepack {
    architecture: String,
    hidden_dim: usize,
    vocab_size: usize,
    layers: Vec<Phi3LayerRepack>,
    output_norm: Vec<f32>,
    lm_head_name: &'static str,
}

/// Type alias matching the canonical issue nomenclature (`Phi3RepackCache`).
pub type Phi3RepackCache = Phi3ModelRepack;

impl Phi3ModelRepack {
    /// Pre-splits all fused `attn_qkv.weight` and `ffn_up.weight` projections across all layers
    /// of `recipe` and caches decoded 1D `RMSNorm` vectors once at model setup.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] or [`K3Error::TensorBoundsError`] if model validation,
    /// weight quantization admission, tensor slicing, or norm decoding fails.
    pub fn from_weights(recipe: &Phi3Recipe, weights: &dyn ModelWeights) -> Result<Self, K3Error> {
        recipe.validate_weights(weights)?;
        if weights.tensor_count() == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture.to_owned(),
                reason: "cannot build Phi3ModelRepack cache from empty synthetic ModelWeights"
                    .to_owned(),
            });
        }

        let mut layers = Vec::with_capacity(recipe.num_layers);
        for layer in 0..recipe.num_layers {
            layers.push(Phi3LayerRepack::from_weights(recipe, layer, weights)?);
        }

        let output_norm_view = weights.tensor("output_norm.weight")?;
        let output_norm = decode_1d_norm(&output_norm_view, recipe.hidden_dim)?;
        let lm_head_name = if weights.contains_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };

        Ok(Self {
            architecture: recipe.architecture.to_owned(),
            hidden_dim: recipe.hidden_dim,
            vocab_size: recipe.vocab_size,
            layers,
            output_norm,
            lm_head_name,
        })
    }

    /// Returns the resolved canonical LM head tensor name (`"output.weight"` or tied
    /// `"token_embd.weight"`) verified during cache setup.
    #[must_use]
    pub const fn lm_head_tensor_name(&self) -> &'static str {
        self.lm_head_name
    }

    /// Returns the recipe architecture tag bound to this cache.
    #[must_use]
    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    /// Returns the hidden dimension bound to this cache.
    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Returns the vocabulary size bound to this cache.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns all per-layer pre-split repack descriptors.
    #[must_use]
    pub fn layers(&self) -> &[Phi3LayerRepack] {
        &self.layers
    }

    /// Returns the pre-split repack descriptor for `layer_idx`, if present.
    #[must_use]
    pub fn layer(&self, layer_idx: usize) -> Option<&Phi3LayerRepack> {
        self.layers.get(layer_idx)
    }

    /// Returns the decoded `f32` final `output_norm.weight` vector (`hidden_dim`).
    #[must_use]
    pub fn output_norm(&self) -> &[f32] {
        &self.output_norm
    }
}

fn require_supported_tensor<'a>(
    recipe: &Phi3Recipe,
    weights: &'a dyn ModelWeights,
    name: &str,
) -> Result<TensorView<'a>, K3Error> {
    let view = weights.tensor(name)?;
    if !recipe.supports_quant(view.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            recipe.architecture,
            view.name(),
            view.quant(),
        ));
    }
    Ok(view)
}

fn split_layer_qkv(
    recipe: &Phi3Recipe,
    layer: usize,
    weights: &dyn ModelWeights,
    hidden: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Result<(Phi3SplitMatrix, Phi3SplitMatrix, Phi3SplitMatrix), K3Error> {
    let qkv_name = format!("blk.{layer}.attn_qkv.weight");
    if let Ok(qkv) = weights.tensor(&qkv_name) {
        if !recipe.supports_quant(qkv.quant()) {
            return Err(K3Error::unsupported_tensor_quant(
                recipe.architecture,
                qkv.name(),
                qkv.quant(),
            ));
        }
        let expected_rows = q_dim + 2 * kv_dim;
        let (rows, _) = resolve_2d_dims(&qkv, hidden)?;
        if rows != expected_rows {
            return Err(K3Error::TensorBoundsError {
                tensor_name: qkv.name().to_owned(),
                offset: qkv.offset(),
                byte_len: qkv.byte_len(),
                buffer_len: qkv.as_bytes().len(),
                reason: format!(
                    "fused attn_qkv row count {rows} != expected q_dim + 2*kv_dim ({expected_rows})"
                ),
            });
        }
        let wq = Phi3SplitMatrix::from_tensor_slice(
            &qkv,
            format!("blk.{layer}.attn_q.weight"),
            0,
            q_dim,
            hidden,
        )?;
        let wk = Phi3SplitMatrix::from_tensor_slice(
            &qkv,
            format!("blk.{layer}.attn_k.weight"),
            q_dim,
            kv_dim,
            hidden,
        )?;
        let wv = Phi3SplitMatrix::from_tensor_slice(
            &qkv,
            format!("blk.{layer}.attn_v.weight"),
            q_dim + kv_dim,
            kv_dim,
            hidden,
        )?;
        return Ok((wq, wk, wv));
    }

    let q_view = require_supported_tensor(recipe, weights, &format!("blk.{layer}.attn_q.weight"))?;
    let k_view = require_supported_tensor(recipe, weights, &format!("blk.{layer}.attn_k.weight"))?;
    let v_view = require_supported_tensor(recipe, weights, &format!("blk.{layer}.attn_v.weight"))?;
    Ok((
        Phi3SplitMatrix::from_tensor(&q_view, q_dim, hidden)?,
        Phi3SplitMatrix::from_tensor(&k_view, kv_dim, hidden)?,
        Phi3SplitMatrix::from_tensor(&v_view, kv_dim, hidden)?,
    ))
}

fn split_layer_mlp_up(
    recipe: &Phi3Recipe,
    layer: usize,
    weights: &dyn ModelWeights,
    hidden: usize,
    ffn_dim: usize,
) -> Result<(Phi3SplitMatrix, Phi3SplitMatrix), K3Error> {
    let ffn_up = require_supported_tensor(recipe, weights, &format!("blk.{layer}.ffn_up.weight"))?;
    let gate_name = format!("blk.{layer}.ffn_gate.weight");
    if let Ok(gate_view) = weights.tensor(&gate_name) {
        if !recipe.supports_quant(gate_view.quant()) {
            return Err(K3Error::unsupported_tensor_quant(
                recipe.architecture,
                gate_view.name(),
                gate_view.quant(),
            ));
        }
        return Ok((
            Phi3SplitMatrix::from_tensor(&gate_view, ffn_dim, hidden)?,
            Phi3SplitMatrix::from_tensor(&ffn_up, ffn_dim, hidden)?,
        ));
    }

    let expected_rows = ffn_dim * 2;
    let (rows, _) = resolve_2d_dims(&ffn_up, hidden)?;
    if rows != expected_rows {
        return Err(K3Error::TensorBoundsError {
            tensor_name: ffn_up.name().to_owned(),
            offset: ffn_up.offset(),
            byte_len: ffn_up.byte_len(),
            buffer_len: ffn_up.as_bytes().len(),
            reason: format!(
                "fused ffn_up row count {rows} != expected 2*ffn_dim ({expected_rows})"
            ),
        });
    }
    let wgate = Phi3SplitMatrix::from_tensor_slice(
        &ffn_up,
        format!("blk.{layer}.ffn_gate.weight"),
        0,
        ffn_dim,
        hidden,
    )?;
    let wup = Phi3SplitMatrix::from_tensor_slice(
        &ffn_up,
        format!("blk.{layer}.ffn_up.weight"),
        ffn_dim,
        ffn_dim,
        hidden,
    )?;
    Ok((wgate, wup))
}

#[cfg(all(test, feature = "with-kernels"))]
mod iq_split_tests {
    use super::*;

    #[test]
    fn test_phi3_split_matrix_gemv_parallel_supports_raw_iq() {
        let cols = 256_usize;
        let rows = 8_usize;
        let row_bytes = QuantType::IQ4_XS.block_bytes();
        let raw = vec![0_u8; rows * row_bytes];
        let shape = [cols, rows];
        let view = TensorView::from_bytes("iq4_xs_split", QuantType::IQ4_XS, &shape, 0, &raw)
            .expect("iq4_xs view");
        let mat = Phi3SplitMatrix::from_tensor(&view, rows, cols).expect("build raw IQ split");
        let input = vec![0.1_f32; cols];
        let mut out_seq = vec![0.0_f32; rows];
        let mut out_par = vec![0.0_f32; rows];
        mat.gemv(&mut out_seq, &input).expect("gemv");
        mat.gemv_parallel(&mut out_par, &input)
            .expect("gemv_parallel must handle SplitWeightStorage::Raw IQ* weights");
        assert_eq!(out_seq, out_par);
    }
}
