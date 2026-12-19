//! Blocks and dense tensors read from GGUF files, as llama.cpp and the quantizers that use it
//! publish them.
//!
//! A model published as a GGUF Q4_K_M needs no quantizing: its matrices already are Q4_K and Q6_K
//! blocks, placed by `llama-quantize`, often with an importance matrix. This module reads them:
//!
//! - [`GgufFile`] is one file: its metadata, its tensor directory, and a tensor's bytes on demand.
//!   Versions 2 and 3 are read. The tensor types it dequantizes are F32, F16, BF16, Q5_0, Q8_0,
//!   Q4_K and Q6_K; a tensor of another type is listed, and refused only when it is read.
//! - [`Gguf`] is the files of one model: llama.cpp splits a multimodal model into the text model
//!   and an `mmproj` file holding its encoder, and both are looked up by name as one.
//! - [`Gguf::blocks`] gives a Q4_K or Q6_K matrix as the kernels' repacked words, as the file has
//!   it; [`Gguf::dense`] dequantizes any tensor into f32, f16 or bf16.
//! - [`RowOrder::UndoRopePermute`] undoes the reordering llama.cpp's converter applies to the
//!   query and key projections of Llama-family models (Mistral, Voxtral), which it stores in the
//!   interleaved order of its own RoPE rather than Hugging Face's rotate-half order. The
//!   reordering moves whole rows, and a row of a k-quant matrix is a whole number of blocks, so it
//!   is undone exactly, on the file's bytes, before they are dequantized or repacked.
//! - [`GgufBlocks`] answers a model's requests for blocks by its own tensor names, the way
//!   [`crate::loader::Quantizer`] does for safetensors: the placement is the file's, so a model
//!   built from it asks [`GgufBlocks::kind`] what each matrix is.
//!
//! The block layouts and their arithmetic are ggml's (`dequantize_row_*` in `ggml-quants.c`).

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use half::{bf16, f16};

use crate::{BlockKind, QK_K, repack};

/// Data offsets are multiples of this unless the file says otherwise.
const DEFAULT_ALIGNMENT: u64 = 32;

/// The dimensions of a ggml tensor.
const GGML_MAX_DIMS: usize = 4;

/// Below this many blocks a tensor is dequantized on the calling thread.
const PARALLEL_MIN_BLOCKS: usize = 1 << 10;

/// String arrays longer than this are skipped rather than kept: a tokenizer's 150 thousand
/// tokens are in the metadata, and no model here reads them.
const MAX_KEPT_STRINGS: u64 = 1024;

/// A tensor's storage type: GGML's type id, with the block layout of the ones this module knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    /// 4-byte floats.
    F32,
    /// IEEE half floats.
    F16,
    /// bfloat16, the type most checkpoints are trained and published in.
    BF16,
    /// 32 values in 22 bytes: an f16 scale, the 32 fifth bits, and 32 nibbles, less 16.
    Q5_0,
    /// 32 values in 34 bytes: an f16 scale and 32 signed bytes.
    Q8_0,
    /// See [`BlockKind::Q4K`].
    Q4K,
    /// See [`BlockKind::Q6K`].
    Q6K,
    /// A type this module lists but cannot read: its id, and its block's values and bytes where
    /// known, so that the directory's offsets can still be checked.
    Other(u32),
}

impl GgmlType {
    /// The type of GGML type id `id`.
    pub const fn from_id(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            6 => Self::Q5_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            14 => Self::Q6K,
            30 => Self::BF16,
            other => Self::Other(other),
        }
    }

    /// The values in a block and the bytes they take, `None` for a type of unknown layout.
    pub const fn block(self) -> Option<(usize, usize)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q5_0 => (32, 22),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (QK_K, 144),
            Self::Q6K => (QK_K, 210),
            // The other block layouts ggml has, so a file holding them is still listed.
            Self::Other(id) => match id {
                2 => (32, 18),     // Q4_0
                3 => (32, 20),     // Q4_1
                7 => (32, 24),     // Q5_1
                9 => (32, 36),     // Q8_1
                10 => (QK_K, 84),  // Q2_K
                11 => (QK_K, 110), // Q3_K
                13 => (QK_K, 176), // Q5_K
                15 => (QK_K, 292), // Q8_K
                24 => (1, 1),      // I8
                25 => (1, 2),      // I16
                26 => (1, 4),      // I32
                27 | 28 => (1, 8), // I64, F64
                _ => return None,
            },
        })
    }

    /// Whether [`dequantize`] reads this type.
    pub const fn is_readable(self) -> bool {
        !matches!(self, Self::Other(_))
    }

    /// The block kind the kernels keep this type as, `None` for one they do not.
    pub const fn block_kind(self) -> Option<BlockKind> {
        match self {
            Self::Q4K => Some(BlockKind::Q4K),
            Self::Q6K => Some(BlockKind::Q6K),
            _ => None,
        }
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Q4K => f.write_str("Q4_K"),
            Self::Q6K => f.write_str("Q6_K"),
            Self::Other(id) => write!(f, "ggml type {id}"),
            other => write!(f, "{other:?}"),
        }
    }
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Any of the unsigned integer types.
    U64(u64),
    /// Any of the signed integer types.
    I64(i64),
    /// Either float type.
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    /// An array of strings too long to keep (see the module's notes): its length.
    Skipped(u64),
}

impl Value {
    /// The value as an unsigned integer, if it is a non-negative integer.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as a float, if it is a number.
    #[allow(clippy::cast_precision_loss)]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::U64(v) => Some(v as f64),
            Self::I64(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            _ => None,
        }
    }

    /// The value as a string, if it is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
}

/// One tensor of a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// Outermost dimension first, as PyTorch writes it. GGUF lists them the other way round,
    /// innermost first, over the same row-major bytes.
    pub shape: Vec<usize>,
    pub ggml_type: GgmlType,
    /// From the start of the file.
    offset: u64,
    /// The bytes the tensor takes, where its type's layout is known.
    len: Option<u64>,
}

impl TensorInfo {
    /// The tensor's values.
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// The rows of the tensor read as a matrix: its outermost dimension, 1 for a vector.
    pub fn rows(&self) -> usize {
        if self.shape.len() < 2 {
            1
        } else {
            self.shape[0]
        }
    }

    /// The values in a row: the product of every dimension but the outermost.
    pub fn cols(&self) -> usize {
        self.elements() / self.rows().max(1)
    }

    /// The block kind the kernels keep this tensor as, `None` for one they do not.
    pub fn block_kind(&self) -> Option<BlockKind> {
        self.ggml_type.block_kind()
    }
}

/// The order a tensor's rows are read in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowOrder {
    /// As the file stores them.
    AsStored,
    /// llama.cpp's converter stores the query and key projections of Llama-family models
    /// (`LlamaModel.permute`) with the two halves of every head's rows interleaved, the order
    /// its own RoPE pairs channels in: row `2j + s` of a head is row `s·d/2 + j` of the
    /// checkpoint's. This restores the checkpoint's rotate-half order. `heads` is the number of
    /// heads the tensor's rows are split into: the query heads for a query projection, the
    /// key-value heads for a key projection. A bias reorders the same way.
    UndoRopePermute { heads: usize },
}

/// `bytes`, a tensor of `rows` rows of `row_bytes` bytes each, in llama.cpp's interleaved RoPE
/// order, put back into rotate-half order (see [`RowOrder::UndoRopePermute`]).
///
/// # Panics
/// If `bytes` are not `rows` rows, or the rows do not split into `heads` heads of an even number
/// of rows.
pub fn undo_rope_permute(bytes: &[u8], rows: usize, heads: usize) -> Vec<u8> {
    assert!(
        rows > 0 && bytes.len().is_multiple_of(rows),
        "{} bytes are no whole number of {rows} rows",
        bytes.len()
    );
    assert!(
        heads > 0 && rows.is_multiple_of(heads) && (rows / heads).is_multiple_of(2),
        "{rows} rows do not split into {heads} heads of an even number of rows"
    );
    let row_bytes = bytes.len() / rows;
    let per_head = rows / heads;
    let half = per_head / 2;
    let mut out = vec![0u8; bytes.len()];
    for head in 0..heads {
        for j in 0..half {
            for s in 0..2 {
                let stored = head * per_head + 2 * j + s;
                let original = head * per_head + s * half + j;
                out[original * row_bytes..(original + 1) * row_bytes]
                    .copy_from_slice(&bytes[stored * row_bytes..(stored + 1) * row_bytes]);
            }
        }
    }
    out
}

/// One open GGUF file: its metadata and tensor directory, and the file to read tensors from.
#[derive(Debug)]
pub struct GgufFile {
    path: PathBuf,
    file: File,
    version: u32,
    metadata: HashMap<String, Value>,
    tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
}

impl GgufFile {
    /// Reads the header, the metadata and the tensor directory of the file at `path`. No tensor
    /// is read until [`Self::read`] asks for it.
    ///
    /// # Errors
    /// If the file cannot be opened, is not a GGUF of version 2 or 3, or is shorter than its
    /// directory says.
    pub fn open(path: &Path) -> io::Result<Self> {
        let fail =
            |err: io::Error| io::Error::new(err.kind(), format!("{}: {err}", path.display()));
        let file = File::open(path).map_err(fail)?;
        let len = file.metadata().map_err(fail)?.len();
        let mut reader = Reader(BufReader::new(file));
        let (version, metadata, tensors) = read_directory(&mut reader, len).map_err(fail)?;
        let by_name = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        Ok(Self {
            path: path.to_path_buf(),
            file: reader.0.into_inner(),
            version,
            metadata,
            tensors,
            by_name,
        })
    }

    /// The file's path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The GGUF version, 2 or 3.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Every metadata key and value but the long string arrays (see [`Value::Skipped`]).
    pub fn metadata(&self) -> &HashMap<String, Value> {
        &self.metadata
    }

    /// The metadata value of `key`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    /// `general.architecture`: `qwen3vl`, `llama`, `clip` for an `mmproj` file, and so on.
    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture").and_then(Value::as_str)
    }

    /// Every tensor, in the file's order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// The tensor named `name`.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// The raw bytes of `tensor`, a tensor of this file.
    ///
    /// # Errors
    /// If its type's layout is unknown, or the file cannot be read.
    pub fn read(&self, tensor: &TensorInfo) -> io::Result<Vec<u8>> {
        let len = tensor.len.ok_or_else(|| {
            invalid(format!(
                "{} in {} is of {}, whose layout this reader does not know",
                tensor.name,
                self.path.display(),
                tensor.ggml_type
            ))
        })?;
        let mut bytes = vec![0; usize::try_from(len).map_err(|e| invalid(e.to_string()))?];
        read_exact_at(&self.file, &mut bytes, tensor.offset)?;
        Ok(bytes)
    }
}

/// The files of one model, looked up by tensor name as one: a text model and its `mmproj`, for
/// example. No two may hold a tensor of the same name.
#[derive(Debug)]
pub struct Gguf {
    files: Vec<GgufFile>,
    /// Tensor name to (file, tensor).
    by_name: HashMap<String, (usize, usize)>,
}

impl Gguf {
    /// Opens the files at `paths` (see [`GgufFile::open`]).
    ///
    /// # Errors
    /// If one cannot be opened or read, or two hold a tensor of the same name.
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> io::Result<Self> {
        let files = paths
            .iter()
            .map(|p| GgufFile::open(p.as_ref()))
            .collect::<io::Result<Vec<_>>>()?;
        Self::from_files(files)
    }

    /// The model the opened `files` hold.
    ///
    /// # Errors
    /// If two hold a tensor of the same name.
    pub fn from_files(files: Vec<GgufFile>) -> io::Result<Self> {
        let mut by_name = HashMap::new();
        for (f, file) in files.iter().enumerate() {
            for (t, tensor) in file.tensors.iter().enumerate() {
                if let Some((other, _)) = by_name.insert(tensor.name.clone(), (f, t)) {
                    return Err(invalid(format!(
                        "{} is in both {} and {}",
                        tensor.name,
                        files[other].path.display(),
                        file.path.display()
                    )));
                }
            }
        }
        Ok(Self { files, by_name })
    }

    /// The files, in the order they were opened.
    pub fn files(&self) -> &[GgufFile] {
        &self.files
    }

    /// The first file whose `general.architecture` is not `clip`: the text model's.
    pub fn text(&self) -> Option<&GgufFile> {
        self.files.iter().find(|f| f.architecture() != Some("clip"))
    }

    /// The first file whose `general.architecture` is `clip`: the `mmproj`.
    pub fn mmproj(&self) -> Option<&GgufFile> {
        self.files.iter().find(|f| f.architecture() == Some("clip"))
    }

    /// The metadata value of `key` in the first file that has it.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.files.iter().find_map(|f| f.get(key))
    }

    /// The tensor named `name`, in whichever file holds it.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name
            .get(name)
            .map(|&(f, t)| &self.files[f].tensors[t])
    }

    /// Every tensor name, file by file.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.files
            .iter()
            .flat_map(|f| f.tensors.iter().map(|t| t.name.as_str()))
    }

    /// The bytes of the rows `rows` of the tensor `name` (its outermost dimension), as the file
    /// stores them, without reading the rest: what a lookup into an embedding table reads.
    /// Dequantize them with [`dequantize`], a row being a whole number of blocks.
    ///
    /// # Errors
    /// If there is no such tensor, its layout is unknown, the rows are past its end, or the file
    /// cannot be read.
    pub fn row_bytes(
        &self,
        name: &str,
        rows: std::ops::Range<usize>,
    ) -> io::Result<(TensorInfo, Vec<u8>)> {
        let &(f, t) = self.by_name.get(name).ok_or_else(|| missing(name))?;
        let file = &self.files[f];
        let info = &file.tensors[t];
        let len = info
            .len
            .ok_or_else(|| invalid(format!("{name} is of an unknown layout")))?;
        let count = info.rows();
        if rows.start > rows.end || rows.end > count {
            return Err(invalid(format!(
                "rows {rows:?} of {name}, which has {count}"
            )));
        }
        let row = len / count as u64;
        let mut bytes =
            vec![0; usize::try_from(row * rows.len() as u64).map_err(|e| invalid(e.to_string()))?];
        read_exact_at(
            &file.file,
            &mut bytes,
            info.offset + row * rows.start as u64,
        )?;
        Ok((info.clone(), bytes))
    }

    /// The bytes of the tensor `name`, in `order`.
    ///
    /// # Errors
    /// If there is no such tensor, its layout is unknown, its rows do not reorder, or the file
    /// cannot be read.
    pub fn bytes(&self, name: &str, order: RowOrder) -> io::Result<(TensorInfo, Vec<u8>)> {
        let &(f, t) = self.by_name.get(name).ok_or_else(|| missing(name))?;
        let info = &self.files[f].tensors[t];
        let bytes = self.files[f].read(info)?;
        let bytes = match order {
            RowOrder::AsStored => bytes,
            RowOrder::UndoRopePermute { heads } => {
                let rows = info.rows();
                // A bias is a vector of rows of one value each.
                let rows = if info.shape.len() < 2 {
                    info.elements()
                } else {
                    rows
                };
                let per_head = rows / heads.max(1);
                if heads == 0 || !rows.is_multiple_of(heads) || per_head % 2 != 0 {
                    return Err(invalid(format!(
                        "{name} of {:?} does not split into {heads} heads of an even number of \
                         rows",
                        info.shape
                    )));
                }
                if let Some((values, block_bytes)) = info.ggml_type.block()
                    && info.shape.len() < 2
                    && values > 1
                {
                    return Err(invalid(format!(
                        "{name} is a {} vector of {block_bytes}-byte blocks, which cannot be \
                         reordered value by value",
                        info.ggml_type
                    )));
                }
                undo_rope_permute(&bytes, rows, heads)
            }
        };
        Ok((info.clone(), bytes))
    }

    /// The tensor `name`, in `order`, dequantized into `E`, with its shape.
    ///
    /// # Errors
    /// See [`Self::bytes`]; also if its type is one [`dequantize`] does not read.
    pub fn dense<E: Dense>(&self, name: &str, order: RowOrder) -> io::Result<(Vec<usize>, Vec<E>)> {
        let (info, bytes) = self.bytes(name, order)?;
        if !info.ggml_type.is_readable() {
            return Err(invalid(format!(
                "{name} is of {}, which this reader does not dequantize",
                info.ggml_type
            )));
        }
        let mut out = vec![E::default(); info.elements()];
        dequantize(info.ggml_type, &bytes, &mut out);
        Ok((info.shape, out))
    }

    /// The tensor `name`, a Q4_K or Q6_K matrix, in `order`, repacked into the kernels' words: its
    /// kind, and the words of its `rows × cols` values. `Ok(None)` where the file stores it in
    /// another type, which the model then takes dense.
    ///
    /// # Errors
    /// See [`Self::bytes`].
    pub fn blocks(&self, name: &str, order: RowOrder) -> io::Result<Option<(BlockKind, Vec<u32>)>> {
        let info = self.tensor(name).ok_or_else(|| missing(name))?;
        let Some(kind) = info.block_kind() else {
            return Ok(None);
        };
        let (_, bytes) = self.bytes(name, order)?;
        Ok(Some((kind, repack_parallel(kind, &bytes))))
    }
}

/// `bytes`, a whole tensor stored as `kind`, repacked on every core.
fn repack_parallel(kind: BlockKind, bytes: &[u8]) -> Vec<u32> {
    let blocks = bytes.len() / kind.file_bytes();
    let threads = threads_for(blocks);
    let per_thread = blocks.div_ceil(threads).max(1) * kind.file_bytes();
    std::thread::scope(|scope| {
        let handles: Vec<_> = bytes
            .chunks(per_thread)
            .map(|c| scope.spawn(move || repack(kind, c)))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a repacking thread panicked"))
            .collect()
    })
}

fn threads_for(blocks: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(blocks.div_ceil(PARALLEL_MIN_BLOCKS))
        .max(1)
}

/// Where a model's matrices come from, by the model's own tensor names: the GGUF tensor each is,
/// and the order to read its rows in. `None` for a name the files do not hold.
pub type NameMap = Box<dyn Fn(&str) -> Option<(String, RowOrder)> + Send + Sync>;

/// Blocks from GGUF files, as a model built by its own tensor names asks for them.
///
/// The counterpart of [`crate::loader::Quantizer`] for a model published as a GGUF: the
/// placement is the file's ([`Self::kind`]), and the words are the file's blocks, repacked. The
/// bytes read go into a counter, for a load's progress. A failure to read is kept and reported by
/// [`Self::error`], so that a model's constructor need not return one.
pub struct GgufBlocks {
    gguf: Gguf,
    names: NameMap,
    read: Option<std::sync::Arc<AtomicU64>>,
    taken: Mutex<Vec<String>>,
    error: Mutex<Option<String>>,
}

impl GgufBlocks {
    /// Blocks of `gguf`'s tensors, found by `names`.
    pub fn new(gguf: Gguf, names: NameMap) -> Self {
        Self {
            gguf,
            names,
            read: None,
            taken: Mutex::new(Vec::new()),
            error: Mutex::new(None),
        }
    }

    /// Counts the file's bytes into `read` as they are read.
    #[must_use]
    pub fn with_read_counter(mut self, read: std::sync::Arc<AtomicU64>) -> Self {
        self.read = Some(read);
        self
    }

    /// The files.
    pub fn gguf(&self) -> &Gguf {
        &self.gguf
    }

    /// The GGUF tensor the model's tensor `name` is, and its row order.
    pub fn source(&self, name: &str) -> Option<(String, RowOrder)> {
        (self.names)(name)
    }

    /// The kind the model's tensor `name` is kept as: the file's Q4_K or Q6_K, `None` where the
    /// file stores it otherwise (or not at all), and the model keeps it dense.
    pub fn kind(&self, name: &str) -> Option<BlockKind> {
        let (gguf_name, _) = self.source(name)?;
        self.gguf.tensor(&gguf_name)?.block_kind()
    }

    /// The repacked blocks of the model's tensor `name`, a `rows × cols` matrix: `None` where it
    /// stays dense (see [`Self::kind`]), or failed to read or to match that shape (see
    /// [`Self::error`]).
    pub fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<(BlockKind, Vec<u32>)> {
        let (gguf_name, order) = self.source(name)?;
        let info = self.gguf.tensor(&gguf_name)?;
        info.block_kind()?;
        if info.rows() != rows || info.cols() != cols {
            self.fail(format!(
                "{gguf_name} is {:?}, where the model's {name} is [{rows}, {cols}]",
                info.shape
            ));
            return None;
        }
        match self.gguf.blocks(&gguf_name, order) {
            Ok(Some((kind, words))) => {
                if let (Some(read), Some(len)) = (&self.read, info.len) {
                    read.fetch_add(len, Ordering::Relaxed);
                }
                if let Ok(mut taken) = self.taken.lock() {
                    taken.push(name.to_string());
                }
                Some((kind, words))
            }
            Ok(None) => None,
            Err(err) => {
                self.fail(err.to_string());
                None
            }
        }
    }

    /// The model's tensor `name` dequantized into `E`, with the file's shape: what a model keeps
    /// dense. Counts its bytes as read.
    ///
    /// # Errors
    /// If the files do not hold it, or it cannot be read or dequantized.
    pub fn dense<E: Dense>(&self, name: &str) -> io::Result<(Vec<usize>, Vec<E>)> {
        let (gguf_name, order) = self.source(name).ok_or_else(|| missing(name))?;
        let out = self.gguf.dense(&gguf_name, order)?;
        if let (Some(read), Some(len)) =
            (&self.read, self.gguf.tensor(&gguf_name).and_then(|t| t.len))
        {
            read.fetch_add(len, Ordering::Relaxed);
        }
        Ok(out)
    }

    /// The model names given as blocks so far.
    pub fn taken(&self) -> Vec<String> {
        self.taken.lock().map(|t| t.clone()).unwrap_or_default()
    }

    /// The first failure, if there was one.
    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|e| e.clone())
    }

    fn fail(&self, err: String) {
        if let Ok(mut first) = self.error.lock() {
            first.get_or_insert(err);
        }
    }
}

/// Fill `buf` from `offset` in `file`. At that offset rather than the file's cursor, so that
/// threads reading one file need not take turns.
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
    }
    // Windows has only the read itself, which may return fewer bytes than asked for.
    #[cfg(windows)]
    {
        let (mut buf, mut offset) = (buf, offset);
        while !buf.is_empty() {
            match std::os::windows::fs::FileExt::seek_read(file, buf, offset) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

fn invalid(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.into())
}

fn missing(name: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        format!("no tensor {name} in the GGUF files"),
    )
}

type Directory = (u32, HashMap<String, Value>, Vec<TensorInfo>);

/// The header, the metadata and the tensor directory, with every tensor's offset made absolute
/// and checked against the file's length.
fn read_directory(r: &mut Reader, file_len: u64) -> io::Result<Directory> {
    let mut magic = [0; 4];
    r.0.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(invalid("not a GGUF file"));
    }
    let version = r.u32()?;
    if !matches!(version, 2 | 3) {
        return Err(invalid(format!(
            "GGUF version {version} is not supported, only 2 and 3"
        )));
    }
    let tensor_count = r.u64()?;
    let metadata_count = r.u64()?;

    let mut metadata = HashMap::new();
    for _ in 0..metadata_count {
        let key = r.string()?;
        let kind = r.u32()?;
        let value = r
            .value(kind)
            .map_err(|e| invalid(format!("reading {key}: {e}")))?;
        metadata.insert(key, value);
    }
    let alignment = metadata
        .get("general.alignment")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_ALIGNMENT);
    if !alignment.is_power_of_two() {
        return Err(invalid(format!(
            "an alignment of {alignment} is not a power of two"
        )));
    }

    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        let name = r.string()?;
        let dims = r.u32()?;
        let mut shape = (0..dims)
            .map(|_| {
                r.u64()
                    .and_then(|d| usize::try_from(d).map_err(|e| invalid(e.to_string())))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let ggml_type = GgmlType::from_id(r.u32()?);
        let offset = r.u64()?;
        let mut len = None;
        if let Some((values, bytes)) = ggml_type.block() {
            let inner = shape.first().copied().unwrap_or(1);
            if !inner.is_multiple_of(values) {
                return Err(invalid(format!(
                    "{name}'s rows of {shape:?} do not split into {ggml_type} blocks of {values}"
                )));
            }
            let elements: usize = shape.iter().product();
            len = Some((elements / values * bytes) as u64);
        }
        shape.reverse();
        // `llama-quantize` writes every tensor with ggml's four dimensions ("always write all
        // dims"), padding with 1s outermost: a matrix comes out as `[1, 1, rows, cols]`, a norm
        // as `[1, 1, 1, n]`. Python's writer gives the real dimensions. Only a four-dimensional
        // entry can be padding, so only its outer 1s go.
        if shape.len() == GGML_MAX_DIMS {
            let pad = shape
                .iter()
                .take(GGML_MAX_DIMS - 1)
                .take_while(|&&d| d == 1)
                .count();
            shape.drain(..pad);
        }
        tensors.push(TensorInfo {
            name,
            shape,
            ggml_type,
            offset,
            len,
        });
    }

    let directory_end = r.0.stream_position()?;
    let data = directory_end.next_multiple_of(alignment);
    for tensor in &mut tensors {
        if !tensor.offset.is_multiple_of(alignment) {
            return Err(invalid(format!(
                "{} starts at {}, off the alignment of {alignment}",
                tensor.name, tensor.offset
            )));
        }
        tensor.offset += data;
        if let Some(len) = tensor.len
            && tensor.offset + len > file_len
        {
            return Err(invalid(format!(
                "{} runs to byte {}, past the end of the file at {file_len}: is it complete?",
                tensor.name,
                tensor.offset + len
            )));
        }
    }
    Ok((version, metadata, tensors))
}

// The metadata value types.
const UINT8: u32 = 0;
const INT8: u32 = 1;
const UINT16: u32 = 2;
const INT16: u32 = 3;
const UINT32: u32 = 4;
const INT32: u32 = 5;
const FLOAT32: u32 = 6;
const BOOL: u32 = 7;
const STRING: u32 = 8;
const ARRAY: u32 = 9;
const UINT64: u32 = 10;
const INT64: u32 = 11;
const FLOAT64: u32 = 12;

/// Little-endian reads over the header.
struct Reader(BufReader<File>);

impl Reader {
    fn take<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.0.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> io::Result<u32> {
        self.take().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> io::Result<u64> {
        self.take().map(u64::from_le_bytes)
    }

    fn string(&mut self) -> io::Result<String> {
        let len = usize::try_from(self.u64()?).map_err(|e| invalid(e.to_string()))?;
        let mut bytes = vec![0; len];
        self.0.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|e| invalid(e.to_string()))
    }

    fn skip(&mut self, bytes: u64) -> io::Result<()> {
        self.0.seek(SeekFrom::Current(
            i64::try_from(bytes).map_err(|e| invalid(e.to_string()))?,
        ))?;
        Ok(())
    }

    fn value(&mut self, kind: u32) -> io::Result<Value> {
        Ok(match kind {
            UINT8 => Value::U64(self.take::<1>()?[0].into()),
            INT8 => Value::I64(i8::from_le_bytes(self.take()?).into()),
            UINT16 => Value::U64(u16::from_le_bytes(self.take()?).into()),
            INT16 => Value::I64(i16::from_le_bytes(self.take()?).into()),
            UINT32 => Value::U64(self.u32()?.into()),
            INT32 => Value::I64(i32::from_le_bytes(self.take()?).into()),
            FLOAT32 => Value::F64(f32::from_le_bytes(self.take()?).into()),
            BOOL => Value::Bool(self.take::<1>()?[0] != 0),
            STRING => Value::String(self.string()?),
            UINT64 => Value::U64(self.u64()?),
            INT64 => Value::I64(i64::from_le_bytes(self.take()?)),
            FLOAT64 => Value::F64(f64::from_le_bytes(self.take()?)),
            ARRAY => {
                let element = self.u32()?;
                let count = self.u64()?;
                if element == STRING && count > MAX_KEPT_STRINGS {
                    for _ in 0..count {
                        let len = self.u64()?;
                        self.skip(len)?;
                    }
                    Value::Skipped(count)
                } else if count > MAX_KEPT_STRINGS
                    && let Some(size) = fixed_size(element)
                {
                    self.skip(count * size)?;
                    Value::Skipped(count)
                } else {
                    Value::Array(
                        (0..count)
                            .map(|_| self.value(element))
                            .collect::<io::Result<_>>()?,
                    )
                }
            }
            _ => return Err(invalid(format!("unknown metadata value type {kind}"))),
        })
    }
}

/// The bytes a value of a fixed-size metadata type takes.
const fn fixed_size(kind: u32) -> Option<u64> {
    match kind {
        UINT8 | INT8 | BOOL => Some(1),
        UINT16 | INT16 => Some(2),
        UINT32 | INT32 | FLOAT32 => Some(4),
        UINT64 | INT64 | FLOAT64 => Some(8),
        _ => None,
    }
}

/// What a tensor can be dequantized into.
pub trait Dense: Copy + Default + Send + Sync {
    fn from_f32(value: f32) -> Self;
}

impl Dense for f32 {
    fn from_f32(value: f32) -> Self {
        value
    }
}

impl Dense for f16 {
    fn from_f32(value: f32) -> Self {
        f16::from_f32(value)
    }
}

impl Dense for bf16 {
    fn from_f32(value: f32) -> Self {
        bf16::from_f32(value)
    }
}

/// Dequantizes `bytes`, a whole tensor stored as `ty`, into `out`, splitting the work across
/// every core.
///
/// # Panics
/// If `ty` is one this module does not read, or `bytes` and `out` disagree on the number of
/// values.
pub fn dequantize<E: Dense>(ty: GgmlType, bytes: &[u8], out: &mut [E]) {
    let (block_values, block_bytes) = ty
        .block()
        .filter(|_| ty.is_readable())
        .unwrap_or_else(|| panic!("{ty} is not dequantized here"));
    let blocks = bytes.len() / block_bytes;
    assert!(
        bytes.len() == blocks * block_bytes && out.len() == blocks * block_values,
        "{} bytes of {ty} are not {} values",
        bytes.len(),
        out.len()
    );
    // A block of one value is a scalar type: count its values in blocks' worth.
    let threads = threads_for(blocks.div_ceil(QK_K / block_values));
    let per_thread = blocks.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (from, to) in bytes
            .chunks(per_thread * block_bytes)
            .zip(out.chunks_mut(per_thread * block_values))
        {
            scope.spawn(move || dequantize_blocks(ty, from, to));
        }
    });
}

fn dequantize_blocks<E: Dense>(ty: GgmlType, bytes: &[u8], out: &mut [E]) {
    match ty {
        GgmlType::F32 => {
            for (from, to) in bytes.as_chunks::<4>().0.iter().zip(out) {
                *to = E::from_f32(f32::from_le_bytes(*from));
            }
        }
        GgmlType::F16 => {
            for (from, to) in bytes.as_chunks::<2>().0.iter().zip(out) {
                *to = E::from_f32(f16::from_le_bytes(*from).to_f32());
            }
        }
        GgmlType::BF16 => {
            for (from, to) in bytes.as_chunks::<2>().0.iter().zip(out) {
                *to = E::from_f32(bf16::from_le_bytes(*from).to_f32());
            }
        }
        GgmlType::Q5_0 => blockwise::<22, 32, E>(bytes, out, q5_0_block),
        GgmlType::Q8_0 => blockwise::<34, 32, E>(bytes, out, q8_0_block),
        GgmlType::Q4K => blockwise::<144, QK_K, E>(bytes, out, crate::q4k_block),
        GgmlType::Q6K => blockwise::<210, QK_K, E>(bytes, out, crate::q6k_block),
        GgmlType::Other(_) => unreachable!("checked by dequantize"),
    }
}

/// Dequantizes `bytes`, blocks of `N` bytes and `V` values, with `block` into `out`, through f32.
fn blockwise<const N: usize, const V: usize, E: Dense>(
    bytes: &[u8],
    out: &mut [E],
    block: fn(&[u8; N], &mut [f32; V]),
) {
    let mut values = [0f32; V];
    for (from, to) in bytes
        .as_chunks::<N>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<V>().0)
    {
        block(from, &mut values);
        for (value, to) in values.iter().zip(to) {
            *to = E::from_f32(*value);
        }
    }
}

fn half_at(bytes: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32()
}

/// One Q8_0 block: an f16 scale, then 32 signed bytes.
fn q8_0_block(block: &[u8; 34], out: &mut [f32; 32]) {
    let d = half_at(block, 0);
    for (q, out) in block[2..].iter().zip(out) {
        *out = d * f32::from(q.cast_signed());
    }
}

/// One Q5_0 block: an f16 scale, 32 fifth bits in a little-endian u32, then 16 bytes whose low
/// nibbles are values 0–15 and high nibbles values 16–31; each value less 16.
fn q5_0_block(block: &[u8; 22], out: &mut [f32; 32]) {
    let d = half_at(block, 0);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let qs = &block[6..];
    for j in 0..16 {
        let high0 = u8::try_from(((qh >> j) << 4) & 0x10).unwrap_or(0);
        let high1 = u8::try_from((qh >> (j + 12)) & 0x10).unwrap_or(0);
        let x0 = i16::from((qs[j] & 0xF) | high0) - 16;
        let x1 = i16::from((qs[j] >> 4) | high1) - 16;
        out[j] = d * f32::from(x0);
        out[j + 16] = d * f32::from(x1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A seeded xorshift, for bytes that are the same every run.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn byte(&mut self) -> u8 {
            self.next().to_le_bytes()[3]
        }

        fn value(&mut self) -> f32 {
            f32::from(self.byte()) / 64.0 - 2.0
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "burn-kquant-gguf-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The metadata values [`write_gguf`] writes.
    enum Meta {
        Str(&'static str),
        U32(u32),
        Strings(Vec<String>),
        F32s(Vec<f32>),
    }

    /// A GGUF file with `tensors`, each `(name, ggml type, dims innermost first, bytes)`, and
    /// `metadata` written before them.
    fn write_gguf(
        path: &Path,
        metadata: &[(&str, Meta)],
        tensors: &[(&str, u32, Vec<u64>, Vec<u8>)],
    ) {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend((metadata.len() as u64).to_le_bytes());
        let string = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        for (key, value) in metadata {
            string(&mut out, key);
            match value {
                Meta::Str(s) => {
                    out.extend(STRING.to_le_bytes());
                    string(&mut out, s);
                }
                Meta::U32(v) => {
                    out.extend(UINT32.to_le_bytes());
                    out.extend(v.to_le_bytes());
                }
                Meta::Strings(items) => {
                    out.extend(ARRAY.to_le_bytes());
                    out.extend(STRING.to_le_bytes());
                    out.extend((items.len() as u64).to_le_bytes());
                    for item in items {
                        string(&mut out, item);
                    }
                }
                Meta::F32s(items) => {
                    out.extend(ARRAY.to_le_bytes());
                    out.extend(FLOAT32.to_le_bytes());
                    out.extend((items.len() as u64).to_le_bytes());
                    for item in items {
                        out.extend(item.to_le_bytes());
                    }
                }
            }
        }
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for (name, kind, dims, bytes) in tensors {
            string(&mut out, name);
            out.extend(u32::try_from(dims.len()).unwrap().to_le_bytes());
            for dim in dims {
                out.extend(dim.to_le_bytes());
            }
            out.extend(kind.to_le_bytes());
            out.extend(offset.to_le_bytes());
            offsets.push(offset);
            offset = (offset + bytes.len() as u64).next_multiple_of(DEFAULT_ALIGNMENT);
        }
        let alignment = usize::try_from(DEFAULT_ALIGNMENT).unwrap();
        out.resize(out.len().next_multiple_of(alignment), 0);
        let data = out.len();
        for ((_, _, _, bytes), offset) in tensors.iter().zip(offsets) {
            out.resize(data + usize::try_from(offset).unwrap(), 0);
            out.extend(bytes);
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn q8_0_is_scale_times_signed_byte() {
        let mut block = [0u8; 34];
        block[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for (k, q) in block[2..].iter_mut().enumerate() {
            *q = (i8::try_from(k).unwrap() - 16).cast_unsigned();
        }
        let mut out = [0f32; 32];
        dequantize(GgmlType::Q8_0, &block, &mut out);
        for (k, v) in out.iter().enumerate() {
            assert_eq!(*v, 0.5 * (k as f32 - 16.0), "{k}");
        }
    }

    #[test]
    fn q5_0_puts_the_fifth_bit_back() {
        // Values 0..32 written as ggml's quantize_row_q5_0_ref packs them, plus 16.
        let values: Vec<u8> = (0..32u8).map(|k| (k * 7) % 32).collect();
        let mut block = [0u8; 22];
        block[..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        let mut qh = 0u32;
        for j in 0..16 {
            let (x0, x1) = (values[j], values[j + 16]);
            block[6 + j] = (x0 & 0xF) | ((x1 & 0xF) << 4);
            qh |= u32::from((x0 & 0x10) >> 4) << j;
            qh |= u32::from((x1 & 0x10) >> 4) << (j + 16);
        }
        block[2..6].copy_from_slice(&qh.to_le_bytes());
        let mut out = [0f32; 32];
        dequantize(GgmlType::Q5_0, &block, &mut out);
        for (k, v) in out.iter().enumerate() {
            assert_eq!(*v, 0.25 * (f32::from(values[k]) - 16.0), "{k}");
        }
    }

    #[test]
    fn bf16_and_f16_widen_exactly() {
        let values = [1.5f32, -0.25, 3.0e-3, 65504.0, -7.0e20];
        let as_bf16: Vec<u8> = values
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();
        let mut out = [0f32; 5];
        dequantize(GgmlType::BF16, &as_bf16, &mut out);
        assert_eq!(
            out.map(f32::to_bits),
            values.map(|v| bf16::from_f32(v).to_f32().to_bits())
        );
        let mut halves = [f16::ZERO; 5];
        dequantize(GgmlType::BF16, &as_bf16, &mut halves);
        assert_eq!(halves[0], f16::from_f32(1.5));
    }

    #[test]
    fn k_quants_dequantize_as_the_crate_does_across_threads() {
        let mut rng = Rng(7);
        let values: Vec<f32> = (0..QK_K * (3 * PARALLEL_MIN_BLOCKS + 5))
            .map(|_| rng.value())
            .collect();
        for kind in [BlockKind::Q4K, BlockKind::Q6K] {
            let bytes = crate::quantize(kind, &values);
            let expected = crate::dequantize(kind, &bytes);
            let ty = if kind == BlockKind::Q4K {
                GgmlType::Q4K
            } else {
                GgmlType::Q6K
            };
            let mut out = vec![0f32; values.len()];
            dequantize(ty, &bytes, &mut out);
            assert!(
                out.iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{kind:?}"
            );
            assert_eq!(
                repack_parallel(kind, &bytes),
                repack(kind, &bytes),
                "{kind:?}"
            );
        }
    }

    #[test]
    fn undoing_the_rope_permute_restores_rotate_half_rows() {
        // llama.cpp's permute: reshape(heads, 2, d/2, cols).swapaxes(1, 2).
        let (heads, per_head, row_bytes) = (3, 8, 5);
        let rows = heads * per_head;
        let original: Vec<u8> = (0..rows * row_bytes)
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        let mut stored = vec![0u8; original.len()];
        for h in 0..heads {
            for s in 0..2 {
                for j in 0..per_head / 2 {
                    let from = h * per_head + s * per_head / 2 + j;
                    let to = h * per_head + 2 * j + s;
                    stored[to * row_bytes..(to + 1) * row_bytes]
                        .copy_from_slice(&original[from * row_bytes..(from + 1) * row_bytes]);
                }
            }
        }
        assert_ne!(stored, original);
        assert_eq!(undo_rope_permute(&stored, rows, heads), original);
    }

    #[test]
    fn a_text_model_and_its_mmproj_read_as_one() {
        let dir = temp_dir("pair");
        let (text, mmproj) = (dir.join("text.gguf"), dir.join("mmproj.gguf"));
        let mut rng = Rng(11);
        let (rows, cols, heads) = (8, 2 * QK_K, 2);
        let values: Vec<f32> = (0..rows * cols).map(|_| rng.value()).collect();
        let q4k = crate::quantize(BlockKind::Q4K, &values);
        let norm: Vec<u8> = (0..4u8).flat_map(|v| f32::from(v).to_le_bytes()).collect();
        let tokens: Vec<String> = (0..2000).map(|i| format!("t{i}")).collect();
        write_gguf(
            &text,
            &[
                ("general.architecture", Meta::Str("qwen3vl")),
                ("tokenizer.ggml.tokens", Meta::Strings(tokens)),
                (
                    "qwen3vl.rope.dimension_sections",
                    Meta::F32s(vec![24.0, 20.0]),
                ),
                ("qwen3vl.block_count", Meta::U32(28)),
            ],
            &[
                (
                    "blk.0.attn_q.weight",
                    12,
                    vec![cols as u64, rows as u64],
                    q4k.clone(),
                ),
                ("output_norm.weight", 0, vec![4], norm),
            ],
        );
        let enc: Vec<f32> = (0..3 * 2 * 4).map(|i| i as f32 / 8.0).collect();
        let enc_bf16: Vec<u8> = enc
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();
        write_gguf(
            &mmproj,
            &[("general.architecture", Meta::Str("clip"))],
            &[("a.conv.weight", 30, vec![4, 2, 3], enc_bf16)],
        );

        let gguf = Gguf::open(&[&text, &mmproj]).unwrap();
        assert_eq!(
            gguf.text().and_then(GgufFile::architecture),
            Some("qwen3vl")
        );
        assert_eq!(gguf.mmproj().map(GgufFile::path), Some(mmproj.as_path()));
        assert_eq!(
            gguf.get("qwen3vl.block_count").and_then(Value::as_u64),
            Some(28)
        );
        assert_eq!(
            gguf.get("tokenizer.ggml.tokens"),
            Some(&Value::Skipped(2000))
        );

        // A 3-D tensor, outermost first, from the mmproj.
        let (shape, conv) = gguf
            .dense::<f32>("a.conv.weight", RowOrder::AsStored)
            .unwrap();
        assert_eq!(shape, [3, 2, 4]);
        assert_eq!(conv, enc);

        // The matrix as blocks, and dense, in both row orders.
        let (kind, words) = gguf
            .blocks("blk.0.attn_q.weight", RowOrder::AsStored)
            .unwrap()
            .unwrap();
        assert_eq!(
            (kind, words),
            (BlockKind::Q4K, repack(BlockKind::Q4K, &q4k))
        );
        let order = RowOrder::UndoRopePermute { heads };
        let (_, permuted) = gguf.bytes("blk.0.attn_q.weight", order).unwrap();
        assert_eq!(permuted, undo_rope_permute(&q4k, rows, heads));
        let (_, dense) = gguf.dense::<f32>("blk.0.attn_q.weight", order).unwrap();
        assert_eq!(dense, crate::dequantize(BlockKind::Q4K, &permuted));
        assert!(
            gguf.blocks("output_norm.weight", RowOrder::AsStored)
                .unwrap()
                .is_none()
        );

        // By the model's names, with the file's placement.
        let names: NameMap = Box::new(|name| match name {
            "model.layers.0.self_attn.q_proj.weight" => {
                Some(("blk.0.attn_q.weight".into(), RowOrder::AsStored))
            }
            "model.norm.weight" => Some(("output_norm.weight".into(), RowOrder::AsStored)),
            _ => None,
        });
        let read = std::sync::Arc::new(AtomicU64::new(0));
        let source = GgufBlocks::new(gguf, names).with_read_counter(read.clone());
        assert_eq!(
            source.kind("model.layers.0.self_attn.q_proj.weight"),
            Some(BlockKind::Q4K)
        );
        assert_eq!(source.kind("model.norm.weight"), None);
        assert!(
            source
                .blocks("model.layers.0.self_attn.q_proj.weight", rows, cols)
                .is_some()
        );
        assert_eq!(read.load(Ordering::Relaxed), q4k.len() as u64);
        assert!(
            source
                .blocks("model.layers.0.self_attn.q_proj.weight", cols, rows)
                .is_none()
        );
        assert!(
            source.error().unwrap().contains("[8, 512]"),
            "{:?}",
            source.error()
        );
        assert_eq!(source.taken(), ["model.layers.0.self_attn.q_proj.weight"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_padding_of_four_dimensional_entries_is_dropped() {
        let dir = temp_dir("padded");
        let path = dir.join("t.gguf");
        let mut rng = Rng(3);
        let (rows, cols) = (4, QK_K);
        let values: Vec<f32> = (0..rows * cols).map(|_| rng.value()).collect();
        let q6k = crate::quantize(BlockKind::Q6K, &values);
        let floats = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1f32.to_le_bytes()).collect() };
        write_gguf(
            &path,
            &[("general.architecture", Meta::Str("qwen3tts"))],
            &[
                // As llama-quantize writes them: innermost first, padded with 1s to four.
                (
                    "output.weight",
                    14,
                    vec![cols as u64, rows as u64, 1, 1],
                    q6k.clone(),
                ),
                ("output_norm.weight", 0, vec![8, 1, 1, 1], floats(8)),
                // A real three-dimensional one, as Python's writer gives it, keeps its 1.
                ("a.post_conv.weight", 0, vec![7, 6, 1], floats(42)),
                // A real four-dimensional one with no padding.
                ("a.four.weight", 0, vec![2, 3, 1, 2], floats(12)),
            ],
        );
        let file = GgufFile::open(&path).unwrap();
        let shape = |name: &str| file.tensor(name).unwrap().shape.clone();
        assert_eq!(shape("output.weight"), [rows, cols]);
        assert_eq!(file.tensor("output.weight").unwrap().rows(), rows);
        assert_eq!(shape("output_norm.weight"), [8]);
        assert_eq!(shape("a.post_conv.weight"), [1, 6, 7]);
        assert_eq!(shape("a.four.weight"), [2, 1, 3, 2]);

        // Rows read on their own are the whole tensor's.
        let gguf = Gguf::from_files(vec![file]).unwrap();
        let row = q6k.len() / rows;
        let (_, two) = gguf.row_bytes("output.weight", 1..3).unwrap();
        assert_eq!(two, q6k[row..3 * row]);
        assert!(gguf.row_bytes("output.weight", 3..5).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn files_it_cannot_read_are_refused_by_what_is_wrong() {
        let dir = temp_dir("refused");
        let path = dir.join("t.gguf");
        let err = |path: &Path| GgufFile::open(path).unwrap_err().to_string();

        std::fs::write(&path, b"GGML\x03\0\0\0").unwrap();
        assert!(err(&path).contains("not a GGUF"), "{}", err(&path));

        write_gguf(&path, &[], &[("w", 12, vec![100], vec![0; 144])]);
        assert!(err(&path).contains("blocks of 256"), "{}", err(&path));

        write_gguf(&path, &[], &[("w", 12, vec![256], vec![0; 144])]);
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(err(&path).contains("past the end"), "{}", err(&path));

        // A type it does not dequantize is listed, and refused when read.
        write_gguf(&path, &[], &[("w", 13, vec![256], vec![0; 176])]);
        let gguf = Gguf::open(&[&path]).unwrap();
        assert_eq!(gguf.tensor("w").unwrap().ggml_type, GgmlType::Other(13));
        let e = gguf
            .dense::<f32>("w", RowOrder::AsStored)
            .unwrap_err()
            .to_string();
        assert!(e.contains("ggml type 13"), "{e}");

        // The same name in two files.
        let twice = dir.join("u.gguf");
        std::fs::copy(&path, &twice).unwrap();
        let e = Gguf::open(&[&path, &twice]).unwrap_err().to_string();
        assert!(e.contains("in both"), "{e}");

        let missing = dir.join("missing.gguf");
        assert!(err(&missing).contains("missing.gguf"), "{}", err(&missing));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn reads_at_an_offset_and_refuses_to_read_past_the_end() {
        let dir = temp_dir("read-at");
        let path = dir.join("bytes");
        let data: Vec<u8> = (0..=255).collect();
        std::fs::write(&path, &data).unwrap();
        let file = File::open(&path).unwrap();
        let mut buf = [0; 16];
        read_exact_at(&file, &mut buf, 100).unwrap();
        assert_eq!(buf[..], data[100..116]);
        // Out of order: no cursor is involved.
        read_exact_at(&file, &mut buf, 3).unwrap();
        assert_eq!(buf[..], data[3..19]);
        let past = read_exact_at(&file, &mut buf, 250).unwrap_err();
        assert_eq!(past.kind(), io::ErrorKind::UnexpectedEof);
        drop(file);
        let _ = std::fs::remove_dir_all(dir);
    }
}
