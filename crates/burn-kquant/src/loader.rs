//! Blocks made at load from a checkpoint's f16, bf16 or f32 safetensors, and kept for the next
//! load.
//!
//! A model shipped in safetensors has no blocks to keep until they are made. This module makes
//! them as the model is built, a matrix at a time:
//!
//! - [`Mix`] says which matrices become blocks and of which kind. Its default, [`Mix::Q4KM`], is
//!   llama.cpp's Q4_K_M: Q4_K for most matrices, Q6_K for the value and down projections of the
//!   first and last eighth of a stack's layers and of every third layer between. A model's output
//!   head is usually kept as Q6_K, which [`Role::Head`] gives under every mix but
//!   [`Mix::Q4K`].
//! - [`Checkpoint`] reads a tensor from one or more safetensors files by name, as f32 values,
//!   without reading the rest of the file.
//! - [`quantize_parallel`] quantizes a matrix on every core and repacks it, into the words the
//!   kernels read.
//! - [`BlockCache`] keeps a load's blocks in one file, so that only the first load of a
//!   checkpoint quantizes. Quantizing is about 60 ns a value on one core: tens of seconds for a
//!   model of a few billion weights, even on every core.
//! - [`Quantizer`] puts them together: it answers a model's request for the blocks of a tensor,
//!   from the cache where it has them, and otherwise from the checkpoint, filling the cache.
//!
//! Which tensors a model asks for, and what it does with the words, is the model's: the
//! placement is a function of the tensor's name, and [`layer_role`] reads the role and layer of
//! the usual Hugging Face names (`….layers.3.self_attn.v_proj.weight`).

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use half::{bf16, f16};

use crate::{BlockKind, QK_K, quantize, repack};

/// llama.cpp's `use_more_bits`: whether layer `layer` of a stack of `layers` is one Q4_K_M
/// gives more bits, the first and last eighth of the layers and every third one between.
pub fn use_more_bits(layer: usize, layers: usize) -> bool {
    layer < layers / 8 || layer >= 7 * layers / 8 || (layer - layers / 8) % 3 == 2
}

/// What a matrix does in a transformer, which is what a [`Mix`] places by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    /// An attention layer's query projection.
    Query,
    /// An attention layer's key projection.
    Key,
    /// An attention layer's value projection.
    Value,
    /// An attention layer's output projection.
    AttentionOutput,
    /// A feed-forward layer's gate projection.
    Gate,
    /// A feed-forward layer's up projection.
    Up,
    /// A feed-forward layer's down projection.
    Down,
    /// The output head, the matrix from the last hidden state to the logits.
    Head,
}

impl Role {
    /// The role of a layer's tensor named as Hugging Face's Llama-family models name them,
    /// `self_attn.q_proj` to `mlp.down_proj`, with or without its `.weight`: `None` for any
    /// other.
    pub fn from_hf(tensor: &str) -> Option<Self> {
        let tensor = tensor.strip_suffix(".weight").unwrap_or(tensor);
        Some(match tensor {
            "self_attn.q_proj" => Self::Query,
            "self_attn.k_proj" => Self::Key,
            "self_attn.v_proj" => Self::Value,
            "self_attn.o_proj" => Self::AttentionOutput,
            "mlp.gate_proj" => Self::Gate,
            "mlp.up_proj" => Self::Up,
            "mlp.down_proj" => Self::Down,
            _ => return None,
        })
    }
}

/// The layer and role of the checkpoint tensor `name` in the stack whose layers are named
/// `{prefix}{layer}.{tensor}`, Hugging Face's names: for example `prefix`
/// `model.layers.` and `name` `model.layers.3.mlp.down_proj.weight` give `(3, Role::Down)`.
/// `None` for a tensor of another stack, or no projection.
pub fn layer_role(name: &str, prefix: &str) -> Option<(usize, Role)> {
    let rest = name.strip_prefix(prefix)?;
    let (layer, tensor) = rest.split_once('.')?;
    Some((layer.parse().ok()?, Role::from_hf(tensor)?))
}

/// How a stack keeps its matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mix {
    /// Dense, in the model's own type.
    Dense,
    /// llama.cpp's Q4_K_M: Q4_K, with Q6_K for the value and down projections of the layers
    /// [`use_more_bits`] picks, and for the head.
    Q4KM,
    /// Q4_K_M with more Q6_K, for a model Q4_K_M costs accuracy: Q6_K for every attention
    /// projection and every down projection, and for the head; Q4_K for the gate and up
    /// projections, which hold most of the weights.
    Q4KMPlus,
    /// Q4_K for every matrix, the head included.
    Q4K,
    /// Q6_K for every matrix.
    Q6K,
}

impl Mix {
    /// Every mix, in the order [`Mix::parse`] lists them.
    pub const ALL: [Self; 5] = [
        Self::Dense,
        Self::Q4KM,
        Self::Q4KMPlus,
        Self::Q4K,
        Self::Q6K,
    ];

    /// The mix named `name`: `dense`, `q4km`, `q4km+`, `q4k` or `q6k`.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mix| mix.name() == name.trim())
    }

    /// The mix's name, as [`Mix::parse`] reads it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Q4KM => "q4km",
            Self::Q4KMPlus => "q4km+",
            Self::Q4K => "q4k",
            Self::Q6K => "q6k",
        }
    }

    /// The kind a matrix of role `role` in layer `layer` of a stack of `layers` is kept as,
    /// `None` for dense. A head's `layer` and `layers` are not read.
    pub fn kind(self, role: Role, layer: usize, layers: usize) -> Option<BlockKind> {
        let more = match self {
            Self::Dense => return None,
            Self::Q4K => false,
            Self::Q6K => true,
            Self::Q4KM => match role {
                Role::Head => true,
                Role::Value | Role::Down => use_more_bits(layer, layers),
                _ => false,
            },
            Self::Q4KMPlus => !matches!(role, Role::Gate | Role::Up),
        };
        Some(if more { BlockKind::Q6K } else { BlockKind::Q4K })
    }
}

impl fmt::Display for Mix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The 32-bit words the repacked blocks of a `rows × cols` matrix of `kind` take.
pub const fn words(kind: BlockKind, rows: usize, cols: usize) -> usize {
    rows * (cols / QK_K) * kind.words()
}

/// The blocks of a `rows × cols` matrix of `kind` that are all zero, repacked: what a model
/// built only to compile its kernels holds.
pub fn zeros(kind: BlockKind, rows: usize, cols: usize) -> Vec<u32> {
    vec![0; words(kind, rows, cols)]
}

/// `values`, a whole number of [`QK_K`]-value blocks, quantized to `kind` and
/// [repacked](crate::repack), on every core: the words [`crate::quantize`] then
/// [`crate::repack`] give, in a fraction of the time.
///
/// # Panics
/// If `values` is no whole number of blocks.
pub fn quantize_parallel(kind: BlockKind, values: &[f32]) -> Vec<u32> {
    assert!(
        values.len().is_multiple_of(QK_K),
        "{} values are no whole number of {QK_K}-value blocks",
        values.len()
    );
    let blocks = values.len() / QK_K;
    // Below 64 blocks a thread costs more than it saves.
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(blocks.div_ceil(64))
        .max(1);
    let per_thread = blocks.div_ceil(threads).max(1) * QK_K;
    let parts: Vec<Vec<u32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = values
            .chunks(per_thread)
            .map(|chunk| scope.spawn(move || repack(kind, &quantize(kind, chunk))))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a quantizing thread panicked"))
            .collect()
    });
    parts.concat()
}

fn invalid(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.into())
}

/// One tensor's entry in a safetensors header.
#[derive(Debug, Clone)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    begin: u64,
    end: u64,
}

/// A safetensors file's tensors, read one at a time by name.
#[derive(Debug)]
pub struct Safetensors {
    path: PathBuf,
    file: File,
    /// Where the data starts: the header's length and the header.
    start: u64,
    entries: HashMap<String, Entry>,
}

impl Safetensors {
    /// The safetensors file at `path`, its header read.
    pub fn open(path: &Path) -> io::Result<Self> {
        let fail =
            |err: io::Error| io::Error::new(err.kind(), format!("{}: {err}", path.display()));
        let mut file = File::open(path).map_err(fail)?;
        let mut len = [0; 8];
        file.read_exact(&mut len).map_err(fail)?;
        let len = u64::from_le_bytes(len);
        // A header is tens of kilobytes; this bounds what a corrupt length would allocate.
        if len > 1 << 26 {
            return Err(fail(invalid(format!("its header claims {len} bytes"))));
        }
        let mut header = vec![0; len as usize];
        file.read_exact(&mut header).map_err(fail)?;
        let header: serde_json::Value =
            serde_json::from_slice(&header).map_err(|e| fail(invalid(e.to_string())))?;
        let header = header
            .as_object()
            .ok_or_else(|| fail(invalid("its header is no object")))?;
        let mut entries = HashMap::with_capacity(header.len());
        for (name, value) in header {
            if name == "__metadata__" {
                continue;
            }
            let entry = (|| {
                let dtype = value.get("dtype")?.as_str()?.to_string();
                let shape = value
                    .get("shape")?
                    .as_array()?
                    .iter()
                    .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
                    .collect::<Option<Vec<_>>>()?;
                let offsets = value.get("data_offsets")?.as_array()?;
                let (begin, end) = (offsets.first()?.as_u64()?, offsets.get(1)?.as_u64()?);
                (offsets.len() == 2 && begin <= end).then_some(Entry {
                    dtype,
                    shape,
                    begin,
                    end,
                })
            })()
            .ok_or_else(|| fail(invalid(format!("its entry for {name} is malformed"))))?;
            entries.insert(name.clone(), entry);
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            start: 8 + len,
            entries,
        })
    }

    /// The file's path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether the file holds the tensor `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// The names of the tensors the file holds.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// The bytes the tensor `name` takes in the file, 0 for one it does not hold.
    pub fn bytes(&self, name: &str) -> u64 {
        self.entries
            .get(name)
            .map_or(0, |entry| entry.end - entry.begin)
    }

    /// The tensor `name`, which must be a `rows × cols` matrix of f16, bf16 or f32, as f32
    /// values.
    pub fn matrix(&self, name: &str, rows: usize, cols: usize) -> io::Result<Vec<f32>> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| invalid(format!("{} has no {name}", self.path.display())))?;
        if entry.shape != [rows, cols] {
            return Err(invalid(format!(
                "{name} is {:?}, the model asks for [{rows}, {cols}]",
                entry.shape
            )));
        }
        let size = match entry.dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            other => return Err(invalid(format!("{name} is stored as {other}"))),
        };
        if entry.end - entry.begin != (rows * cols * size) as u64 {
            return Err(invalid(format!(
                "{name} takes bytes {}..{}",
                entry.begin, entry.end
            )));
        }
        let mut bytes = vec![0u8; rows * cols * size];
        let mut file = &self.file;
        file.seek(SeekFrom::Start(self.start + entry.begin))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| io::Error::new(e.kind(), format!("reading {name}: {e}")))?;
        Ok(match entry.dtype.as_str() {
            "BF16" => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b).to_f32())
                .collect(),
            "F16" => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_le_bytes(*b).to_f32())
                .collect(),
            _ => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        })
    }
}

/// A checkpoint of one or more safetensors files, each tensor read from the file that holds
/// it.
#[derive(Debug)]
pub struct Checkpoint {
    files: Vec<Safetensors>,
}

impl Checkpoint {
    /// The checkpoint whose files are `paths`, their headers read.
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> io::Result<Self> {
        let files = paths
            .iter()
            .map(|p| Safetensors::open(p.as_ref()))
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Self { files })
    }

    /// The checkpoint's files.
    pub fn files(&self) -> &[Safetensors] {
        &self.files
    }

    fn file(&self, name: &str) -> Option<&Safetensors> {
        self.files.iter().find(|file| file.contains(name))
    }

    /// Whether a file of the checkpoint holds the tensor `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.file(name).is_some()
    }

    /// The bytes the tensor `name` takes in its file, 0 for one the checkpoint does not hold.
    pub fn bytes(&self, name: &str) -> u64 {
        self.file(name).map_or(0, |file| file.bytes(name))
    }

    /// The tensor `name`, a `rows × cols` matrix, as f32 values; see [`Safetensors::matrix`].
    pub fn matrix(&self, name: &str, rows: usize, cols: usize) -> io::Result<Vec<f32>> {
        self.file(name)
            .ok_or_else(|| invalid(format!("the checkpoint has no {name}")))?
            .matrix(name, rows, cols)
    }
}

/// The blocks of one checkpoint at one placement, kept in a file so that only its first load
/// quantizes: the words of every matrix one after the other, then an index, its length and a
/// magic. A cache that is not whole, from a load that failed or was killed, is no cache: it is
/// written under another name and renamed once the load succeeds.
///
/// Its name covers what its blocks depend on: the checkpoint files' paths, sizes and
/// modification times, the caller's tag for the placement, and the format; see
/// [`BlockCache::path`]. Writing a new cache of a checkpoint removes its other ones, so a change
/// of placement does not leave the old blocks behind.
pub struct BlockCache {
    path: PathBuf,
    /// The words of the cached matrices, by name.
    index: Index,
    file: Option<File>,
    /// Where the matrices the cache did not have are written, when it is not whole.
    writer: Mutex<Option<CacheWriter>>,
}

struct CacheWriter {
    out: BufWriter<File>,
    at: u64,
    index: Index,
}

/// Where each matrix's words are in a cache, by name: their offset in bytes and their count.
type Index = HashMap<String, (u64, u64)>;

const CACHE_MAGIC: &[u8; 8] = b"KQBLOCK1";

impl BlockCache {
    /// Where the cache of the checkpoint `files` at the placement `tag` names goes, in `dir`:
    /// `None` if a file cannot be read. The name is `{stem}-{hash}.blocks`, `stem` the name of
    /// the directory the first file is in.
    pub fn path<P: AsRef<Path>>(dir: &Path, files: &[P], tag: &str) -> Option<PathBuf> {
        let mut key = String::new();
        for file in files {
            let file = file.as_ref();
            let meta = std::fs::metadata(file).ok()?;
            let modified = meta
                .modified()
                .ok()?
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?
                .as_nanos();
            key.push_str(&format!("{}|{}|{modified}|", file.display(), meta.len()));
        }
        key.push_str(tag);
        key.push('|');
        key.push_str(&String::from_utf8_lossy(CACHE_MAGIC));
        let hash = key.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        let stem = files
            .first()?
            .as_ref()
            .parent()
            .and_then(Path::file_name)
            .map_or_else(
                || "model".into(),
                |name| name.to_string_lossy().into_owned(),
            );
        Some(dir.join(format!("{stem}-{hash:016x}.blocks")))
    }

    /// The cache at `path`: what it holds if it is whole, and otherwise an empty one that writes
    /// what the load gives it.
    pub fn open(path: PathBuf) -> Self {
        let mut cache = Self {
            path,
            index: HashMap::new(),
            file: None,
            writer: Mutex::new(None),
        };
        match Self::read_index(&cache.path) {
            Ok((file, index)) => {
                cache.file = Some(file);
                cache.index = index;
            }
            Err(err) => {
                if cache.path.exists() {
                    log::warn!("ignoring the block cache {}: {err}", cache.path.display());
                }
                cache.writer = Mutex::new(cache.start_writing());
            }
        }
        cache
    }

    /// The cache's path.
    pub fn file_path(&self) -> &Path {
        &self.path
    }

    /// Whether the cache was whole when opened, so a load reads its blocks rather than makes
    /// them.
    pub fn is_whole(&self) -> bool {
        self.file.is_some()
    }

    fn read_index(path: &Path) -> io::Result<(File, Index)> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        if len < 16 {
            return Err(invalid("too short"));
        }
        let mut trailer = [0u8; 16];
        file.seek(SeekFrom::Start(len - 16))?;
        file.read_exact(&mut trailer)?;
        if &trailer[8..] != CACHE_MAGIC {
            return Err(invalid("not a whole cache"));
        }
        let index_len = u64::from_le_bytes(trailer[..8].try_into().expect("eight bytes"));
        let start = (len - 16)
            .checked_sub(index_len)
            .ok_or_else(|| invalid("an index longer than the file"))?;
        let mut bytes = vec![0u8; usize::try_from(index_len).map_err(|_| invalid("index"))?];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut bytes)?;
        let index = decode_index(&bytes).ok_or_else(|| invalid("an unreadable index"))?;
        if index
            .values()
            .any(|&(offset, words)| offset + 4 * words > start)
        {
            return Err(invalid("an index past the blocks"));
        }
        Ok((file, index))
    }

    fn start_writing(&self) -> Option<CacheWriter> {
        let dir = self.path.parent()?;
        let created = std::fs::create_dir_all(dir)
            .and_then(|()| File::create(self.path.with_extension("partial")));
        match created {
            Ok(file) => Some(CacheWriter {
                out: BufWriter::with_capacity(1 << 20, file),
                at: 0,
                index: HashMap::new(),
            }),
            Err(err) => {
                log::warn!("not caching the blocks in {}: {err}", dir.display());
                None
            }
        }
    }

    /// The `len` words of `name`, if the cache holds them.
    pub fn get(&self, name: &str, len: usize) -> Option<Vec<u32>> {
        let &(offset, words) = self.index.get(name)?;
        if words != len as u64 {
            return None;
        }
        let mut bytes = vec![0u8; 4 * len];
        let mut file = self.file.as_ref()?;
        file.seek(SeekFrom::Start(offset))
            .and_then(|_| file.read_exact(&mut bytes))
            .ok()?;
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect(),
        )
    }

    /// Writes the words of `name`, when the cache is being written.
    pub fn put(&self, name: &str, words: &[u32]) {
        let Ok(mut writer) = self.writer.lock() else {
            return;
        };
        let Some(w) = writer.as_mut() else {
            return;
        };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        if let Err(err) = w.out.write_all(&bytes) {
            log::warn!("not caching the blocks: {err}");
            *writer = None;
            return;
        }
        w.index.insert(name.to_string(), (w.at, words.len() as u64));
        w.at += bytes.len() as u64;
    }

    /// Completes a cache being written: its index, then its name. Removes the other caches of
    /// the same checkpoint, those of the same stem in the same directory.
    pub fn finish(self) {
        let Some(mut w) = self.writer.into_inner().ok().flatten() else {
            return;
        };
        let partial = self.path.with_extension("partial");
        let done = (|| {
            let index = encode_index(&w.index);
            w.out.write_all(&index)?;
            w.out.write_all(&(index.len() as u64).to_le_bytes())?;
            w.out.write_all(CACHE_MAGIC)?;
            w.out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
            std::fs::rename(&partial, &self.path)
        })();
        if let Err(err) = done {
            log::warn!("not caching the blocks in {}: {err}", self.path.display());
            let _ = std::fs::remove_file(&partial);
            return;
        }
        let (Some(dir), Some(name)) = (self.path.parent(), self.path.file_name()) else {
            return;
        };
        let name = name.to_string_lossy();
        let Some((stem, _)) = name.rsplit_once('-') else {
            return;
        };
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let other = entry.file_name().to_string_lossy().into_owned();
                if other != name
                    && other.rsplit_once('-').is_some_and(|(s, _)| s == stem)
                    && other.ends_with(".blocks")
                {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        log::info!("cached the blocks in {}", self.path.display());
    }
}

/// The index as bytes: per matrix, its name's length (u32), the name, its offset and its word
/// count (u64 each), little-endian.
fn encode_index(index: &Index) -> Vec<u8> {
    let mut names: Vec<&String> = index.keys().collect();
    names.sort();
    let mut out = Vec::new();
    for name in names {
        let (offset, words) = index[name];
        out.extend((name.len() as u32).to_le_bytes());
        out.extend(name.as_bytes());
        out.extend(offset.to_le_bytes());
        out.extend(words.to_le_bytes());
    }
    out
}

fn decode_index(mut bytes: &[u8]) -> Option<Index> {
    let mut index = HashMap::new();
    let mut take = |n: usize| -> Option<&[u8]> {
        let (head, rest) = bytes.split_at_checked(n)?;
        bytes = rest;
        Some(head)
    };
    while let Some(len) = take(4) {
        let len = u32::from_le_bytes(len.try_into().ok()?) as usize;
        let name = String::from_utf8(take(len)?.to_vec()).ok()?;
        let offset = u64::from_le_bytes(take(8)?.try_into().ok()?);
        let words = u64::from_le_bytes(take(8)?.try_into().ok()?);
        index.insert(name, (offset, words));
    }
    Some(index)
}

/// Which kind a checkpoint's tensor is kept as, by name, `None` for dense.
pub type Placement = Box<dyn Fn(&str) -> Option<BlockKind> + Send + Sync>;

/// Blocks made from a checkpoint's weights as a model asks for them.
///
/// A model built from it asks for each matrix it would keep as blocks, by the checkpoint's
/// name and shape ([`Quantizer::blocks`]); the placement answers whether it is, and the
/// quantizer gives the words, from the cache where it has them. The bytes it reads, or would
/// have read for what the cache had, go into a counter, for a load's progress. A failure to
/// read is kept and reported by [`Quantizer::error`], so that a model's constructor need not
/// return one: the matrix stays dense, and the load fails once the model is built.
pub struct Quantizer {
    checkpoint: Checkpoint,
    placement: Placement,
    read: Option<std::sync::Arc<AtomicU64>>,
    cache: Option<BlockCache>,
    taken: Mutex<Vec<String>>,
    error: Mutex<Option<String>>,
}

impl Quantizer {
    /// Blocks of `checkpoint`'s tensors where `placement` names a kind.
    pub fn new(checkpoint: Checkpoint, placement: Placement) -> Self {
        Self {
            checkpoint,
            placement,
            read: None,
            cache: None,
            taken: Mutex::new(Vec::new()),
            error: Mutex::new(None),
        }
    }

    /// Counts the checkpoint's bytes into `read` as they are read, or found in the cache.
    #[must_use]
    pub fn with_read_counter(mut self, read: std::sync::Arc<AtomicU64>) -> Self {
        self.read = Some(read);
        self
    }

    /// Takes the blocks from `cache` where it has them, and gives it the ones it has not.
    #[must_use]
    pub fn with_cache(mut self, cache: BlockCache) -> Self {
        self.cache = Some(cache);
        self
    }

    /// The checkpoint the blocks are made from.
    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }

    /// The kind the tensor `name`, `rows × cols`, is kept as: `None` where it stays dense,
    /// because the placement says so or because its rows are no whole number of blocks.
    pub fn kind(&self, name: &str, cols: usize) -> Option<BlockKind> {
        if cols == 0 || !cols.is_multiple_of(QK_K) {
            return None;
        }
        (self.placement)(name)
    }

    /// The repacked blocks of the checkpoint's tensor `name`, a `rows × cols` matrix: `None`
    /// where it stays dense (see [`Quantizer::kind`]) or failed to read (see
    /// [`Quantizer::error`]).
    pub fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<(BlockKind, Vec<u32>)> {
        let kind = self.kind(name, cols)?;
        let len = words(kind, rows, cols);
        let count = |bytes: u64| {
            if let Some(read) = &self.read {
                read.fetch_add(bytes, Ordering::Relaxed);
            }
        };
        let words = if let Some(words) = self.cache.as_ref().and_then(|cache| cache.get(name, len))
        {
            count(self.checkpoint.bytes(name));
            words
        } else {
            match self.checkpoint.matrix(name, rows, cols) {
                Ok(values) => {
                    count(self.checkpoint.bytes(name));
                    let words = quantize_parallel(kind, &values);
                    if let Some(cache) = &self.cache {
                        cache.put(name, &words);
                    }
                    words
                }
                Err(err) => {
                    if let Ok(mut first) = self.error.lock() {
                        first.get_or_insert(err.to_string());
                    }
                    return None;
                }
            }
        };
        if let Ok(mut taken) = self.taken.lock() {
            taken.push(name.to_string());
        }
        Some((kind, words))
    }

    /// The names of the tensors given as blocks so far: a load that also fills the model's
    /// dense parameters from the checkpoint finds these unclaimed.
    pub fn taken(&self) -> Vec<String> {
        self.taken.lock().map(|t| t.clone()).unwrap_or_default()
    }

    /// The first tensor that failed to read, if one did.
    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|e| e.clone())
    }

    /// Ends a load that succeeded: the cache keeps what it was given.
    pub fn finish(self) {
        if let Some(cache) = self.cache {
            cache.finish();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_k_m_gives_more_bits_where_llama_cpp_does() {
        // 28 layers: the first 3, the last 4, and every third from 3 + 2.
        let more: Vec<usize> = (0..28)
            .filter(|&l| Mix::Q4KM.kind(Role::Value, l, 28) == Some(BlockKind::Q6K))
            .collect();
        assert_eq!(more, [0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27]);
        // 30 layers, Voxtral Mini's decoder.
        let more: Vec<usize> = (0..30)
            .filter(|&l| Mix::Q4KM.kind(Role::Down, l, 30) == Some(BlockKind::Q6K))
            .collect();
        assert_eq!(more, [0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 26, 27, 28, 29]);
        for role in [
            Role::Query,
            Role::Key,
            Role::AttentionOutput,
            Role::Gate,
            Role::Up,
        ] {
            assert_eq!(Mix::Q4KM.kind(role, 0, 30), Some(BlockKind::Q4K));
        }
        assert_eq!(Mix::Q4KM.kind(Role::Head, 0, 1), Some(BlockKind::Q6K));
        assert_eq!(Mix::Q4K.kind(Role::Head, 0, 1), Some(BlockKind::Q4K));
        assert_eq!(Mix::Dense.kind(Role::Down, 0, 30), None);
        assert_eq!(Mix::Q4KMPlus.kind(Role::Key, 15, 30), Some(BlockKind::Q6K));
        assert_eq!(Mix::Q4KMPlus.kind(Role::Up, 0, 30), Some(BlockKind::Q4K));
    }

    #[test]
    fn mixes_parse_by_name() {
        for mix in Mix::ALL {
            assert_eq!(Mix::parse(mix.name()), Some(mix));
        }
        assert_eq!(Mix::parse(" q4km "), Some(Mix::Q4KM));
        assert_eq!(Mix::parse("q3k"), None);
    }

    #[test]
    fn layer_roles_are_read_from_hugging_face_names() {
        let prefix = "language_model.model.layers.";
        assert_eq!(
            layer_role(
                "language_model.model.layers.12.mlp.down_proj.weight",
                prefix
            ),
            Some((12, Role::Down))
        );
        assert_eq!(
            layer_role(
                "language_model.model.layers.0.self_attn.q_proj.weight",
                prefix
            ),
            Some((0, Role::Query))
        );
        assert_eq!(
            layer_role(
                "language_model.model.layers.0.input_layernorm.weight",
                prefix
            ),
            None
        );
        assert_eq!(
            layer_role("audio_tower.layers.0.self_attn.q_proj.weight", prefix),
            None
        );
    }

    #[test]
    fn the_parallel_quantizer_gives_the_serial_ones_words() {
        let values: Vec<f32> = (0..300 * QK_K)
            .map(|i| ((i as f32) * 0.37).sin() * (1.0 + (i % 7) as f32))
            .collect();
        for kind in [BlockKind::Q4K, BlockKind::Q6K] {
            assert_eq!(
                quantize_parallel(kind, &values),
                repack(kind, &quantize(kind, &values))
            );
        }
    }

    /// A safetensors file of the given tensors, each `(name, dtype, shape, bytes)`.
    fn safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let begin = data.len();
            data.extend(bytes);
            header.insert(
                (*name).to_string(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len()]}),
            );
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = Vec::new();
        file.extend((header.len() as u64).to_le_bytes());
        file.extend(header);
        file.extend(data);
        std::fs::write(path, file).unwrap();
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "burn-kquant-loader-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_quantizer_reads_quantizes_and_caches_a_checkpoints_matrices() {
        let dir = temp_dir("quantizer");
        let model = dir.join("model");
        std::fs::create_dir_all(&model).unwrap();
        let (rows, cols) = (4, 2 * QK_K);
        let values: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.01).cos()).collect();
        let as_bf16: Vec<u8> = values
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();
        let rounded: Vec<f32> = values.iter().map(|v| bf16::from_f32(*v).to_f32()).collect();
        let shards = [model.join("a.safetensors"), model.join("b.safetensors")];
        safetensors(
            &shards[0],
            &[(
                "layers.0.mlp.up_proj.weight",
                "BF16",
                vec![rows, cols],
                as_bf16.clone(),
            )],
        );
        safetensors(
            &shards[1],
            &[
                (
                    "layers.0.mlp.down_proj.weight",
                    "BF16",
                    vec![rows, cols],
                    as_bf16,
                ),
                ("norm.weight", "F32", vec![cols], vec![0; 4 * cols]),
            ],
        );
        let placement = || -> Placement {
            Box::new(|name| {
                let (layer, role) = layer_role(name, "layers.")?;
                Mix::Q4KM.kind(role, layer, 1)
            })
        };
        let cache_dir = dir.join("cache");
        let cache = BlockCache::path(&cache_dir, &shards, "q4km").unwrap();
        assert!(
            cache
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("model-")
        );

        let read = std::sync::Arc::new(AtomicU64::new(0));
        let quantizer = Quantizer::new(Checkpoint::open(&shards).unwrap(), placement())
            .with_read_counter(read.clone())
            .with_cache(BlockCache::open(cache.clone()));
        let (kind, up) = quantizer
            .blocks("layers.0.mlp.up_proj.weight", rows, cols)
            .unwrap();
        assert_eq!(kind, BlockKind::Q4K);
        assert_eq!(up, quantize_parallel(BlockKind::Q4K, &rounded));
        let (kind, down) = quantizer
            .blocks("layers.0.mlp.down_proj.weight", rows, cols)
            .unwrap();
        // Layer 0 of 1 is in the first eighth.
        assert_eq!(kind, BlockKind::Q6K);
        assert!(quantizer.blocks("norm.weight", 1, cols).is_none());
        assert!(
            quantizer
                .blocks("layers.0.mlp.gate_proj.weight", rows, cols)
                .is_none()
        );
        assert!(quantizer.error().is_some(), "a missing tensor is an error");
        assert_eq!(read.load(Ordering::Relaxed), 2 * (rows * cols * 2) as u64);
        let mut taken = quantizer.taken();
        taken.sort();
        assert_eq!(
            taken,
            [
                "layers.0.mlp.down_proj.weight",
                "layers.0.mlp.up_proj.weight"
            ]
        );
        quantizer.finish();

        // The next load reads them from the cache, whatever the checkpoint holds now.
        let cached = BlockCache::open(cache.clone());
        assert!(cached.is_whole());
        let quantizer =
            Quantizer::new(Checkpoint::open(&shards).unwrap(), placement()).with_cache(cached);
        assert_eq!(
            quantizer
                .blocks("layers.0.mlp.down_proj.weight", rows, cols)
                .unwrap()
                .1,
            down
        );
        assert!(quantizer.error().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A cache gives back what a load put into it once the load finished, and nothing before;
    /// a cache cut short is ignored and rewritten; a new cache of a checkpoint removes its
    /// other ones.
    #[test]
    fn a_block_cache_gives_back_what_a_finished_load_put() {
        let dir = temp_dir("cache");
        let path = dir.join("model-0000000000000001.blocks");
        let other = dir.join("model-0000000000000002.blocks");
        std::fs::write(&other, b"an old cache").unwrap();

        let cache = BlockCache::open(path.clone());
        assert_eq!(cache.get("a", 3), None);
        cache.put("a", &[1, 2, 3]);
        cache.put("b", &[u32::MAX]);
        drop(cache);
        // Not finished: no cache.
        assert!(!path.exists());

        let cache = BlockCache::open(path.clone());
        assert!(!cache.is_whole());
        cache.put("a", &[1, 2, 3]);
        cache.put("b", &[u32::MAX]);
        cache.finish();
        assert!(path.exists());
        assert!(!other.exists());

        let cache = BlockCache::open(path.clone());
        assert!(cache.is_whole());
        assert_eq!(cache.get("a", 3), Some(vec![1, 2, 3]));
        assert_eq!(cache.get("b", 1), Some(vec![u32::MAX]));
        assert_eq!(cache.get("a", 4), None);
        assert_eq!(cache.get("c", 1), None);
        drop(cache);

        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        let cache = BlockCache::open(path.clone());
        assert_eq!(cache.get("a", 3), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
