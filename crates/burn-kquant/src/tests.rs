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
}

fn half_bytes(value: f32) -> [u8; 2] {
    f16::from_f32(value).to_le_bytes()
}

/// A Q4_K block written field by field: `scales[i]` and `mins[i]` are the six-bit scale and
/// minimum of sub-block `i`, `quants[k]` the four-bit value of element `k`.
fn q4k_bytes(d: f32, dmin: f32, scales: [u8; 8], mins: [u8; 8], quants: &[u8]) -> Vec<u8> {
    let mut packed = [0u8; 12];
    for j in 0..8 {
        let (sc, m) = (scales[j], mins[j]);
        if j < 4 {
            packed[j] |= sc & 63;
            packed[j + 4] |= m & 63;
        } else {
            packed[j + 4] |= (sc & 0xF) | ((m & 0xF) << 4);
            packed[j - 4] |= (sc >> 4) << 6;
            packed[j] |= (m >> 4) << 6;
        }
    }
    let mut qs = [0u8; 128];
    for (k, &q) in quants.iter().enumerate() {
        let (run, within) = (k / 64, k % 64);
        let byte = &mut qs[32 * run + within % 32];
        *byte |= if within < 32 { q & 0xF } else { (q & 0xF) << 4 };
    }
    let mut block = Vec::with_capacity(144);
    block.extend(half_bytes(d));
    block.extend(half_bytes(dmin));
    block.extend(packed);
    block.extend(qs);
    block
}

/// A Q6_K block written field by field: `scales[i]` is the signed scale of sub-block `i`,
/// `quants[k]` the six-bit value of element `k`.
fn q6k_bytes(d: f32, scales: [i8; 16], quants: &[u8]) -> Vec<u8> {
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    for (k, &q) in quants.iter().enumerate() {
        let (half, within) = (k / 128, k % 128);
        let (quarter, l) = (within / 32, within % 32);
        let low = &mut ql[64 * half + l + if quarter % 2 == 1 { 32 } else { 0 }];
        *low |= if quarter < 2 { q & 0xF } else { (q & 0xF) << 4 };
        qh[32 * half + l] |= ((q >> 4) & 3) << (2 * quarter);
    }
    let mut block = Vec::with_capacity(210);
    block.extend(ql);
    block.extend(qh);
    block.extend(scales.map(i8::to_le_bytes).concat());
    block.extend(half_bytes(d));
    block
}

fn q4k_matrix(rng: &mut Rng, blocks: usize) -> Vec<u8> {
    (0..blocks)
        .flat_map(|_| {
            let scales = core::array::from_fn(|_| rng.byte() & 63);
            let mins = core::array::from_fn(|_| rng.byte() & 63);
            let quants: Vec<u8> = (0..QK_K).map(|_| rng.byte() & 0xF).collect();
            let d = f32::from(rng.byte()) / 4096.0;
            let dmin = f32::from(rng.byte()) / 8192.0;
            q4k_bytes(d, dmin, scales, mins, &quants)
        })
        .collect()
}

fn q6k_matrix(rng: &mut Rng, blocks: usize) -> Vec<u8> {
    (0..blocks)
        .flat_map(|_| {
            let scales = core::array::from_fn(|_| rng.byte().cast_signed());
            let quants: Vec<u8> = (0..QK_K).map(|_| rng.byte() & 63).collect();
            q6k_bytes(f32::from(rng.byte()) / 65536.0, scales, &quants)
        })
        .collect()
}

fn matrix(rng: &mut Rng, kind: BlockKind, blocks: usize) -> Vec<u8> {
    match kind {
        BlockKind::Q4K => q4k_matrix(rng, blocks),
        BlockKind::Q6K => q6k_matrix(rng, blocks),
    }
}

/// The repacked words unpacked on the host, value by value, as the kernels unpack them: 32 lanes
/// to a block, each taking the words its lane reads on the GPU.
fn unpack(kind: BlockKind, words: &[u32]) -> Vec<f32> {
    let byte = |w: u32, b: usize| w.to_le_bytes()[b];
    let mut out = Vec::with_capacity(words.len() / kind.words() * QK_K);
    for block in words.chunks_exact(kind.words()) {
        let mut values = [0f32; QK_K];
        match kind {
            BlockKind::Q4K => {
                let (d, dmin) = (f32::from_bits(block[0]), f32::from_bits(block[1]));
                for lane in 0..32 {
                    let (j, l0) = (lane / 8, (lane % 8) * 4);
                    let sc = |i: usize| f32::from(byte(block[2 + i / 4], i % 4));
                    let m = |i: usize| f32::from(byte(block[4 + i / 4], i % 4));
                    let q = block[6 + lane];
                    for b in 0..4 {
                        let (lo, hi) = (f32::from(byte(q, b) & 0xF), f32::from(byte(q, b) >> 4));
                        values[64 * j + l0 + b] = d * sc(2 * j) * lo - dmin * m(2 * j);
                        values[64 * j + 32 + l0 + b] = d * sc(2 * j + 1) * hi - dmin * m(2 * j + 1);
                    }
                }
            }
            BlockKind::Q6K => {
                let d = f32::from_bits(block[52]);
                for lane in 0..32 {
                    let (n, part, l0) = (lane / 16, (lane % 16) / 8, (lane % 8) * 4);
                    let ql = block[16 * n + 8 * part + l0 / 4];
                    let qh = block[32 + 8 * n + l0 / 4];
                    let is_lo = 8 * n + l0 / 16 + 2 * part;
                    let scale = |i: usize| f32::from(byte(block[48 + i / 4], i % 4).cast_signed());
                    let at = 128 * n + l0 + 32 * part;
                    for b in 0..4 {
                        let (qb, hb) = (byte(ql, b), byte(qh, b));
                        let lo = (qb & 0xF) | (((hb >> (2 * part)) & 3) << 4);
                        let hi = (qb >> 4) | (((hb >> (4 + 2 * part)) & 3) << 4);
                        values[at + b] = d * scale(is_lo) * (f32::from(lo) - 32.0);
                        values[at + 64 + b] = d * scale(is_lo + 4) * (f32::from(hi) - 32.0);
                    }
                }
            }
        }
        out.extend(values);
    }
    out
}

/// Every element of a Q4_K block is its sub-block's scale times its value, less its sub-block's
/// minimum, in the order ggml lays them out.
#[test]
fn a_q4k_block_is_scale_times_value_less_min() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let scales: [u8; 8] = core::array::from_fn(|_| rng.byte() & 63);
    let mins: [u8; 8] = core::array::from_fn(|_| rng.byte() & 63);
    let quants: Vec<u8> = (0..QK_K).map(|_| rng.byte() & 0xF).collect();
    // Both stored in f16, which 0.0125 is not.
    let d = f16::from_f32(0.012_5).to_f32();
    let dmin = 0.003_906_25;
    let out = dequantize(BlockKind::Q4K, &q4k_bytes(d, dmin, scales, mins, &quants));
    for (k, value) in out.iter().enumerate() {
        let sub = k / 32;
        let expected =
            d * f32::from(scales[sub]) * f32::from(quants[k]) - dmin * f32::from(mins[sub]);
        assert!(
            (value - expected).abs() < 1e-6,
            "{k}: {value} against {expected}"
        );
    }
}

/// Every element of a Q6_K block is its sub-block's signed scale times its value less 32.
#[test]
fn a_q6k_block_is_signed_scale_times_value() {
    let mut rng = Rng(0xfedc_ba98_7654_3210);
    let scales: [i8; 16] = core::array::from_fn(|_| rng.byte().cast_signed());
    let quants: Vec<u8> = (0..QK_K).map(|_| rng.byte() & 63).collect();
    let d = 0.000_976_562_5;
    let out = dequantize(BlockKind::Q6K, &q6k_bytes(d, scales, &quants));
    for (k, value) in out.iter().enumerate() {
        let expected = d * f32::from(scales[k / 16]) * f32::from(i16::from(quants[k]) - 32);
        assert!(
            (value - expected).abs() < 1e-6,
            "{k}: {value} against {expected}"
        );
    }
}

/// The repacked words unpack to what the file's blocks dequantize to, and name their kind.
#[test]
fn repacked_blocks_unpack_as_the_file_dequantizes() {
    let mut rng = Rng(0x005e_ed0f_b10c);
    for kind in [BlockKind::Q4K, BlockKind::Q6K] {
        let bytes = matrix(&mut rng, kind, 6);
        let want = dequantize(kind, &bytes);
        let words = repack(kind, &bytes);
        assert_eq!(words.len(), 6 * kind.words());
        assert_eq!(BlockKind::of(words.len(), 3, 2 * QK_K), kind);
        let got = unpack(kind, &words);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-6 * w.abs().max(1.0),
                "{kind:?} {i}: {g} {w}"
            );
        }
    }
}

/// GGUF names the two kinds by their GGML type ids.
#[test]
fn ggml_type_ids_name_the_kinds() {
    assert_eq!(BlockKind::from_ggml_type(12), Some(BlockKind::Q4K));
    assert_eq!(BlockKind::from_ggml_type(14), Some(BlockKind::Q6K));
    assert_eq!(BlockKind::from_ggml_type(1), None);
}

/// Words of no k-quant matrix of the shape are refused.
#[test]
#[should_panic(expected = "no k-quant matrix")]
fn words_of_another_shape_are_refused() {
    BlockKind::of(38 * 6 + 1, 3, 2 * QK_K);
}

#[test]
fn a_matvec_reads_whole_blocks() {
    assert_eq!(
        crate::matvec_width([1, 2 * QK_K], 38 * 6, 3, false),
        2 * QK_K
    );
    assert_eq!(
        crate::matvec_width([1, 4 * QK_K], 53 * 6, 3, true),
        2 * QK_K
    );
}

#[test]
#[should_panic(expected = "rows of whole 256-value blocks, not of 300 values")]
fn a_matvec_refuses_a_row_of_part_of_a_block() {
    // Floored, 300 values would pass for one block and the kernel would drop 44 of them.
    crate::matvec_width([1, 300], 38 * 3, 3, false);
}

#[test]
#[should_panic(expected = "not a row of 513 values")]
fn a_gated_matvec_refuses_an_odd_row() {
    crate::matvec_width([1, 2 * QK_K + 1], 38 * 3, 3, true);
}

#[test]
#[should_panic(expected = "one row of activations, not 2")]
fn a_matvec_refuses_two_rows() {
    crate::matvec_width([2, QK_K], 38 * 3, 3, false);
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;

    fn device() -> Device {
        let device = Device::default();
        assert!(
            available(&device),
            "the default device runs no k-quant kernels"
        );
        device
    }

    fn values(tensor: Tensor<2>) -> Vec<f32> {
        tensor
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()
    }

    /// Every kernel agrees with the host's unpacking: the rows exactly, the product to rounding.
    #[test]
    fn the_kernels_agree_with_the_host() {
        let device = device();
        let mut rng = Rng(0xfeed_beef);
        let (n, k) = (37, 3 * QK_K);
        for kind in [BlockKind::Q4K, BlockKind::Q6K] {
            let words = repack(kind, &matrix(&mut rng, kind, n * k / QK_K));
            let matrix = unpack(kind, &words);
            let len = words.len();
            let blocks =
                Tensor::<1, Int>::from_data(TensorData::new(words, [len]), (&device, DType::U32));

            let ids = [5u32, 0, 36, 5];
            let ids_tensor = Tensor::<1, Int>::from_data(
                TensorData::new(ids.to_vec(), [4]),
                (&device, DType::U32),
            );
            let rows = values(dequantize_rows(
                blocks.clone(),
                ids_tensor,
                n,
                k,
                DType::F32,
            ));
            for (i, &id) in ids.iter().enumerate() {
                let id = id as usize;
                assert_eq!(
                    &rows[i * k..(i + 1) * k],
                    &matrix[id * k..(id + 1) * k],
                    "{kind:?} row {id}"
                );
            }
            let all = values(dequantize_all(blocks.clone(), n, k, DType::F32));
            assert_eq!(all, matrix, "{kind:?} whole matrix");

            let x: Vec<f32> = (0..k)
                .map(|_| f32::from(rng.byte()) / 128.0 - 1.0)
                .collect();
            let xs = Tensor::<2>::from_data(TensorData::new(x.clone(), [1, k]), &device);
            let got = values(matvec(xs, blocks, n));
            for row in 0..n {
                let want: f32 = matrix[row * k..(row + 1) * k]
                    .iter()
                    .zip(&x)
                    .map(|(w, x)| w * x)
                    .sum();
                assert!(
                    (got[row] - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "{kind:?} row {row}: {} {want}",
                    got[row]
                );
            }
        }
    }

    /// The product of many rows by the blocks is the activations times the host's unpacking, to
    /// f32 rounding, at rows and columns that fill no box of cubek's routine, a single block a row
    /// and a prompt's rows, on both sides of the rows the routine takes from; in f16 to its
    /// rounding too. Columns no multiple of four, which the
    /// routine does not take, are unpacked and multiplied by Burn's matmul instead.
    #[test]
    fn the_product_of_many_rows_is_the_unpacked_product() {
        let device = device();
        let mut rng = Rng(0x0a7_e1e5);
        for (m, n, k) in [
            (2, 64, QK_K),
            (7, 36, 3 * QK_K),
            (13, 36, 3 * QK_K),
            (130, 132, 2 * QK_K),
            (385, 256, 4 * QK_K),
            (5, 37, QK_K),
        ] {
            for kind in [BlockKind::Q4K, BlockKind::Q6K] {
                let words = repack(kind, &matrix(&mut rng, kind, n * k / QK_K));
                let weights = unpack(kind, &words);
                let len = words.len();
                let blocks = Tensor::<1, Int>::from_data(
                    TensorData::new(words, [len]),
                    (&device, DType::U32),
                );
                let x: Vec<f32> = (0..m * k)
                    .map(|_| f32::from(rng.byte()) / 128.0 - 1.0)
                    .collect();
                for dtype in [DType::F32, DType::F16] {
                    let xs = Tensor::<2>::from_data(TensorData::new(x.clone(), [m, k]), &device)
                        .cast(dtype);
                    let got = values(matmul(xs, blocks.clone(), n));
                    assert_eq!(got.len(), m * n);
                    for row in 0..m {
                        for col in 0..n {
                            let products = weights[col * k..(col + 1) * k]
                                .iter()
                                .zip(&x[row * k..(row + 1) * k])
                                .map(|(w, x)| f64::from(*w) * f64::from(*x));
                            let (want, magnitude) =
                                products.fold((0f64, 0f64), |(s, a), p| (s + p, a + p.abs()));
                            let rounding = if dtype == DType::F16 { 2e-3 } else { 1e-6 };
                            let tolerance = 1e-4 * magnitude + rounding * want.abs() + 1e-5;
                            let value = f64::from(got[row * n + col]);
                            assert!(
                                (value - want).abs() <= tolerance,
                                "{kind:?} {dtype:?} {m}x{n}x{k} [{row}, {col}]: {value} {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The mean time of `f` over enough calls to take about a fifth of a second, after three
    /// calls that tune it, every output held until the device is done.
    fn time<T>(device: &Device, mut f: impl FnMut() -> T) -> f64 {
        use std::time::Instant;
        for _ in 0..3 {
            let _held = f();
            device.sync().unwrap();
        }
        let started = Instant::now();
        let first = f();
        device.sync().unwrap();
        let once = started.elapsed().as_secs_f64();
        drop(first);
        let calls = ((0.2 / once.max(1e-6)) as usize).clamp(3, 200);
        let started = Instant::now();
        let held: Vec<T> = (0..calls).map(|_| f()).collect();
        device.sync().unwrap();
        let mean = started.elapsed().as_secs_f64() / calls as f64;
        drop(held);
        mean
    }

    /// Times the product of many rows by k-quant blocks (`matmul`) against the blocks unpacked
    /// then Burn's tuned matmul, the path it replaces, and for a few rows against one matvec a
    /// row, in f16, at the prefill shapes of Voxtral Mini 3B, Qwen3-ASR 1.7B and S1-mini (Qwen3
    /// 0.6B). `KQ_BENCH_ROWS` overrides the rows (comma-separated), `KQ_BENCH_MODELS` picks
    /// models (`voxtral,asr,s1`), `KQ_BENCH_KINDS` the kinds (`q4k,q6k`).
    #[test]
    #[ignore = "a benchmark: run on purpose, alone"]
    fn bench_the_product_of_many_rows() {
        let device = device();
        let env = |name: &str, default: &str| std::env::var(name).unwrap_or(default.into());
        let rows: Vec<usize> = env("KQ_BENCH_ROWS", "2,4,8,16,64,128,385,1024")
            .split(',')
            .map(|r| r.trim().parse().unwrap())
            .collect();
        let models = env("KQ_BENCH_MODELS", "voxtral,asr,s1");
        let kinds = env("KQ_BENCH_KINDS", "q4k,q6k");
        // (model, projection, n, k): each distinct projection a layer runs.
        let shapes: &[(&str, &str, usize, usize)] = &[
            ("voxtral", "q", 4096, 3072),
            ("voxtral", "k/v", 1024, 3072),
            ("voxtral", "o", 3072, 4096),
            ("voxtral", "gate/up", 8192, 3072),
            ("voxtral", "down", 3072, 8192),
            ("asr", "q/o", 2048, 2048),
            ("asr", "k/v", 1024, 2048),
            ("asr", "gate/up", 6144, 2048),
            ("asr", "down", 2048, 6144),
            ("s1", "q", 2048, 1024),
            ("s1", "k/v", 1024, 1024),
            ("s1", "o", 1024, 2048),
            ("s1", "gate/up", 3072, 1024),
            ("s1", "down", 1024, 3072),
        ];
        let mut rng = Rng(0xbe9c_4000);
        println!("model\tproj\tkind\tn\tk\tm\tnew_ms\tunpack_matmul_ms\tmatvecs_ms\tspeedup");
        for &(model, projection, n, k) in shapes {
            if !models.split(',').any(|m| m == model) {
                continue;
            }
            for kind in [BlockKind::Q4K, BlockKind::Q6K] {
                let name = if kind == BlockKind::Q4K { "q4k" } else { "q6k" };
                if !kinds.split(',').any(|k| k == name) {
                    continue;
                }
                let words = repack(kind, &matrix(&mut rng, kind, n * k / QK_K));
                let len = words.len();
                let blocks = Tensor::<1, Int>::from_data(
                    TensorData::new(words, [len]),
                    (&device, DType::U32),
                );
                for &m in &rows {
                    let x: Vec<f32> = (0..m * k)
                        .map(|_| f32::from(rng.byte()) / 128.0 - 1.0)
                        .collect();
                    let xs = Tensor::<2>::from_data(TensorData::new(x, [m, k]), &device)
                        .cast(DType::F16);
                    let new = time(&device, || matmul(xs.clone(), blocks.clone(), n));
                    let old = time(&device, || {
                        let weight = dequantize_all(blocks.clone(), n, k, DType::F16);
                        xs.clone().matmul(weight.transpose())
                    });
                    let matvecs = if m <= 16 {
                        let t = time(&device, || {
                            (0..m)
                                .map(|r| matvec(xs.clone().narrow(0, r, 1), blocks.clone(), n))
                                .collect::<Vec<_>>()
                        });
                        format!("{:.3}", 1e3 * t)
                    } else {
                        "-".into()
                    };
                    println!(
                        "{model}\t{projection}\t{name}\t{n}\t{k}\t{m}\t{:.3}\t{:.3}\t{matvecs}\t{:.2}",
                        1e3 * new,
                        1e3 * old,
                        old / new
                    );
                }
            }
        }
    }

    /// The gated matvec multiplies by what Burn's `silu(gate) * up` computes, in f32 and in f16,
    /// where the two products are rounded to f16 as Burn rounds them.
    #[test]
    fn the_gated_matvec_multiplies_silu_of_the_gate_by_the_up() {
        let device = device();
        let mut rng = Rng(0x5117_0b0e);
        let (n, k) = (37, 2 * QK_K);
        for (dtype, tolerance) in [(DType::F32, 1e-6), (DType::F16, 2e-3)] {
            for kind in [BlockKind::Q4K, BlockKind::Q6K] {
                let words = repack(kind, &matrix(&mut rng, kind, n * k / QK_K));
                let len = words.len();
                let blocks = Tensor::<1, Int>::from_data(
                    TensorData::new(words, [len]),
                    (&device, DType::U32),
                );
                let x: Vec<f32> = (0..2 * k)
                    .map(|_| f32::from(rng.byte()) / 32.0 - 4.0)
                    .collect();
                let gate_up =
                    Tensor::<2>::from_data(TensorData::new(x, [1, 2 * k]), &device).cast(dtype);
                let gate = gate_up.clone().narrow(1, 0, k);
                let up = gate_up.clone().narrow(1, k, k);
                let product = burn::tensor::activation::silu(gate) * up;
                let want = values(matvec(product, blocks.clone(), n));
                let got = values(matvec_gated(gate_up, blocks, n));
                let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
                for (row, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= tolerance * scale,
                        "{dtype:?} {kind:?} row {row}: {g} {w}"
                    );
                }
            }
        }
    }

    /// A row too long to stage at once is staged a part at a time: 18 blocks in two parts of
    /// nine, 17 in parts of one, plain and gated, against the host's unpacking.
    #[test]
    fn a_long_row_is_staged_in_parts() {
        let device = device();
        let mut rng = Rng(0x0057_a6ed);
        let n = 21;
        for supers in [18, 17] {
            let k = supers * QK_K;
            for kind in [BlockKind::Q4K, BlockKind::Q6K] {
                let words = repack(kind, &matrix(&mut rng, kind, n * supers));
                let matrix = unpack(kind, &words);
                let len = words.len();
                let blocks = Tensor::<1, Int>::from_data(
                    TensorData::new(words, [len]),
                    (&device, DType::U32),
                );
                let x: Vec<f32> = (0..2 * k)
                    .map(|_| f32::from(rng.byte()) / 128.0 - 1.0)
                    .collect();
                let gate_up =
                    Tensor::<2>::from_data(TensorData::new(x.clone(), [1, 2 * k]), &device);
                let plain = values(matvec(gate_up.clone().narrow(1, 0, k), blocks.clone(), n));
                let product = burn::tensor::activation::silu(gate_up.clone().narrow(1, 0, k))
                    * gate_up.clone().narrow(1, k, k);
                let product = values(product);
                let gated = values(matvec_gated(gate_up, blocks, n));
                for (got, x, what) in [(plain, &x[..k], "plain"), (gated, &product[..], "gated")] {
                    for row in 0..n {
                        let want: f32 = matrix[row * k..(row + 1) * k]
                            .iter()
                            .zip(x)
                            .map(|(w, x)| w * x)
                            .sum();
                        assert!(
                            (got[row] - want).abs() <= 1e-3 * want.abs().max(1.0),
                            "{kind:?} {supers} blocks {what}, row {row}: {} {want}",
                            got[row]
                        );
                    }
                }
            }
        }
    }

    /// The modules compute what dense weights of the dequantized values compute: a layer over
    /// one row and over several, and an embedding.
    #[test]
    fn the_modules_compute_what_dense_weights_do() {
        let device = device();
        let mut rng = Rng(0x0dd_ba11);
        let (d_output, d_input) = (40, 2 * QK_K);
        for kind in [BlockKind::Q4K, BlockKind::Q6K] {
            let bytes = matrix(&mut rng, kind, d_output * d_input / QK_K);
            let dense = Tensor::<2>::from_data(
                TensorData::new(dequantize(kind, &bytes), [d_output, d_input]),
                &device,
            );
            let linear = KQuantLinear::from_gguf(kind, &bytes, d_output, d_input, &device);
            for rows in [1, 5] {
                let x: Vec<f32> = (0..rows * d_input)
                    .map(|_| f32::from(rng.byte()) / 128.0 - 1.0)
                    .collect();
                let xs = Tensor::<3>::from_data(TensorData::new(x, [1, rows, d_input]), &device);
                let want = values(
                    xs.clone()
                        .matmul(dense.clone().transpose().unsqueeze())
                        .reshape([rows, d_output]),
                );
                let got = values(linear.forward(xs).reshape([rows, d_output]));
                let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= 1e-4 * scale,
                        "{kind:?} {rows} rows, {i}: {g} {w}"
                    );
                }
            }

            let embedding =
                KQuantEmbedding::from_gguf(kind, &bytes, d_output, d_input, DType::F32, &device);
            let ids =
                Tensor::<2, Int>::from_data(TensorData::new(vec![3i64, 39, 3], [1, 3]), &device);
            let got = values(embedding.forward(ids).reshape([3, d_input]));
            let want = values(
                dense
                    .clone()
                    .select(0, Tensor::<1, Int>::from_data([3i64, 39, 3], &device)),
            );
            assert_eq!(got, want, "{kind:?} embedding");
        }
    }

    /// Operands the routine does not take are composed on the backend rather than refused:
    /// positions of `i16`, which the routine does not read, give what Burn's ops give.
    #[test]
    fn the_norm_rope_op_composes_what_the_routine_does_not_take() {
        let device = device();
        if !device.supports_dtype(DType::I16) {
            eprintln!("skipped: the device holds no i16");
            return;
        }
        let (heads, seq, dim, table) = (4, 3, 64, 16);
        let wave =
            |n: usize, f: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * f).sin()).collect() };
        let x = Tensor::<4>::from_data(
            TensorData::new(wave(heads * seq * dim, 0.37), [1, heads, seq, dim]),
            &device,
        );
        let weight = Tensor::<2>::from_data(
            TensorData::new(
                wave(heads * dim, 0.11)
                    .iter()
                    .map(|v| 1.0 + v / 2.0)
                    .collect(),
                [heads, dim],
            ),
            &device,
        );
        let angles = Tensor::<2>::from_data(
            TensorData::new(wave(table * dim / 2, 0.73), [table, dim / 2]),
            &device,
        )
        .mul_scalar(3.0);
        let (cos, sin) = (angles.clone().cos(), angles.sin());
        let positions =
            Tensor::<2, Int>::from_data(TensorData::new(vec![5i64, 0, 11], [1, seq]), &device)
                .cast(burn::tensor::IntDType::I16);
        assert!(!norm_rope_fused(&x, &weight, &cos, &sin, &positions));

        let got = crate::gpu::norm_rope(
            x.clone(),
            weight.clone(),
            cos.clone(),
            sin.clone(),
            positions.clone(),
            1e-6,
        );
        let want = crate::norm_rope_composed(x, weight, 1e-6, cos, sin, positions);
        got.into_data()
            .assert_approx_eq::<f32>(&want.into_data(), burn::tensor::Tolerance::default());
    }

    /// One kernel normalizes and turns the heads as Burn's `rms_norm` then `rotary_encoding` do:
    /// a decode step's query heads by the query norm, its 24 packed query and key heads by a
    /// weight a head, and a prompt's heads, in f32 and in f16, at positions read on the device.
    #[test]
    fn the_norm_rope_kernel_is_the_norm_then_the_rotation() {
        let device = device();
        let mut rng = Rng(0x0005_eed5);
        let mut uniform = |n: usize, low: f32, high: f32| -> Vec<f32> {
            (0..n)
                .map(|_| low + (high - low) * f32::from(rng.byte()) / 255.0)
                .collect()
        };
        let (dim, table) = (128, 40);
        let angles = uniform(table * dim / 2, -3.0, 3.0);
        for dtype in [DType::F32, DType::F16] {
            let tensor = |values: Vec<f32>, shape: Vec<usize>| {
                Tensor::<4>::from_data(
                    TensorData::new(values, [shape[0], shape[1], shape[2], shape[3]]),
                    &device,
                )
                .cast(dtype)
            };
            let cos = Tensor::<2>::from_data(
                TensorData::new(angles.iter().map(|a| a.cos()).collect(), [table, dim / 2]),
                &device,
            )
            .cast(dtype);
            let sin = Tensor::<2>::from_data(
                TensorData::new(angles.iter().map(|a| a.sin()).collect(), [table, dim / 2]),
                &device,
            )
            .cast(dtype);
            for (heads, seq, per_head) in [(16, 1, false), (24, 1, true), (4, 9, false)] {
                let x = tensor(
                    uniform(heads * seq * dim, -2.0, 2.0),
                    vec![1, heads, seq, dim],
                );
                let rows = if per_head { heads } else { 1 };
                let weight = Tensor::<2>::from_data(
                    TensorData::new(uniform(rows * dim, 0.5, 1.5), [rows, dim]),
                    &device,
                )
                .cast(dtype);
                let positions = Tensor::<2, Int>::from_data(
                    TensorData::new(
                        (0..seq).map(|i| ((7 * i + 3) % table) as u32).collect(),
                        [1, seq],
                    ),
                    (&device, DType::U32),
                );
                assert!(norm_rope_fused(&x, &weight, &cos, &sin, &positions));
                let fused = norm_rope(
                    x.clone(),
                    weight.clone(),
                    1e-6,
                    cos.clone(),
                    sin.clone(),
                    positions.clone(),
                );
                let composed =
                    crate::norm_rope_composed(x, weight, 1e-6, cos.clone(), sin.clone(), positions);
                let got = fused
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                let want = composed
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                let tolerance = if dtype == DType::F16 { 1e-2 } else { 1e-4 };
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= tolerance * w.abs().max(1.0),
                        "{dtype:?} {heads} heads of {seq}, {i}: {g} {w}"
                    );
                }
            }
        }
    }

    /// One kernel normalizes as Burn's `rms_norm` does: a decode step's hidden state, a prompt's,
    /// and its heads under leading dimensions, in f32 and in f16.
    #[test]
    fn the_rms_norm_kernel_is_burns_rms_norm() {
        let device = device();
        let mut rng = Rng(0x0005_eed6);
        let mut uniform = |n: usize, low: f32, high: f32| -> Vec<f32> {
            (0..n)
                .map(|_| low + (high - low) * f32::from(rng.byte()) / 255.0)
                .collect()
        };
        for dtype in [DType::F32, DType::F16] {
            for [batch, rows, dim] in [[1, 1, 1024], [1, 9, 1024], [3, 16, 128]] {
                let x = Tensor::<3>::from_data(
                    TensorData::new(uniform(batch * rows * dim, -2.0, 2.0), [batch, rows, dim]),
                    &device,
                )
                .cast(dtype);
                let gamma =
                    Tensor::<1>::from_data(TensorData::new(uniform(dim, 0.5, 1.5), [dim]), &device)
                        .cast(dtype);
                let fused = rms_norm(x.clone(), gamma.clone(), 1e-6);
                let composed = burn::tensor::module::rms_norm(x, gamma, 1e-6);
                let got = fused
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                let want = composed
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                let tolerance = if dtype == DType::F16 { 1e-2 } else { 1e-4 };
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= tolerance * w.abs().max(1.0),
                        "{dtype:?} [{batch}, {rows}, {dim}], {i}: {g} {w}"
                    );
                }
            }
        }
    }
}
