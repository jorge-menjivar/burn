use super::*;
use burn_tensor::TensorData;
use burn_tensor::Tolerance;
use burn_tensor::module::{RotaryPairing, rotary_encoding};

// Reference values computed with PyTorch 2.x in float64, from the same inputs and tables: the
// Hugging Face composition `x · cos + rotate(x) · sin` over the turned channels.

/// The angles of RoPE at base 10000, `[positions, rotary / 2]`: their cosines and sines.
fn tables(positions: usize, rotary: usize) -> (TestTensor<2>, TestTensor<2>) {
    let device = Default::default();
    let half = rotary / 2;
    let angles: Vec<f64> = (0..positions * half)
        .map(|i| {
            let (position, pair) = (i / half, i % half);
            position as f64 / 10000f64.powf(2.0 * pair as f64 / rotary as f64)
        })
        .collect();
    let table = |values: Vec<f32>| {
        TestTensor::<2>::from_data(TensorData::new(values, [positions, half]), &device)
    };
    (
        table(angles.iter().map(|angle| angle.cos() as f32).collect()),
        table(angles.iter().map(|angle| angle.sin() as f32).collect()),
    )
}

fn positions<const N: usize, const L: usize>(values: [[i64; L]; N]) -> TestTensorInt<2> {
    TestTensorInt::<2>::from_data(TensorData::from(values), &Default::default())
}

fn tolerance() -> Tolerance<FloatElem> {
    Tolerance::rel_abs(1e-4, 1e-4)
        .set_half_precision_relative(1e-2)
        .set_half_precision_absolute(1e-2)
}

#[test]
fn test_rotary_encoding_halves() {
    // One head of four channels at positions 0 and 1: pairs (0, 2) and (1, 3).
    let x = TestTensor::<4>::from([[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]]]);
    let (cos, sin) = tables(4, 4);

    let output = rotary_encoding(x, cos, sin, positions([[0, 1]]), RotaryPairing::Halves);

    let expected = TensorData::from([[[
        [1.0, 2.0, 3.0, 4.0],
        [-3.1887854, 5.9197013, 7.9894711, 8.0595990],
    ]]]);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance());
}

#[test]
fn test_rotary_encoding_interleaved() {
    // One head of four channels at positions 0 and 1: pairs (0, 1) and (2, 3).
    let x = TestTensor::<4>::from([[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]]]);
    let (cos, sin) = tables(4, 4);

    let output = rotary_encoding(x, cos, sin, positions([[0, 1]]), RotaryPairing::Interleaved);

    let expected = TensorData::from([[[
        [1.0, 2.0, 3.0, 4.0],
        [-2.3473144, 7.4491688, 6.9196513, 8.0695988],
    ]]]);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance());
}

#[test]
fn test_rotary_encoding_partial_with_positions_per_batch_entry() {
    // Two batch entries at positions of their own, two heads of six channels, the first four
    // turned and the last two copied.
    let x = TestTensor::<4>::from([
        [
            [
                [0.5, -1.0, 1.5, 2.0, -0.25, 3.0],
                [1.0, 0.75, -2.0, 0.5, 1.25, -1.5],
            ],
            [
                [-0.5, 2.5, 1.0, -1.0, 0.0, 0.5],
                [2.0, -0.5, 0.25, 1.5, -3.0, 1.0],
            ],
        ],
        [
            [
                [1.5, 0.5, -0.75, 1.0, 2.0, -2.0],
                [-1.0, 1.0, 2.5, -0.5, 0.75, 0.25],
            ],
            [
                [0.25, -2.0, 0.5, 3.0, -1.5, 1.0],
                [1.0, 1.5, -1.0, -2.5, 0.5, 2.0],
            ],
        ],
    ]);
    let (cos, sin) = tables(8, 4);

    let output = rotary_encoding(
        x,
        cos,
        sin,
        positions([[3, 7], [1, 5]]),
        RotaryPairing::Halves,
    );

    let expected = TensorData::from([
        [
            [
                [-0.7066763, -1.0595410, -1.4144287, 1.9691046, -0.25, 3.0],
                [2.0678755, 0.7131918, -0.8508179, 0.5512326, 1.25, -1.5],
            ],
            [
                [0.3538762, 2.5288706, -1.0605525, -0.9245613, 0.0, 0.5],
                [1.3435579, -0.6036898, 1.5024488, 1.4613551, -3.0, 1.0],
            ],
        ],
        [
            [
                [1.4415567, 0.4899752, 0.8569797, 1.0049499, 2.0, -2.0],
                [2.1136485, 1.0237398, 1.6680797, -0.4493960, 0.75, 0.25],
            ],
            [
                [-0.2856599, -2.0298995, 0.4805189, 2.9798503, -1.5, 1.0],
                [-0.6752621, 1.6230733, -1.2425865, -2.4219069, 0.5, 2.0],
            ],
        ],
    ]);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance());
}

#[test]
fn test_rotary_encoding_three_pairs_with_positions_shared_by_the_batch() {
    // Rows of ten channels, the first six turned in three interleaved pairs, at one position both
    // batch entries share.
    let x = TestTensor::<4>::from([
        [[[0.5, -1.0, 1.5, 2.0, -0.25, 3.0, 1.0, -0.5, 0.75, 2.5]]],
        [[[1.0, 0.75, -2.0, 0.5, 1.25, -1.5, -1.0, 2.0, 0.25, -0.75]]],
    ]);
    let (cos, sin) = tables(16, 6);

    let output = rotary_encoding(x, cos, sin, positions([[13]]), RotaryPairing::Interleaved);

    let expected = TensorData::from([
        [[[
            0.8738904, -0.6973633, 0.1002095, 2.4979908, -0.3339139, 2.9918224, 1.0, -0.5, 0.75,
            2.5,
        ]]],
        [[[
            0.5923215, 1.1007521, -1.9305401, -0.7231978, 1.2915157, -1.4644067, -1.0, 2.0, 0.25,
            -0.75,
        ]]],
    ]);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance());
}

#[test]
fn test_rotary_encoding_reads_heads_of_a_transposed_view() {
    // A projection's output, `[batch, seq, heads, head_dim]`, viewed as heads without a copy.
    let projection = TestTensor::<4>::from([[
        [[1.0, -2.0, 0.5, 3.0], [2.0, 1.0, -1.5, 0.25]],
        [[-0.5, 1.5, 2.5, -1.0], [0.75, -0.25, 1.0, 2.0]],
    ]]);
    let (cos, sin) = tables(8, 4);

    let output = rotary_encoding(
        projection.swap_dims(1, 2),
        cos,
        sin,
        positions([[2, 6]]),
        RotaryPairing::Halves,
    );

    let expected = TensorData::from([[
        [
            [-0.8707955, -2.0595960, 0.7012240, 2.9594027],
            [0.2184536, 1.5572648, 2.5401335, -0.9082545],
        ],
        [
            [0.5316525, 0.9948003, 2.4428151, 0.2699487],
            [0.9995432, -0.3694781, 0.7506087, 1.9814101],
        ],
    ]]);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance());
}
