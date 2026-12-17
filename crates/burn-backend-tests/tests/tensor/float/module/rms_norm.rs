use super::*;
use burn_tensor::TensorData;
use burn_tensor::Tolerance;
use burn_tensor::module::rms_norm;

// Reference values computed with PyTorch 2.x: `torch.nn.functional.rms_norm(x, (d,), gamma, eps)`
// in float64.

fn tolerance() -> Tolerance<FloatElem> {
    Tolerance::rel_abs(1e-3, 1e-4).set_half_precision_relative(2e-2)
}

#[test]
fn test_rms_norm_2d() {
    let x = TestTensor::<2>::from([[1.0, 2.0, 3.0], [-4.0, 0.5, 2.5]]);
    let gamma = TestTensor::<1>::from([1.0, 0.75, 2.0]);

    let output = rms_norm(x, gamma, 1e-5);

    let expected = TensorData::from([
        [0.4629096, 0.6943643, 2.7774573],
        [-1.4605925, 0.1369305, 1.8257406],
    ]);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance());
}

#[test]
fn test_rms_norm_of_a_transposed_view() {
    // The rows of `test_rms_norm_2d`, read across a column-major buffer.
    let x = TestTensor::<2>::from([[1.0, -4.0], [2.0, 0.5], [3.0, 2.5]]).transpose();
    let gamma = TestTensor::<1>::from([1.0, 0.75, 2.0]);

    let output = rms_norm(x, gamma, 1e-5);

    let expected = TensorData::from([
        [0.4629096, 0.6943643, 2.7774573],
        [-1.4605925, 0.1369305, 1.8257406],
    ]);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance());
}

#[test]
fn test_rms_norm_3d_adds_epsilon_under_the_root() {
    // The third row is small enough that `epsilon` sets most of its scale.
    let x = TestTensor::<3>::from([
        [[0.5, -1.5, 2.0], [3.0, 0.25, -1.0]],
        [[0.02, -0.01, 0.03], [-2.5, 4.0, 1.5]],
    ]);
    let gamma = TestTensor::<1>::from([0.75, 1.25, -0.5]);

    let output = rms_norm(x, gamma, 1e-2);

    let expected = TensorData::from([
        [
            [0.2541764, -1.2708822, -0.6778039],
            [1.2267153, 0.1703771, 0.2726034],
        ],
        [
            [0.1466179, -0.1221816, -0.1466179],
            [-0.6557120, 1.7485653, -0.2622848],
        ],
    ]);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance());
}

#[test]
fn test_rms_norm_long_rows() {
    // Rows of 1000, longer than a plane or a cube's units hold, each repeating four values.
    const D: usize = 1000;
    let rows = [[1.0, -2.0, 3.0, -4.0], [0.5, -0.25, 1.0, 0.75]];
    let x: Vec<f32> = rows
        .iter()
        .flat_map(|row| (0..D).map(move |i| row[i % 4]))
        .collect();
    let gamma: Vec<f32> = (0..D).map(|i| [0.5, 1.5][i % 2]).collect();
    let x = TestTensor::<2>::from_data(TensorData::new(x, [2, D]), &Default::default());
    let gamma = TestTensor::<1>::from_data(TensorData::new(gamma, [D]), &Default::default());

    let output = rms_norm(x, gamma, 1e-6);

    let expected = [
        [0.1825742, -1.095445, 0.5477225, -2.19089],
        [0.365148, -0.547722, 0.730296, 1.643166],
    ];
    let expected: Vec<f32> = expected
        .iter()
        .flat_map(|row| (0..D).map(move |i| row[i % 4]))
        .collect();
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::new(expected, [2, D]), tolerance());
}

#[test]
fn test_rms_norm_zero_row_is_zero() {
    // A row of zeros divides by `sqrt(epsilon)` alone.
    let x = TestTensor::<2>::zeros([2, 64], &Default::default());
    let gamma = TestTensor::<1>::ones([64], &Default::default());

    let output = rms_norm(x, gamma, 1e-6);

    output.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::zeros::<f32, _>([2, 64]),
        Tolerance::absolute(1e-6),
    );
}

#[test]
fn test_rms_norm_empty_input() {
    // No rows to normalize: an empty output of the input's shape.
    let x = TestTensor::<2>::zeros([0, 64], &Default::default());
    let gamma = TestTensor::<1>::ones([64], &Default::default());

    let output = rms_norm(x, gamma, 1e-6);

    assert_eq!(output.dims(), [0, 64]);
}
