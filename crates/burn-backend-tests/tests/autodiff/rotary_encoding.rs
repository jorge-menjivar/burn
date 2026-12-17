use super::*;
use burn_tensor::module::{RotaryPairing, rotary_encoding};
use burn_tensor::{TensorData, Tolerance};

// Reference gradients of the input computed with PyTorch 2.x autograd in float64, through the
// Hugging Face composition `x · cos + rotate(x) · sin`, at the same inputs and tables; those of the
// tables in float64 with NumPy, by central finite differences of the same composition.

/// The gradient of `sum(rotary_encoding(x) · w)` in `x`.
fn input_grad(pairing: RotaryPairing) -> TensorData {
    let device = AutodiffDevice::new();
    let x = TestTensor::<4>::from_data(
        TensorData::from([[[[0.5, -1.0, 1.5, 2.0], [1.0, 0.75, -2.0, 0.5]]]]),
        &device,
    )
    .require_grad();
    let w = TestTensor::<4>::from_data(
        TensorData::from([[[[1.0, 0.5, -0.25, 2.0], [-1.5, 1.0, 0.75, -0.5]]]]),
        &device,
    );
    // RoPE's angles at base 10000 for 8 positions and pairs 0 and 1.
    let angles: Vec<f32> = (0..8)
        .flat_map(|position| [position as f32, position as f32 / 100.0])
        .collect();
    let angles = TestTensor::<2>::from_data(TensorData::new(angles, [8, 2]), &device);
    let positions = TestTensorInt::<2>::from_data(TensorData::from([[2, 5]]), &device);

    let out = rotary_encoding(
        x.clone(),
        angles.clone().cos(),
        angles.sin(),
        positions,
        pairing,
    );
    let grads = (out * w).sum().backward();

    x.grad(&grads).unwrap().into_data()
}

#[test]
fn test_rotary_encoding_halves_grad() {
    let expected = TensorData::from([[[
        [-0.6434712, 0.5398973, -0.8052607, 1.9896007],
        [-1.1446865, 0.9737607, -1.2256398, -0.5493543],
    ]]]);

    input_grad(RotaryPairing::Halves)
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn test_rotary_encoding_interleaved_grad() {
    let expected = TensorData::from([[[
        [0.0385019, -1.1173708, -0.2099527, 2.0045997],
        [-1.3844176, -1.1547242, 0.7240731, -0.5368595],
    ]]]);

    input_grad(RotaryPairing::Interleaved)
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

/// The gradients of `sum(rotary_encoding(x) · w)` in the cosine and sine tables, two batch
/// entries reading position 5 between them.
fn table_grads(pairing: RotaryPairing) -> (TensorData, TensorData) {
    let device = AutodiffDevice::new();
    let x = TestTensor::<4>::from_data(
        TensorData::from([
            [[[0.5, -1.0, 1.5, 2.0], [1.0, 0.75, -2.0, 0.5]]],
            [[[-0.25, 2.0, 1.0, -1.5], [0.5, -0.5, 2.5, 1.0]]],
        ]),
        &device,
    );
    let w = TestTensor::<4>::from_data(
        TensorData::from([
            [[[1.0, 0.5, -0.25, 2.0], [-1.5, 1.0, 0.75, -0.5]]],
            [[[0.5, -1.0, 1.5, 0.25], [2.0, 0.75, -0.5, 1.0]]],
        ]),
        &device,
    );
    let angles: Vec<f32> = (0..8)
        .flat_map(|position| [position as f32, position as f32 / 100.0])
        .collect();
    let angles = TestTensor::<2>::from_data(TensorData::new(angles, [8, 2]), &device);
    let cos = angles.clone().cos().require_grad();
    let sin = angles.sin().require_grad();
    let positions = TestTensorInt::<2>::from_data(TensorData::from([[2, 5], [5, 1]]), &device);

    let out = rotary_encoding(x, cos.clone(), sin.clone(), positions, pairing);
    let grads = (out * w).sum().backward();

    (
        cos.grad(&grads).unwrap().into_data(),
        sin.grad(&grads).unwrap().into_data(),
    )
}

#[test]
fn test_rotary_encoding_halves_table_grads() {
    let (cos, sin) = table_grads(RotaryPairing::Halves);

    cos.assert_approx_eq::<FloatElem>(
        &TensorData::from([
            [0.0, 0.0],
            [-0.25, 0.625],
            [0.125, 3.5],
            [0.0, 0.0],
            [0.0, 0.0],
            [-1.625, -1.875],
            [0.0, 0.0],
            [0.0, 0.0],
        ]),
        Tolerance::default(),
    );
    sin.assert_approx_eq::<FloatElem>(
        &TensorData::from([
            [0.0, 0.0],
            [-5.25, -1.25],
            [-1.625, -3.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [-3.125, -1.875],
            [0.0, 0.0],
            [0.0, 0.0],
        ]),
        Tolerance::default(),
    );
}

#[test]
fn test_rotary_encoding_interleaved_table_grads() {
    let (cos, sin) = table_grads(RotaryPairing::Interleaved);

    cos.assert_approx_eq::<FloatElem>(
        &TensorData::from([
            [0.0, 0.0],
            [0.625, -0.25],
            [0.0, 3.625],
            [0.0, 0.0],
            [0.0, 0.0],
            [-2.875, -0.625],
            [0.0, 0.0],
            [0.0, 0.0],
        ]),
        Tolerance::default(),
    );
    sin.assert_approx_eq::<FloatElem>(
        &TensorData::from([
            [0.0, 0.0],
            [1.375, 3.0],
            [1.25, 3.5],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.375, 3.125],
            [0.0, 0.0],
            [0.0, 0.0],
        ]),
        Tolerance::default(),
    );
}
