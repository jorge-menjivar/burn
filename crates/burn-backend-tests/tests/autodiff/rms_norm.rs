use super::*;
use burn_tensor::module::rms_norm;
use burn_tensor::{TensorData, Tolerance};

// Reference gradients computed in float64 with NumPy from the closed form of the RMS norm's
// derivative, `r·γ·w − r³·x·Σ(γ·w·x)/d` in `x` and `Σ w·x·r` over the rows in `γ` (with
// `r = 1/sqrt(mean(x²) + ε)`), checked against central finite differences.

#[test]
fn test_rms_norm_grad() {
    let device = AutodiffDevice::new();
    let x = TestTensor::<3>::from_data(
        TensorData::from([
            [[1.0, 2.0, 3.0], [-4.0, 0.5, 2.5]],
            [[0.25, -1.5, 0.75], [2.0, -3.0, 1.0]],
        ]),
        &device,
    )
    .require_grad();
    let gamma =
        TestTensor::<1>::from_data(TensorData::from([1.0, 0.75, 2.0]), &device).require_grad();
    let w = TestTensor::<3>::from_data(
        TensorData::from([
            [[1.0, -1.0, 0.5], [2.0, 0.25, -0.5]],
            [[-0.75, 1.5, 1.0], [0.5, 0.5, -2.0]],
        ]),
        &device,
    );

    let grads = (rms_norm(x.clone(), gamma.clone(), 1e-5) * w)
        .sum()
        .backward();

    let tolerance = Tolerance::rel_abs(1e-3, 1e-4).set_half_precision_relative(2e-2);
    x.grad(&grads)
        .unwrap()
        .into_data()
        .assert_approx_eq::<FloatElem>(
            &TensorData::from([
                [
                    [0.3802473, -0.5125067, 0.2149228],
                    [0.0547731, 0.1529057, 0.0570538],
                ],
                [
                    [-0.7328174, 0.9493332, 2.1429336],
                    [0.5042402, -0.2355870, -1.7152455],
                ],
            ]),
            tolerance,
        );
    gamma
        .grad(&grads)
        .unwrap()
        .into_data()
        .assert_approx_eq::<FloatElem>(
            &TensorData::from([-2.1868976, -3.8729206, 0.0782369]),
            tolerance,
        );
}
