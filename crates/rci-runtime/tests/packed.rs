use rci_kernels::registry::KernelRegistry;
use rci_quant::{QuantType, QuantizedMatrix};
use rci_runtime::{
    ExecutionPlan, Node, Operator, PackedWeightShape, PlanLimits, RuntimeError, SessionState,
    TensorId,
};
use rci_tensor::{OwnedTensor, TensorShape};

fn q4_row(packed: u8) -> Vec<u8> {
    let mut row = 0x3C00u16.to_le_bytes().to_vec();
    row.extend_from_slice(&[packed; 16]);
    row
}

fn q8_row(value: u8) -> Vec<u8> {
    let mut row = 0x3C00u16.to_le_bytes().to_vec();
    row.extend_from_slice(&[value; 32]);
    row
}

fn plan(input: usize, weight: PackedWeightShape) -> ExecutionPlan {
    ExecutionPlan::new_with_packed_weights(
        &[TensorShape::new(&[input]).unwrap()],
        &[],
        &[weight],
        vec![Node {
            operator: Operator::QuantizedGemv { weight: 0 },
            inputs: vec![TensorId(0)],
        }],
        vec![TensorId(1)],
        PlanLimits::default(),
    )
    .unwrap()
}

#[test]
fn packed_gemv_uses_the_borrowed_matrix_and_reports_dispatch() {
    let plan = plan(32, PackedWeightShape { rows: 2, cols: 32 });
    let input =
        OwnedTensor::from_vec(TensorShape::new(&[32]).unwrap(), vec![1f32; 32], 128).unwrap();

    for (format, bytes, selected) in [
        (
            QuantType::Q4_0,
            {
                let mut bytes = q4_row(0x99);
                bytes.extend_from_slice(&q4_row(0x88));
                bytes
            },
            "scalar.q4_0.matvec",
        ),
        (
            QuantType::Q8_0,
            {
                let mut bytes = q8_row(1);
                bytes.extend_from_slice(&q8_row(0));
                bytes
            },
            "scalar.q8_0.matvec",
        ),
    ] {
        let matrix = QuantizedMatrix::new(format, 2, 32, &bytes).unwrap();
        let execution = plan
            .execute_with_packed(
                std::slice::from_ref(&input),
                &[],
                std::slice::from_ref(&matrix),
                &KernelRegistry::new(),
            )
            .unwrap();
        let output = execution.output(0).unwrap();
        assert_eq!(output.metadata().shape().dimensions(), &[2]);
        assert_eq!(output.as_slice(), &[32.0, 0.0]);
        assert_eq!(execution.reports()[0].selected.id, selected);
    }
}

#[test]
fn plans_requiring_packed_weights_reject_plain_execution() {
    let plan = plan(32, PackedWeightShape { rows: 2, cols: 32 });
    let input =
        OwnedTensor::from_vec(TensorShape::new(&[32]).unwrap(), vec![1f32; 32], 128).unwrap();
    assert!(matches!(
        plan.execute(std::slice::from_ref(&input), &KernelRegistry::new())
            .unwrap_err(),
        RuntimeError::PackedWeightCount {
            expected: 1,
            actual: 0
        }
    ));
}

#[test]
fn borrowed_weight_shapes_are_checked_before_execution() {
    let plan = plan(32, PackedWeightShape { rows: 2, cols: 32 });
    let input =
        OwnedTensor::from_vec(TensorShape::new(&[32]).unwrap(), vec![1f32; 32], 128).unwrap();
    let bytes = q4_row(0x88);
    let wrong = QuantizedMatrix::new(QuantType::Q4_0, 1, 32, &bytes).unwrap();
    assert!(matches!(
        plan.execute_with_packed(
            std::slice::from_ref(&input),
            &[],
            std::slice::from_ref(&wrong),
            &KernelRegistry::new(),
        )
        .unwrap_err(),
        RuntimeError::PackedWeightShape { index: 0 }
    ));
}

#[test]
fn packed_nodes_are_validated_at_construction() {
    assert!(matches!(
        ExecutionPlan::new_with_packed_weights(
            &[TensorShape::new(&[16]).unwrap()],
            &[],
            &[PackedWeightShape { rows: 2, cols: 32 }],
            vec![Node {
                operator: Operator::QuantizedGemv { weight: 0 },
                inputs: vec![TensorId(0)],
            }],
            vec![],
            PlanLimits::default(),
        ),
        Err(RuntimeError::InvalidNode { node: 0, .. })
    ));
}

#[test]
fn packed_unquantized_gemv_accepts_unaligned_columns() {
    let plan = plan(3, PackedWeightShape { rows: 2, cols: 3 });
    let input =
        OwnedTensor::from_vec(TensorShape::new(&[3]).unwrap(), vec![2f32, -1., 0.5], 32).unwrap();
    let f32_bytes: Vec<u8> = [1f32, 2., 3., -1., 0.5, 4.]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let f16_bytes: Vec<u8> = [0x3C00u16, 0x4000, 0x4200, 0xBC00, 0x3800, 0x4400]
        .iter()
        .flat_map(|bits| bits.to_le_bytes())
        .collect();
    let bf16_bytes: Vec<u8> = [0x3F80u16, 0x4000, 0x4040, 0xBF80, 0x3F00, 0x4080]
        .iter()
        .flat_map(|bits| bits.to_le_bytes())
        .collect();
    for (format, bytes, selected) in [
        (QuantType::F32, f32_bytes, "scalar.f32.packed_matvec"),
        (QuantType::F16, f16_bytes, "scalar.f16.packed_matvec"),
        (QuantType::BF16, bf16_bytes, "scalar.bf16.packed_matvec"),
    ] {
        let matrix = QuantizedMatrix::new(format, 2, 3, &bytes).unwrap();
        let execution = plan
            .execute_with_packed(
                std::slice::from_ref(&input),
                &[],
                std::slice::from_ref(&matrix),
                &KernelRegistry::new(),
            )
            .unwrap();
        assert_eq!(execution.output(0).unwrap().as_slice(), &[1.5, -0.5]);
        assert_eq!(execution.reports()[0].selected.id, selected);
    }
}

#[test]
fn packed_matmul_projects_each_token_row_independently() {
    let plan = ExecutionPlan::new_with_packed_weights(
        &[TensorShape::new(&[2, 32]).unwrap()],
        &[],
        &[PackedWeightShape { rows: 2, cols: 32 }],
        vec![Node {
            operator: Operator::QuantizedMatmul { weight: 0 },
            inputs: vec![TensorId(0)],
        }],
        vec![TensorId(1)],
        PlanLimits::default(),
    )
    .unwrap();
    let mut values = vec![1f32; 32];
    values.extend(std::iter::repeat_n(2f32, 32));
    let input = OwnedTensor::from_vec(TensorShape::new(&[2, 32]).unwrap(), values, 256).unwrap();
    let mut bytes = q4_row(0x99);
    bytes.extend_from_slice(&q4_row(0x88));
    let matrix = QuantizedMatrix::new(QuantType::Q4_0, 2, 32, &bytes).unwrap();
    let execution = plan
        .execute_with_packed(
            std::slice::from_ref(&input),
            &[],
            std::slice::from_ref(&matrix),
            &KernelRegistry::new(),
        )
        .unwrap();
    let output = execution.output(0).unwrap();
    assert_eq!(output.metadata().shape().dimensions(), &[2, 2]);
    assert_eq!(output.as_slice(), &[32.0, 0.0, 64.0, 0.0]);
    assert_eq!(execution.reports()[0].selected.id, "scalar.q4_0.matmul");
}

#[test]
fn packed_session_reuses_borrowed_weights_and_clears_runs() {
    let plan = plan(32, PackedWeightShape { rows: 2, cols: 32 });
    let mut bytes = q4_row(0x99);
    bytes.extend_from_slice(&q4_row(0x88));
    let matrix = QuantizedMatrix::new(QuantType::Q4_0, 2, 32, &bytes).unwrap();
    let registry = KernelRegistry::new();

    let mut session = plan.create_packed_session(&registry, vec![matrix]).unwrap();
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(session.packed_weights().len(), 1);
    assert_eq!(session.output_count(), 0);

    let first =
        OwnedTensor::from_vec(TensorShape::new(&[32]).unwrap(), vec![1f32; 32], 128).unwrap();
    session.run(vec![first]).unwrap();
    assert_eq!(session.state(), SessionState::Completed);
    assert_eq!(session.output(0).unwrap().as_slice(), &[32., 0.]);
    assert_eq!(session.reports()[0].selected.id, "scalar.q4_0.matvec");
    assert_eq!(session.retained_payload_bytes(), 136);

    let second =
        OwnedTensor::from_vec(TensorShape::new(&[32]).unwrap(), vec![2f32; 32], 128).unwrap();
    session.run(vec![second]).unwrap();
    assert_eq!(session.output(0).unwrap().as_slice(), &[64., 0.]);

    session.reset();
    assert_eq!(session.state(), SessionState::Idle);
    assert_eq!(session.output_count(), 0);
    assert_eq!(session.retained_payload_bytes(), 0);
    assert_eq!(session.packed_weights().len(), 1);
}

#[test]
fn packed_session_rejects_incompatible_weights_at_construction() {
    let plan = plan(32, PackedWeightShape { rows: 2, cols: 32 });
    let bytes = q4_row(0x88);
    let wrong = QuantizedMatrix::new(QuantType::Q4_0, 1, 32, &bytes).unwrap();
    assert!(matches!(
        plan.create_packed_session(&KernelRegistry::new(), vec![wrong]),
        Err(RuntimeError::PackedWeightShape { index: 0 })
    ));
}
