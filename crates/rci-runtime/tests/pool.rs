use rci_kernels::registry::{KernelRegistry, Threading};
use rci_quant::{OwnedQuantizedMatrix, QuantType};
use rci_runtime::{
    ExecutionPlan, Node, Operator, PackedWeightShape, PlanLimits, PoolConfig, PoolError,
    RuntimeError, TensorId, WorkerPool,
};
use rci_tensor::{OwnedTensor, TensorShape};
use std::sync::Arc;
fn plan() -> Arc<ExecutionPlan> {
    Arc::new(
        ExecutionPlan::new(
            &[TensorShape::new(&[2]).unwrap()],
            vec![Node {
                operator: Operator::Scale { factor: 3. },
                inputs: vec![TensorId(0)],
            }],
            vec![TensorId(0), TensorId(1), TensorId(1)],
            PlanLimits {
                max_payload_bytes: 16,
                ..PlanLimits::default()
            },
        )
        .unwrap(),
    )
}
fn inputs(i: usize) -> Vec<OwnedTensor<f32>> {
    vec![OwnedTensor::from_vec(TensorShape::new(&[2]).unwrap(), vec![i as f32, 2.], 8).unwrap()]
}
#[test]
fn explicit_configuration_is_validated_before_spawn() {
    for config in [
        PoolConfig {
            workers: 0,
            queue_capacity: 1,
            max_payload_bytes: 512 * 1024 * 1024,
        },
        PoolConfig {
            workers: 65,
            queue_capacity: 1,
            max_payload_bytes: 512 * 1024 * 1024,
        },
        PoolConfig {
            workers: 1,
            queue_capacity: 0,
            max_payload_bytes: 512 * 1024 * 1024,
        },
        PoolConfig {
            workers: 1,
            queue_capacity: 1025,
            max_payload_bytes: 512 * 1024 * 1024,
        },
    ] {
        assert!(matches!(
            WorkerPool::new(config),
            Err(PoolError::InvalidConfig)
        ));
    }
}
#[test]
fn requests_match_direct_results_with_one_two_and_four_workers() {
    let plan = plan();
    let registry = Arc::new(KernelRegistry::new());
    for workers in [1, 2, 4] {
        let pool = WorkerPool::new(PoolConfig {
            workers,
            queue_capacity: 32,
            max_payload_bytes: 512 * 1024 * 1024,
        })
        .unwrap();
        assert_eq!(pool.config().workers, workers);
        let mut jobs = Vec::new();
        for i in 0..32 {
            jobs.push((
                i,
                pool.try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs(i))
                    .unwrap(),
            ));
        }
        // Observation order differs from submission order without mixing results.
        for (i, job) in jobs.into_iter().rev() {
            let result = job.wait().unwrap();
            let input = inputs(i);
            let direct = plan.execute(&input, &registry).unwrap();
            assert_eq!(
                result.output(1).unwrap().as_slice(),
                direct.output(1).unwrap().as_slice()
            );
            assert_eq!(result.output(0).unwrap().as_slice(), &[i as f32, 2.]);
            assert!(std::ptr::eq(
                result.output(1).unwrap(),
                result.output(2).unwrap()
            ));
            assert_eq!(
                result.retained_payload_bytes(),
                direct.retained_payload_bytes()
            );
            assert_eq!(result.output_count(), 3);
            assert!(result.output(3).is_none());
            assert_eq!(result.reports()[0].selected.id, "scalar.f32.scale");
            assert_eq!(
                result.reports()[0].selected.threading,
                Threading::SingleThreaded
            );
        }
    }
}
#[test]
fn invalid_request_does_not_poison_the_next_request() {
    let plan = plan();
    let registry = Arc::new(KernelRegistry::new());
    let pool = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 2,
        max_payload_bytes: 512 * 1024 * 1024,
    })
    .unwrap();
    assert!(matches!(
        pool.try_submit(Arc::clone(&plan), Arc::clone(&registry), vec![]),
        Err(PoolError::Execution(RuntimeError::InputCount { .. }))
    ));
    let good = pool.try_submit(plan, registry, inputs(7)).unwrap();
    assert_eq!(
        good.wait().unwrap().output(1).unwrap().as_slice(),
        &[21., 6.]
    );
}
#[test]
fn results_outlive_pool_and_shared_execution_resources() {
    let plan = plan();
    let registry = Arc::new(KernelRegistry::new());
    let pool = WorkerPool::new(PoolConfig {
        workers: 2,
        queue_capacity: 4,
        max_payload_bytes: 512 * 1024 * 1024,
    })
    .unwrap();
    let job = pool
        .try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs(8))
        .unwrap();
    let abandoned = pool
        .try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs(1))
        .unwrap();
    drop(abandoned);
    drop(plan);
    drop(registry);
    drop(pool); // Accepted jobs complete even before wait() is called.
    let result = job.wait().unwrap();
    assert_eq!(result.output(1).unwrap().as_slice(), &[24., 6.]);
    assert_eq!(result.output(0).unwrap().as_slice(), &[8., 2.]);
}
#[test]
fn creating_and_dropping_pools_releases_shared_resources() {
    let plan = plan();
    let registry = Arc::new(KernelRegistry::new());
    for i in 0..20 {
        let pool = WorkerPool::new(PoolConfig {
            workers: 2,
            queue_capacity: 1,
            max_payload_bytes: 512 * 1024 * 1024,
        })
        .unwrap();
        let job = pool
            .try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs(i))
            .unwrap();
        drop(job);
        drop(pool);
        assert_eq!(Arc::strong_count(&plan), 1);
        assert_eq!(Arc::strong_count(&registry), 1);
    }
}

fn tight_plan(limit: u64) -> Arc<ExecutionPlan> {
    Arc::new(
        ExecutionPlan::new(
            &[TensorShape::new(&[2]).unwrap()],
            vec![Node {
                operator: Operator::Scale { factor: 3. },
                inputs: vec![TensorId(0)],
            }],
            vec![TensorId(1)],
            PlanLimits {
                max_payload_bytes: limit,
                ..PlanLimits::default()
            },
        )
        .unwrap(),
    )
}
#[test]
fn completed_results_hold_budget_until_drop_and_success_shrinks_reservation() {
    let pool = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 2,
        max_payload_bytes: 24,
    })
    .unwrap();
    let plan = tight_plan(24);
    let registry = Arc::new(KernelRegistry::new());
    let result = pool
        .try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs(1))
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(pool.reserved_payload_bytes(), 16);
    assert!(matches!(
        pool.try_submit(Arc::clone(&plan), Arc::clone(&registry), inputs(2)),
        Err(PoolError::PayloadBudgetExceeded)
    ));
    drop(result);
    assert_eq!(pool.reserved_payload_bytes(), 0);
    drop(
        pool.try_submit(plan, registry, inputs(3))
            .unwrap()
            .wait()
            .unwrap(),
    );
    assert_eq!(pool.reserved_payload_bytes(), 0);
}
#[test]
fn oversized_inputs_fail_before_queueing_or_reserving() {
    let pool = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 1,
        max_payload_bytes: 16,
    })
    .unwrap();
    let mut data = Vec::with_capacity(32);
    data.extend([1f32, 2.]);
    let inputs = vec![OwnedTensor::from_vec(TensorShape::new(&[2]).unwrap(), data, 128).unwrap()];
    assert!(matches!(
        pool.try_submit(tight_plan(16), Arc::new(KernelRegistry::new()), inputs),
        Err(PoolError::Execution(RuntimeError::LimitExceeded(_)))
    ));
    assert_eq!(pool.reserved_payload_bytes(), 0);
}
#[test]
fn zero_budget_supports_empty_requests_only() {
    let pool = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 2,
        max_payload_bytes: 0,
    })
    .unwrap();
    let registry = Arc::new(KernelRegistry::new());
    assert!(matches!(
        pool.try_submit(tight_plan(16), Arc::clone(&registry), inputs(1)),
        Err(PoolError::PayloadBudgetExceeded)
    ));
    let plan = Arc::new(
        ExecutionPlan::new(
            &[],
            vec![],
            vec![],
            PlanLimits {
                max_payload_bytes: 0,
                ..PlanLimits::default()
            },
        )
        .unwrap(),
    );
    let result = pool
        .try_submit(plan, registry, vec![])
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(result.retained_payload_bytes(), 0);
    assert_eq!(pool.reserved_payload_bytes(), 0);
}

fn packed_plan() -> Arc<ExecutionPlan> {
    Arc::new(
        ExecutionPlan::new_with_packed_weights(
            &[TensorShape::new(&[32]).unwrap()],
            &[],
            &[PackedWeightShape { rows: 2, cols: 32 }],
            vec![Node {
                operator: Operator::QuantizedGemv { weight: 0 },
                inputs: vec![TensorId(0)],
            }],
            vec![TensorId(1)],
            PlanLimits {
                max_payload_bytes: 1024,
                ..PlanLimits::default()
            },
        )
        .unwrap(),
    )
}

fn packed_bytes(first: u8, second: u8) -> Vec<u8> {
    let mut bytes = Vec::new();
    for value in [first, second] {
        bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
        bytes.extend_from_slice(&[value; 16]);
    }
    bytes
}

#[test]
fn packed_requests_reuse_owned_weights_and_match_direct_execution() {
    let plan = packed_plan();
    let registry = Arc::new(KernelRegistry::new());
    let pool = WorkerPool::new(PoolConfig {
        workers: 2,
        queue_capacity: 8,
        max_payload_bytes: 512 * 1024 * 1024,
    })
    .unwrap();
    let mut handles = Vec::new();
    for i in 1..=4 {
        let packed = vec![
            OwnedQuantizedMatrix::new(QuantType::Q4_0, 2, 32, packed_bytes(0x99, 0x88)).unwrap(),
        ];
        let input = vec![
            OwnedTensor::from_vec(TensorShape::new(&[32]).unwrap(), vec![i as f32; 32], 256)
                .unwrap(),
        ];
        handles.push((
            i,
            pool.try_submit_packed(Arc::clone(&plan), Arc::clone(&registry), input, packed)
                .unwrap(),
        ));
    }
    for (i, handle) in handles {
        let result = handle.wait().unwrap();
        assert_eq!(
            result.output(0).unwrap().as_slice(),
            &[32.0 * i as f32, 0.0]
        );
        assert_eq!(result.reports()[0].selected.id, "scalar.q4_0.matvec");
    }
}

#[test]
fn packed_requests_reject_shape_mismatches_before_admission() {
    let plan = packed_plan();
    let registry = Arc::new(KernelRegistry::new());
    let pool = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 4,
        max_payload_bytes: 512 * 1024 * 1024,
    })
    .unwrap();
    let input =
        vec![OwnedTensor::from_vec(TensorShape::new(&[32]).unwrap(), vec![1f32; 32], 256).unwrap()];
    let wrong = vec![
        OwnedQuantizedMatrix::new(
            QuantType::Q4_0,
            1,
            32,
            packed_bytes(0x88, 0x88)[..18].to_vec(),
        )
        .unwrap(),
    ];
    assert!(matches!(
        pool.try_submit_packed(plan, registry, input, wrong),
        Err(PoolError::Execution(RuntimeError::PackedWeightShape {
            index: 0
        }))
    ));
    assert_eq!(pool.reserved_payload_bytes(), 0);
}
