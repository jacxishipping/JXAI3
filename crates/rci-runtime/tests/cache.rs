use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    ExecutionPlan, KvCache, KvCacheConfig, KvCacheError, Node, Operator, PlanLimits, RopeConfig,
    RopeLayout, RuntimeError, TensorId,
};
use rci_tensor::{OwnedTensor, TensorShape};

fn shape(dimensions: &[usize]) -> TensorShape {
    TensorShape::new(dimensions).unwrap()
}

fn cached_plan(context: u32) -> ExecutionPlan {
    ExecutionPlan::new(
        &[shape(&[1, 1, 2]), shape(&[1, 1, 2]), shape(&[1, 1, 2])],
        vec![Node {
            operator: Operator::CachedAttention {
                scale: 0.5,
                context_length: context,
                layer: 0,
            },
            inputs: vec![TensorId(0), TensorId(1), TensorId(2)],
        }],
        vec![TensorId(3)],
        PlanLimits::default(),
    )
    .unwrap()
}

fn cache(max_context: usize) -> KvCache {
    KvCache::new(KvCacheConfig::new(max_context, 1, 2, 1).unwrap(), 1024).unwrap()
}

fn tensor(values: &[f32]) -> OwnedTensor<f32> {
    OwnedTensor::from_vec(shape(&[1, 1, 2]), values.to_vec(), 64).unwrap()
}

#[test]
fn cached_attention_appends_then_attends_over_the_growing_prefix() {
    let plan = cached_plan(2);
    let mut cache = cache(2);
    let registry = KernelRegistry::new();

    let zero = tensor(&[0., 0.]);
    let v1 = tensor(&[1., 2.]);
    let inputs = [tensor(&[0., 0.]), tensor(&[0., 0.]), v1];
    let execution = plan
        .execute_with_cache(&inputs, &[], &[], &mut cache, &registry)
        .unwrap();
    assert_eq!(execution.output(0).unwrap().as_slice(), &[1., 2.]);
    assert_eq!(
        execution.reports()[0].selected.id,
        "scalar.f32.causal_attention"
    );
    assert_eq!(cache.position(), 1);
    assert_eq!(
        cache.layer_values(0).unwrap().as_contiguous_slice(),
        Some(&[1., 2.][..])
    );

    let v2 = tensor(&[3., 4.]);
    let inputs = [tensor(&[0., 0.]), zero, v2];
    let execution = plan
        .execute_with_cache(&inputs, &[], &[], &mut cache, &registry)
        .unwrap();
    assert_eq!(execution.output(0).unwrap().as_slice(), &[2., 3.]);
    assert_eq!(cache.position(), 2);
    assert_eq!(cache.used_bytes(), 32);
}

#[test]
fn cached_attention_requires_a_cache_and_rejects_plain_execution() {
    let plan = cached_plan(1);
    let zero = tensor(&[0., 0.]);
    let inputs = [tensor(&[0., 0.]), tensor(&[0., 0.]), zero];
    assert!(matches!(
        plan.execute(&inputs, &KernelRegistry::new()).unwrap_err(),
        RuntimeError::MissingCache { node: 0 }
    ));
}

#[test]
fn failed_cached_execution_aborts_staged_rows() {
    let plan = ExecutionPlan::new(
        &[shape(&[1, 1, 2]), shape(&[1, 1, 2]), shape(&[1, 1, 2])],
        vec![
            Node {
                operator: Operator::CachedAttention {
                    scale: 0.5,
                    context_length: 2,
                    layer: 0,
                },
                inputs: vec![TensorId(0), TensorId(1), TensorId(2)],
            },
            Node {
                operator: Operator::CachedAttention {
                    scale: 0.5,
                    context_length: 2,
                    layer: 0,
                },
                inputs: vec![TensorId(0), TensorId(1), TensorId(2)],
            },
        ],
        vec![TensorId(4)],
        PlanLimits::default(),
    )
    .unwrap();
    let mut cache = cache(2);
    let zero = tensor(&[0., 0.]);
    let inputs = [tensor(&[0., 0.]), tensor(&[0., 0.]), zero];
    assert!(matches!(
        plan.execute_with_cache(&inputs, &[], &[], &mut cache, &KernelRegistry::new())
            .unwrap_err(),
        RuntimeError::Cache(KvCacheError::DuplicateStage { layer: 0 })
    ));
    assert_eq!(cache.position(), 0);
    assert!(!cache.has_staged());
    assert_eq!(
        cache.layer_keys(0).unwrap().as_contiguous_slice(),
        Some(&[][..])
    );
}

#[test]
fn cache_capacity_and_shape_are_checked_before_staging() {
    let plan = cached_plan(1);
    let registry = KernelRegistry::new();
    let inputs = [tensor(&[0., 0.]), tensor(&[0., 0.]), tensor(&[0., 0.])];
    let mut cache = cache(1);
    plan.execute_with_cache(&inputs, &[], &[], &mut cache, &registry)
        .unwrap();
    assert_eq!(cache.position(), 1);
    assert!(matches!(
        plan.execute_with_cache(&inputs, &[], &[], &mut cache, &registry)
            .unwrap_err(),
        RuntimeError::InvalidCache {
            node: 0,
            reason: "cache capacity would be exceeded"
        }
    ));
    assert_eq!(cache.position(), 1);

    let mut wrong = KvCache::new(KvCacheConfig::new(1, 2, 2, 1).unwrap(), 1024).unwrap();
    assert!(matches!(
        plan.execute_with_cache(&inputs, &[], &[], &mut wrong, &registry)
            .unwrap_err(),
        RuntimeError::InvalidCache {
            node: 0,
            reason: "Q/K/V shapes do not match the cache"
        }
    ));
    assert_eq!(wrong.position(), 0);
}

#[test]
fn busy_cache_is_rejected_before_execution() {
    let plan = cached_plan(1);
    let mut cache = cache(1);
    let row = tensor(&[1., 2.]);
    cache.stage(0, &row.view(), &row.view()).unwrap();
    let zero = tensor(&[0., 0.]);
    let inputs = [tensor(&[0., 0.]), tensor(&[0., 0.]), zero];
    assert!(matches!(
        plan.execute_with_cache(&inputs, &[], &[], &mut cache, &KernelRegistry::new())
            .unwrap_err(),
        RuntimeError::CacheBusy
    ));
    assert!(cache.has_staged());
    assert_eq!(cache.position(), 0);
}

#[test]
fn plan_must_stage_every_layer_of_a_multi_layer_cache() {
    let plan = cached_plan(1);
    let mut cache = KvCache::new(KvCacheConfig::new(1, 1, 2, 2).unwrap(), 1024).unwrap();
    let inputs = [tensor(&[0., 0.]), tensor(&[0., 0.]), tensor(&[0., 0.])];
    assert!(matches!(
        plan.execute_with_cache(&inputs, &[], &[], &mut cache, &KernelRegistry::new())
            .unwrap_err(),
        RuntimeError::InvalidCache {
            node: 0,
            reason: "plan must stage every KV cache layer"
        }
    ));
    assert_eq!(cache.position(), 0);
    assert!(!cache.has_staged());
}

fn rope(start: Option<u32>, context: u32) -> ExecutionPlan {
    let config = RopeConfig::new(2, 10_000., 1., context, RopeLayout::Interleaved).unwrap();
    let (operator, inputs) = match start {
        Some(start) => (
            Operator::Rope {
                config,
                start_position: start,
            },
            vec![TensorId(0)],
        ),
        None => (Operator::CachedRope { config }, vec![TensorId(0)]),
    };
    ExecutionPlan::new(
        &[shape(&[1, 1, 2])],
        vec![Node { operator, inputs }],
        vec![TensorId(1)],
        PlanLimits::default(),
    )
    .unwrap()
}

#[test]
fn cached_rope_uses_the_cache_position() {
    let cached = rope(None, 2);
    let explicit0 = rope(Some(0), 2);
    let explicit1 = rope(Some(1), 2);
    let mut cache = cache(2);
    let registry = KernelRegistry::new();
    let q = tensor(&[1., 2.]);
    let inputs = [q];
    for (start, expected_plan) in [(0, &explicit0), (1, &explicit1)] {
        if start == 1 {
            let advance = tensor(&[0., 0.]);
            cache.append(&[advance.view()], &[advance.view()]).unwrap();
        }
        assert_eq!(cache.position(), start);
        let actual = cached
            .execute_with_cache(&inputs, &[], &[], &mut cache, &registry)
            .unwrap();
        let expected = expected_plan.execute(&inputs, &registry).unwrap();
        assert_eq!(
            actual.output(0).unwrap().as_slice(),
            expected.output(0).unwrap().as_slice()
        );
    }
}

#[test]
fn cached_rope_requires_a_cache() {
    let cached = rope(None, 1);
    let inputs = [tensor(&[1., 2.])];
    assert!(matches!(
        cached.execute(&inputs, &KernelRegistry::new()).unwrap_err(),
        RuntimeError::MissingCache { node: 0 }
    ));
}

#[test]
fn flatten_view_copies_elements_to_rank_one() {
    let plan = ExecutionPlan::new(
        &[shape(&[1, 3])],
        vec![Node {
            operator: Operator::Flatten,
            inputs: vec![TensorId(0)],
        }],
        vec![TensorId(1)],
        PlanLimits::default(),
    )
    .unwrap();
    let input = OwnedTensor::from_vec(shape(&[1, 3]), vec![1., 2., 3.], 64).unwrap();
    let execution = plan
        .execute(std::slice::from_ref(&input), &KernelRegistry::new())
        .unwrap();
    assert_eq!(execution.output(0).unwrap().as_slice(), &[1., 2., 3.]);
}
