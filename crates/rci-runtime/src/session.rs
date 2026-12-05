use crate::{
    ExecutionPlan, ExecutionStorage, QuantizedMatrix, RuntimeError, TokenInput, WorkerConfig,
};
use rci_kernels::registry::{KernelRegistry, SelectionReport};
use rci_tensor::OwnedTensor;

/// Synchronous observable states. A failed run has no retained results. Reset
/// returns to Idle; either Completed or Failed may start another run directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionState {
    Idle,
    Completed,
    Failed,
}

/// Request-owned inputs and results for a borrowed immutable plan/registry.
/// `run` consumes its input tensors, validates them, then executes synchronously.
/// A new run first releases prior state. Failure drops supplied inputs and any
/// partial results and leaves Failed with no outputs or reports. Numerical NaNs
/// follow the kernel contracts and do not themselves imply a failed run.
///
/// ```
/// use rci_runtime::{ExecutionPlan, Node, Operator, PlanLimits, SessionState, TensorId};
/// use rci_tensor::{OwnedTensor, TensorShape};
/// use rci_kernels::registry::KernelRegistry;
/// let shape = TensorShape::new(&[2])?;
/// let plan = ExecutionPlan::new(&[shape.clone()], vec![Node {
///     operator: Operator::Scale { factor: 2. }, inputs: vec![TensorId(0)],
/// }], vec![TensorId(1)], PlanLimits::default())?;
/// let registry = KernelRegistry::new();
/// let mut session = plan.create_session(&registry);
/// session.run(vec![OwnedTensor::from_vec(shape, vec![3f32, 4.], 8)?])?;
/// assert_eq!(session.output(0).unwrap().as_slice(), &[6., 8.]);
/// session.reset();
/// assert_eq!(session.state(), SessionState::Idle);
/// assert!(session.output(0).is_none());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Output references prevent reset, rerun or destruction while still borrowed:
///
/// ```compile_fail
/// use rci_runtime::{ExecutionPlan, PlanLimits, TensorId};
/// use rci_tensor::{OwnedTensor, TensorShape};
/// use rci_kernels::registry::KernelRegistry;
/// let shape = TensorShape::new(&[1]).unwrap();
/// let plan = ExecutionPlan::new(&[shape.clone()], vec![], vec![TensorId(0)], PlanLimits::default()).unwrap();
/// let registry = KernelRegistry::new();
/// let mut session = plan.create_session(&registry);
/// session.run(vec![OwnedTensor::from_vec(shape, vec![1f32], 4).unwrap()]).unwrap();
/// let result = session.output(0).unwrap();
/// session.reset();
/// assert_eq!(result.as_slice(), &[1.]);
/// ```
pub struct Session<'a> {
    plan: &'a ExecutionPlan,
    registry: &'a KernelRegistry,
    inputs: Vec<OwnedTensor<f32>>,
    tokens: Vec<TokenInput>,
    storage: Option<ExecutionStorage>,
    state: SessionState,
    config: WorkerConfig,
}
impl<'a> Session<'a> {
    pub(crate) fn new(
        plan: &'a ExecutionPlan,
        registry: &'a KernelRegistry,
        config: WorkerConfig,
    ) -> Self {
        Self {
            plan,
            registry,
            inputs: Vec::new(),
            tokens: Vec::new(),
            storage: None,
            state: SessionState::Idle,
            config,
        }
    }
    pub fn run(&mut self, inputs: Vec<OwnedTensor<f32>>) -> Result<(), RuntimeError> {
        self.run_with_tokens(inputs, Vec::new())
    }
    pub fn run_with_tokens(
        &mut self,
        inputs: Vec<OwnedTensor<f32>>,
        tokens: Vec<TokenInput>,
    ) -> Result<(), RuntimeError> {
        self.reset();
        // Set failure state before fallible execution so no previous successful
        // result survives an error. No self-referential borrows are stored.
        self.state = SessionState::Failed;
        let storage = self
            .plan
            .execute_storage(&inputs, &tokens, &[], self.registry)?;
        self.inputs = inputs;
        self.tokens = tokens;
        self.storage = Some(storage);
        self.state = SessionState::Completed;
        Ok(())
    }
    /// Drop all per-run inputs, slots and reports, including container capacity.
    /// The immutable plan and registry stay borrowed for another run.
    pub fn reset(&mut self) {
        self.storage = None;
        self.inputs = Vec::new();
        self.tokens = Vec::new();
        self.state = SessionState::Idle;
    }
    pub fn token_inputs(&self) -> &[TokenInput] {
        &self.tokens
    }
    pub fn worker_config(&self) -> WorkerConfig {
        self.config
    }
    pub fn state(&self) -> SessionState {
        self.state
    }
    pub fn output(&self, index: usize) -> Option<&OwnedTensor<f32>> {
        self.storage.as_ref()?.output(&self.inputs, index)
    }
    pub fn output_count(&self) -> usize {
        self.storage
            .as_ref()
            .map_or(0, |s| s.output_locations.len())
    }
    pub fn reports(&self) -> &[SelectionReport] {
        self.storage.as_ref().map_or(&[], |s| s.reports.as_slice())
    }
    /// Actual retained input and slot Vec capacity, excluding metadata/reports.
    pub fn retained_payload_bytes(&self) -> u64 {
        self.storage
            .as_ref()
            .map_or(0, |s| s.retained_payload_bytes)
    }
}

/// Session-owned request state for a plan whose packed weights are borrowed.
///
/// The plan and registry are borrowed for the session lifetime; the packed
/// matrices are validated once at construction and borrowed for `'w`. Run
/// inputs and results have the same ownership and failure semantics as
/// [`Session`], but execution uses the stored packed matrices instead of
/// requiring them at every call.
pub struct PackedSession<'a, 'w> {
    plan: &'a ExecutionPlan,
    registry: &'a KernelRegistry,
    packed: Vec<QuantizedMatrix<'w>>,
    inputs: Vec<OwnedTensor<f32>>,
    tokens: Vec<TokenInput>,
    storage: Option<ExecutionStorage>,
    state: SessionState,
    config: WorkerConfig,
}
impl<'a, 'w> PackedSession<'a, 'w> {
    pub(crate) fn new(
        plan: &'a ExecutionPlan,
        registry: &'a KernelRegistry,
        packed: Vec<QuantizedMatrix<'w>>,
        config: WorkerConfig,
    ) -> Result<Self, RuntimeError> {
        plan.validate_packed(&packed)?;
        Ok(Self {
            plan,
            registry,
            packed,
            inputs: Vec::new(),
            tokens: Vec::new(),
            storage: None,
            state: SessionState::Idle,
            config,
        })
    }
    pub fn run(&mut self, inputs: Vec<OwnedTensor<f32>>) -> Result<(), RuntimeError> {
        self.run_with_tokens(inputs, Vec::new())
    }
    /// Run with separate owned u32 token buffers under the same reset and
    /// failure semantics as [`Session::run_with_tokens`].
    pub fn run_with_tokens(
        &mut self,
        inputs: Vec<OwnedTensor<f32>>,
        tokens: Vec<TokenInput>,
    ) -> Result<(), RuntimeError> {
        self.reset();
        self.state = SessionState::Failed;
        let storage = self
            .plan
            .execute_storage(&inputs, &tokens, &self.packed, self.registry)?;
        self.inputs = inputs;
        self.tokens = tokens;
        self.storage = Some(storage);
        self.state = SessionState::Completed;
        Ok(())
    }
    /// Drop per-run inputs, slots and reports while retaining borrows and packed
    /// weights.
    pub fn reset(&mut self) {
        self.storage = None;
        self.inputs = Vec::new();
        self.tokens = Vec::new();
        self.state = SessionState::Idle;
    }
    pub fn packed_weights(&self) -> &[QuantizedMatrix<'w>] {
        &self.packed
    }
    pub fn token_inputs(&self) -> &[TokenInput] {
        &self.tokens
    }
    pub fn worker_config(&self) -> WorkerConfig {
        self.config
    }
    pub fn state(&self) -> SessionState {
        self.state
    }
    pub fn output(&self, index: usize) -> Option<&OwnedTensor<f32>> {
        self.storage.as_ref()?.output(&self.inputs, index)
    }
    pub fn output_count(&self) -> usize {
        self.storage
            .as_ref()
            .map_or(0, |s| s.output_locations.len())
    }
    pub fn reports(&self) -> &[SelectionReport] {
        self.storage.as_ref().map_or(&[], |s| s.reports.as_slice())
    }
    pub fn retained_payload_bytes(&self) -> u64 {
        self.storage
            .as_ref()
            .map_or(0, |s| s.retained_payload_bytes)
    }
}
