//! Bounded request-level parallelism. Operators within each request stay serial.
use crate::{ExecutionPlan, ExecutionStorage, RuntimeError, TokenInput};
use rci_kernels::registry::{KernelRegistry, SelectionReport};
use rci_quant::OwnedQuantizedMatrix;
use rci_tensor::OwnedTensor;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

type Task = Box<dyn FnOnce() + Send + 'static>;

/// Explicit resource counts, independent of the direct execution worker policy.
/// At most 64 workers and 1024 queued requests are supported. Queue capacity
/// excludes requests already running and caller-retained completed results.
#[derive(Debug, Clone, Copy)]
pub struct PoolConfig {
    pub workers: usize,
    pub queue_capacity: usize,
    /// Maximum reserved payload across queued/active requests and held results.
    pub max_payload_bytes: u64,
}
#[derive(Debug)]
pub enum PoolError {
    InvalidConfig,
    PayloadBudgetExceeded,
    Spawn(std::io::Error),
    QueueFull,
    Disconnected,
    WorkerPanicked,
    Execution(RuntimeError),
}
impl std::fmt::Display for PoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig => {
                write!(f, "pool requires 1..=64 workers and 1..=1024 queue slots")
            }
            Self::PayloadBudgetExceeded => write!(f, "pool payload reservation budget exceeded"),
            Self::Spawn(e) => write!(f, "cannot spawn runtime worker: {e}"),
            Self::QueueFull => write!(f, "runtime request queue is full"),
            Self::Disconnected => write!(f, "runtime worker or result channel disconnected"),
            Self::WorkerPanicked => write!(f, "runtime request panicked"),
            Self::Execution(e) => write!(f, "runtime request: {e}"),
        }
    }
}
impl std::error::Error for PoolError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spawn(e) => Some(e),
            Self::Execution(e) => Some(e),
            _ => None,
        }
    }
}

/// Fixed worker threads and a bounded FIFO channel. Submission never waits for
/// space. Dropping the pool drains accepted requests and joins all workers; it
/// can block until execution finishes. There is no cancellation or nested pool.
/// Panics unwinding within a request become a result error; allocation aborts
/// and panic=abort builds cannot be recovered this way.
pub struct WorkerPool {
    sender: Option<mpsc::SyncSender<Task>>,
    workers: Vec<JoinHandle<()>>,
    config: PoolConfig,
    budget: Arc<Budget>,
}
impl WorkerPool {
    pub fn new(config: PoolConfig) -> Result<Self, PoolError> {
        if !(1..=64).contains(&config.workers) || !(1..=1024).contains(&config.queue_capacity) {
            return Err(PoolError::InvalidConfig);
        }
        let (sender, receiver) = mpsc::sync_channel::<Task>(config.queue_capacity);
        let receiver = Arc::new(Mutex::new(receiver));
        let mut pool = Self {
            sender: Some(sender),
            workers: Vec::new(),
            config,
            budget: Arc::new(Budget {
                reserved: AtomicU64::new(0),
                limit: config.max_payload_bytes,
            }),
        };
        for index in 0..config.workers {
            let receiver = Arc::clone(&receiver);
            let worker = thread::Builder::new()
                .name(format!("rci-worker-{index}"))
                .spawn(move || {
                    loop {
                        // Receive serializes queue access only; the guard is released
                        // before task execution so workers execute concurrently.
                        let next = receiver.lock().expect("worker queue lock").recv();
                        match next {
                            Ok(task) => task(),
                            Err(_) => break,
                        }
                    }
                })
                .map_err(PoolError::Spawn)?;
            pool.workers.push(worker);
        }
        Ok(pool)
    }
    pub fn config(&self) -> PoolConfig {
        self.config
    }
    /// Current payload reservations, including completed results not yet dropped.
    pub fn reserved_payload_bytes(&self) -> u64 {
        self.budget.reserved.load(Ordering::Acquire)
    }
    /// Move inputs into an independent request. On rejection they are dropped;
    /// on success they live until the returned result or abandoned job drops.
    /// Shared plan/registry Arcs remain alive through execution. Per-plan payload
    /// limits still apply. Admission reserves the entire per-plan payload limit
    /// until execution succeeds, then retains only actual result capacity.
    pub fn try_submit(
        &self,
        plan: Arc<ExecutionPlan>,
        registry: Arc<KernelRegistry>,
        inputs: Vec<OwnedTensor<f32>>,
    ) -> Result<JobHandle, PoolError> {
        self.try_submit_with_tokens(plan, registry, inputs, Vec::new())
    }
    /// Submit separate owned u32 token buffers under the same payload lease.
    pub fn try_submit_with_tokens(
        &self,
        plan: Arc<ExecutionPlan>,
        registry: Arc<KernelRegistry>,
        inputs: Vec<OwnedTensor<f32>>,
        tokens: Vec<TokenInput>,
    ) -> Result<JobHandle, PoolError> {
        plan.validate_inputs(&inputs, &tokens)
            .map_err(PoolError::Execution)?;
        let lease = Lease::acquire(Arc::clone(&self.budget), plan.limits.max_payload_bytes)?;
        let (sender, receiver) = mpsc::sync_channel(1);
        let task = Box::new(move || {
            let result = catch_request(|| {
                let storage = plan
                    .execute_storage(&inputs, &tokens, &[], &registry)
                    .map_err(PoolError::Execution)?;
                let mut lease = lease;
                lease.shrink(storage.retained_payload_bytes);
                Ok(OwnedExecution {
                    inputs,
                    tokens,
                    storage,
                    _lease: lease,
                })
            });
            // An abandoned handle releases its results rather than blocking a worker.
            let _ = sender.send(result);
        });
        self.enqueue(task)?;
        Ok(JobHandle { receiver })
    }
    /// Submit a request that borrows packed weights from owned byte buffers.
    ///
    /// Shapes are validated before enqueue; the matrices move into the request
    /// and are released with the result. Packed bytes are not charged to
    /// `max_payload_bytes`, so callers sharing many jobs should reserve them
    /// outside the pool budget.
    pub fn try_submit_packed(
        &self,
        plan: Arc<ExecutionPlan>,
        registry: Arc<KernelRegistry>,
        inputs: Vec<OwnedTensor<f32>>,
        packed: Vec<OwnedQuantizedMatrix>,
    ) -> Result<JobHandle, PoolError> {
        self.try_submit_packed_with_tokens(plan, registry, inputs, packed, Vec::new())
    }
    /// Submit packed weights together with separate owned u32 token buffers.
    pub fn try_submit_packed_with_tokens(
        &self,
        plan: Arc<ExecutionPlan>,
        registry: Arc<KernelRegistry>,
        inputs: Vec<OwnedTensor<f32>>,
        packed: Vec<OwnedQuantizedMatrix>,
        tokens: Vec<TokenInput>,
    ) -> Result<JobHandle, PoolError> {
        plan.validate_inputs(&inputs, &tokens)
            .map_err(PoolError::Execution)?;
        let borrowed: Vec<_> = packed.iter().map(OwnedQuantizedMatrix::as_matrix).collect();
        plan.validate_packed(&borrowed)
            .map_err(PoolError::Execution)?;
        let lease = Lease::acquire(Arc::clone(&self.budget), plan.limits.max_payload_bytes)?;
        let (sender, receiver) = mpsc::sync_channel(1);
        let task = Box::new(move || {
            let result = catch_request(|| {
                let borrowed: Vec<_> = packed.iter().map(OwnedQuantizedMatrix::as_matrix).collect();
                let storage = plan
                    .execute_storage(&inputs, &tokens, &borrowed, &registry)
                    .map_err(PoolError::Execution)?;
                let mut lease = lease;
                lease.shrink(storage.retained_payload_bytes);
                Ok(OwnedExecution {
                    inputs,
                    tokens,
                    storage,
                    _lease: lease,
                })
            });
            let _ = sender.send(result);
        });
        self.enqueue(task)?;
        Ok(JobHandle { receiver })
    }
    fn enqueue(&self, task: Task) -> Result<(), PoolError> {
        self.sender
            .as_ref()
            .ok_or(PoolError::Disconnected)?
            .try_send(task)
            .map_err(|e| match e {
                mpsc::TrySendError::Full(_) => PoolError::QueueFull,
                mpsc::TrySendError::Disconnected(_) => PoolError::Disconnected,
            })
    }
}
#[derive(Debug)]
struct Budget {
    reserved: AtomicU64,
    limit: u64,
}
#[derive(Debug)]
struct Lease {
    budget: Arc<Budget>,
    bytes: u64,
}
impl Lease {
    fn acquire(budget: Arc<Budget>, bytes: u64) -> Result<Self, PoolError> {
        budget
            .reserved
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(bytes).filter(|&n| n <= budget.limit)
            })
            .map_err(|_| PoolError::PayloadBudgetExceeded)?;
        Ok(Self { budget, bytes })
    }
    fn shrink(&mut self, bytes: u64) {
        assert!(
            bytes <= self.bytes,
            "execution respects its plan payload limit"
        );
        self.budget
            .reserved
            .fetch_sub(self.bytes - bytes, Ordering::AcqRel);
        self.bytes = bytes;
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.budget.reserved.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

fn catch_request<T>(request: impl FnOnce() -> Result<T, PoolError>) -> Result<T, PoolError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(request))
        .unwrap_or(Err(PoolError::WorkerPanicked))
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.sender.take();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// One request result. Dropping a handle abandons observation, not execution.
pub struct JobHandle {
    receiver: mpsc::Receiver<Result<OwnedExecution, PoolError>>,
}
impl JobHandle {
    pub fn wait(self) -> Result<OwnedExecution, PoolError> {
        self.receiver.recv().map_err(|_| PoolError::Disconnected)?
    }
}

/// Independent owning result that may outlive the pool, plan and registry.
/// Inputs and slots are moved, not copied; duplicate output IDs share storage.
#[derive(Debug)]
pub struct OwnedExecution {
    inputs: Vec<OwnedTensor<f32>>,
    tokens: Vec<TokenInput>,
    storage: ExecutionStorage,
    _lease: Lease,
}
impl OwnedExecution {
    pub fn token_inputs(&self) -> &[TokenInput] {
        &self.tokens
    }
    pub fn output(&self, index: usize) -> Option<&OwnedTensor<f32>> {
        self.storage.output(&self.inputs, index)
    }
    pub fn output_count(&self) -> usize {
        self.storage.output_locations.len()
    }
    pub fn reports(&self) -> &[SelectionReport] {
        &self.storage.reports
    }
    pub fn retained_payload_bytes(&self) -> u64 {
        self.storage.retained_payload_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn queue_rejection_and_abandoned_result_release_reservations() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 1,
            max_payload_bytes: 32,
        })
        .unwrap();
        let (started, active) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        pool.enqueue(Box::new(move || {
            started.send(()).unwrap();
            wait.recv().unwrap();
        }))
        .unwrap();
        active.recv_timeout(Duration::from_secs(5)).unwrap();
        let shape = rci_tensor::TensorShape::new(&[2]).unwrap();
        let plan = Arc::new(
            ExecutionPlan::new(
                &[shape.clone()],
                vec![],
                vec![crate::TensorId(0)],
                crate::PlanLimits {
                    max_payload_bytes: 16,
                    ..crate::PlanLimits::default()
                },
            )
            .unwrap(),
        );
        let registry = Arc::new(KernelRegistry::new());
        let input = || vec![OwnedTensor::from_vec(shape.clone(), vec![1f32, 2.], 8).unwrap()];
        let job = pool
            .try_submit(Arc::clone(&plan), Arc::clone(&registry), input())
            .unwrap();
        assert_eq!(pool.reserved_payload_bytes(), 16);
        assert!(matches!(
            pool.try_submit(plan, registry, input()),
            Err(PoolError::QueueFull)
        ));
        assert_eq!(pool.reserved_payload_bytes(), 16);
        drop(job);
        let budget = Arc::clone(&pool.budget);
        release.send(()).unwrap();
        drop(pool);
        assert_eq!(budget.reserved.load(Ordering::Acquire), 0);
    }

    #[test]
    fn concurrent_admission_cannot_exceed_budget_and_panics_release_leases() {
        let budget = Arc::new(Budget {
            reserved: AtomicU64::new(0),
            limit: 64,
        });
        let barrier = Arc::new(std::sync::Barrier::new(17));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let budget = Arc::clone(&budget);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let lease = Lease::acquire(budget, 8);
                barrier.wait();
                barrier.wait();
                lease.is_ok()
            }));
        }
        barrier.wait();
        assert_eq!(budget.reserved.load(Ordering::Acquire), 64);
        barrier.wait();
        assert_eq!(
            handles
                .into_iter()
                .map(|h| usize::from(h.join().unwrap()))
                .sum::<usize>(),
            8
        );
        assert_eq!(budget.reserved.load(Ordering::Acquire), 0);
        let lease = Lease::acquire(Arc::clone(&budget), 64).unwrap();
        let result = catch_request::<()>(move || {
            let _lease = lease;
            panic!("lease unwind");
        });
        assert!(matches!(result, Err(PoolError::WorkerPanicked)));
        assert_eq!(budget.reserved.load(Ordering::Acquire), 0);
    }

    #[test]
    fn request_panic_is_reported_and_worker_accepts_the_next_task() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 2,
            max_payload_bytes: 512 * 1024 * 1024,
        })
        .unwrap();
        let (done, results) = mpsc::channel();
        let first = done.clone();
        pool.enqueue(Box::new(move || {
            first
                .send(catch_request::<usize>(|| panic!("injected request panic")))
                .unwrap();
        }))
        .unwrap();
        pool.enqueue(Box::new(move || {
            done.send(catch_request(|| Ok(7))).unwrap();
        }))
        .unwrap();
        assert!(matches!(
            results.recv_timeout(Duration::from_secs(5)).unwrap(),
            Err(PoolError::WorkerPanicked)
        ));
        assert_eq!(
            results
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap(),
            7
        );
    }

    #[test]
    fn saturation_is_nonblocking_and_worker_count_bounds_concurrent_tasks() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 2,
            queue_capacity: 1,
            max_payload_bytes: 512 * 1024 * 1024,
        })
        .unwrap();
        let (started, starts) = mpsc::channel();
        let mut releases = Vec::new();
        for _ in 0..2 {
            let (release, wait) = mpsc::channel();
            releases.push(release);
            let started = started.clone();
            pool.enqueue(Box::new(move || {
                started.send(()).unwrap();
                wait.recv().unwrap();
            }))
            .unwrap();
            starts.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        let (finished, finishes) = mpsc::channel();
        pool.enqueue(Box::new(move || {
            finished.send(()).unwrap();
        }))
        .unwrap();
        assert!(matches!(
            pool.enqueue(Box::new(|| {})),
            Err(PoolError::QueueFull)
        ));
        assert!(matches!(
            finishes.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        for release in releases {
            release.send(()).unwrap();
        }
        finishes.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(pool);
    }

    #[test]
    fn dropping_pool_drains_accepted_tasks_and_joins_workers() {
        let pool = WorkerPool::new(PoolConfig {
            workers: 1,
            queue_capacity: 4,
            max_payload_bytes: 512 * 1024 * 1024,
        })
        .unwrap();
        let (done, completed) = mpsc::channel();
        for i in 0..4 {
            let done = done.clone();
            pool.enqueue(Box::new(move || {
                done.send(i).unwrap();
            }))
            .unwrap();
        }
        drop(done);
        drop(pool);
        assert_eq!(completed.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3]);
    }
}
