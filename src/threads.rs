//! Threads for the parallel functions of the extension.
//!
//! Three rules, each from a hang, a stall or a crash that happened:
//!
//! * **A pool of its own for every call, dropped at the end.** rayon's global
//!   pool outlives a `fork()` without its threads, and a child process that
//!   uses it waits for them for ever. That is Python's `multiprocessing` on
//!   Linux. A pool costs about 1 ms to build at 20 threads.
//! * **Python's lock is released while the work runs,** and the thread Python
//!   called watches for Ctrl-C: signals reach Python on its main thread only.
//!   Without this a long call blocks every other Python thread and cannot be
//!   interrupted.
//! * **The thread Python called never waits through std's thread parker.** It
//!   waits on a mutex and a condition variable of the call, and joins its
//!   worker itself. A channel's `recv_timeout`, and the end of
//!   `std::thread::scope` while a thread of the scope still runs, both park
//!   the calling thread. On macOS the parker is a dispatch semaphore, whose
//!   Mach port a forked child does not inherit: after one such wait in the
//!   parent, the next one in the child, on the same thread, is a trap
//!   (SIGTRAP) with no message. Linux parks on a futex and was not affected.
//!
//! `count(0)` means the same in every function: RAYON_NUM_THREADS if set,
//! else the cores this process may use (a cluster job's allocation).

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// The number of threads for a call: what was asked for; else
/// RAYON_NUM_THREADS; else the cores this process may use. Reads the
/// environment, not rayon's global pool, which asking would create.
pub fn count(asked: usize) -> usize {
    if asked > 0 {
        return asked;
    }
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|x| x.parse::<usize>().ok())
        .filter(|&x| x > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1))
}

/// A pool of `n` threads (`count` applied) for one call.
pub fn pool(n: usize) -> Result<rayon::ThreadPool, String> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(count(n))
        .build()
        .map_err(|e| format!("thread pool: {}", e))
}

/// The process that was interrupted, from the moment Ctrl-C is seen until the
/// interrupted job has returned; 0 when none. The process id and not a flag:
/// a child forked in that moment inherits the value with the rest of the
/// memory, and nothing in the child would ever clear a flag.
static INTERRUPT: AtomicU32 = AtomicU32::new(0);

/// Whether an interrupt waits for the running job to stop. A long loop that
/// was not handed the job's own flag asks this between units of work.
pub fn interrupted() -> bool {
    let pid = INTERRUPT.load(Relaxed);
    pid != 0 && pid == std::process::id()
}

/// Leave the current unit of work at once when an interrupt is pending. It
/// unwinds without a panic message; `run_released` catches it and raises
/// KeyboardInterrupt. For loops whose units return a value, not a `Result`.
pub fn stop_if_interrupted() {
    if interrupted() {
        std::panic::resume_unwind(Box::new("interrupted"));
    }
}

/// The guard of a mutex whose holder cannot leave it half written: a poisoned
/// one is taken as it is.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn panic_message(p: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "a panic without a message".into()
    }
}

/// Run `job` on a pool of `n_threads` threads (`count` applied), with
/// Python's lock released.
///
/// The calling thread waits for the result on a condition variable and looks
/// for a signal every 100 ms. On Ctrl-C it sets the
/// flag `job` is given, waits for `job` to return, and raises
/// KeyboardInterrupt; `job` should check the flag between units of work and
/// return early. A panic in `job` comes back as RuntimeError naming `what`.
///
/// For Rust-only work: `job` must not call into Python, since the calling
/// thread holds the lock while it checks for signals.
pub fn run_released<T, F>(py: Python<'_>, what: &str, n_threads: usize, job: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce(&AtomicBool) -> T + Send,
{
    let cancel = AtomicBool::new(false);
    let mut interrupted: Option<PyErr> = None;
    let outcome = py.detach(|| -> Result<T, String> {
        let pool = pool(n_threads)?;
        // Where the worker leaves its result, and how it says so. Not a
        // channel: see the third rule at the top of this file.
        let slot: Mutex<Option<Result<T, String>>> = Mutex::new(None);
        let filled = Condvar::new();
        std::thread::scope(|scope| {
            let (cancel, slot, filled) = (&cancel, &slot, &filled);
            let worker = scope.spawn(move || {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.install(|| job(cancel))));
                drop(pool);
                *lock(slot) = Some(r.map_err(panic_message));
                filled.notify_one();
            });
            let mut guard = lock(slot);
            let result = loop {
                if let Some(r) = guard.take() {
                    break r;
                }
                let (g, waited) = filled
                    .wait_timeout(guard, Duration::from_millis(100))
                    .unwrap_or_else(|e| e.into_inner());
                guard = g;
                if guard.is_some() || !waited.timed_out() {
                    continue;
                }
                if worker.is_finished() {
                    // the worker ended and the slot is still empty: it did not reach the line that fills it
                    break guard.take().unwrap_or_else(|| Err("the worker thread ended without a result".into()));
                }
                if interrupted.is_none() {
                    drop(guard); // not held while Python looks at its signals
                    if let Err(e) = Python::attach(|py| py.check_signals()) {
                        interrupted = Some(e);
                        cancel.store(true, Relaxed);
                        INTERRUPT.store(std::process::id(), Relaxed);
                    }
                    guard = lock(slot);
                }
            };
            drop(guard);
            // Joined here, with the thread's own join: the scope then finds no
            // thread running when it ends, and does not park this one.
            let _ = worker.join();
            result
        })
    });
    if let Some(e) = interrupted {
        INTERRUPT.store(0, Relaxed);
        return Err(e);
    }
    outcome.map_err(|e| PyRuntimeError::new_err(format!("{}: {}", what, e)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interrupt_of_another_process_is_not_this_ones() {
        // What a child forked during an interrupt finds: the parent's id. (This process's
        // own id is not stored here: other tests of this binary run beside this one and
        // ask the same question.)
        let other = std::process::id().wrapping_add(1).max(1);
        INTERRUPT.store(other, Relaxed);
        let seen = interrupted();
        INTERRUPT.store(0, Relaxed);
        assert!(!seen);
        assert!(!interrupted());
    }

    #[test]
    fn count_follows_the_request_then_the_environment() {
        assert_eq!(count(3), 3);
        assert!(count(0) >= 1);
    }

    #[test]
    fn pool_has_the_asked_size() {
        let p = pool(3).unwrap();
        assert_eq!(p.install(rayon::current_num_threads), 3);
    }
}
