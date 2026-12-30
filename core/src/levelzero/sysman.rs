//! The Linux driver's Sysman half, started so that it closes no other
//! thread's file.
//!
//! Intel's `libze_intel_gpu.so.1` closes its render node twice in `zesInit`
//! (still so in release 26.48). Between the two closes another thread of
//! the process can be given that number for a file or a socket of its own,
//! which the second close then closes. The backend makes no Sysman call on
//! Linux for that reason (memory.rs), but SYCL's Level Zero adapter, which
//! oneDNN runs on, calls `zesInit` itself on Xe2 GPUs, and no setting of
//! its own stops it. The driver does the work of `zesInit` once per
//! process. So the backend has it done before SYCL starts, on a thread
//! whose closes are held back and done once each (`closes_once`), and
//! SYCL's call finds nothing left to do.

use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc;

/// What `closes_once`'s thread closes to say it is done: a number no file
/// has.
const DONE: i32 = i32::MIN;

/// Has the driver do its Sysman start now, its closes held. Later calls
/// do nothing, here as in the driver. Err says why the closes could not be
/// held; the driver has then not been called.
#[cfg(feature = "levelzero-onednn")]
pub fn start() -> Result<(), String> {
    if std::env::var_os("UNFIXED").is_some() {
        return Ok(());
    }
    type Init = unsafe extern "C" fn(u32) -> super::ze::Status;
    static STARTED: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    STARTED
        .get_or_init(|| {
            // A loader without Sysman leaves SYCL none to start.
            let init = super::driver()?.and_then(|d| d.api.core.optional_symbol::<Init>("zesInit"));
            // Its status is SYCL's to read, from the same call.
            init.map_or(Ok(()), |init| closes_once(|| unsafe { init(0) }).map(|_| ()))
        })
        .clone()
}

/// Runs `f` on a thread of its own and holds back every close(2) that
/// thread makes: `f` is told the close succeeded, and each number it closed
/// is closed once, after `f` has returned. A number `f` closes twice is so
/// never free between the two, and no other thread can have been given it.
/// Threads that `f` starts must end before it returns. Err, with `f` not
/// run, where the kernel holds no calls for us (seccomp's user
/// notification, Linux 5.0).
fn closes_once<T: Send>(f: impl FnOnce() -> T + Send) -> Result<T, String> {
    std::thread::scope(|s| {
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("turbo-sysman".into())
            .spawn_scoped(s, move || {
                let listener = hold_closes();
                let held = listener.is_ok();
                let _ = tx.send(listener);
                // A panic must reach the close that ends the caller's wait.
                let out = held.then(|| catch_unwind(AssertUnwindSafe(f)));
                if held {
                    unsafe { libc::close(DONE) };
                }
                out
            })
            .map_err(|e| format!("no thread to start Sysman on: {e}"))?;
        let listener = rx.recv().map_err(|e| e.to_string())??;
        let closed = held_closes(&listener);
        // From here a close still on its way fails and closes nothing.
        drop(listener);
        let out = worker.join().unwrap_or_else(|p| resume_unwind(p));
        for fd in closed {
            unsafe { libc::close(fd) };
        }
        match out.expect("the closes were held") {
            Ok(v) => Ok(v),
            Err(p) => resume_unwind(p),
        }
    })
}

/// From here on every close(2) of the calling thread waits for an answer
/// from who reads the returned listener. The rest of the process is not
/// touched.
fn hold_closes() -> Result<OwnedFd, String> {
    let failed = |what: &str| format!("{what}: {}", std::io::Error::last_os_error());
    let nr = std::mem::offset_of!(libc::seccomp_data, nr) as u32;
    let load = (libc::BPF_LD | libc::BPF_W | libc::BPF_ABS) as u16;
    let equal = (libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K) as u16;
    let ret = (libc::BPF_RET | libc::BPF_K) as u16;
    // A filter needs CAP_SYS_ADMIN or this, which is the thread's alone.
    if unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
        return Err(failed("PR_SET_NO_NEW_PRIVS"));
    }
    let mut filter = unsafe {
        [
            libc::BPF_STMT(load, nr),
            libc::BPF_JUMP(equal, libc::SYS_close as u32, 0, 1),
            libc::BPF_STMT(ret, libc::SECCOMP_RET_USER_NOTIF),
            libc::BPF_STMT(ret, libc::SECCOMP_RET_ALLOW),
        ]
    };
    let program = libc::sock_fprog { len: filter.len() as u16, filter: filter.as_mut_ptr() };
    let fd = unsafe {
        libc::syscall(
            libc::SYS_seccomp,
            libc::SECCOMP_SET_MODE_FILTER,
            libc::SECCOMP_FILTER_FLAG_NEW_LISTENER,
            &program as *const libc::sock_fprog,
        )
    };
    if fd < 0 { Err(failed("seccomp")) } else { Ok(unsafe { OwnedFd::from_raw_fd(fd as i32) }) }
}

/// Answers each close with success, without doing it, until the thread
/// closes `DONE`: the numbers it closed, each once.
fn held_closes(listener: &OwnedFd) -> Vec<i32> {
    let mut closed = Vec::new();
    loop {
        // The kernel takes only a zeroed one.
        let mut call: libc::seccomp_notif = unsafe { std::mem::zeroed() };
        if unsafe { libc::ioctl(listener.as_raw_fd(), libc::SECCOMP_IOCTL_NOTIF_RECV, &mut call) } != 0 {
            match std::io::Error::last_os_error().raw_os_error() {
                // A signal here, or one there, after which the close is
                // made again.
                Some(libc::EINTR | libc::ENOENT) => continue,
                _ => return closed,
            }
        }
        let fd = call.data.args[0] as i32;
        if fd != DONE && !closed.contains(&fd) {
            closed.push(fd);
        }
        // A close that a signal has interrupted takes no answer: it is
        // made again too.
        let mut answer = libc::seccomp_notif_resp { id: call.id, val: 0, error: 0, flags: 0 };
        let sent = unsafe { libc::ioctl(listener.as_raw_fd(), libc::SECCOMP_IOCTL_NOTIF_SEND, &mut answer) };
        if fd == DONE && sent == 0 {
            return closed;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::os::fd::IntoRawFd;
    use std::path::Path;

    use turbo_scratch::Scratch;

    use super::*;

    /// A directory of the test's own, so that the descriptors open on its
    /// files can be told from those of the tests beside it.
    fn dir(name: &str) -> Scratch {
        let dir = std::env::temp_dir().canonicalize().unwrap();
        let scratch = Scratch::at(dir.join(format!("turbo-sysman-{name}-{}", std::process::id())));
        std::fs::create_dir_all(scratch.path()).unwrap();
        for file in ["twice", "once", "other"] {
            std::fs::write(scratch.path().join(file), file).unwrap();
        }
        scratch
    }

    /// The process's descriptors that are open on `path`.
    fn open_on(path: &Path) -> Vec<i32> {
        std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|e| {
                let e = e.ok()?;
                (std::fs::read_link(e.path()).ok()? == path).then(|| e.file_name().to_str()?.parse().ok())?
            })
            .collect()
    }

    /// The driver's fault, made here: a routine closes one number twice,
    /// and between the two another thread opens files, which are given the
    /// lowest free numbers. Not held, the second close takes one of them.
    #[test]
    fn a_number_closed_twice_takes_no_other_threads_file() {
        const FILES: usize = 64;
        let dir = dir("twice");
        let [twice, once, other] = ["twice", "once", "other"].map(|f| dir.path().join(f));
        let (closed, wait_closed) = mpsc::channel();
        let (opened, wait_opened) = mpsc::channel();
        std::thread::scope(|s| {
            let path = &other;
            s.spawn(move || {
                wait_closed.recv().unwrap();
                for _ in 0..FILES {
                    // As numbers: std ends the process when it finds a
                    // File of its own closed.
                    let _ = File::open(path).unwrap().into_raw_fd();
                }
                opened.send(()).unwrap();
            });
            let (twice, once) = (&twice, &once);
            closes_once(move || {
                drop(File::open(once).unwrap());
                let fd = File::open(twice).unwrap().into_raw_fd();
                assert_eq!(unsafe { libc::close(fd) }, 0);
                closed.send(()).unwrap();
                wait_opened.recv().unwrap();
                assert_eq!(unsafe { libc::close(fd) }, 0);
            })
            .unwrap();
        });
        let left = open_on(&other);
        left.iter().for_each(|&fd| assert_eq!(unsafe { libc::close(fd) }, 0));
        assert_eq!(left.len(), FILES, "the second close took a file of the other thread");
        // Held, not forgotten: what the routine closed is closed.
        assert!(open_on(&twice).is_empty() && open_on(&once).is_empty());
    }

    /// The routine's value comes back, and so does a panic in it, with the
    /// file it had open closed; the caller's own closes are not held.
    #[test]
    fn the_caller_gets_the_value_or_the_panic() {
        assert_eq!(closes_once(|| 7), Ok(7));
        let dir = dir("panic");
        let file = dir.path().join("once");
        let panicked = catch_unwind(|| {
            closes_once(|| {
                let _open = File::open(&file).unwrap();
                panic!("in the routine")
            })
        });
        assert_eq!(*panicked.unwrap_err().downcast::<&str>().unwrap(), "in the routine");
        assert!(open_on(&file).is_empty());
        let mine = File::open(&file).unwrap().into_raw_fd();
        assert_eq!(open_on(&file), [mine]);
        assert_eq!(unsafe { libc::close(mine) }, 0);
        assert!(open_on(&file).is_empty());
    }
}
