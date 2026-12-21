use std::ffi::{CStr, c_char, c_int, c_void};
use std::io;
use turbo_hailo_capture::Encoder;

use std::{env, process::ExitCode};

fn main() -> ExitCode {
    let Some(args) = turbo_hailo_capture::parse_args(env::args_os().skip(1)) else {
        eprintln!("usage: turbo-hailo-capture MODEL.hef ROWS.npy MASK.npy STATES.npy [--suffix SUFFIX.hef]");
        return ExitCode::from(2);
    };
    let result = match &args.suffix {
        Some(suffix) => {
            turbo_hailo_capture::capture_pair(&args.hef, suffix, &args.rows, &args.mask, &args.output, Device::open)
        }
        None => turbo_hailo_capture::capture(&args.hef, &args.rows, &args.mask, &args.output, Device::open),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("capture failed: {error}");
            ExitCode::FAILURE
        }
    }
}

unsafe extern "C" {
    fn capture_open(
        hef: *const u8,
        len: usize,
        seq: usize,
        hidden: usize,
        widths: *mut usize,
        handle: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn capture_run(
        handle: *mut c_void,
        words: *const f32,
        bias: *const f32,
        flags: *const f32,
        out: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn capture_finish(handle: *mut c_void, error: *mut c_char, capacity: usize) -> c_int;
    fn capture_close(handle: *mut c_void);
}

fn checked(call: impl FnOnce(*mut c_char, usize) -> c_int) -> io::Result<()> {
    let mut error = [0; 512];
    if call(error.as_mut_ptr(), error.len()) != 0 {
        // SAFETY: the bridge uses snprintf with the supplied nonzero capacity.
        let detail = unsafe { CStr::from_ptr(error.as_ptr()) };
        return Err(io::Error::other(detail.to_string_lossy().into_owned()));
    }
    Ok(())
}

struct Device {
    handle: *mut c_void,
    // HailoRT may continue reading the HEF until the model is released.
    _hef: Vec<u8>,
    seq: usize,
    hidden: usize,
    widths: [usize; 2],
}

impl Device {
    fn open(hef: Vec<u8>, seq: usize, hidden: usize) -> io::Result<Self> {
        let mut widths = [0; 2];
        let mut handle = std::ptr::null_mut();
        // SAFETY: the HEF allocation is kept until after capture_close. The
        // bridge writes two widths and transfers a single handle on success.
        checked(|error, capacity| unsafe {
            capture_open(hef.as_ptr(), hef.len(), seq, hidden, widths.as_mut_ptr(), &mut handle, error, capacity)
        })?;
        Ok(Self { handle, _hef: hef, seq, hidden, widths })
    }
}

impl Encoder for Device {
    fn finish(self) -> io::Result<()> {
        // SAFETY: this consumes the live encoder before Drop closes it.
        checked(|error, capacity| unsafe { capture_finish(self.handle, error, capacity) })
    }

    fn bias_width(&self) -> usize {
        self.widths[0]
    }

    fn run(&mut self, words: &[f32], bias: &[f32], flags: &[f32], out: &mut [f32]) -> io::Result<()> {
        for (width, len) in [
            (self.hidden, words.len()),
            (self.hidden, out.len()),
            (self.widths[0], bias.len()),
            (self.widths[1], flags.len()),
        ] {
            if self.seq.checked_mul(width) != Some(len) {
                return Err(io::Error::other("frame buffer size differs from HEF"));
            }
        }
        // SAFETY: each slice matches its HEF stream, out is exclusive and
        // the bridge copies the inputs before submitting asynchronous work.
        checked(|error, capacity| unsafe {
            capture_run(self.handle, words.as_ptr(), bias.as_ptr(), flags.as_ptr(), out.as_mut_ptr(), error, capacity)
        })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: only this owner releases the successfully opened handle.
        unsafe { capture_close(self.handle) }
    }
}
