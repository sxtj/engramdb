//! Lightweight process/system stats sampling for the Stats tab.
//!
//! Cheap by construction — no child processes, no polling crate. We read the
//! process's cumulative CPU time via POSIX `getrusage` (microsecond-precise,
//! unambiguous units) and derive an instantaneous CPU% from the delta between
//! samples. Live memory (resident + physical footprint) and total RAM come from
//! macOS `proc_pid_rusage` / `sysctlbyname`. The caller samples once per second.

use std::time::Instant;

/// A single point-in-time reading of process resource usage.
#[derive(Clone, Copy, Default)]
pub struct Snapshot {
    /// Resident set size, bytes.
    pub resident: u64,
    /// Physical footprint (what Activity Monitor labels "Memory"), bytes.
    pub footprint: u64,
    /// Instantaneous CPU usage, percent. May exceed 100 across multiple cores.
    pub cpu_pct: f32,
    /// Whether live metrics are available on this platform.
    pub supported: bool,
}

/// Stateful sampler: holds the previous CPU reading so each `sample` can compute
/// usage over the interval since the last call.
pub struct Sampler {
    total_ram: u64,
    cores: u32,
    last_cpu_micros: u64,
    last_at: Instant,
    supported: bool,
}

impl Sampler {
    pub fn new() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1);

        #[cfg(target_os = "macos")]
        let (total_ram, last_cpu_micros, supported) = (
            imp::total_ram(),
            imp::cpu_micros().unwrap_or(0),
            imp::mem().is_some(),
        );
        #[cfg(not(target_os = "macos"))]
        let (total_ram, last_cpu_micros, supported) = (0u64, 0u64, false);

        Sampler {
            total_ram,
            cores,
            last_cpu_micros,
            last_at: Instant::now(),
            supported,
        }
    }

    pub fn cores(&self) -> u32 {
        self.cores
    }
    pub fn total_ram(&self) -> u64 {
        self.total_ram
    }

    /// Take a reading. CPU% is measured over the time since the previous call.
    pub fn sample(&mut self) -> Snapshot {
        #[cfg(target_os = "macos")]
        {
            let now = Instant::now();
            let elapsed_us = now.duration_since(self.last_at).as_micros() as u64;
            let cpu_now = imp::cpu_micros().unwrap_or(self.last_cpu_micros);
            let cpu_pct = if elapsed_us > 0 {
                let delta = cpu_now.saturating_sub(self.last_cpu_micros);
                (delta as f64 / elapsed_us as f64 * 100.0) as f32
            } else {
                0.0
            };
            self.last_cpu_micros = cpu_now;
            self.last_at = now;
            let (resident, footprint) = imp::mem().unwrap_or((0, 0));
            Snapshot {
                resident,
                footprint,
                cpu_pct,
                supported: self.supported,
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Snapshot::default()
        }
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::os::raw::{c_char, c_int, c_void};

    const RUSAGE_SELF: c_int = 0;
    const RUSAGE_INFO_V0: c_int = 0;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Timeval {
        tv_sec: i64,
        tv_usec: i32,
    }

    // Full `struct rusage` layout (LP64 macOS). We only read the two leading
    // time fields, but mirror the whole struct so the kernel write is in bounds.
    #[repr(C)]
    #[allow(dead_code)]
    struct Rusage {
        ru_utime: Timeval,
        ru_stime: Timeval,
        ru_maxrss: i64,
        ru_ixrss: i64,
        ru_idrss: i64,
        ru_isrss: i64,
        ru_minflt: i64,
        ru_majflt: i64,
        ru_nswap: i64,
        ru_inblock: i64,
        ru_oublock: i64,
        ru_msgsnd: i64,
        ru_msgrcv: i64,
        ru_nsignals: i64,
        ru_nvcsw: i64,
        ru_nivcsw: i64,
    }

    // `rusage_info_v0` from <libproc.h>. Memory sizes are in bytes.
    #[repr(C)]
    #[allow(dead_code)]
    struct RUsageInfoV0 {
        ri_uuid: [u8; 16],
        ri_user_time: u64,
        ri_system_time: u64,
        ri_pkg_idle_wkups: u64,
        ri_interrupt_wkups: u64,
        ri_pageins: u64,
        ri_wired_size: u64,
        ri_resident_size: u64,
        ri_phys_footprint: u64,
        ri_proc_start_abstime: u64,
        ri_proc_exit_abstime: u64,
    }

    extern "C" {
        fn getpid() -> c_int;
        fn getrusage(who: c_int, usage: *mut Rusage) -> c_int;
        fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *mut RUsageInfoV0) -> c_int;
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    /// Total process CPU time (user + system) in microseconds.
    pub fn cpu_micros() -> Option<u64> {
        let mut u: Rusage = unsafe { std::mem::zeroed() };
        if unsafe { getrusage(RUSAGE_SELF, &mut u) } != 0 {
            return None;
        }
        let micros = |t: &Timeval| t.tv_sec as u64 * 1_000_000 + t.tv_usec.max(0) as u64;
        Some(micros(&u.ru_utime) + micros(&u.ru_stime))
    }

    /// Current `(resident, physical_footprint)` of this process, in bytes.
    pub fn mem() -> Option<(u64, u64)> {
        let mut info: RUsageInfoV0 = unsafe { std::mem::zeroed() };
        if unsafe { proc_pid_rusage(getpid(), RUSAGE_INFO_V0, &mut info) } != 0 {
            return None;
        }
        Some((info.ri_resident_size, info.ri_phys_footprint))
    }

    /// Total physical RAM in bytes (`hw.memsize`).
    pub fn total_ram() -> u64 {
        let name = b"hw.memsize\0";
        let mut out: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr() as *const c_char,
                &mut out as *mut u64 as *mut c_void,
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 {
            out
        } else {
            0
        }
    }
}
