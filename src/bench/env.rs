//! The environment a result was measured on. A benchmark number without this
//! block is not reproducible.

use std::num::NonZeroUsize;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct Environment {
    pub cores: Option<NonZeroUsize>,
    pub rustc: String,
    pub commit: String,
    pub is_release_build: bool,
    /// Profiling features compiled in, which perturb the timings.
    pub instrumentation: Vec<&'static str>,
}

impl Environment {
    pub fn detect() -> Environment {
        let mut instrumentation = Vec::new();
        if cfg!(feature = "hotpath") {
            instrumentation.push("hotpath");
        }
        if cfg!(feature = "hotpath-alloc") {
            instrumentation.push("hotpath-alloc");
        }
        if cfg!(feature = "hotpath-cpu") {
            instrumentation.push("hotpath-cpu");
        }

        let cores = std::thread::available_parallelism().ok();
        let rustc = capture("rustc", &["--version"]).unwrap_or_else(|| "unknown".into());
        let commit =
            capture("git", &["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".into());
        let is_release_build = !cfg!(debug_assertions);

        Environment {
            cores,
            rustc,
            commit,
            is_release_build,
            instrumentation,
        }
    }

    /// Whether measured timings can be trusted as KPIs. Instrumentation and
    /// debug builds both invalidate them, in opposite directions of severity
    /// but with the same conclusion.
    pub fn timings_are_kpi_grade(&self) -> bool {
        self.instrumentation.is_empty() && self.is_release_build
    }
}

fn capture(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.to_string())
}

/// Peak resident set size of this process, in bytes.
///
/// `ru_maxrss` is bytes on macOS and kilobytes on Linux, which is a classic
/// way to publish a benchmark figure that is wrong by 1024x.
#[cfg(unix)]
pub fn peak_rss_bytes() -> Option<u64> {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a valid, correctly sized rusage for the kernel to
    // fill; the call cannot fail for RUSAGE_SELF.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
    if rc != 0 {
        return None;
    }
    let raw = usage.ru_maxrss as u64;
    let bytes = if cfg!(target_os = "macos") {
        raw
    } else {
        raw * 1024
    };
    Some(bytes)
}

#[cfg(not(unix))]
pub fn peak_rss_bytes() -> Option<u64> {
    None
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn peak_rss_is_in_bytes_on_every_unix() {
        let rss = peak_rss_bytes().expect("getrusage succeeds for RUSAGE_SELF");
        assert!(
            rss > 1 << 20,
            "peak rss {rss} below 1 MB: ru_maxrss kB/B unit slip"
        );
        assert!(
            rss < 1 << 40,
            "peak rss {rss} above 1 TB: ru_maxrss kB/B unit slip"
        );
    }
}
