use std::num::NonZeroUsize;
use std::process::Command;

/// Record the environment a benchmark number was measured on, which makes it reproducible.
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
        let rustc = trimmed_stdout_of("rustc", &["--version"]).unwrap_or_else(|| "unknown".into());
        let commit = trimmed_stdout_of("git", &["rev-parse", "--short", "HEAD"])
            .unwrap_or_else(|| "unknown".into());
        let is_release_build = !cfg!(debug_assertions);

        Environment {
            cores,
            rustc,
            commit,
            is_release_build,
            instrumentation,
        }
    }

    /// Tell whether timings are KPI grade: a release build with no instrumentation.
    pub fn timings_are_kpi_grade(&self) -> bool {
        let is_uninstrumented = self.instrumentation.is_empty();
        is_uninstrumented && self.is_release_build
    }
}

fn trimmed_stdout_of(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output();
    let Ok(output) = output else {
        return None;
    };
    let has_failed = !output.status.success();
    if has_failed {
        return None;
    }
    let Ok(text) = String::from_utf8(output.stdout) else {
        return None;
    };
    let trimmed = text.trim();
    let is_blank = trimmed.is_empty();
    if is_blank {
        return None;
    }
    let stdout = trimmed.to_string();
    Some(stdout)
}

/// Read this process's peak RSS in bytes: `ru_maxrss` on macOS, `ru_maxrss * 1024` on Linux.
#[cfg(unix)]
pub fn peak_rss_bytes() -> Option<u64> {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a valid, correctly sized rusage that cannot fail to fill for RUSAGE_SELF.
    let status_code = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
    let has_failed = status_code != 0;
    if has_failed {
        return None;
    }
    let max_rss = usage.ru_maxrss as u64;
    let bytes = if cfg!(target_os = "macos") {
        max_rss
    } else {
        max_rss * 1024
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
