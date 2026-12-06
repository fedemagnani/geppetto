use std::fmt::{self, Write as _};

use crate::bench::alloc;
use crate::bench::{Environment, Samples, ScenarioResult};

const STRING_WRITE_NEVER_FAILS: &str = "writing into a String never fails";

/// Report a completed run: every scenario's samples plus the environment they were taken in.
pub struct Report {
    pub environment: Environment,
    pub model: String,
    pub model_bytes: u64,
    pub results: Vec<ScenarioResult>,
    /// Seconds to open the file and build the model, `None` when not measured.
    pub load_seconds: Option<Samples>,
    pub peak_rss_bytes: Option<u64>,
}

impl Report {
    pub fn new(
        environment: Environment,
        model: String,
        model_bytes: u64,
        results: Vec<ScenarioResult>,
        peak_rss_bytes: Option<u64>,
    ) -> Report {
        Report {
            environment,
            model,
            model_bytes,
            results,
            load_seconds: None,
            peak_rss_bytes,
        }
    }

    pub fn with_load_seconds(mut self, load_seconds: Samples) -> Report {
        self.load_seconds = Some(load_seconds);
        self
    }

    pub fn to_text(&self) -> String {
        let mut text = String::new();
        self.write_header(&mut text)
            .expect(STRING_WRITE_NEVER_FAILS);
        self.write_table(&mut text).expect(STRING_WRITE_NEVER_FAILS);
        self.write_summary(&mut text)
            .expect(STRING_WRITE_NEVER_FAILS);
        text
    }

    fn write_header(&self, out: &mut String) -> fmt::Result {
        let env = &self.environment;
        let model_megabytes = self.model_bytes as f64 / 1e6;
        writeln!(out, "geppetto bench")?;
        writeln!(out, "  model      {}", self.model)?;
        writeln!(out, "  model size {model_megabytes:.1} MB")?;
        writeln!(out, "  commit     {}", env.commit)?;
        writeln!(out, "  rustc      {}", env.rustc)?;
        let profile = profile_name(env.is_release_build);
        let cores = or_unknown(env.cores);
        writeln!(out, "  profile    {profile}")?;
        writeln!(out, "  cores      {cores}")?;

        let instrumentation = if env.instrumentation.is_empty() {
            "none".to_string()
        } else {
            env.instrumentation.join(", ")
        };
        writeln!(out, "  profiling  {instrumentation}")?;

        let has_untrusted_timings = !env.timings_are_kpi_grade();
        if has_untrusted_timings {
            let reason = if env.is_release_build {
                "Instrumentation perturbs what it measures. "
            } else {
                "This is a debug build. "
            };
            writeln!(
                out,
                "\n  WARNING: these timings are NOT KPI grade.\n  \
                 {reason}Record KPIs from a --release build with no profiling features."
            )?;
        }
        writeln!(out)
    }

    fn write_table(&self, out: &mut String) -> fmt::Result {
        writeln!(
            out,
            "{:<18} {:>7} {:>12} {:>12} {:>12} {:>8}",
            "scenario", "samples", "median", "p10", "p90", "spread"
        )?;
        let separator = "-".repeat(74);
        writeln!(out, "{separator}")?;

        for result in &self.results {
            let scenario_label = result.scenario.to_string();
            let per_second = result.tokens_per_second();
            let millis_per_token = result.millis_per_token();
            write_row(out, &scenario_label, &per_second, 1, " tok/s")?;
            write_row(out, "  latency", &millis_per_token, 2, " ms")?;

            if let Some(allocs_per_forward) = result.allocs_per_forward() {
                write_row(out, "  allocs", &allocs_per_forward, 0, "")?;
            }
            if let Some(bytes_per_forward) = result.bytes_per_forward() {
                write_row(out, "  alloc bytes", &bytes_per_forward, 0, " B")?;
            }
            let scenario_peak_rss_bytes = result.peak_rss_bytes();
            let peak_rss = megabytes_or_unknown(scenario_peak_rss_bytes);
            writeln!(out, "{:<18} {:>7} {:>12}", "  peak RSS", "", peak_rss)?;
        }
        if let Some(load_seconds) = &self.load_seconds {
            write_row(out, "load", load_seconds, 3, " s")?;
        }
        writeln!(out)
    }

    fn write_summary(&self, out: &mut String) -> fmt::Result {
        let peak_rss = megabytes_or_unknown(self.peak_rss_bytes);
        writeln!(out, "peak RSS   {peak_rss} (whole process, all scenarios)")?;
        if let Some(peak_rss_bytes) = self.peak_rss_bytes
            && self.model_bytes > 0
        {
            let rss_to_model_ratio = peak_rss_bytes as f64 / self.model_bytes as f64;
            writeln!(out, "           {rss_to_model_ratio:.2}x the model file")?;
        }
        let is_hotpath_owning_allocator = !alloc::is_installed();
        if is_hotpath_owning_allocator {
            writeln!(
                out,
                "\nallocation counts come from the hotpath table below \
                 (hotpath-alloc owns the global allocator)"
            )?;
        }
        Ok(())
    }

    /// Render the report as hand-rolled JSON, so journal entries are pasted rather than transcribed.
    pub fn to_json(&self) -> String {
        let mut json = String::new();
        self.write_json(&mut json).expect(STRING_WRITE_NEVER_FAILS);
        json
    }

    fn write_json(&self, out: &mut String) -> fmt::Result {
        let env = &self.environment;
        let model = json_string_literal(&self.model);
        let commit = json_string_literal(&env.commit);
        let rustc = json_string_literal(&env.rustc);
        let profile_name = profile_name(env.is_release_build);
        let profile = json_string_literal(profile_name);
        let cores = or_null(env.cores);
        let quoted_features: Vec<String> = env
            .instrumentation
            .iter()
            .map(|feature| json_string_literal(feature))
            .collect();
        let instrumentation = quoted_features.join(", ");
        let kpi_grade = env.timings_are_kpi_grade();
        let peak_rss_bytes = or_null(self.peak_rss_bytes);
        writeln!(out, "{{")?;
        writeln!(out, "  \"model\": {model},")?;
        writeln!(out, "  \"model_bytes\": {},", self.model_bytes)?;
        writeln!(out, "  \"commit\": {commit},")?;
        writeln!(out, "  \"rustc\": {rustc},")?;
        writeln!(out, "  \"profile\": {profile},")?;
        writeln!(out, "  \"cores\": {cores},")?;
        writeln!(out, "  \"instrumentation\": [{instrumentation}],")?;
        writeln!(out, "  \"kpi_grade\": {kpi_grade},")?;
        writeln!(out, "  \"peak_rss_bytes\": {peak_rss_bytes},")?;
        writeln!(out, "  \"scenarios\": [")?;

        for (index, result) in self.results.iter().enumerate() {
            let is_later_row = index > 0;
            if is_later_row {
                out.write_str(",\n")?;
            }
            write_scenario_json(out, result)?;
        }
        writeln!(out)?;
        writeln!(out, "  ],")?;
        let load = self
            .load_seconds
            .as_ref()
            .map_or_else(|| "null".into(), load_json);
        writeln!(out, "  \"load\": {load}")?;
        writeln!(out, "}}")
    }
}

/// Writes one table row of `samples`, each statistic at `decimals` places followed by `suffix`.
fn write_row(
    out: &mut String,
    label: &str,
    samples: &Samples,
    decimals: usize,
    suffix: &str,
) -> fmt::Result {
    let n_samples = samples.n_samples();
    let median = samples.median();
    let p10 = samples.percentile(0.10);
    let p90 = samples.percentile(0.90);
    let median_text = format!("{median:.decimals$}{suffix}");
    let p10_text = format!("{p10:.decimals$}{suffix}");
    let p90_text = format!("{p90:.decimals$}{suffix}");
    let spread_percent = samples.relative_spread() * 100.0;
    writeln!(
        out,
        "{label:<18} {n_samples:>7} {median_text:>12} {p10_text:>12} {p90_text:>12} {spread_percent:>7.1}%",
    )
}

fn load_json(load_seconds: &Samples) -> String {
    let n_samples = load_seconds.n_samples();
    let seconds_median = load_seconds.median();
    let relative_spread = load_seconds.relative_spread();
    format!(
        "{{\"samples\": {n_samples}, \"seconds_median\": {seconds_median:.6}, \"relative_spread\": {relative_spread:.4}}}"
    )
}

fn write_scenario_json(out: &mut String, result: &ScenarioResult) -> fmt::Result {
    let scenario = result.scenario;
    let seconds = result.seconds();
    let scenario_label = scenario.to_string();
    let name = json_string_literal(&scenario_label);
    let kind = json_string_literal(scenario.key());
    let cache_depth = scenario.cache_depth();
    let n_samples = result.n_samples();
    let seconds_median = seconds.median();
    write!(out, "    {{")?;
    write!(out, "\"name\": {name}, ")?;
    write!(out, "\"kind\": {kind}, ")?;
    write!(out, "\"cache_depth\": {cache_depth}, ")?;
    write!(out, "\"samples\": {n_samples}, ")?;
    write!(out, "\"seconds_median\": {seconds_median:.6}, ")?;

    let per_second = result.tokens_per_second();
    let per_second_median = per_second.median();
    let per_second_p10 = per_second.percentile(0.10);
    let per_second_p90 = per_second.percentile(0.90);
    let millis_per_token = result.millis_per_token();
    let millis_per_token_median = millis_per_token.median();
    write!(out, "\"tok_per_s_median\": {per_second_median:.4}, ")?;
    write!(out, "\"tok_per_s_p10\": {per_second_p10:.4}, ")?;
    write!(out, "\"tok_per_s_p90\": {per_second_p90:.4}, ")?;
    write!(
        out,
        "\"ms_per_token_median\": {millis_per_token_median:.4}, "
    )?;
    if let Some(allocs_per_forward) = result.allocs_per_forward() {
        let median = allocs_per_forward.median();
        write!(out, "\"allocs_per_forward_median\": {median:.1}, ")?;
    }
    if let Some(bytes_per_forward) = result.bytes_per_forward() {
        let median = bytes_per_forward.median();
        write!(out, "\"alloc_bytes_per_forward_median\": {median:.0}, ")?;
    }
    let scenario_peak_rss_bytes = result.peak_rss_bytes();
    let peak_rss_bytes = or_null(scenario_peak_rss_bytes);
    write!(out, "\"peak_rss_bytes\": {peak_rss_bytes}, ")?;
    let relative_spread = seconds.relative_spread();
    write!(out, "\"relative_spread\": {relative_spread:.4}}}")
}

/// Escape `text` into a minimal JSON string literal, enough for paths, versions and scenario names.
fn json_string_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            control_char if (control_char as u32) < 0x20 => {
                let escaped = format!("\\u{:04x}", control_char as u32);
                out.push_str(&escaped);
            }
            other_char => out.push(other_char),
        }
    }
    out.push('"');
    out
}

const fn profile_name(is_release_build: bool) -> &'static str {
    if is_release_build { "release" } else { "debug" }
}

fn megabytes_or_unknown(bytes: Option<u64>) -> String {
    bytes.map_or_else(
        || "unknown".into(),
        |bytes| format!("{:.0} MB", bytes as f64 / 1e6),
    )
}

fn or_unknown(value: Option<impl ToString>) -> String {
    value.map_or_else(|| "unknown".into(), |value| value.to_string())
}

fn or_null(value: Option<impl ToString>) -> String {
    value.map_or_else(|| "null".into(), |value| value.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_debug_report_is_labelled_not_kpi_grade() {
        let environment = debug_environment();
        let model = "none.gguf".to_string();
        let no_results = Vec::new();
        let report = Report::new(environment, model, 0, no_results, None);
        let text = report.to_text();
        let has_warning_banner = text.contains("NOT KPI grade");
        assert!(
            has_warning_banner,
            "a debug report must carry the warning banner so its numbers never reach the journal:\n{text}"
        );
    }

    #[test]
    fn json_output_is_well_formed_and_carries_provenance() {
        let environment = debug_environment();
        let model = "model.gguf".to_string();
        let no_results = Vec::new();
        let report = Report::new(environment, model, 1234, no_results, None);
        let json = report.to_json();

        let open_braces = json.matches('{').count();
        let close_braces = json.matches('}').count();
        let starts_with_brace = json.starts_with('{');
        let ends_with_brace = json.trim_end().ends_with('}');
        let is_object = starts_with_brace && ends_with_brace;
        assert!(is_object, "json report must be one object:\n{json}");
        assert_eq!(
            open_braces, close_braces,
            "json report has unbalanced braces:\n{json}"
        );
        for field in [
            "\"model\": \"model.gguf\"",
            "\"model_bytes\": 1234",
            "\"commit\"",
            "\"rustc\"",
            "\"kpi_grade\": false",
            "\"peak_rss_bytes\"",
        ] {
            let has_field = json.contains(field);
            assert!(
                has_field,
                "json report must carry provenance field {field}:\n{json}"
            );
        }
    }

    #[test]
    fn json_string_literal_escapes_into_valid_json() {
        let cases = [
            ("plain", "\"plain\""),
            ("say \"hi\"", "\"say \\\"hi\\\"\""),
            ("back\\slash", "\"back\\\\slash\""),
            ("line\nbreak", "\"line\\nbreak\""),
            ("\u{1}", "\"\\u0001\""),
        ];
        for (raw, expected) in cases {
            let quoted = json_string_literal(raw);
            assert_eq!(
                quoted, expected,
                "{raw:?} must be escaped into a valid JSON string literal"
            );
        }
    }

    fn debug_environment() -> Environment {
        Environment {
            cores: None,
            rustc: "rustc test".into(),
            commit: "abc1234".into(),
            is_release_build: false,
            instrumentation: Vec::new(),
        }
    }
}
