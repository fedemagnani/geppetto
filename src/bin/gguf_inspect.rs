use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use geppetto::gguf::{ArrayValue, GgufFile, Value};

/// Print the metadata and tensor table of a GGUF file.
#[derive(Parser)]
struct Cli {
    /// Path to the GGUF file.
    path: PathBuf,
}

fn main() -> ExitCode {
    let args = Cli::parse();
    let path = args.path.display();
    let file = match GgufFile::open(&args.path) {
        Ok(file) => file,
        Err(err) => {
            eprintln!("gguf-inspect: {path}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let alignment = file
        .metadata()
        .alignment()
        .expect("parsing already rejected an invalid alignment");
    println!("{path}");
    println!("  version:   {}", file.version());
    println!("  alignment: {alignment}");
    println!("  kv pairs:  {}", file.metadata().len());
    println!("  tensors:   {}", file.tensors().len());

    println!("\nmetadata:");
    for (key, value) in file.metadata().iter() {
        let formatted_value = format_value(value);
        println!("  {key}: {formatted_value}");
    }

    println!("\ntensor table:");
    for info in file.tensors().values() {
        let dims = info
            .dims()
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(" x ");
        let dtype = info.dtype().map_or_else(
            || format!("type#{}", info.type_id()),
            |dtype| dtype.to_string(),
        );
        let nbytes = info
            .nbytes()
            .map_or_else(|| "?".into(), |nbytes| nbytes.to_string());
        println!(
            "  {:<48} {:>6} [{dims}] offset={} bytes={nbytes}",
            info.name(),
            dtype,
            info.offset()
        );
    }
    ExitCode::SUCCESS
}

fn format_value(value: &Value) -> String {
    let value_type = value.value_type();
    let payload = match value {
        Value::U8(scalar) => scalar.to_string(),
        Value::I8(scalar) => scalar.to_string(),
        Value::U16(scalar) => scalar.to_string(),
        Value::I16(scalar) => scalar.to_string(),
        Value::U32(scalar) => scalar.to_string(),
        Value::I32(scalar) => scalar.to_string(),
        Value::F32(scalar) => scalar.to_string(),
        Value::Bool(scalar) => scalar.to_string(),
        Value::String(scalar) => format_truncated_str(scalar),
        Value::U64(scalar) => scalar.to_string(),
        Value::I64(scalar) => scalar.to_string(),
        Value::F64(scalar) => scalar.to_string(),
        Value::Array(array) => {
            let head = format_array_head(array, 4);
            let is_truncated = array.len() > 4;
            let ellipsis = if is_truncated { ", ..." } else { "" };
            let elem_type = array.elem_type();
            let len = array.len();
            return format!("[{elem_type} x {len}] [{head}{ellipsis}]");
        }
    };
    format!("[{value_type}] {payload}")
}

fn format_array_head(array: &ArrayValue, max_elements: usize) -> String {
    fn join_first<T, F: Fn(&T) -> String>(
        elements: &[T],
        max_elements: usize,
        format_element: F,
    ) -> String {
        elements
            .iter()
            .take(max_elements)
            .map(format_element)
            .collect::<Vec<_>>()
            .join(", ")
    }
    match array {
        ArrayValue::U8(elements) => join_first(elements, max_elements, u8::to_string),
        ArrayValue::I8(elements) => join_first(elements, max_elements, i8::to_string),
        ArrayValue::U16(elements) => join_first(elements, max_elements, u16::to_string),
        ArrayValue::I16(elements) => join_first(elements, max_elements, i16::to_string),
        ArrayValue::U32(elements) => join_first(elements, max_elements, u32::to_string),
        ArrayValue::I32(elements) => join_first(elements, max_elements, i32::to_string),
        ArrayValue::F32(elements) => join_first(elements, max_elements, f32::to_string),
        ArrayValue::Bool(elements) => join_first(elements, max_elements, bool::to_string),
        ArrayValue::String(elements) => join_first(elements, max_elements, |string| {
            format_truncated_str(string)
        }),
        ArrayValue::U64(elements) => join_first(elements, max_elements, u64::to_string),
        ArrayValue::I64(elements) => join_first(elements, max_elements, i64::to_string),
        ArrayValue::F64(elements) => join_first(elements, max_elements, f64::to_string),
    }
}

fn format_truncated_str(string: &str) -> String {
    let mut truncated: String = string.chars().take(60).collect();
    let is_truncated = string.chars().count() > 60;
    if is_truncated {
        truncated.push_str("...");
    }
    format!("{truncated:?}")
}
