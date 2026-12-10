use super::fixtures::FixtureBuilder;
use crate::gguf::{ArrayValue, GgufError, GgufFile, Value};

const F32_ID: u32 = 0;
const F16_ID: u32 = 1;
const Q8_0_ID: u32 = 8;

#[test]
fn fixture_file_reads_back_every_value_and_tensor() {
    let written_metadata = [
        ("k.u8", Value::U8(7)),
        ("k.i8", Value::I8(-7)),
        ("k.u16", Value::U16(300)),
        ("k.i16", Value::I16(-300)),
        ("k.u32", Value::U32(70_000)),
        ("k.i32", Value::I32(-70_000)),
        ("k.f32", Value::F32(1.5)),
        ("k.bool", Value::Bool(true)),
        ("k.str", Value::String("hello".into())),
        ("k.u64", Value::U64(1 << 40)),
        ("k.i64", Value::I64(-(1 << 40))),
        ("k.f64", Value::F64(2.5)),
        ("a.u32", Value::Array(ArrayValue::U32(vec![1, 2, 3]))),
        (
            "a.str",
            Value::Array(ArrayValue::String(vec!["ab".into(), "".into()])),
        ),
        ("a.empty", Value::Array(ArrayValue::I64(vec![]))),
    ];
    let f32_values = [1.0, 2.0, 3.0];
    let f32_weight = f32_bytes(&f32_values);
    let f16_exact_values = [1.0, -2.0, 0.5, 4.0];
    let f16_weight = f16_bytes(&f16_exact_values);
    let mut builder = FixtureBuilder::new().with_alignment(64);
    for (key, value) in &written_metadata {
        builder = builder.kv(key, value.clone());
    }
    let bytes = builder
        .tensor("f32", &[3], F32_ID, f32_weight)
        .tensor("f16", &[4], F16_ID, f16_weight)
        .tensor("q8_0", &[32], Q8_0_ID, vec![0; 34])
        .build();

    let file = GgufFile::from_bytes(bytes).unwrap();

    for (key, value) in &written_metadata {
        assert_eq!(
            file.metadata().get(key),
            Some(value),
            "metadata {key} must read back as written"
        );
    }
    assert_eq!(
        file.tensor("f16").unwrap().offset(),
        64,
        "each tensor must start at the next multiple of general.alignment"
    );
    let f32_tensor = file.weight_tensor("f32").unwrap();
    assert_eq!(
        f32_tensor.data(),
        &f32_values,
        "f32 data must decode to the written values"
    );
    let f16_tensor = file.weight_tensor("f16").unwrap();
    assert_eq!(
        f16_tensor.data(),
        &f16_exact_values,
        "f16 data must widen to the written values at two bytes per element"
    );
    let q8_0_tensor = file.weight_tensor("q8_0");
    let is_unsupported_type_refused = matches!(
        q8_0_tensor,
        Err(GgufError::UnsupportedTensorType {
            type_id: Q8_0_ID,
            ..
        })
    );
    assert!(
        is_unsupported_type_refused,
        "unknown tensor types must parse but refuse data access"
    );
}

#[test]
fn truncation_is_rejected_at_every_point() {
    let bytes = FixtureBuilder::new()
        .kv("key", Value::String("value".into()))
        .tensor("t", &[4], F32_ID, f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
        .build();
    let is_untruncated_parsed = GgufFile::from_bytes(bytes.clone()).is_ok();
    assert!(is_untruncated_parsed, "the untruncated file must parse");
    for prefix_len in 0..bytes.len() {
        let prefix = bytes[..prefix_len].to_vec();
        let is_prefix_rejected = GgufFile::from_bytes(prefix).is_err();
        assert!(
            is_prefix_rejected,
            "prefix of {prefix_len} bytes must not parse"
        );
    }
}

#[test]
fn tensor_layouts_that_misplace_data_are_rejected() {
    let overlapping = FixtureBuilder::new()
        .tensor("a", &[4], F32_ID, f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
        .tensor_at("b", &[4], F32_ID, f32_bytes(&[5.0, 6.0, 7.0, 8.0]), 0)
        .build();
    let overlapping_parse = GgufFile::from_bytes(overlapping);
    let is_overlap_rejected = matches!(
        overlapping_parse,
        Err(GgufError::BadTensorOffset { name, offset: 0, expected: 32 }) if name == "b"
    );
    assert!(
        is_overlap_rejected,
        "a tensor overlapping its predecessor must be rejected"
    );

    let gap_before_first = FixtureBuilder::new()
        .tensor_at("a", &[1], F32_ID, f32_bytes(&[1.0]), 32)
        .build();
    let gap_before_first_parse = GgufFile::from_bytes(gap_before_first);
    let is_gap_rejected = matches!(
        gap_before_first_parse,
        Err(GgufError::BadTensorOffset { .. })
    );
    assert!(
        is_gap_rejected,
        "the first tensor must start at the data section"
    );

    let duplicate_name = FixtureBuilder::new()
        .tensor("t", &[1], F32_ID, f32_bytes(&[1.0]))
        .tensor_at("t", &[1], F32_ID, f32_bytes(&[2.0]), 32)
        .build();
    let duplicate_name_parse = GgufFile::from_bytes(duplicate_name);
    let is_duplicate_name_rejected = matches!(
        duplicate_name_parse,
        Err(GgufError::DuplicateTensor(name)) if name == "t"
    );
    assert!(
        is_duplicate_name_rejected,
        "a tensor name must resolve to exactly one byte range"
    );

    let zero_dim = FixtureBuilder::new()
        .tensor("z", &[0], F32_ID, vec![])
        .build();
    let zero_dim_parse = GgufFile::from_bytes(zero_dim);
    let is_zero_dim_rejected = matches!(
        zero_dim_parse,
        Err(GgufError::ZeroDim { name }) if name == "z"
    );
    assert!(
        is_zero_dim_rejected,
        "a zero dim must be rejected before it reaches a shape"
    );

    let zero_alignment = FixtureBuilder::new().with_alignment(0).build();
    let zero_alignment_parse = GgufFile::from_bytes(zero_alignment);
    let is_zero_alignment_rejected =
        matches!(zero_alignment_parse, Err(GgufError::InvalidAlignment(0)));
    assert!(
        is_zero_alignment_rejected,
        "a non-power-of-two alignment must be rejected before offsets are padded to it"
    );
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| half::f16::from_f32(value).to_le_bytes())
        .collect()
}
