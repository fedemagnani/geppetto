use super::fixtures::FixtureBuilder;
use crate::gguf::{ArrayValue, GgufError, GgufFile, Value};

const F32_ID: u32 = 0;
const F16_ID: u32 = 1;
const Q8_0_ID: u32 = 8;

#[test]
fn fixture_file_reads_back_every_value_and_tensor_byte() {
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
    let f32_weight = f32_bytes(&[1.0, 2.0, 3.0]);
    let f16_weight: Vec<u8> = (0..8).collect();
    let mut builder = FixtureBuilder::new().alignment(64);
    for (key, value) in &written_metadata {
        builder = builder.kv(key, value.clone());
    }
    let bytes = builder
        .tensor("f32", &[3], F32_ID, f32_weight.clone())
        .tensor("f16", &[4], F16_ID, f16_weight.clone())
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
        file.tensor("f16").unwrap().offset,
        64,
        "each tensor must start at the next multiple of general.alignment"
    );
    assert_eq!(
        file.tensor_data("f32").unwrap(),
        f32_weight,
        "f32 data must read back byte-exact"
    );
    assert_eq!(
        file.tensor_data("f16").unwrap(),
        f16_weight,
        "f16 data must read back byte-exact at two bytes per element"
    );
    assert!(
        matches!(
            file.tensor_data("q8_0"),
            Err(GgufError::UnsupportedTensorType {
                type_id: Q8_0_ID,
                ..
            })
        ),
        "unknown tensor types must parse but refuse data access"
    );
}

#[test]
fn truncation_is_rejected_at_every_point() {
    let bytes = FixtureBuilder::new()
        .kv("key", Value::String("value".into()))
        .tensor("t", &[4], F32_ID, f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
        .build();
    assert!(
        GgufFile::from_bytes(bytes.clone()).is_ok(),
        "the untruncated file must parse"
    );
    for len in 0..bytes.len() {
        assert!(
            GgufFile::from_bytes(bytes[..len].to_vec()).is_err(),
            "prefix of {len} bytes must not parse"
        );
    }
}

#[test]
fn tensor_layouts_that_misplace_data_are_rejected() {
    let overlapping = FixtureBuilder::new()
        .tensor("a", &[4], F32_ID, f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
        .tensor_at("b", &[4], F32_ID, f32_bytes(&[5.0, 6.0, 7.0, 8.0]), 0)
        .build();
    assert!(
        matches!(
            GgufFile::from_bytes(overlapping),
            Err(GgufError::BadTensorOffset { name, offset: 0, expected: 32 }) if name == "b"
        ),
        "a tensor overlapping its predecessor must be rejected"
    );

    let gap_before_first = FixtureBuilder::new()
        .tensor_at("a", &[1], F32_ID, f32_bytes(&[1.0]), 32)
        .build();
    assert!(
        matches!(
            GgufFile::from_bytes(gap_before_first),
            Err(GgufError::BadTensorOffset { .. })
        ),
        "the first tensor must start at the data section"
    );

    let duplicate_name = FixtureBuilder::new()
        .tensor("t", &[1], F32_ID, f32_bytes(&[1.0]))
        .tensor_at("t", &[1], F32_ID, f32_bytes(&[2.0]), 32)
        .build();
    assert!(
        matches!(
            GgufFile::from_bytes(duplicate_name),
            Err(GgufError::DuplicateTensor(name)) if name == "t"
        ),
        "a tensor name must resolve to exactly one byte range"
    );

    let zero_dim = FixtureBuilder::new()
        .tensor("z", &[0], F32_ID, vec![])
        .build();
    assert!(
        matches!(
            GgufFile::from_bytes(zero_dim),
            Err(GgufError::ZeroDim { name }) if name == "z"
        ),
        "a zero dim must be rejected before it reaches a shape"
    );

    let zero_alignment = FixtureBuilder::new().alignment(0).build();
    assert!(
        matches!(
            GgufFile::from_bytes(zero_alignment),
            Err(GgufError::InvalidAlignment(0))
        ),
        "a non-power-of-two alignment must be rejected before offsets are padded to it"
    );
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
