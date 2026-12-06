//! Streams decoded token bytes as complete UTF-8 text.

/// Streams bytes as complete UTF-8 text, matching `String::from_utf8_lossy` over the whole input.
#[derive(Debug, Default)]
pub struct Utf8Stream {
    /// Bytes seen but not yet emitted: always a proper prefix of some multi-byte character.
    buffer: Vec<u8>,
}

impl Utf8Stream {
    pub fn new() -> Utf8Stream {
        Utf8Stream::default()
    }

    /// Pushes `bytes` into the stream, appending every now-complete character to `out`.
    pub fn push(&mut self, bytes: &[u8], out: &mut String) {
        self.buffer.extend_from_slice(bytes);
        loop {
            let error = match std::str::from_utf8(&self.buffer) {
                Ok(text) => {
                    out.push_str(text);
                    self.buffer.clear();
                    return;
                }
                Err(error) => error,
            };

            let valid_up_to = error.valid_up_to();
            let valid_prefix =
                std::str::from_utf8(&self.buffer[..valid_up_to]).expect("prefix is valid utf-8");
            out.push_str(valid_prefix);

            let Some(invalid_len) = error.error_len() else {
                // an unfinished character waits for more bytes
                self.buffer.drain(..valid_up_to);
                return;
            };
            out.push(char::REPLACEMENT_CHARACTER);
            self.buffer.drain(..valid_up_to + invalid_len);
        }
    }

    /// Finishes the stream, flushing a never-completed tail to `out` as one U+FFFD.
    pub fn finish(&mut self, out: &mut String) {
        let is_buffer_empty = self.buffer.is_empty();
        if is_buffer_empty {
            return;
        }
        self.buffer.clear();
        out.push(char::REPLACEMENT_CHARACTER);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_output_is_a_growing_prefix_of_from_utf8_lossy() {
        let every_byte_value: Vec<u8> = (0..=255u8).cycle().take(1024).collect();
        let cases: &[&[u8]] = &[
            "hello 🦙 wörld — 你好 🏳️‍🌈 done".as_bytes(),
            &[0xFF, 0xFE],                   // never valid
            &[b'a', 0x80, b'b'],             // a stray continuation byte
            &[b'a', 0xE4, 0xBD, 0xA0, b'b'], // valid, surrounded
            &[0xE4, 0xBD],                   // truncated at the end
            &every_byte_value,
        ];
        for bytes in cases {
            let expected = String::from_utf8_lossy(bytes);
            for chunk_len in 1..=4 {
                let mut stream = Utf8Stream::new();
                let mut out = String::new();
                for chunk in bytes.chunks(chunk_len) {
                    stream.push(chunk, &mut out);
                    assert!(
                        expected.starts_with(&out),
                        "a streaming reader must never see text it has to take back: {bytes:?} in chunks of {chunk_len}"
                    );
                }
                stream.finish(&mut out);
                assert_eq!(
                    out, expected,
                    "streaming must match from_utf8_lossy over the whole input: {bytes:?} in chunks of {chunk_len}"
                );
            }
        }
    }
}
