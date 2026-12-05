//! Incremental UTF-8 assembly for streaming output.
//!
//! Byte-level BPE splits multi-byte characters across tokens, so the bytes of
//! a single token are often not valid UTF-8 on their own. This buffers the
//! incomplete tail until the following token completes it.

/// Accumulates decoded bytes and hands back only the text that is complete.
///
/// The output matches `String::from_utf8_lossy` over the concatenated input:
/// genuinely invalid sequences become U+FFFD, while a merely unfinished tail
/// waits for the next push.
#[derive(Debug, Default)]
pub struct Utf8Stream {
    /// Bytes seen but not yet emitted: always a proper prefix of some
    /// multi-byte character.
    buffer: Vec<u8>,
}

impl Utf8Stream {
    pub fn new() -> Utf8Stream {
        Utf8Stream::default()
    }

    /// Appends `bytes` and pushes every character that is now complete onto
    /// `out`.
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
            // `valid_up_to` is by definition the length of a valid prefix
            let valid =
                std::str::from_utf8(&self.buffer[..valid_up_to]).expect("prefix is valid utf-8");
            out.push_str(valid);

            let Some(invalid_len) = error.error_len() else {
                // an unfinished character: keep it and wait for more bytes
                self.buffer.drain(..valid_up_to);
                return;
            };
            // a genuinely malformed sequence: replace it and keep scanning
            out.push(char::REPLACEMENT_CHARACTER);
            self.buffer.drain(..valid_up_to + invalid_len);
        }
    }

    /// Flushes whatever is left. Anything still buffered is an unfinished
    /// character that will never be completed, so it becomes one U+FFFD.
    pub fn finish(&mut self, out: &mut String) {
        if self.buffer.is_empty() {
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
