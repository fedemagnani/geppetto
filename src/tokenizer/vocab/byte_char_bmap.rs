//! Map raw bytes bijectively to GPT-2's printable unicode codepoints.

use std::collections::HashMap;

/// Map each byte to a printable char and back, since BPE vocab strings must be printable.
pub struct ByteCharBmap {
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl ByteCharBmap {
    /// Build the map `char(b) = b` if printable, else `U+0100 + #{non-printable b' < b}`.
    pub fn new() -> ByteCharBmap {
        let mut byte_to_char = ['\0'; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        let mut next_unprintable_codepoint = 0x100u32;

        let is_printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);

        for (byte_index, slot) in byte_to_char.iter_mut().enumerate() {
            let byte = byte_index as u8;
            let mapped_char = if is_printable(byte) {
                byte as char
            } else {
                let remapped =
                    char::from_u32(next_unprintable_codepoint).expect("below surrogate range");
                next_unprintable_codepoint += 1;
                remapped
            };
            *slot = mapped_char;
            char_to_byte.insert(mapped_char, byte);
        }

        ByteCharBmap {
            byte_to_char,
            char_to_byte,
        }
    }

    pub fn byte_to_char(&self, b: u8) -> char {
        self.byte_to_char[b as usize]
    }

    /// Map `c` back to its byte, `None` outside the 256 mapped chars.
    pub fn char_to_byte(&self, c: char) -> Option<u8> {
        self.char_to_byte.get(&c).copied()
    }
}

impl Default for ByteCharBmap {
    fn default() -> ByteCharBmap {
        ByteCharBmap::new()
    }
}
