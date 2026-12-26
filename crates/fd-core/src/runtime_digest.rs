//! Run-time SHA-256 using RustCrypto's CPU dispatch. The build scripts still
//! import sha256.rs directly, without third-party build dependencies.
use sha2::Digest;
#[allow(dead_code)]
#[path = "sha256.rs"]
mod portable;
pub use portable::lower_hex;

#[derive(Default)]
pub struct Sha256(sha2::Sha256);
impl Sha256 {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }
    pub fn finish(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    sha2::Sha256::digest(data).into()
}

pub fn sha256_hex(data: &[u8]) -> String {
    String::from_utf8(lower_hex(&sha256(data)).to_vec()).expect("ASCII hex")
}

#[test]
fn runtime_and_build_digests_match_across_chunk_boundaries() {
    let bytes: Vec<u8> = (0..131073).map(|i| (i * 37 + 17) as u8).collect();
    for n in [
        0, 1, 55, 56, 63, 64, 65, 127, 128, 129, 4096, 65535, 65536, 131073,
    ] {
        let data = &bytes[..n];
        let expected = portable::sha256(data);
        assert_eq!(sha256(data), expected);
        assert_eq!(sha256_hex(data), portable::sha256_hex(data));
        for size in [1, 7, 63, 64, 65, 4096, 65536] {
            let mut s = Sha256::new();
            for chunk in data.chunks(size) {
                s.update(chunk);
            }
            assert_eq!(s.finish(), expected);
        }
    }
}
