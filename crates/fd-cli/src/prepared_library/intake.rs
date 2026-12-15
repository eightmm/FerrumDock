//! Checked row-at-a-time consumption of one opened prepared library.

use super::{read_regular, Library, Row, Verified, MANIFEST_NAME, MAX_MANIFEST_BYTES};
use fd_chem::sha256_hex;

impl Library {
    /// SHA-256 of the manifest file this handle is pinned to, for binding
    /// downstream work to the library. `Manifest::parse` admits only canonical
    /// bytes, so this equals the digest of the file `open` read.
    pub(crate) fn identity(&self) -> String {
        sha256_hex(self.manifest.encode().as_bytes())
    }

    /// Move each verified row into `accept` in source order, with one shard
    /// resident. A row is either prepared (`member` with its stereo) or an
    /// explicit rejection (`reason` and `detail`, no member). Without `accept`
    /// no row leaves the check, so only one decoded row is resident at a time.
    ///
    /// Rows arrive before the whole library has verified, so a consumer must
    /// stage its effects until this returns `Ok`: that requires every shard,
    /// the manifest totals and row chain, and a manifest file that still has
    /// the pinned identity. The first error, including one from `accept`, ends
    /// consumption.
    pub(crate) fn consume(
        &self,
        accept: Option<impl FnMut(Row) -> Result<(), String>>,
    ) -> Result<Verified, String> {
        let verified = match accept {
            Some(mut accept) => {
                let mut walk = self.walk();
                for row in &mut walk {
                    accept(row?)?;
                }
                walk.finish()?
            }
            None => self.scan_totals()?,
        };
        let manifest = read_regular(&self.root.join(MANIFEST_NAME), MAX_MANIFEST_BYTES, None)?;
        if sha256_hex(&manifest) != self.identity() {
            return Err("library manifest changed after it was opened".into());
        }
        Ok(verified)
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::scratch::Scratch;

    /// Five rows over shards of two, with duplicates and two rejections.
    const INPUT: &str = "CCO\tdup\n\nCCO\tdup\nC.C\tsalt\r\nF/C=C/Cl";

    fn library(tmp: &Scratch, name: &str, seed: u64) -> PathBuf {
        let smi = tmp.0.join(format!("{name}.smi"));
        fs::write(&smi, INPUT).unwrap();
        let out = tmp.0.join(name);
        let opts = BuildOptions {
            seed,
            rows_per_shard: 2,
            shard_bytes: 1 << 20,
            max_shards: MAX_SHARDS,
            workers: 1,
        };
        assert_eq!(build(&smi, &out, opts).unwrap().manifest.shards.len(), 3);
        out
    }

    #[test]
    fn rows_are_handed_off_in_order_with_members_or_rejections() {
        let tmp = Scratch::new("fd-pl");
        let out = library(&tmp, "lib", 0);
        let lib = Library::open(&out).unwrap();
        let mut rows = Vec::new();
        let verified = lib
            .consume(Some(|row| {
                rows.push(row);
                Ok(())
            }))
            .unwrap();
        assert_eq!(verified.rows, 5);
        let got: Vec<_> = rows
            .iter()
            .map(|r| {
                let label = r.record.as_ref().and_then(|(_, l)| l.as_deref());
                (r.ordinal, r.reason, label, r.member.is_some())
            })
            .collect();
        assert_eq!(
            got,
            [
                (1, Reason::Prepared, Some("dup"), true),
                (2, Reason::BlankLine, None, false),
                (3, Reason::Prepared, Some("dup"), true),
                (4, Reason::UnsupportedSmiles, Some("salt"), false),
                (5, Reason::Prepared, None, true),
            ]
        );
        assert_eq!(rows[0].source_sha256, sha256_hex(b"CCO\tdup\n"));
        assert_eq!(rows[0].source_sha256, rows[2].source_sha256);
        assert_eq!(rows[0].member, rows[2].member);
        assert!(!rows[3].detail.is_empty());
        let stereo = &rows[4].member.as_ref().unwrap().stereo;
        assert_eq!(*stereo, *parse_smiles("F/C=C/Cl").unwrap().stereo());

        let identity = sha256_hex(&fs::read(out.join(MANIFEST_NAME)).unwrap());
        assert_eq!(lib.identity(), identity);
        assert_eq!(Library::open(&out).unwrap().identity(), identity);
        let other = Library::open(&library(&tmp, "other", 1)).unwrap();
        assert_ne!(other.identity(), identity);
    }

    #[test]
    fn consumer_error_stops_at_that_row_and_is_returned_unchanged() {
        let tmp = Scratch::new("fd-pl");
        let lib = Library::open(&library(&tmp, "lib", 0)).unwrap();
        for stop in [1, 3, 5] {
            let mut calls = 0;
            let result = lib.consume(Some(|row: Row| {
                calls += 1;
                if row.ordinal == stop {
                    return Err("consumer stopped".into());
                }
                Ok(())
            }));
            assert_eq!(result.unwrap_err(), "consumer stopped");
            assert_eq!(calls, stop);
        }
    }

    #[test]
    fn late_shard_corruption_is_an_error_after_earlier_rows() {
        let tmp = Scratch::new("fd-pl");
        let out = library(&tmp, "lib", 0);
        let lib = Library::open(&out).unwrap();
        let mut seen = Vec::new();
        let result = lib.consume(Some(|row: Row| {
            if row.ordinal == 1 {
                let path = out.join(shard_name(2));
                let mut bytes = fs::read(&path).unwrap();
                *bytes.last_mut().unwrap() ^= 1;
                fs::write(path, bytes).unwrap();
            }
            seen.push(row.ordinal);
            Ok(())
        }));
        let error = result.unwrap_err();
        assert!(error.contains(&shard_name(2)), "{error}");
        assert_eq!(seen, [1, 2, 3, 4]);
    }

    #[test]
    fn manifest_changed_after_open_is_not_success() {
        let tmp = Scratch::new("fd-pl");
        // A different, valid manifest: only the recorded seed and digests differ.
        let other = fs::read(library(&tmp, "other", 1).join(MANIFEST_NAME)).unwrap();
        type Change = fn(&Path, &[u8]);
        let changes: [(&str, Change); 3] = [
            ("rewritten", |path, other| fs::write(path, other).unwrap()),
            ("renamed-over", |path, other| {
                let new = path.parent().unwrap().with_extension("new");
                fs::write(&new, other).unwrap();
                fs::rename(new, path).unwrap();
            }),
            ("removed", |path, _| fs::remove_file(path).unwrap()),
        ];
        for (name, change) in changes {
            // Between open and the first row (the `verify` path).
            let out = library(&tmp, name, 0);
            let lib = Library::open(&out).unwrap();
            change(&out.join(MANIFEST_NAME), &other);
            assert!(lib.verify().is_err(), "{name}");

            // While rows are being consumed.
            let out = library(&tmp, &format!("{name}-late"), 0);
            let lib = Library::open(&out).unwrap();
            let mut calls = 0;
            let result = lib.consume(Some(|_| {
                calls += 1;
                if calls == 1 {
                    change(&out.join(MANIFEST_NAME), &other);
                }
                Ok(())
            }));
            assert!(result.is_err(), "{name}");
            assert_eq!(calls, 5, "{name}");
        }
    }
}
