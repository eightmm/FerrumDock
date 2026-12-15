//! Invariant and edge-case tests for bounded screening intake.

use fd_cli::screen_intake::{
    preflight_jsonl, preflight_sdf, BackpressureLimits, BoundedIntake, IntakeBox, IntakeError,
    IntakeErrorKind as K, IntakeItem, IntakeLimits, JsonlTasks, Poll, SdfIdPolicy, SdfRecords,
    TaskRecord,
};
use fd_cli::screen_intake::{
    LineEnd, SmilesBoundary, SmilesRejection as Rej, SmilesRow, SmilesRows,
};
use std::cell::Cell;
use std::io::{BufReader, Cursor, Read};
use std::path::{Path, PathBuf};
use std::rc::Rc;

fn limits() -> IntakeLimits {
    IntakeLimits {
        max_line_bytes: 512,
        max_record_bytes: 4096,
        max_records: 100,
        max_total_bytes: 1 << 20,
    }
}

fn task(id: &str) -> String {
    format!(
        r#"{{"task_id": "{id}", "receptor": "r.fdmol", "ligand": "l/{id}.fdmol", "box": {{"center": [0,0,0], "size": [10,10,10]}}}}"#
    )
}

fn jsonl(ids: Vec<String>) -> String {
    let mut out = ids.iter().map(|i| task(i)).collect::<Vec<_>>().join("\n");
    out.push('\n');
    out
}

fn tasks(text: &str) -> Vec<Result<TaskRecord, IntakeError>> {
    JsonlTasks::new(
        Cursor::new(text.as_bytes().to_vec()),
        Path::new("/base"),
        limits(),
    )
    .unwrap()
    .collect()
}

fn first_err(text: &str) -> IntakeError {
    tasks(text)
        .into_iter()
        .find_map(Result::err)
        .expect("an error")
}

/// Serves `Read` bytes and counts them, to prove how much was consumed.
struct Counting<R> {
    inner: R,
    served: Rc<Cell<usize>>,
}
impl<R: Read> Read for Counting<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.served.set(self.served.get() + n);
        Ok(n)
    }
}

// ------------------------------------------------------------- JSONL happy

fn jsonl_parses_all_fields_resolves_paths_and_counts() {
    let text = format!(
        "{}\r\n{}\n{}",
        r#"{"task_id":"a","receptor":"rec/r.fdmol","ligand":"/abs/l.fdmol","box_json":"b.json","seed":"18446744073709551615","exhaustiveness":8,"mc_steps":3,"local_evals":5,"num_modes":9}"#,
        task("B"),
        task("c-3.x_y"), // no trailing newline
    );
    let got: Vec<TaskRecord> = tasks(&text).into_iter().map(Result::unwrap).collect();
    assert_eq!(got.len(), 3);
    let a = &got[0];
    assert_eq!((a.index, a.line), (0, 1));
    assert_eq!(a.receptor, PathBuf::from("/base/rec/r.fdmol"));
    assert_eq!(
        a.ligand,
        PathBuf::from("/abs/l.fdmol"),
        "absolute stays as declared"
    );
    assert_eq!(
        a.search_box,
        IntakeBox::JsonFile(PathBuf::from("/base/b.json"))
    );
    assert_eq!(a.seed, Some(u64::MAX), "string seed keeps all 64 bits");
    assert_eq!(
        (a.exhaustiveness, a.mc_steps, a.local_evals, a.num_modes),
        (Some(8), Some(3), Some(5), Some(9))
    );
    assert_eq!(
        got[1].search_box,
        IntakeBox::Explicit {
            center: [0.0; 3],
            size: [10.0; 3]
        }
    );
    assert_eq!((got[2].index, got[2].line), (2, 3));
    assert_eq!(got[2].seed, None);
}

// ---------------------------------------------------------- malformed table

fn malformed_records_are_explicit_errors_with_their_line_number() {
    let ok = task("ok");
    let long_id = "x".repeat(65);
    let cases: Vec<(String, K)> = vec![
        ("{".into(), K::InvalidJson("expected a string key")),
        (format!("{} x", task("t")), K::InvalidJson("trailing characters after the JSON value")),
        ("[1,2]".into(), K::NotAnObject),
        ("\"s\"".into(), K::NotAnObject),
        (r#"{"task_id":"t","extra":1}"#.into(), K::UnknownKey("extra".into())),
        (r#"{"task_id":"t","task_id":"u"}"#.into(), K::DuplicateKey("task_id".into())),
        (r#"{"task_id":"t","ligand":"l","box_json":"b"}"#.into(), K::MissingField("receptor")),
        (r#"{"receptor":"r","ligand":"l","box_json":"b"}"#.into(), K::MissingField("task_id")),
        (r#"{"task_id":"t","receptor":"r","ligand":"l"}"#.into(), K::MissingField("box_json or box")),
        (
            r#"{"task_id":"t","receptor":"r","ligand":"l","box_json":"b","box":{"center":[0,0,0],"size":[1,1,1]}}"#.into(),
            K::InvalidBox("provide exactly one of box_json or box".into()),
        ),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[0,1,1]}}"#.into(), K::InvalidBox(String::new())),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box":{"center":[0,0],"size":[1,1,1]}}"#.into(), K::InvalidBox("box.center needs 3 numbers".into())),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box":{"center":[0,0,1e999],"size":[1,1,1]}}"#.into(), K::InvalidBox("box.center must be finite".into())),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box":{"center":[0,0,0]}}"#.into(), K::InvalidBox("box needs both center and size".into())),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box":{"centre":[0,0,0]}}"#.into(), K::UnknownKey("box.centre".into())),
        (r#"{"task_id":"../t","receptor":"r","ligand":"l","box_json":"b"}"#.into(), K::InvalidTaskId("../t".into())),
        (format!(r#"{{"task_id":"{long_id}","receptor":"r","ligand":"l","box_json":"b"}}"#), K::InvalidTaskId(long_id.clone())),
        (r#"{"task_id":"","receptor":"r","ligand":"l","box_json":"b"}"#.into(), K::InvalidTaskId(String::new())),
        (r#"{"task_id":"..","receptor":"r","ligand":"l","box_json":"b"}"#.into(), K::InvalidTaskId("..".into())),
        (r#"{"task_id":"t","receptor":"../r","ligand":"l","box_json":"b"}"#.into(), K::InvalidPath { field: "receptor" }),
        (r#"{"task_id":"t","receptor":"r","ligand":"a/../../l","box_json":"b"}"#.into(), K::InvalidPath { field: "ligand" }),
        (r#"{"task_id":"t","receptor":"","ligand":"l","box_json":"b"}"#.into(), K::InvalidPath { field: "receptor" }),
        (r#"{"task_id":"t","receptor":"r\u0000x","ligand":"l","box_json":"b"}"#.into(), K::InvalidPath { field: "receptor" }),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box_json":"b","seed":-1}"#.into(), K::InvalidValue("seed")),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box_json":"b","seed":1.5}"#.into(), K::InvalidValue("seed")),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box_json":"b","seed":"abc"}"#.into(), K::InvalidValue("seed")),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box_json":"b","seed":18446744073709551616}"#.into(), K::InvalidValue("seed")),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box_json":"b","seed":007}"#.into(), K::InvalidJson("expected ',' or '}'")),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box_json":"b","num_modes":0}"#.into(), K::InvalidValue("num_modes")),
        (r#"{"task_id":"t","receptor":"r","ligand":"l","box_json":"b","mc_steps":"5"}"#.into(), K::WrongType("mc_steps")),
        (r#"{"task_id":7,"receptor":"r","ligand":"l","box_json":"b"}"#.into(), K::WrongType("task_id")),
        (r#"{"task_id":"\ud800","receptor":"r"}"#.into(), K::InvalidJson("lone high surrogate")),
        (r#"{"task_id":"\udc00"}"#.into(), K::InvalidJson("lone low surrogate")),
        ("{\"task_id\":\"a\tb\"}".into(), K::InvalidJson("raw control character in string")),
        (r#"{"a":[[[[[[[[[[1]]]]]]]]]]}"#.into(), K::JsonTooDeep),
        ("\u{feff}{}".into(), K::InvalidJson("unexpected character")),
        ("   ".into(), K::BlankLine),
        (String::new(), K::BlankLine),
    ];
    for (i, (bad, want)) in cases.iter().enumerate() {
        // A valid record first proves the reported line is the bad one.
        let e = first_err(&format!("{ok}\n{bad}\n"));
        assert_eq!(e.line, Some(2), "case {i}: {bad}");
        match (want, &e.kind) {
            (K::InvalidBox(w), K::InvalidBox(g)) if w.is_empty() => {
                assert!(!g.is_empty(), "case {i}")
            }
            _ => assert_eq!(&e.kind, want, "case {i}: {bad}"),
        }
    }
}

fn utf8_pair_escape_is_accepted_and_invalid_utf8_is_rejected() {
    let pair = r#"{"task_id":"t","receptor":"😀","ligand":"l","box_json":"b"}"#;
    let got = tasks(&format!("{pair}\n")).pop().unwrap().unwrap();
    assert_eq!(got.receptor, PathBuf::from("/base/😀"));
    let mut bytes = task("a").into_bytes();
    bytes.extend_from_slice(b"\n{\"task_id\":\"\xff\"}\n");
    let e = JsonlTasks::new(Cursor::new(bytes), Path::new("/b"), limits())
        .unwrap()
        .find_map(Result::err)
        .unwrap();
    assert_eq!((e.kind, e.line), (K::InvalidUtf8, Some(2)));
}

fn failed_stream_is_finished_and_yields_nothing_more() {
    let text = format!("{}\nnot json\n{}\n", task("a"), task("b"));
    let mut it =
        JsonlTasks::new(Cursor::new(text.into_bytes()), Path::new("/b"), limits()).unwrap();
    assert!(it.next().unwrap().is_ok());
    assert!(it.next().unwrap().is_err());
    assert!(it.next().is_none());
    assert!(it.next().is_none());
}

// -------------------------------------------------------------- duplicates

fn duplicate_task_ids_fail_preflight_including_case_collisions() {
    let text = format!(
        "{}\n{}\n{}\n{}\n",
        task("a"),
        task("b"),
        task("c"),
        task("b")
    );
    let e = preflight_jsonl(Cursor::new(text.into_bytes()), Path::new("/b"), limits()).unwrap_err();
    assert_eq!(e.line, Some(4));
    assert_eq!(
        e.kind,
        K::DuplicateTaskId {
            id: "b".into(),
            first_line: 2
        }
    );

    // `Task` and `task` would share a directory on a case-insensitive filesystem.
    let text = format!("{}\n{}\n", task("Task"), task("task"));
    let e = preflight_jsonl(Cursor::new(text.into_bytes()), Path::new("/b"), limits()).unwrap_err();
    assert_eq!(
        e.kind,
        K::DuplicateTaskId {
            id: "task".into(),
            first_line: 1
        }
    );
}

fn preflight_rejection_happens_before_any_task_is_handed_out() {
    // Preflight consumes the whole source and yields no records at all; a bad
    // record at the end still rejects the batch of otherwise valid ones.
    let mut text = jsonl((0..50).map(|i| format!("t{i}")).collect());
    text.push_str("{bad\n");
    assert_eq!(
        preflight_jsonl(Cursor::new(text.into_bytes()), Path::new("/b"), limits())
            .unwrap_err()
            .line,
        Some(51)
    );
}

// ---------------------------------------------------------------- limits

fn unbounded_line_without_newline_is_cut_off_at_the_limit() {
    let served = Rc::new(Cell::new(0));
    let reader = BufReader::with_capacity(
        16,
        Counting {
            inner: std::io::repeat(b'a'),
            served: served.clone(),
        },
    );
    let e = JsonlTasks::new(reader, Path::new("/b"), limits())
        .unwrap()
        .find_map(Result::err)
        .unwrap();
    assert_eq!((e.kind, e.line), (K::LineTooLong { limit: 512 }, Some(1)));
    // Never reads more than the limit plus one buffer fill past it.
    assert!(served.get() <= 512 + 2 * 16, "served {}", served.get());
}

fn line_exactly_at_the_limit_is_accepted_one_over_is_not() {
    let mut l = limits();
    l.max_line_bytes = task("a").len();
    let at = JsonlTasks::new(
        Cursor::new(format!("{}\n", task("a")).into_bytes()),
        Path::new("/b"),
        l,
    )
    .unwrap()
    .collect::<Vec<_>>();
    assert!(at[0].is_ok());
    l.max_line_bytes -= 1;
    let over = JsonlTasks::new(
        Cursor::new(format!("{}\n", task("a")).into_bytes()),
        Path::new("/b"),
        l,
    )
    .unwrap()
    .next()
    .unwrap();
    assert_eq!(
        over.unwrap_err().kind,
        K::LineTooLong {
            limit: l.max_line_bytes
        }
    );
}

fn record_and_byte_limits_stop_reading_early() {
    let served = Rc::new(Cell::new(0));
    // Endless valid-looking lines with unique ids would never terminate without limits.
    struct Endless(usize);
    impl Read for Endless {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let line = format!("{}\n", task(&format!("t{}", self.0)));
            self.0 += 1;
            let n = line.len().min(buf.len());
            buf[..n].copy_from_slice(&line.as_bytes()[..n]);
            if n < line.len() {
                // Keep it simple: tests use a buffer large enough for a full line.
                panic!("buffer too small");
            }
            Ok(n)
        }
    }
    let mut l = limits();
    l.max_records = 7;
    let reader = BufReader::with_capacity(
        4096,
        Counting {
            inner: Endless(0),
            served: served.clone(),
        },
    );
    let results: Vec<_> = JsonlTasks::new(reader, Path::new("/b"), l)
        .unwrap()
        .collect();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 7);
    let e = results.last().unwrap().as_ref().unwrap_err();
    assert_eq!(
        (e.kind.clone(), e.line),
        (K::TooManyRecords { limit: 7 }, Some(8))
    );
    assert!(
        served.get() < 4096 * 3,
        "read {} bytes for 8 records",
        served.get()
    );

    let mut l = limits();
    l.max_total_bytes = (task("a").len() as u64 + 1) * 2;
    let text = jsonl((0..5u8).map(|i| ((b'a' + i) as char).to_string()).collect());
    let r: Vec<_> = JsonlTasks::new(Cursor::new(text.into_bytes()), Path::new("/b"), l)
        .unwrap()
        .collect();
    assert_eq!(r.iter().filter(|x| x.is_ok()).count(), 2);
    assert!(matches!(
        r[2],
        Err(IntakeError {
            kind: K::TotalBytesExceeded { .. },
            line: Some(3)
        })
    ));
}

fn invalid_limits_are_rejected_up_front() {
    for edit in [
        |l: &mut IntakeLimits| l.max_line_bytes = 0,
        |l: &mut IntakeLimits| l.max_records = 0,
        |l: &mut IntakeLimits| l.max_total_bytes = 0,
        |l: &mut IntakeLimits| l.max_record_bytes = l.max_line_bytes - 1,
    ] {
        let mut l = limits();
        edit(&mut l);
        assert!(matches!(
            JsonlTasks::new(Cursor::new(Vec::new()), Path::new("/b"), l)
                .err()
                .map(|e| e.kind),
            Some(K::InvalidLimits(_))
        ));
    }
}

// ------------------------------------------------------------ source change

fn stream_bound_to_preflight_detects_a_changed_source() {
    let a = format!("{}\n{}\n", task("a"), task("b"));
    let report = preflight_jsonl(
        Cursor::new(a.clone().into_bytes()),
        Path::new("/b"),
        limits(),
    )
    .unwrap();
    assert_eq!(report.records, 2);
    // Same bytes: clean.
    let same: Vec<_> = JsonlTasks::new(
        Cursor::new(a.clone().into_bytes()),
        Path::new("/b"),
        limits(),
    )
    .unwrap()
    .bound_to(report.clone())
    .collect();
    assert!(same.iter().all(Result::is_ok));
    // Same length and record count, one byte different (still valid): detected at EOF.
    let b = a.replacen("l/a.fdmol", "l/z.fdmol", 1);
    assert_eq!(a.len(), b.len());
    let changed: Vec<_> = JsonlTasks::new(Cursor::new(b.into_bytes()), Path::new("/b"), limits())
        .unwrap()
        .bound_to(report.clone())
        .collect();
    assert_eq!(
        changed.last().unwrap().as_ref().unwrap_err().kind,
        K::SourceChanged
    );
    // A source that grew is also detected.
    let grown = format!("{a}{}\n", task("c"));
    let r: Vec<_> = JsonlTasks::new(Cursor::new(grown.into_bytes()), Path::new("/b"), limits())
        .unwrap()
        .bound_to(report)
        .collect();
    assert_eq!(
        r.last().unwrap().as_ref().unwrap_err().kind,
        K::SourceChanged
    );
}

// -------------------------------------------------------------------- SDF

fn sdf(title: &str) -> String {
    format!("{title}\n  prog\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0\nM  END\n> <NAME>\nvalue\n\n$$$$\n")
}

fn sdf_records(
    text: &str,
    policy: SdfIdPolicy,
) -> Vec<Result<fd_cli::screen_intake::SdfRecord, IntakeError>> {
    SdfRecords::new(Cursor::new(text.as_bytes().to_vec()), policy, limits())
        .unwrap()
        .collect()
}

fn multi_sdf_records_split_on_exact_terminator_only() {
    let tricky = "mol1\n  p\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n> <NOTE>\n$$$$ not a terminator\n$$$$$\n\n$$$$\r\n";
    let text = format!("{tricky}{}", sdf("mol2"));
    let r: Vec<_> = sdf_records(&text, SdfIdPolicy::Title)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    assert_eq!(r.len(), 2);
    assert_eq!(
        (r[0].task_id.as_str(), r[0].index, r[0].line),
        ("mol1", 0, 1)
    );
    assert!(r[0].text.contains("$$$$ not a terminator") && r[0].text.contains("$$$$$"));
    assert!(!r[0].text.contains('\r'));
    assert_eq!(
        (r[1].task_id.as_str(), r[1].index, r[1].line),
        ("mol2", 1, 11)
    );
}

fn sdf_malformed_records_are_errors_not_skips() {
    let cases: Vec<(String, K)> = vec![
        (
            "m\n  p\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\n$$$$\n".into(),
            K::MalformedSdf("record has no 'M  END' line"),
        ),
        (format!("{}m3", sdf("m1")), K::UnterminatedSdfRecord),
        (
            format!("{}m3\n  p\n\n  0 0\nM  END\n", sdf("m1")),
            K::UnterminatedSdfRecord,
        ),
        (
            "m\nM  END\n$$$$\n".into(),
            K::MalformedSdf("record has fewer than 4 header lines"),
        ),
        (
            "bad title!\n  p\n\n  0\nM  END\n$$$$\n".into(),
            K::InvalidTaskId("bad title!".into()),
        ),
        (
            "\n  p\n\n  0\nM  END\n$$$$\n".into(),
            K::InvalidTaskId(String::new()),
        ),
        (
            "m\n  p\n\n  0\nM  END\n\0\n$$$$\n".into(),
            K::MalformedSdf("NUL byte in record"),
        ),
    ];
    for (i, (bad, want)) in cases.iter().enumerate() {
        let e = sdf_records(&bad.to_string(), SdfIdPolicy::Title)
            .into_iter()
            .find_map(Result::err)
            .unwrap_or_else(|| panic!("case {i} produced no error"));
        assert_eq!(&e.kind, want, "case {i}");
    }
    // Trailing blank lines after the last terminator are not a record.
    let ok = format!("{}\n\n", sdf("m1"));
    assert!(sdf_records(&ok, SdfIdPolicy::Title)
        .into_iter()
        .all(|r| r.is_ok()));
}

fn sdf_duplicate_titles_fail_preflight_but_indexed_ids_are_unique() {
    let text = format!("{}{}{}", sdf("lig"), sdf("other"), sdf("LIG"));
    let e = preflight_sdf(
        Cursor::new(text.clone().into_bytes()),
        SdfIdPolicy::Title,
        limits(),
    )
    .unwrap_err();
    assert_eq!(
        e.kind,
        K::DuplicateTaskId {
            id: "LIG".into(),
            first_line: 1
        }
    );
    // Same input, titles ignored: 3 distinct ids, no title is used as a path.
    let r = preflight_sdf(
        Cursor::new(text.clone().into_bytes()),
        SdfIdPolicy::Indexed {
            prefix: "lig-".into(),
        },
        limits(),
    )
    .unwrap();
    assert_eq!(r.records, 3);
    let ids: Vec<_> = sdf_records(
        &text,
        SdfIdPolicy::Indexed {
            prefix: "lig-".into(),
        },
    )
    .into_iter()
    .map(|r| r.unwrap().task_id)
    .collect();
    assert_eq!(ids, ["lig-00000000", "lig-00000001", "lig-00000002"]);
    assert!(SdfRecords::new(
        Cursor::new(Vec::new()),
        SdfIdPolicy::Indexed {
            prefix: "../".into()
        },
        limits()
    )
    .is_err());
    assert!(SdfRecords::new(
        Cursor::new(Vec::new()),
        SdfIdPolicy::Indexed {
            prefix: "p".repeat(56)
        },
        limits()
    )
    .is_err());
}

fn sdf_record_size_limit_applies_without_a_terminator() {
    let served = Rc::new(Cell::new(0));
    struct Lines;
    impl Read for Lines {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let line = b"0123456789012345678901234567890123456789\n";
            buf[..line.len()].copy_from_slice(line);
            Ok(line.len())
        }
    }
    let reader = BufReader::with_capacity(
        64,
        Counting {
            inner: Lines,
            served: served.clone(),
        },
    );
    let e = SdfRecords::new(reader, SdfIdPolicy::Title, limits())
        .unwrap()
        .find_map(Result::err)
        .unwrap();
    assert_eq!(e.kind, K::RecordTooLarge { limit: 4096 });
    assert!(
        served.get() <= 4096 + 2 * 64 + 41,
        "served {}",
        served.get()
    );
}

fn sdf_stream_bound_to_preflight_detects_change() {
    let text = format!("{}{}", sdf("a"), sdf("b"));
    let report = preflight_sdf(
        Cursor::new(text.clone().into_bytes()),
        SdfIdPolicy::Title,
        limits(),
    )
    .unwrap();
    let tampered = text.replacen("value", "VALUE", 1);
    let r: Vec<_> = SdfRecords::new(
        Cursor::new(tampered.into_bytes()),
        SdfIdPolicy::Title,
        limits(),
    )
    .unwrap()
    .bound_to(report)
    .collect();
    assert_eq!(
        r.last().unwrap().as_ref().unwrap_err().kind,
        K::SourceChanged
    );
}

// ------------------------------------------------------------ backpressure

#[derive(Debug, Clone, PartialEq)]
struct Item {
    id: u32,
    bytes: usize,
}
impl IntakeItem for Item {
    fn intake_bytes(&self) -> usize {
        self.bytes
    }
}

fn source(
    items: Vec<Item>,
    pulled: Rc<Cell<usize>>,
) -> impl Iterator<Item = Result<Item, IntakeError>> {
    items.into_iter().map(move |i| {
        pulled.set(pulled.get() + 1);
        Ok(i)
    })
}

fn bp(
    batch_items: usize,
    batch_bytes: usize,
    in_items: usize,
    in_bytes: usize,
) -> BackpressureLimits {
    BackpressureLimits {
        max_batch_items: batch_items,
        max_batch_bytes: batch_bytes,
        max_inflight_items: in_items,
        max_inflight_bytes: in_bytes,
    }
}

fn saturation_blocks_reads_and_release_restores_credit() {
    let pulled = Rc::new(Cell::new(0));
    let items: Vec<Item> = (0..20).map(|id| Item { id, bytes: 10 }).collect();
    let mut intake =
        BoundedIntake::new(source(items, pulled.clone()), bp(3, 1000, 5, 1000)).unwrap();

    let Poll::Ready(b1) = intake.poll_batch().unwrap() else {
        panic!()
    };
    assert_eq!(b1.items.iter().map(|i| i.id).collect::<Vec<_>>(), [0, 1, 2]);
    let Poll::Ready(b2) = intake.poll_batch().unwrap() else {
        panic!()
    };
    assert_eq!(b2.items.len(), 2, "only 2 credits left of 5");
    assert_eq!(intake.inflight(), (5, 50));

    let pulled_before = pulled.get();
    for _ in 0..3 {
        assert!(matches!(
            intake.poll_batch().unwrap(),
            Poll::Saturated {
                inflight_items: 5,
                inflight_bytes: 50
            }
        ));
    }
    assert_eq!(
        pulled.get(),
        pulled_before,
        "a saturated poll must not read the source"
    );
    assert_eq!(intake.stats().saturated_polls, 3);

    intake.release(b1.ticket).unwrap();
    let Poll::Ready(b3) = intake.poll_batch().unwrap() else {
        panic!()
    };
    assert_eq!(
        b3.items.iter().map(|i| i.id).collect::<Vec<_>>(),
        [5, 6, 7],
        "order continues, nothing skipped"
    );
    assert!(intake.stats().max_inflight_items <= 5);
    intake.release(b2.ticket).unwrap();
    intake.release(b3.ticket).unwrap();
    assert_eq!(intake.inflight(), (0, 0));
}

fn byte_limit_holds_one_record_without_losing_or_duplicating_it() {
    let pulled = Rc::new(Cell::new(0));
    let sizes = [100, 100, 100, 60, 100, 30];
    let items: Vec<Item> = sizes
        .iter()
        .enumerate()
        .map(|(i, &b)| Item {
            id: i as u32,
            bytes: b,
        })
        .collect();
    let mut intake =
        BoundedIntake::new(source(items, pulled.clone()), bp(10, 250, 10, 250)).unwrap();
    let mut seen = Vec::new();
    loop {
        match intake.poll_batch().unwrap() {
            Poll::Ready(b) => {
                let bytes: usize = b.items.iter().map(|i| i.bytes).sum();
                assert!(bytes <= 250);
                assert!(
                    pulled.get() <= seen.len() + b.items.len() + 1,
                    "at most one record read ahead"
                );
                seen.extend(b.items.iter().map(|i| i.id));
                intake.release(b.ticket).unwrap();
            }
            Poll::Saturated { .. } => panic!("nothing is in flight; must not saturate"),
            Poll::Exhausted => break,
        }
    }
    assert_eq!(seen, [0, 1, 2, 3, 4, 5]);
    let stats = intake.finish().unwrap();
    assert_eq!((stats.items_emitted, stats.bytes_emitted), (6, 490));
    assert!(stats.max_inflight_bytes <= 250);
}

fn record_that_can_never_fit_is_an_error_not_a_stall() {
    let pulled = Rc::new(Cell::new(0));
    let items = vec![Item { id: 0, bytes: 10 }, Item { id: 1, bytes: 500 }];
    let mut intake = BoundedIntake::new(source(items, pulled), bp(4, 100, 4, 300)).unwrap();
    let e = intake.poll_batch().unwrap_err();
    assert!(matches!(
        e.kind,
        K::RecordExceedsInflightLimit { bytes: 500, .. }
    ));
    assert_eq!(intake.inflight(), (0, 0), "no batch was handed out");
    assert_eq!(intake.poll_batch().unwrap_err().kind, K::Aborted);
}

fn source_error_mid_batch_aborts_without_delivering_a_partial_batch() {
    let mut n = 0;
    let src = std::iter::from_fn(move || {
        n += 1;
        match n {
            1 | 2 => Some(Ok(Item { id: n, bytes: 5 })),
            3 => Some(Err(IntakeError {
                kind: K::BlankLine,
                line: Some(3),
            })),
            _ => Some(Ok(Item { id: n, bytes: 5 })),
        }
    });
    let mut intake = BoundedIntake::new(src, bp(10, 100, 10, 100)).unwrap();
    assert_eq!(intake.poll_batch().unwrap_err().kind, K::BlankLine);
    assert_eq!(intake.inflight(), (0, 0));
    assert_eq!(intake.poll_batch().unwrap_err().kind, K::Aborted);
}

fn tickets_cannot_cross_intakes_and_finish_checks_credit() {
    let mk = || {
        BoundedIntake::new(
            source(vec![Item { id: 0, bytes: 1 }], Rc::new(Cell::new(0))),
            bp(1, 10, 1, 10),
        )
        .unwrap()
    };
    let (mut a, mut b) = (mk(), mk());
    let Poll::Ready(batch) = a.poll_batch().unwrap() else {
        panic!()
    };
    assert_eq!(b.release(batch.ticket).unwrap_err().kind, K::ForeignTicket);
    // `a` still has the batch in flight (the foreign release consumed the ticket,
    // so the credit is stuck): finish must refuse to report success.
    assert!(matches!(
        a.finish().unwrap_err().kind,
        K::UnreleasedBatches { items: 1, .. }
    ));

    let mut c = mk();
    assert!(matches!(c.poll_batch().unwrap(), Poll::Ready(_)));
    // Finishing before the source is exhausted and before release is an error.
    let mut d = BoundedIntake::new(
        source(
            (0..3).map(|id| Item { id, bytes: 1 }).collect(),
            Rc::new(Cell::new(0)),
        ),
        bp(1, 10, 3, 10),
    )
    .unwrap();
    let Poll::Ready(first) = d.poll_batch().unwrap() else {
        panic!()
    };
    d.release(first.ticket).unwrap();
    assert_eq!(d.finish().unwrap_err().kind, K::SourceNotExhausted);
}

#[test]
fn randomized_release_order_keeps_invariants_and_delivers_everything_once_in_order() {
    let mut x: u64 = 0x1234_5678_9abc_def0;
    let mut rnd = move |m: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % m as u64) as usize
    };
    let total = 400u32;
    let items: Vec<Item> = (0..total)
        .map(|id| Item {
            id,
            bytes: 1 + rnd(40),
        })
        .collect();
    let limits = bp(7, 120, 20, 300);
    let mut intake = BoundedIntake::new(source(items, Rc::new(Cell::new(0))), limits).unwrap();
    let mut outstanding = Vec::new();
    let mut delivered = Vec::new();
    let mut exhausted = false;
    let mut guard = 0;
    while !(exhausted && outstanding.is_empty()) {
        guard += 1;
        assert!(guard < 100_000, "livelock");
        if !exhausted && (outstanding.is_empty() || rnd(2) == 0) {
            match intake.poll_batch().unwrap() {
                Poll::Ready(b) => {
                    assert!(b.items.len() <= 7);
                    assert!(b.items.iter().map(|i| i.bytes).sum::<usize>() <= 120);
                    delivered.extend(b.items.iter().map(|i| i.id));
                    outstanding.push(b.ticket);
                }
                Poll::Saturated { .. } => {
                    assert!(!outstanding.is_empty(), "saturated with nothing in flight")
                }
                Poll::Exhausted => exhausted = true,
            }
        } else if !outstanding.is_empty() {
            let t = outstanding.swap_remove(rnd(outstanding.len()));
            intake.release(t).unwrap();
        }
        let (i, b) = intake.inflight();
        assert!(i <= 20 && b <= 300, "in-flight {i}/{b} exceeds limits");
    }
    assert_eq!(delivered, (0..total).collect::<Vec<_>>());
    let stats = intake.finish().unwrap();
    assert_eq!(stats.items_emitted, u64::from(total));
    assert!(stats.max_inflight_items <= 20 && stats.max_inflight_bytes <= 300);
}

fn backpressure_limits_are_validated() {
    for bad in [
        bp(0, 1, 1, 1),
        bp(1, 0, 1, 1),
        bp(2, 1, 1, 1),
        bp(1, 5, 1, 4),
    ] {
        let r = BoundedIntake::new(std::iter::empty::<Result<Item, IntakeError>>(), bad);
        assert!(
            matches!(r.err().map(|e| e.kind), Some(K::InvalidLimits(_))),
            "{bad:?}"
        );
    }
}

#[test]
fn real_jsonl_stream_flows_through_bounded_intake_with_accounting() {
    let text = jsonl((0..30).map(|i| format!("job{i}")).collect());
    let bytes = text.len();
    let stream =
        JsonlTasks::new(Cursor::new(text.into_bytes()), Path::new("/b"), limits()).unwrap();
    let per = task("job0").len();
    let mut intake = BoundedIntake::new(stream, bp(4, per * 4, 8, per * 8)).unwrap();
    let mut ids = Vec::new();
    let mut held = Vec::new();
    loop {
        match intake.poll_batch().unwrap() {
            Poll::Ready(b) => {
                ids.extend(b.items.iter().map(|t| t.task_id.clone()));
                held.push(b.ticket);
            }
            Poll::Saturated { .. } => {
                for t in held.drain(..) {
                    intake.release(t).unwrap();
                }
            }
            Poll::Exhausted => break,
        }
    }
    for t in held.drain(..) {
        intake.release(t).unwrap();
    }
    assert_eq!(ids.len(), 30);
    assert_eq!(ids[29], "job29");
    let s = intake.finish().unwrap();
    assert!(s.saturated_polls > 0 && s.max_inflight_items <= 8);
    assert!(s.bytes_emitted as usize <= bytes);
}

#[test]
fn jsonl_parsing_and_error_reporting() {
    jsonl_parses_all_fields_resolves_paths_and_counts();
    malformed_records_are_explicit_errors_with_their_line_number();
    utf8_pair_escape_is_accepted_and_invalid_utf8_is_rejected();
    failed_stream_is_finished_and_yields_nothing_more();
}

#[test]
fn preflight_duplicates_and_source_change_detection() {
    duplicate_task_ids_fail_preflight_including_case_collisions();
    preflight_rejection_happens_before_any_task_is_handed_out();
    stream_bound_to_preflight_detects_a_changed_source();
    sdf_stream_bound_to_preflight_detects_change();
}

#[test]
fn jsonl_line_record_and_byte_limits() {
    unbounded_line_without_newline_is_cut_off_at_the_limit();
    line_exactly_at_the_limit_is_accepted_one_over_is_not();
    record_and_byte_limits_stop_reading_early();
    invalid_limits_are_rejected_up_front();
}

#[test]
fn sdf_record_splitting_and_limits() {
    multi_sdf_records_split_on_exact_terminator_only();
    sdf_malformed_records_are_errors_not_skips();
    sdf_duplicate_titles_fail_preflight_but_indexed_ids_are_unique();
    sdf_record_size_limit_applies_without_a_terminator();
}

#[test]
fn backpressure_saturation_release_and_limits() {
    saturation_blocks_reads_and_release_restores_credit();
    byte_limit_holds_one_record_without_losing_or_duplicating_it();
    record_that_can_never_fit_is_an_error_not_a_stall();
    backpressure_limits_are_validated();
}

#[test]
fn mid_batch_failure_atomicity_and_ticket_ownership() {
    source_error_mid_batch_aborts_without_delivering_a_partial_batch();
    tickets_cannot_cross_intakes_and_finish_checks_credit();
}

// ------------------------------------------------------------------ SMILES

fn smi_rows(bytes: &[u8]) -> Vec<Result<SmilesRow, IntakeError>> {
    SmilesRows::new(Cursor::new(bytes.to_vec()), limits())
        .unwrap()
        .collect()
}

fn smi_ok(bytes: &[u8]) -> Vec<SmilesRow> {
    smi_rows(bytes).into_iter().map(Result::unwrap).collect()
}

#[test]
fn smiles_rows_keep_order_labels_duplicates_and_exact_hashes() {
    let rows = smi_ok(b"CCO\tethanol\nCCO\tethanol\nc1ccccc1\nCCO\tother\n");
    assert_eq!(rows.len(), 4);
    assert_eq!(
        rows.iter().map(|r| r.ordinal).collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );
    let rec = |i: usize| rows[i].record.clone().unwrap();
    assert_eq!(rec(0).smiles, "CCO");
    assert_eq!(rec(0).label.as_deref(), Some("ethanol"));
    assert_eq!(rec(2).label, None);
    // Duplicate rows are separate rows with identical digests but distinct ordinals.
    assert_eq!(rows[0].source_sha256, rows[1].source_sha256);
    assert_ne!(rows[0].source_sha256, rows[3].source_sha256);
    assert_eq!(
        rows[0].source_sha256,
        fd_chem::sha256_hex(b"CCO\tethanol\n")
    );
    assert_eq!(
        (rows[1].byte_offset, rows[1].source_bytes),
        (12, 12),
        "offsets are physical byte positions"
    );
    assert!(rows.iter().all(|r| r.line_end == LineEnd::Lf));
}

#[test]
fn smiles_crlf_and_final_row_without_newline_hash_exact_bytes() {
    let rows = smi_ok(b"CCO\r\nCCN");
    assert_eq!(rows[0].line_end, LineEnd::CrLf);
    assert_eq!(rows[0].record.clone().unwrap().smiles, "CCO");
    assert_eq!(rows[0].source_sha256, fd_chem::sha256_hex(b"CCO\r\n"));
    assert_eq!(rows[0].source_bytes, 5);
    assert_eq!(rows[1].line_end, LineEnd::Eof);
    assert_eq!(rows[1].source_sha256, fd_chem::sha256_hex(b"CCN"));
    assert_eq!(rows[1].ordinal, 2);
    // A trailing newline does not create an extra empty row.
    assert_eq!(smi_ok(b"CCO\n").len(), 1);
    assert!(smi_ok(b"").is_empty());
}

#[test]
fn smiles_bare_terminal_cr_is_content_not_a_crlf() {
    let rows = smi_ok(b"CCO\r");
    assert_eq!(rows[0].line_end, LineEnd::Eof);
    assert_eq!(rows[0].source_bytes, 4);
    assert_eq!(rows[0].source_sha256, fd_chem::sha256_hex(b"CCO\r"));
    assert_eq!(rows[0].record, Err(Rej::InvalidSmilesByte));
    let rows = smi_ok(b"CCO\tname\r");
    assert_eq!(rows[0].record, Err(Rej::InvalidLabel));
    // Terminated CRLF is unchanged.
    assert_eq!(smi_ok(b"CCO\r\n")[0].line_end, LineEnd::CrLf);
}

#[test]
fn smiles_credit_charges_owned_row_bytes_not_source_bytes() {
    let rows = smi_ok(b"\nCCO\tlabel\n");
    let fixed = std::mem::size_of::<SmilesRow>() + 64;
    // A rejected blank row is one source byte but still owns a digest.
    assert_eq!(rows[0].source_bytes, 1);
    assert!(rows[0].intake_bytes() >= fixed);
    assert!(rows[1].intake_bytes() >= fixed + "CCO".len() + "label".len());
}

#[test]
fn smiles_row_errors_are_yielded_and_the_next_row_survives() {
    let rows = smi_ok(b"CCO\n\n   \n\tid\nC C\nCCO\t\nCCO\ta\tb\nCCO\tbad\x01\n\xff\xfe\nCCN\n");
    let kinds: Vec<_> = rows.iter().map(|r| r.record.clone().err()).collect();
    assert_eq!(
        kinds,
        [
            None,
            Some(Rej::BlankLine),
            Some(Rej::BlankLine),
            Some(Rej::EmptySmiles),
            Some(Rej::InvalidSmilesByte),
            Some(Rej::EmptyLabel),
            Some(Rej::TooManyFields),
            Some(Rej::InvalidLabel),
            Some(Rej::InvalidUtf8),
            None,
        ]
    );
    assert_eq!(rows[9].ordinal, 10);
    assert_eq!(rows[8].source_sha256, fd_chem::sha256_hex(b"\xff\xfe\n"));
    // Non-ASCII SMILES is rejected; non-ASCII label is metadata.
    let rows = smi_ok("C\u{e9}\nCCO\t\u{b3b5}\n".as_bytes());
    assert_eq!(rows[0].record, Err(Rej::InvalidSmilesByte));
    assert_eq!(
        rows[1].record.clone().unwrap().label.as_deref(),
        Some("\u{b3b5}")
    );
}

#[test]
fn smiles_hard_limits_are_terminal_with_a_resumable_boundary() {
    // Over-long line: rows before it are delivered, then one terminal error.
    let mut data = b"CCO\nCCN\n".to_vec();
    data.extend(std::iter::repeat_n(b'C', 600));
    data.extend_from_slice(b"\nCCC\n");
    let mut it = SmilesRows::new(Cursor::new(data), limits()).unwrap();
    assert!(it.next().unwrap().is_ok() && it.next().unwrap().is_ok());
    let e = it.next().unwrap().unwrap_err();
    assert_eq!((e.kind, e.line), (K::LineTooLong { limit: 512 }, Some(3)));
    assert!(it.next().is_none());
    assert_eq!(it.boundary(), SmilesBoundary { rows: 2, bytes: 8 });

    // Row cap counts rejected rows too.
    let l = IntakeLimits {
        max_records: 2,
        ..limits()
    };
    let mut it = SmilesRows::new(Cursor::new(b"CCO\n\nCCN\n".to_vec()), l).unwrap();
    assert!(it.next().unwrap().is_ok() && it.next().unwrap().is_ok());
    let e = it.next().unwrap().unwrap_err();
    assert_eq!((e.kind, e.line), (K::TooManyRecords { limit: 2 }, Some(3)));
    assert_eq!(it.boundary().rows, 2);

    // Total byte cap.
    let l = IntakeLimits {
        max_total_bytes: 6,
        ..limits()
    };
    let r: Vec<_> = SmilesRows::new(Cursor::new(b"CCO\nCCN\nCCC\n".to_vec()), l)
        .unwrap()
        .collect();
    assert_eq!(r.len(), 2);
    assert_eq!(
        r[1].as_ref().unwrap_err().kind,
        K::TotalBytesExceeded { limit: 6 }
    );
}

struct FailAfter(Cursor<Vec<u8>>);
impl Read for FailAfter {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self.0.read(buf)? {
            0 => Err(std::io::Error::other("disk gone")),
            n => Ok(n),
        }
    }
}

#[test]
fn smiles_io_failure_after_rows_is_terminal_not_a_truncated_success() {
    let reader = BufReader::with_capacity(4, FailAfter(Cursor::new(b"CCO\nCCN\n".to_vec())));
    let mut it = SmilesRows::new(reader, limits()).unwrap();
    assert!(it.next().unwrap().is_ok() && it.next().unwrap().is_ok());
    let e = it.next().unwrap().unwrap_err();
    assert!(matches!(e.kind, K::Io(_)));
    assert!(it.next().is_none());
    assert_eq!(it.boundary().rows, 2);
}

#[test]
fn smiles_unterminated_long_stream_reads_incrementally() {
    let served = Rc::new(Cell::new(0));
    let reader = BufReader::with_capacity(
        16,
        Counting {
            inner: std::io::repeat(b'C'),
            served: served.clone(),
        },
    );
    let e = SmilesRows::new(reader, limits())
        .unwrap()
        .find_map(Result::err)
        .unwrap();
    assert_eq!(e.kind, K::LineTooLong { limit: 512 });
    assert!(served.get() <= 512 + 2 * 16, "served {}", served.get());

    // Rows are pulled lazily: one row's worth of reads for one `next`.
    let served = Rc::new(Cell::new(0));
    let body: Vec<u8> = b"CCO\n".repeat(10_000);
    let reader = BufReader::with_capacity(
        16,
        Counting {
            inner: Cursor::new(body),
            served: served.clone(),
        },
    );
    let mut it = SmilesRows::new(
        reader,
        IntakeLimits {
            max_records: 1 << 20,
            ..limits()
        },
    )
    .unwrap();
    it.next().unwrap().unwrap();
    assert!(served.get() <= 16, "served {}", served.get());
}

#[test]
fn smiles_rows_flow_through_credit_without_dropping_rejections() {
    let mut text = Vec::new();
    for i in 0..40 {
        if i % 7 == 3 {
            text.extend_from_slice(b"\n");
        } else {
            text.extend_from_slice(format!("CCO\tm{i}\n").as_bytes());
        }
    }
    let stream = SmilesRows::new(Cursor::new(text), limits()).unwrap();
    let mut intake = BoundedIntake::new(stream, bp(4, 2048, 8, 4096)).unwrap();
    let mut ordinals = Vec::new();
    let mut held = Vec::new();
    loop {
        match intake.poll_batch().unwrap() {
            Poll::Ready(b) => {
                ordinals.extend(b.items.iter().map(|r| r.ordinal));
                held.push(b.ticket);
            }
            Poll::Saturated { .. } => {
                for t in held.drain(..) {
                    intake.release(t).unwrap();
                }
            }
            Poll::Exhausted => break,
        }
    }
    for t in held.drain(..) {
        intake.release(t).unwrap();
    }
    assert_eq!(ordinals, (1..=40).collect::<Vec<u64>>());
    let s = intake.finish().unwrap();
    assert!(s.saturated_polls > 0 && s.max_inflight_items <= 8 && s.max_inflight_bytes <= 4096);

    // A hard error aborts the intake after the preceding rows were delivered.
    let stream = SmilesRows::new(
        Cursor::new(b"CCO\nCCN\n".to_vec()),
        IntakeLimits {
            max_records: 1,
            ..limits()
        },
    )
    .unwrap();
    let mut intake = BoundedIntake::new(stream, bp(1, 1024, 4, 2048)).unwrap();
    assert!(matches!(intake.poll_batch().unwrap(), Poll::Ready(_)));
    let e = intake.poll_batch().unwrap_err();
    assert_eq!(e.kind, K::TooManyRecords { limit: 1 });
}
