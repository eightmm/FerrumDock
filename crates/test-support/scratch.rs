//! Test-only scratch directory owner, included by suites as a private
//! `#[path]` module.

use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

const ATTEMPTS: usize = 1024;

/// A directory that `new_in` created exclusively, so dropping it removes only
/// this owner's files.
pub struct Scratch(pub PathBuf);

impl Scratch {
    /// `new_in` under the absolute temporary directory.
    pub fn new(name: &str) -> Self {
        Self::new_in(&std::path::absolute(std::env::temp_dir()).unwrap(), name)
    }

    /// Creates the first free `{name}-{pid}-{n}` directly under `parent` with
    /// owner-only permissions. Occupied names of any entry type are skipped
    /// untouched; nothing is deleted before creation.
    pub fn new_in(parent: &Path, name: &str) -> Self {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        for n in 0..ATTEMPTS {
            let child = format!("{name}-{}-{n}", std::process::id());
            let mut components = Path::new(&child).components();
            assert!(
                matches!(components.next(), Some(Component::Normal(_)))
                    && components.next().is_none(),
                "scratch name {child:?} is not a single path component"
            );
            let root = parent.join(child);
            match builder.create(&root) {
                Ok(()) => return Self(root),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                Err(e) => panic!("cannot create {}: {e}", root.display()),
            }
        }
        panic!("no free scratch directory for {name:?} after {ATTEMPTS} attempts");
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(e) = fs::remove_dir_all(&self.0) {
            if !std::thread::panicking() {
                panic!("cannot remove {}: {e}", self.0.display());
            }
        }
    }
}
