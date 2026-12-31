//! Build in a private sibling directory. Publication is one atomic,
//! no-replace operation even if a competing destination is an empty directory.
use super::*;
use std::path::PathBuf;

pub(crate) fn random_id() -> io::Result<String> {
    let mut nonce = [0u8; 32];
    File::open("/dev/urandom")?.read_exact(&mut nonce)?;
    Ok(sha256_hex(&nonce))
}

pub(crate) struct Staging {
    pub(crate) path: PathBuf,
    published: bool,
}

impl Staging {
    /// Private staging directory of `id` under `parent`. The id is checked
    /// before any filesystem use, so it always names a single child entry.
    pub(super) fn path_of(parent: &Path, id: &str) -> io::Result<PathBuf> {
        if !super::canonical::valid_run_id(id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "staging id must be 1-64 characters of [A-Za-z0-9._-]",
            ));
        }
        Ok(parent.join(format!(".fd-stage-{id}")))
    }

    pub(crate) fn new(parent: &Path, id: &str) -> io::Result<Self> {
        let path = Self::path_of(parent, id)?;
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&path)?;
        Ok(Self {
            path,
            published: false,
        })
    }

    /// Take ownership of a staged directory a previous process left behind.
    pub(super) fn adopt(path: PathBuf) -> Self {
        Self {
            path,
            published: false,
        }
    }

    /// Publish a stage that must survive a failed publication, such as the
    /// verified copy a previous process left behind.
    pub(super) fn publish_retained(path: PathBuf, dest: &Path) -> io::Result<()> {
        let mut stage = Self::adopt(path);
        // Disarms removal on drop before the rename is attempted.
        stage.published = true;
        stage.publish(dest)
    }

    /// Keep the staged directory on disk and return its path.
    pub(super) fn persist(mut self) -> PathBuf {
        self.published = true;
        self.path.clone()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn publish(mut self, dest: &Path) -> io::Result<()> {
        use rustix::fs::{renameat_with, RenameFlags, CWD};
        renameat_with(CWD, &self.path, CWD, dest, RenameFlags::NOREPLACE)?;
        self.published = true;
        let parent = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        File::open(parent)?.sync_all()
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn publish(self, _dest: &Path) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Parquet preview publication requires Linux no-replace rename",
        ))
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn concurrent_publication_preserves_exactly_one_complete_directory() {
        let parent = std::env::temp_dir().join(random_id().unwrap());
        fs::create_dir(&parent).unwrap();
        let dest = parent.join("dataset");
        let barrier = Arc::new(Barrier::new(2));
        let outcomes = std::thread::scope(|scope| {
            let writers = ["first", "second"].map(|id| {
                let stage = Staging::new(&parent, id).unwrap();
                fs::write(stage.path.join("manifest.json"), id).unwrap();
                let b = barrier.clone();
                let path = &dest;
                scope.spawn(move || {
                    b.wait();
                    stage.publish(path).map(|_| id)
                })
            });
            writers.map(|w| w.join().unwrap())
        });
        let winners: Vec<_> = outcomes.into_iter().filter_map(|r| r.ok()).collect();
        assert_eq!(winners.len(), 1);
        assert_eq!(
            fs::read_to_string(dest.join("manifest.json")).unwrap(),
            winners[0]
        );
        assert_eq!(fs::read_dir(&parent).unwrap().count(), 1);
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn incomplete_staging_and_existing_empty_destination_are_never_published_over() {
        let parent = std::env::temp_dir().join(random_id().unwrap());
        fs::create_dir(&parent).unwrap();
        let dest = parent.join("dataset");
        {
            let stage = Staging::new(&parent, "unfinished").unwrap();
            fs::write(stage.path.join("one-table"), "incomplete").unwrap();
        }
        assert_eq!(fs::read_dir(&parent).unwrap().count(), 0);
        fs::create_dir(&dest).unwrap();
        let stage = Staging::new(&parent, "ready").unwrap();
        fs::write(stage.path.join("manifest.json"), "complete").unwrap();
        assert_eq!(
            stage.publish(&dest).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read_dir(dest).unwrap().count(), 0);
        assert_eq!(fs::read_dir(&parent).unwrap().count(), 1);
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn canonical_staging_ids_are_checked_before_any_filesystem_use() {
        let parent = std::env::temp_dir().join(random_id().unwrap());
        fs::create_dir(&parent).unwrap();
        fs::create_dir(parent.join(".fd-stage-a")).unwrap();
        for bad in ["a/b", "", "../x", &"x".repeat(65)] {
            assert_eq!(
                Staging::path_of(&parent, bad).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert!(Staging::new(&parent, bad).is_err());
        }
        assert_eq!(fs::read_dir(parent.join(".fd-stage-a")).unwrap().count(), 0);
        assert_eq!(fs::read_dir(&parent).unwrap().count(), 1);
        assert_eq!(
            Staging::path_of(&parent, "run-0.x_1").unwrap(),
            parent.join(".fd-stage-run-0.x_1")
        );
        fs::remove_dir_all(parent).unwrap();
    }
}
