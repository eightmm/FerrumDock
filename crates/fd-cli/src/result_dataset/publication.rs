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
    pub(crate) fn new(parent: &Path, id: &str) -> io::Result<Self> {
        let path = parent.join(format!(".fd-stage-{id}"));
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
}
