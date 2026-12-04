//! Cross-process OS file lock (`flock`) that serializes live speaker and
//! microphone turns across overlapping `voice` processes without a daemon.
//!
//! Uses `std::fs::File::try_lock()` on `~/.voice/audio.lock`. Because the lock
//! is held by the kernel on the open file descriptor, it is released
//! automatically when `AudioLock` drops or if the process crashes / receives
//! `SIGKILL`.

use crate::{interrupted, QUIET};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::Duration;

const LOCK_ENV: &str = "VOICE_AUDIO_LOCK";
const POLL_INTERVAL: Duration = Duration::from_millis(25);

/// Guard representing exclusive access to local audio I/O.
pub struct AudioLock {
    file: File,
}

impl Drop for AudioLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Resolve the lockfile path (`~/.voice/audio.lock`, overridable via `VOICE_AUDIO_LOCK`).
pub fn lock_path() -> PathBuf {
    if let Ok(path) = std::env::var(LOCK_ENV) {
        if !path.trim().is_empty() {
            return PathBuf::from(path);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".voice")
        .join("audio.lock")
}

/// Acquire the cross-process audio lock, waiting cleanly if another `voice`
/// process is speaking or listening. Returns `Ok(None)` if interrupted while
/// waiting.
pub fn acquire() -> Result<Option<AudioLock>, String> {
    acquire_at(&lock_path())
}

fn acquire_at(path: &std::path::Path) -> Result<Option<AudioLock>, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create lock dir {}: {e}", parent.display()))?;
    }

    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(path)
        .map_err(|e| format!("open audio lock {}: {e}", path.display()))?;

    let mut announced = false;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(Some(AudioLock { file })),
            Err(TryLockError::WouldBlock) => {
                if interrupted() {
                    return Ok(None);
                }
                if !announced && !QUIET.load(Ordering::Relaxed) {
                    eprintln!("Waiting for active voice session...");
                    announced = true;
                }
                std::thread::sleep(POLL_INTERVAL);
            }
            Err(TryLockError::Error(e)) => {
                return Err(format!("lock audio file {}: {e}", path.display()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn serializes_concurrent_acquires_and_releases_on_drop() {
        let path =
            std::env::temp_dir().join(format!("voice-audio-lock-test-{}.lock", std::process::id()));
        let _ = fs::remove_file(&path);

        let guard = acquire_at(&path).unwrap().expect("first lock acquired");

        let path_for_thread = path.clone();
        let entered = Arc::new(Barrier::new(2));
        let entered_clone = entered.clone();
        let acquired = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let acquired_clone = acquired.clone();

        let handle = std::thread::spawn(move || {
            entered_clone.wait();
            let _second = acquire_at(&path_for_thread)
                .unwrap()
                .expect("second lock acquired after drop");
            acquired_clone.store(true, Ordering::SeqCst);
        });

        entered.wait();
        std::thread::sleep(Duration::from_millis(75));
        assert!(
            !acquired.load(Ordering::SeqCst),
            "second caller must wait while first lock is held"
        );

        drop(guard);
        handle.join().unwrap();
        assert!(acquired.load(Ordering::SeqCst));

        let _ = fs::remove_file(&path);
    }
}
