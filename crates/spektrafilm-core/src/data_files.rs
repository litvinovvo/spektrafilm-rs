//! Data-file access for profiles, spectral LUTs and filter databases.
//!
//! Native builds read from disk. Browser builds have no filesystem, so the
//! host registers file contents under the same paths before building a
//! pipeline (see `spektrafilm-web`).

use std::path::Path;

/// Read a data file's bytes.
pub fn read(path: &Path) -> std::io::Result<Vec<u8>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::fs::read(path)
    }
    #[cfg(target_arch = "wasm32")]
    {
        registry::read(path)
    }
}

/// Register a file's contents for [`read`]. Only meaningful on wasm, where
/// there is no filesystem; native builds ignore it and keep reading disk.
pub fn register(path: &Path, bytes: Vec<u8>) {
    #[cfg(target_arch = "wasm32")]
    registry::register(path, bytes);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (path, bytes);
}

/// Whether a file has been registered (wasm) or exists on disk (native).
pub fn exists(path: &Path) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        path.exists()
    }
    #[cfg(target_arch = "wasm32")]
    {
        registry::exists(path)
    }
}

#[cfg(target_arch = "wasm32")]
mod registry {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, OnceLock};

    fn files() -> &'static Mutex<HashMap<PathBuf, Arc<Vec<u8>>>> {
        static FILES: OnceLock<Mutex<HashMap<PathBuf, Arc<Vec<u8>>>>> = OnceLock::new();
        FILES.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub fn register(path: &Path, bytes: Vec<u8>) {
        files().lock().unwrap().insert(path.to_path_buf(), Arc::new(bytes));
    }

    pub fn exists(path: &Path) -> bool {
        files().lock().unwrap().contains_key(path)
    }

    pub fn read(path: &Path) -> std::io::Result<Vec<u8>> {
        files()
            .lock()
            .unwrap()
            .get(path)
            .map(|bytes| bytes.as_ref().clone())
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("data file not registered: {}", path.display()),
                )
            })
    }
}
