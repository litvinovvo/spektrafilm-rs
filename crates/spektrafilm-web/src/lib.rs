//! Browser bindings for spektrafilm-rs.
//!
//! The browser has no filesystem and cannot block on GPU work, so this crate:
//!
//! - exposes [`register_data_file`] for the host to supply profiles, the
//!   spectral upsampling LUT and the neutral-filter database;
//! - runs the GPU-resident film chain on WebGPU through wgpu, submitting it
//!   synchronously from inside [`Pipeline::process`] and awaiting the
//!   readback afterwards.
//!
//! Everything outside the resident chain runs on the CPU backend, which never
//! blocks on GPU polling.

use std::path::{Path, PathBuf};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Mutex;

use spektrafilm_core::data_files;
use spektrafilm_core::params::RuntimeParams;
use spektrafilm_core::pipeline::Pipeline;
use spektrafilm_core::profile::{self, Profile};
use spektrafilm_gpu::cpu_backend::CpuBackend;
use spektrafilm_gpu::wgpu_backend::{PendingFilmChain, WgpuBackend};
use spektrafilm_gpu::{ComputeBackend, FilmChainParams, Lut3D};
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::{from_f32, to_f32};
use wasm_bindgen::prelude::*;

/// Virtual root under which the host registers data files.
const DATA_ROOT: &str = "/spektrafilm";

#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
}

fn data_root() -> &'static Path {
    Path::new(DATA_ROOT)
}

fn data_path(relative: &str) -> PathBuf {
    data_root().join(relative.trim_start_matches('/'))
}

/// Register a data file, addressed relative to the spektrafilm data
/// directory (for example `profiles/kodak_portra_400.json`).
#[wasm_bindgen(js_name = registerDataFile)]
pub fn register_data_file(relative_path: &str, bytes: Vec<u8>) {
    data_files::register(&data_path(relative_path), bytes);
}

/// Whether a data file has been registered.
#[wasm_bindgen(js_name = hasDataFile)]
pub fn has_data_file(relative_path: &str) -> bool {
    data_files::exists(&data_path(relative_path))
}

/// Read the `target_print` a film profile recommends, if any. The profile
/// must already be registered.
#[wasm_bindgen(js_name = targetPrint)]
pub fn target_print(film: &str) -> Result<Option<String>, JsError> {
    Ok(load_profile(film)?.info.target_print)
}

fn load_profile(stock: &str) -> Result<Profile, JsError> {
    profile::load_profile_by_name(data_root(), stock)
        .map_err(|e| JsError::new(&format!("loading profile {stock}: {e}")))
}

/// Backend whose resident chain submits GPU work and leaves the readback to
/// an awaited future. All other operations use the CPU backend.
struct SubmitBackend {
    gpu: WgpuBackend,
    cpu: CpuBackend,
    pending: Mutex<Option<PendingFilmChain>>,
}

impl ComputeBackend for SubmitBackend {
    fn colorspace_convert(&self, img: &ImageBuf, matrix: &[[f32; 3]; 3]) -> ImageBuf {
        self.cpu.colorspace_convert(img, matrix)
    }

    fn cctf_encode_srgb(&self, img: &ImageBuf) -> ImageBuf {
        self.cpu.cctf_encode_srgb(img)
    }

    fn cctf_decode_srgb(&self, img: &ImageBuf) -> ImageBuf {
        self.cpu.cctf_decode_srgb(img)
    }

    fn gaussian_blur(&self, img: &ImageBuf, sigma: f32) -> ImageBuf {
        self.cpu.gaussian_blur(img, sigma)
    }

    fn table_lookup(&self, img: &ImageBuf, table_x: &[f32], table_y: &[[f32; 3]]) -> ImageBuf {
        self.cpu.table_lookup(img, table_x, table_y)
    }

    fn lut3d_interp(&self, img: &ImageBuf, lut: &Lut3D) -> ImageBuf {
        self.cpu.lut3d_interp(img, lut)
    }

    fn try_run_film_chain(&self, params: &FilmChainParams<'_>) -> Option<ImageBuf> {
        let pending = self.gpu.submit_film_chain(params);
        let (width, height) = (pending.width(), pending.height());
        *self.pending.lock().unwrap() = Some(pending);
        // Placeholder: the real pixels are read back asynchronously.
        Some(ImageBuf {
            width,
            height,
            data: Vec::new(),
        })
    }

    fn resident_chain_applies_post_scan(&self) -> bool {
        true
    }

    fn is_gpu(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        "wgpu (WebGPU)"
    }
}

/// A WebGPU device plus the backend that drives it.
#[wasm_bindgen]
pub struct Engine {
    backend: Rc<SubmitBackend>,
}

#[wasm_bindgen]
impl Engine {
    /// Request a WebGPU adapter and device.
    pub async fn create() -> Result<Engine, JsError> {
        let gpu = WgpuBackend::new_async()
            .await
            .ok_or_else(|| JsError::new("WebGPU adapter or device is unavailable"))?;
        Ok(Engine {
            backend: Rc::new(SubmitBackend {
                gpu,
                cpu: CpuBackend,
                pending: Mutex::new(None),
            }),
        })
    }

    /// Build a pipeline for a film and print stock. `params_json` holds
    /// partial `RuntimeParams` overrides; omitted fields keep their defaults.
    /// Pass the film itself as `print` together with `io.scan_film` to scan
    /// the developed film directly.
    #[wasm_bindgen(js_name = createPipeline)]
    pub fn create_pipeline(
        &self,
        film: &str,
        print: &str,
        params_json: &str,
    ) -> Result<FilmPipeline, JsError> {
        let params: RuntimeParams = serde_json::from_str(params_json)
            .map_err(|e| JsError::new(&format!("invalid spektrafilm params: {e}")))?;
        let film = load_profile(film)?;
        let print = load_profile(print)?;
        let pipeline = Pipeline::new_with_spectral(film, print, params, data_root())
            .map_err(|e| JsError::new(&e))?;
        Ok(FilmPipeline {
            pipeline: Rc::new(RefCell::new(pipeline)),
        })
    }

    /// Process interleaved RGB f32 pixels (`width * height * 3`). Resolves to
    /// interleaved RGB f32 output of the same size. `grain_seed` selects the
    /// grain pattern, so pass a different value per video frame.
    pub fn process(
        &self,
        pipeline: &FilmPipeline,
        width: u32,
        height: u32,
        rgb: Vec<f32>,
        grain_seed: u32,
    ) -> Result<js_sys::Promise, JsError> {
        let expected = width as usize * height as usize * 3;
        if rgb.len() != expected {
            return Err(JsError::new(&format!(
                "expected {expected} RGB values for {width}x{height}, got {}",
                rgb.len()
            )));
        }
        let backend = Rc::clone(&self.backend);
        let pipeline = Rc::clone(&pipeline.pipeline);
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            let image = ImageBuf::from_data(width, height, rgb.into_iter().map(from_f32).collect());
            pipeline.borrow_mut().grain_seed = grain_seed;
            let fallback = pipeline.borrow().process(image, backend.as_ref());
            let pending = backend.pending.lock().unwrap().take();
            let output = match pending {
                Some(pending) => backend
                    .gpu
                    .read_film_chain(pending)
                    .await
                    .map_err(|e| JsValue::from(JsError::new(&e)))?,
                // The pipeline fell back to its CPU stages.
                None => fallback,
            };
            let data: Vec<f32> = output.data.iter().map(|&v| to_f32(v)).collect();
            Ok(js_sys::Float32Array::from(data.as_slice()).into())
        }))
    }
}

/// A configured film → print → scan pipeline.
#[wasm_bindgen]
pub struct FilmPipeline {
    pipeline: Rc<RefCell<Pipeline>>,
}
