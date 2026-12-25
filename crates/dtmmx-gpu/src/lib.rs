//! dtmmx-gpu: wgpu compute backend (Point 49 starter).
use num_complex::Complex;
use wgpu::util::DeviceExt;

pub type C32 = Complex<f32>;

/// Everything a kernel needs: the logical device and its command queue.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
}

#[derive(Debug)]
pub enum GpuError {
    NoAdapter(String),
    Device(String),
    Map(String),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for GpuError {}

impl Gpu {
    /// Picks the best adapter (discrete > integrated > software) and opens a device.
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        let info = adapter.get_info();
        let limits = adapter.limits(); // ask for everything the hardware offers
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("dtmmx"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::Device(e.to_string()))?;
        Ok(Self { device, queue, info, limits })
    }

    /// Uploads complex numbers as a storage buffer (each element = vec2<f32>).
    pub fn upload(&self, data: &[C32]) -> wgpu::Buffer {
        let raw: Vec<[f32; 2]> = data.iter().map(|z| [z.re, z.im]).collect();
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("complex"),
            contents: bytemuck::cast_slice(&raw),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
    }

    /// Copies a storage buffer back to the CPU (blocks until the GPU is done).
    pub fn download(&self, buf: &wgpu::Buffer) -> Result<Vec<C32>, GpuError> {
        let size = buf.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Map(e.to_string()))?;
        rx.recv().unwrap().map_err(|e| GpuError::Map(e.to_string()))?;
        let out = {
            let bytes = slice.get_mapped_range().map_err(|e| GpuError::Map(e.to_string()))?;
            let raw: &[[f32; 2]] = bytemuck::cast_slice(&bytes);
            raw.iter().map(|v| C32::new(v[0], v[1])).collect()
        };
        staging.unmap();
        Ok(out)
    }
}

/// First kernel: a[i] = a[i] * b[i] for complex vectors.
pub struct ComplexMul {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

const WORKGROUP: u32 = 64;

const COMPLEX_MUL_WGSL: &str = include_str!("shaders/complex_mul.wgsl");

impl ComplexMul {
    pub fn new(gpu: &Gpu) -> Self {
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("complex_mul"),
            source: wgpu::ShaderSource::Wgsl(COMPLEX_MUL_WGSL.into()),
        });
        let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("complex_mul"),
            layout: None, // let wgpu derive the bind group layout from the shader
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        Self { pipeline, layout }
    }

    /// Records a[i] *= b[i] into `enc` (nothing runs until the encoder is submitted).
    pub fn record(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, a: &wgpu::Buffer, b: &wgpu::Buffer) {
        let n = (a.size() / 8) as u32;
        let params = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::cast_slice(&[n, 0, 0, 0]), // uniforms are padded to 16 bytes
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("complex_mul"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(n.div_ceil(WORKGROUP), 1, 1);
    }
}

/// 16-bytes in the shader.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScaleParams {
    n: u32,
    _pad: u32,
    s: [f32; 2],
}

pub struct ComplexScale {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
}

const COMPLEX_SCALE_WGSL: &str = include_str!("shaders/complex_scale.wgsl");

impl ComplexScale {
    pub fn new(gpu: &Gpu) -> Self {
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scale params"),
            source: wgpu::ShaderSource::Wgsl(COMPLEX_SCALE_WGSL.into()),
        });
        let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scale params"),
            layout: None, // let wgpu derive the bind group layout from the shader
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let params = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scale params"),
            size: std::mem::size_of::<ScaleParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = pipeline.get_bind_group_layout(0);
        Self { pipeline, layout, params }
    }

    pub fn record(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, a: &wgpu::Buffer, s: C32) {
        let n = (a.size() / 8) as u32;
        let p = ScaleParams { n, _pad: 0, s: [s.re, s.im] };
        gpu.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("complex_scale"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.params.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(n.div_ceil(WORKGROUP), 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_multiply_matches_cpu() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => { eprintln!("no GPU, skipping: {e}"); return; }
        };
        eprintln!("adapter: {} ({:?}, {:?})", gpu.info.name, gpu.info.device_type, gpu.info.backend);
        eprintln!("{:#?}", gpu.limits);
        let n = 1000; // deliberately not a multiple of 64
        let a: Vec<C32> = (0..n).map(|i| C32::new(i as f32, 1.0)).collect();
        let b: Vec<C32> = (0..n).map(|i| C32::new(0.5, -(i as f32) * 1e-3)).collect();
        let (ga, gb) = (gpu.upload(&a), gpu.upload(&b));
        let k = ComplexMul::new(&gpu);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        k.record(&gpu, &mut enc, &ga, &gb);
        gpu.queue.submit([enc.finish()]);
        let out = gpu.download(&ga).unwrap();
        for i in 0..n {
            let want = a[i] * b[i];
            assert!((out[i] - want).norm() <= 1e-6 * want.norm().max(1.0), "i = {i}");
        }
    }

    #[test]
    fn complex_scale_matches_cpu() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => { eprintln!("no GPU, skipping: {e}"); return; }
        };
        let n = 1000;
        let a: Vec<C32> = (0..n).map(|i| C32::new(i as f32, 1.0)).collect();
        let s = C32::from_polar(1.0, 0.3);      // e^{i·0.3}
        let ga = gpu.upload(&a);                                        
        let k = ComplexScale::new(&gpu);                                
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        k.record(&gpu, &mut enc, &ga, s);                               
        gpu.queue.submit([enc.finish()]);                               
        let out = gpu.download(&ga).unwrap();                           
        for i in 0..n {
            let want = s * a[i];
            assert!((out[i] - want).norm() <= 1e-6 * want.norm().max(1.0),
                    "i = {i}: gpu {} vs cpu {}", out[i], want);
        }
    }
}

