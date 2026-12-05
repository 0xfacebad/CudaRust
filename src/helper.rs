use std::ffi::c_void;
use std::os::raw::c_int;
use std::ptr;
use std::slice;

const DIGEST_BYTES: usize = 16;
const CHUNK_BYTES: usize = 64; // MD5 block size
const BATCH_SIZE: usize = 256*1024;
const N_BUFFERS: usize = 3;

#[allow(non_camel_case_types)]
type cudaStream_t = *mut c_void;
const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;

// FFI signatures (declare as plain functions; calls are unsafe)
unsafe extern "C" {
    unsafe fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> c_int;
    unsafe fn cudaFree(ptr: *mut c_void) -> c_int;
    unsafe fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> c_int;
    unsafe fn cudaFreeHost(ptr: *mut c_void) -> c_int;
    unsafe fn cudaStreamCreate(stream: *mut cudaStream_t) -> c_int;
    unsafe fn cudaStreamDestroy(stream: cudaStream_t) -> c_int;
    unsafe fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    fn cudaStreamSynchronize(stream: cudaStream_t) -> c_int;

    // your kernel wrapper — adapt args to your real kernel
    fn md5_kernel_launch(
        d_msgs: *const u8,
        d_digests: *mut u8,
        count: usize,
        threads_per_block: c_int,
        stream: cudaStream_t,
    ) -> c_int;
}

fn check_rc(rc: c_int, msg: &str) {
    if rc != 0 {
        panic!("CUDA call failed {} rc={}", msg, rc);
    }
}
#[allow(dead_code)]
fn to_hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{:02x}", b)).collect()
}
#[derive(Clone)]
pub struct GpuContext {
    // pinned host buffers
    h_in: [*mut c_void; N_BUFFERS],
    h_out: [*mut c_void; N_BUFFERS],
    // device buffers
    d_in: [*mut c_void; N_BUFFERS],
    d_out: [*mut c_void; N_BUFFERS],
    // streams
    streams: [cudaStream_t; N_BUFFERS],
}

unsafe impl Send for GpuContext {}
unsafe impl Sync for GpuContext {}

impl GpuContext {
    pub fn new() -> Self {
        let mut ctx = GpuContext {
            h_in: [ptr::null_mut(); N_BUFFERS],
            h_out: [ptr::null_mut(); N_BUFFERS],
            d_in: [ptr::null_mut(); N_BUFFERS],
            d_out: [ptr::null_mut(); N_BUFFERS],
            streams: [ptr::null_mut(); N_BUFFERS],
        };

        unsafe {
            let batch_bytes = BATCH_SIZE * CHUNK_BYTES;
            let batch_digests = BATCH_SIZE * DIGEST_BYTES;

            for i in 0..N_BUFFERS {
                check_rc(cudaStreamCreate(&mut ctx.streams[i]), "cudaStreamCreate");
                check_rc(
                    cudaMallocHost(&mut ctx.h_in[i], batch_bytes),
                    "cudaMallocHost(h_in)",
                );
                check_rc(
                    cudaMallocHost(&mut ctx.h_out[i], batch_digests),
                    "cudaMallocHost(h_out)",
                );
                check_rc(
                    cudaMalloc(&mut ctx.d_in[i], batch_bytes),
                    "cudaMalloc(d_in)",
                );
                check_rc(
                    cudaMalloc(&mut ctx.d_out[i], batch_digests),
                    "cudaMalloc(d_out)",
                );
            }
        }

        ctx
    }

    /// Send a slice of padded blocks (Vec<[u8;64]>) to GPU in batches and return Vec of digests
    pub fn send_to_gpu(&self, padded_blocks: &[[u8; CHUNK_BYTES]])->Vec<[u8;DIGEST_BYTES]> {
        let total_msgs = padded_blocks.len();
        let mut results: Vec<[u8; DIGEST_BYTES]> = Vec::with_capacity(total_msgs);

        // iterate batches
        let mut offset = 0usize;
        let mut buffer_index = 0usize;

        unsafe {
            while offset < total_msgs {
                let remaining = total_msgs - offset;
                let this_batch_count = if remaining >= BATCH_SIZE {
                    BATCH_SIZE
                } else {
                    remaining
                };
                let bytes = this_batch_count * CHUNK_BYTES;
                let digest_bytes = this_batch_count * DIGEST_BYTES;
                assert!(!self.h_in[buffer_index].is_null());
                assert!(!self.d_in[buffer_index].is_null());
                // host pinned pointer for this buffer
                let host_ptr = self.h_in[buffer_index] as *mut u8;
                // copy messages into pinned buffer
                // padded_blocks is contiguous; copy from padded_blocks[offset..offset+this_batch_count] memory
                let base_ptr = padded_blocks.as_ptr() as *const u8;
                let src_ptr = base_ptr.add(offset * CHUNK_BYTES);
                check_rc(cudaStreamSynchronize(self.streams[buffer_index]), "sync before reuse");
                ptr::copy_nonoverlapping(src_ptr, host_ptr, bytes);

                if self.h_in[buffer_index].is_null() || self.d_in[buffer_index].is_null() {
                    panic!(
                        "NULL CUDA pointer at buffer {}: h_in={:p}, d_in={:p}",
                        buffer_index, self.h_in[buffer_index], self.d_in[buffer_index]
                    );
                }
                // async copy host->device
                check_rc(
                    cudaMemcpyAsync(
                        self.d_in[buffer_index],
                        self.h_in[buffer_index],
                        bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        self.streams[buffer_index],
                    ),
                    "cudaMemcpyAsync H->D",
                );

                //launch kernel on this stream
                check_rc(
                    md5_kernel_launch(
                        self.d_in[buffer_index] as *const u8,
                        self.d_out[buffer_index] as *mut u8,
                        this_batch_count,
                        256, /* threads_per_block */
                        self.streams[buffer_index],
                    ),
                    "md5_kernel_launch",
                );

                // copy digests back to pinned host (async)
                check_rc(
                    cudaMemcpyAsync(
                        self.h_out[buffer_index],
                        self.d_out[buffer_index],
                        digest_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.streams[buffer_index],
                    ),
                    "cudaMemcpyAsync D->H",
                );

                // wait for this stream to finish (simpler approach). For higher throughput replace with events.
                check_rc(
                    cudaStreamSynchronize(self.streams[buffer_index]),
                    "cudaStreamSynchronize",
                );

                // read out results from pinned host buffer
                let host_dig_ptr = self.h_out[buffer_index] as *const u8;
                let slice = slice::from_raw_parts(host_dig_ptr, digest_bytes);
                for i in 0..this_batch_count {
                    let start = i * DIGEST_BYTES;
                    let mut digest = [0u8; DIGEST_BYTES];
                    digest.copy_from_slice(&slice[start..start + DIGEST_BYTES]);
                    results.push(digest);
                }

                // advance
                offset += this_batch_count;
                buffer_index = (buffer_index + 1) % N_BUFFERS;
            }
        }
        // for digest in &results {
        //     println!("{}", to_hex(digest));
        // }
        results
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        unsafe {
            for i in 0..N_BUFFERS {
                if !self.d_in[i].is_null() {
                    let _ = cudaFree(self.d_in[i]);
                }
                if !self.d_out[i].is_null() {
                    let _ = cudaFree(self.d_out[i]);
                }
                if !self.h_in[i].is_null() {
                    let _ = cudaFreeHost(self.h_in[i]);
                }
                if !self.h_out[i].is_null() {
                    let _ = cudaFreeHost(self.h_out[i]);
                }
                if !self.streams[i].is_null() {
                    let _ = cudaStreamDestroy(self.streams[i]);
                }
            }
        }
    }
}
