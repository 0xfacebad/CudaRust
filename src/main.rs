

use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader};

mod helper;
const CHUNK_BYTES: usize = 64;

fn pad_md5_block(msg: &[u8], out: &mut [u8; CHUNK_BYTES]) {
    debug_assert!(
        msg.len() <= 55,
        "line must be <= 55 bytes for single-block MD5"
    );
    out.fill(0u8);
    out[..msg.len()].copy_from_slice(msg);
    out[msg.len()] = 0x80u8;
    let bit_len = (msg.len() as u64) * 8u64;
    out[56..64].copy_from_slice(&bit_len.to_le_bytes()); // MD5 uses little-endian length
}
fn main() {
    const CHUNK_LINES: usize = 8_000_000; // 8 Million/lines

    let gpu = std::sync::Arc::new(helper::GpuContext::new()); // Allocate CUDA resources once
    let time_taken = std::time::Instant::now();
    rayon::scope(|s| {
        let file = File::open("wordlist.txt").unwrap();
        let reader = BufReader::new(file);
        let mut chunk: Vec<String> = Vec::with_capacity(CHUNK_LINES);
        for (_, line) in reader.lines().enumerate() {
            let text = line.unwrap();
            if text.len() > 55 {continue;}
            chunk.push(text);
            if chunk.len() == CHUNK_LINES {
                // Take the chunk out
                let completed = std::mem::take(&mut chunk);
                let gpu_ctx = gpu.clone();

                // Spawn Rayon worker for padding → GPU
                s.spawn(move |_| {
                    // Pad the chunk using Rayon parallel iterator
                    let mut padded_blocks = vec![[0u8; 64]; completed.len()];
                    completed
                        .par_iter()
                        .zip(padded_blocks.par_iter_mut())
                        .for_each(|(line, out)| {
                            pad_md5_block(line.as_bytes(), out);
                        });

                    // Now send padded data to the GPU
                    gpu_ctx.send_to_gpu(&padded_blocks);
                });
            }
        }

        // Process final shorter chunk
        if !chunk.is_empty() {
            let completed = std::mem::take(&mut chunk);
            let gpu_ctx = gpu.clone();
            s.spawn(move |_| {
                let mut padded_blocks = vec![[0u8; 64]; completed.len()];
                completed
                    .par_iter()
                    .zip(padded_blocks.par_iter_mut())
                    .for_each(|(line, out)| {
                        pad_md5_block(line.as_bytes(), out);
                    });

                gpu_ctx.send_to_gpu(&padded_blocks);
            });
        }
    }); // <–– waits for all Rayon tasks to finish

    println!(
        "All chunks processed time taken {:.2?}",
        time_taken.elapsed()
    );
}


// use libc::{c_char, c_int};

// use crate::mylib::{FILE, rwirte};
// #[allow(unused_imports)]
// use crate::mylib::{cudaMalloc, cudaMemcpy, kernel_launch};
// use std::{
//     arch::x86_64::_rdtsc, ffi::CString, fs::File, io::{BufRead, BufReader, Write}, net::{TcpListener, TcpStream}, os::raw::c_void
// };
// mod mylib {
//     use std::ffi::{c_char, c_int, c_void};
//     #[repr(C)]
//     pub struct FILE {
//         _unused: [u8; 0],
//     }
//     #[allow(non_camel_case_types)]
//     #[allow(dead_code)]
//     #[repr(C)]
//     #[derive(Debug, Clone, Copy)]
//     pub enum cudaMemcpyKind {
//         HostToHost = 0,
//         HostToDevice = 1,
//         DeviceToHost = 2,
//         DeviceToDevice = 3,
//         Default = 4,
//     }

//     unsafe extern "C" {
//         #[allow(dead_code)]
//         pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> c_int;
//         #[allow(dead_code)]
//         pub fn cudaMemcpy(ds1: *mut c_void, src: *const c_void, count: usize, kind: cudaMemcpyKind);
//         // // FILE *fopen(const char *restrict pathname, const char *restrict mode)
//         #[link_name = "fopen"]
//         pub fn fopen_rust(path_name: *const c_char, mode: *const c_char) -> *mut FILE;
//         //   char *fgets(char s[restrict .size], int size, FILE *restrict stream);
//         #[link_name = "fgets"]
//         pub fn fgets_raw(s: *mut c_char, size: c_int, stream: *mut FILE) -> *mut c_char;
//         #[allow(dead_code)]
//         pub fn kernel_launch(d_in: *mut c_void, d_out: *mut c_void, size: usize);
//         #[link_name = "cudaGetDeviceCount"]
//         pub unsafe fn cuda_get_device_count(count: *mut c_int) -> c_int;
//         #[link_name = "fwrite"]
//         pub fn rwirte(ptr: *const c_void, size: usize, nmemb: usize, stream: *mut FILE) -> usize;

//         //void *memcpy(void *dest, const void *src, size_t n);
       
//     }
// }
// #[allow(dead_code)]
// #[repr(C)]
// struct DeviceCopyHost {
//     h_in: [*mut c_void; 3],
//     d_out: [*mut c_void; 3],
// }

// use std::mem::size_of;
// const FREQ: u32 = 44100; //44.1hz
// const DURATION: u32 = 3;
// const PI: f32 = 3.1415926535f32;

// macro_rules! write_str_lit_c {
//     ($f:expr , $s:literal) => {{ mylib::rwirte($s.as_ptr() as *const c_void, 1, $s.len(), $f) }};
// }

// fn write_16(f: *mut FILE, n: u16) {
//     unsafe {
//         rwirte(&n as *const u16 as *const c_void, size_of::<u16>(), 1, f);
//     }
// }



// fn write_32(f: *mut FILE, n: u32) {
//     unsafe {
//         rwirte(&n as *const u32 as *const c_void, size_of::<u32>(), 1, f);
//     }
// }

// // Calculate the CPU ticks
// #[cfg(target_arch = "x86_64")]
// #[inline]
// fn rdtsc() -> u64 {
//     unsafe {
//         core::arch::x86_64::_mm_lfence();
//         let t = core::arch::x86_64::_rdtsc();
//         core::arch::x86_64::_mm_lfence();
//         t
//     }
// }



// const MELODY: &[(f32, f32)] = &[
//     (392.0, 0.5),  // G
//     (392.0, 0.5),  // G
//     (440.0, 1.0),  // A
//     (392.0, 1.0),  // G
//     (523.25, 1.0), // C
//     (493.88, 2.0), // B
//     (392.0, 0.5),  // G
//     (392.0, 0.5),  // G
//     (440.0, 1.0),  // A
//     (392.0, 1.0),  // G
//     (587.33, 1.0), // D
//     (523.25, 2.0), // C
// ];

// fn envelope(t: f32, dur: f32) -> f32 {
//     let attack = 0.02;
//     let release = 0.05;

//     if t < attack {
//         t / attack
//     } else if t > dur - release {
//         (dur - t) / release
//     } else {
//         1.0
//     }
// }
// use serde::{Serialize,Deserialize};

// #[derive(Debug , Serialize , Deserialize)]
// struct Trade {
//       stock_name:String,
//       price:usize,
//       timestamp:usize,
//       stock_collection :Vec<i32>,
// }
// impl Trade {
//        fn new(stock_name:String , 
//               price:usize, 
//               timestamp : usize , 
//               stock_collection:Vec<i32>)->Self{
//             Self {
//                     stock_name,
//                     price,
//                     timestamp,
//                     stock_collection,
//             }
//        }

// }
// use std::ptr;

// fn serialize(buffer: *mut u8, td: &Trade) -> usize {
//     let mut offset = 0;

//     unsafe {
//         // price
//         ptr::copy_nonoverlapping(
//             &td.price as *const usize as *const u8,
//             buffer.add(offset),
//             size_of::<usize>(),
//         );
//         offset += size_of::<usize>();

//         // timestamp
//         ptr::copy_nonoverlapping(
//             &td.timestamp as *const usize as *const u8,
//             buffer.add(offset),
//             size_of::<usize>(),
//         );
//         offset += size_of::<usize>();

//         // stock_name length + bytes
//         let name = td.stock_name.as_bytes();
//         let len = name.len();

//         ptr::copy_nonoverlapping(
//             &len as *const usize as *const u8,
//             buffer.add(offset),
//             size_of::<usize>(),
//         );
//         offset += size_of::<usize>();

//         ptr::copy_nonoverlapping(
//             name.as_ptr(),
//             buffer.add(offset),
//             len,
//         );
//         offset += len;
//     }

//     offset
// }


// fn main() {

//      let  td1 = Trade::new("bajaj".to_string(), 
//                                            2345 ,
//                                           23,
//                                            vec![2,3,4]);
    
//     let json = serde_json::to_string_pretty(&td1).unwrap();
//     println!("{:?}", json.as_bytes());

//     // let mut stream = TcpStream::connect("127.0.0.1:6000").unwrap();
//     // stream.write_all(json.as_bytes()).unwrap();
    
//     let mut buffer = vec![0u8;1024];

//     let written =  serialize(buffer.as_mut_ptr(), &td1);
//      println!("{:02x?}", &buffer[..written]);
//     // unsafe {
//     //     let file_name = CString::new("new_word.wav").unwrap();
//     //     let mode = CString::new("wb").unwrap();
//     //     let fp = mylib::fopen_rust(file_name.as_ptr(), mode.as_ptr());
//     //     if fp == std::ptr::null_mut() {
//     //         eprintln!("Failed");
//     //         return;
//     //     }

//     //     let num_samples: u32 = DURATION * FREQ;
//     //     let file_size: u32 = num_samples * size_of::<u16>() as u32 + 44;

//     //     //[Master RIFF chunk]
//     //     write_str_lit_c!(fp, "RIFF"); // FileTypeBlocID  (4 bytes) : Identifier « RIFF »  (0x52, 0x49, 0x46, 0x46)
//     //     write_32(fp, file_size - 8); //FileSize  (4 bytes) : Overall file size minus 8 bytes
//     //     write_str_lit_c!(fp, "WAVE"); //FileFormatID (4 bytes) : Format = « WAVE »  (0x57, 0x41, 0x56, 0x45)

//     //     //[Chunk describing the data format]
//     //     write_str_lit_c!(fp, "fmt "); //  FormatBlocID (4 bytes) : Identifier « fmt␣ »  (0x66, 0x6D, 0x74, 0x20)
//     //     write_32(fp, 16); // BlocSize  (4 bytes) : Chunk size minus 8 bytes, which is 16 bytes here  (0x10)
//     //     write_16(fp, 1); // AudioFormat (2 bytes) : Audio format (1: PCM integer, 3: IEEE 754 float)
//     //     write_16(fp, 1); //  NbrChannels (2 bytes) : Number of channels
//     //     write_32(fp, FREQ); // Frequency(4 bytes) : Sample rate (in hertz)
//     //     write_32(fp, FREQ * size_of::<u16>() as u32); // BytePerSec      (4 bytes) : Number of bytes to read per second (Frequency * BytePerBloc).
//     //     write_16(fp, size_of::<u16>() as u16); // BytePerBloc     (2 bytes) : Number of bytes per block (NbrChannels * BitsPerSample / 8).
//     //     write_16(fp, (size_of::<u16>() * 8) as u16); // BitsPerSample   (2 bytes) : Number of bits per sample

//     //     //[Chunk containing the sampled data]
//     //     write_str_lit_c!(fp, "data"); // DataBlocID      (4 bytes) : Identifier « data »  (0x64, 0x61, 0x74, 0x61)
//     //     write_32(fp, num_samples * size_of::<u16>() as u32); //  DataSize        (4 bytes) : SampledData size
//     //     //SampleData
//     //     let mut sample_index: u32 = 0u32;
//     //     for &(freq, dur) in MELODY {
//     //         let samples = (dur * FREQ as f32) as u32;

//     //         for i in 0..samples {
//     //             let t = i as f32 / FREQ as f32;
//     //             let vibrato = 0.8 * (2.0 * PI * 5.0 * t).sin();
//     //             let amp = envelope(t, dur);
//     //             let f = freq + vibrato;
//     //             let y = 0.7 * (2.0 * PI * f * t).sin()
//     //                 + 0.2 * (2.0 * PI * 2.0 * f * t).sin()
//     //                 + 0.1 * (2.0 * PI * 3.0 * f * t).sin();
//     //             let y = 0.9 * amp * y;
//     //             let sample: i16 = (y.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
//     //             write_16(fp, sample as u16);
//     //             sample_index += 1;
//     //         }
//     //     }

//         // for i in 0..num_samples {
//         //     let t: f32 = i as f32 / FREQ as f32;
//         //     let vibrato = 5.0 * (2.0 * PI * 5.0 * t).sin();
//         //     let y = 0.3 * (2.0 * PI * (440.0 + vibrato) * t).sin();
//         //     let sample: i16 = (y * i16::MAX as f32) as i16;
//         //     write_16(fp, sample as u16);
//         // }
//         // let file_name = CString::new("new_word.txt").unwrap();
//         // let mode = CString::new("r").unwrap();
//         // let fp = mylib::fopen_rust(file_name.as_ptr(), mode.as_ptr());
//         // if fp.is_null() {
//         //     println!("failed");
//         // }
//         // let mut buf = vec![0u8; 500];
//         // let start = std::time::Instant::now();
//         // loop {
//         //     let ptr = mylib::fgets_raw(buf.as_mut_ptr() as *mut i8, buf.len() as i32, fp);
//         //     if ptr.is_null() {
//         //         break; // EOF
//         //     }
//         //     let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
//         //     let bytes_line = &buf[..len - 1];
//         //     let line = String::from_utf8(bytes_line.to_vec()).unwrap_or("EOF".to_string());
//         //     println!("{:?}", line);
//         // }

//         // println!("Time Taken C =  {:?}", start.elapsed());
//     }
//     // std::thread::sleep(std::time::Duration::from_secs(3));
//     // let start_time = std::time::Instant::now();
//     // let fs = File::open("new_word.txt").unwrap();
//     // let l = BufReader::new(fs);

//     // for line in l.lines() {
//     //     match line {
//     //         Ok(line) => println!("{}", line),
//     //         Err(_) => eprintln!("failed"),
//     //     }
//     // }
//     // println!("Rust FILE = {:?}", start_time.elapsed());

//     //     let flat_bytes:Vec<u8> = buf.join("\n").into_bytes();
//     //     let total_bytes = flat_bytes.len();
//     //     unsafe {
//     //     let mut gpu: DeviceCopyHost = DeviceCopyHost {
//     //         h_in: [std::ptr::null_mut(); 3],
//     //         d_out: [std::ptr::null_mut(); 3],
//     //     };

//     //     for i in 0..3 {
//     //         cudaMalloc(&mut gpu.h_in[i], total_bytes);
//     //         cudaMalloc(&mut gpu.d_out[i], total_bytes);
//     //     }

//     //     // host -> device
//     //     cudaMemcpy(
//     //         gpu.h_in[0],
//     //         flat_bytes.as_ptr() as *const c_void,
//     //         total_bytes,
//     //         mylib::cudaMemcpyKind::HostToDevice,
//     //     );

//     //     kernel_launch(gpu.h_in[0], gpu.d_out[0], total_bytes);
//     //     // ------- PROPER WAY TO CHECK DEVICE MEMORY -------
//     //     let mut check = vec![0u8; total_bytes];

//     //     cudaMemcpy(
//     //         check.as_mut_ptr() as *mut c_void,
//     //         gpu.d_out[0],
//     //         total_bytes,
//     //         mylib::cudaMemcpyKind::DeviceToHost,
//     //     );

//     //     println!("Copied GPU contents:");
//     //     println!("{}", String::from_utf8_lossy(&check));
//     // }
// //}
