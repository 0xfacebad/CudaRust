# gpu-md5

A GPU-accelerated MD5 hasher. The front-end is written in **Rust** and the hashing engine is a **CUDA C++** GPU back-end that computes millions of MD5 digests in milliseconds.

> **Working title:** `gpu-md5`. The repository folder is currently named `cuda_rust`, so pick one name before publishing.

---

## Table of contents

- [Why this exists](#why-this-exists)
- [Features](#features)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Build](#build)
- [Usage](#usage)
- [Performance](#performance)
- [Correctness](#correctness)
- [Project layout](#project-layout)
- [Security note](#security-note)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Why this exists

MD5 is a simple, fast hash, and hashing a large batch of independent inputs is a naturally parallel job: every input can be processed without waiting for any other. A CPU works through them a few at a time. A GPU can work through thousands at the same time.

This project moves that work onto the GPU and keeps the user-facing part in safe, ergonomic Rust.

Typical uses:

- Bulk checksums for large datasets and file collections
- Deduplication of millions of records
- Benchmarking GPU throughput on a well-known workload
- Learning how to bridge Rust and a CUDA GPU back-end

---

## Features

- **Massively parallel hashing** on the GPU, one input per GPU thread
- **Batch-oriented**: built to hash millions of inputs per run
- **Rust front-end** for input handling, batching and output
- **CUDA C++ back-end** (in `src/gpu_code/`) for the hashing kernel and device management
- **Verified against the RFC 1321 test vectors** (see [Correctness](#correctness))

---

## How it works

```mermaid
flowchart LR
    A[Input<br/>file or stdin] --> B[Rust front-end<br/>read, batch, pack]
    B -->|C ABI / FFI| C[CUDA C++ back-end<br/>host code]
    C -->|copy to device| D[GPU kernel<br/>MD5 per thread]
    D -->|copy back| C
    C -->|digests| B
    B --> E[Output<br/>hex digests]
```

1. **Read and batch (Rust).** The front-end reads the inputs, packs them into a contiguous buffer with an offsets/lengths table, and splits the work into batches that fit in GPU memory.
2. **Cross the boundary (FFI).** Rust calls the CUDA back-end through a small C-compatible interface (`extern "C"`), passing pointers and lengths.
3. **Hash on the GPU (CUDA).** The back-end copies a batch to the device and launches the kernel. Each GPU thread pads one message, runs the 64 MD5 steps over its 512-bit blocks, and writes a 16-byte digest.
4. **Return results.** Digests are copied back and handed to Rust, which formats and writes them out.

Design choices worth knowing about:

- **One message per thread.** MD5 is sequential *within* a message, so the parallelism comes from hashing many messages at once.
- **Batching** hides the cost of host-to-device transfers. Larger batches usually give better throughput until the GPU is saturated.
- **A narrow FFI surface** keeps `unsafe` code in one place on the Rust side.

---

## Requirements

- An **NVIDIA GPU with CUDA support**
- NVIDIA drivers and the **CUDA Toolkit** (provides `nvcc`), version **[FILL IN: e.g. 12.x]**
- Rust (stable), installed with [rustup](https://rustup.rs)
- A host C++ compiler supported by `nvcc` (GCC or Clang on Linux, MSVC on Windows)

Tested on: **[FILL IN: OS, GPU model, driver version]**

---

## Build

```bash
git clone https://github.com/<your-username>/cuda_rust.git
cd cuda_rust
cargo build --release
```

`build.rs` compiles the CUDA code in `src/gpu_code/` with `nvcc` and links it into the Rust binary, so `nvcc` must be on your `PATH`.

The release binary is placed in `target/release/`.

---

## Usage

> **Replace the commands below with your actual CLI.** The flags shown are examples of what a typical interface looks like.

Hash every line of a file and write the digests to another file:

```bash
gpu-md5 --input words.txt --output hashes.txt
```

Read from standard input:

```bash
cat words.txt | gpu-md5 > hashes.txt
```

Choose a batch size or a GPU device:

```bash
gpu-md5 --input words.txt --batch-size 1000000 --device 0
```

Example output (one digest per input, in input order):

```text
5d41402abc4b2a76b9719d911017c592
7d793037a0760186574b0282f2f435e7
```

---

## Performance

The headline result: **millions of hashes in milliseconds** on a GPU.

Real numbers depend heavily on the hardware, so please record your own measurements here.

| Inputs | Input size | GPU time (ms) | CPU baseline (ms) | Speedup |
|---|---|---|---|---|
| 1,000,000 | **[FILL IN]** | **[FILL IN]** | **[FILL IN]** | **[FILL IN]** |
| 10,000,000 | **[FILL IN]** | **[FILL IN]** | **[FILL IN]** | **[FILL IN]** |

Measured on: **[FILL IN: GPU model, CPU model, driver and compiler versions]**

### Measuring honestly

A few things change what "fast" means, so state them next to your numbers:

- **Kernel time vs end-to-end time.** The kernel alone can be very fast, while copying data to and from the GPU adds time. Report both.
- **Warm-up.** The first GPU launch includes one-time setup costs. Run a warm-up pass and average several runs.
- **Input length.** Short inputs (a few bytes each) hash much faster per item than long ones. Say which you measured.
- **The CPU baseline.** Compare against a well-optimised, multi-threaded CPU implementation, not a single slow loop.

---

## Correctness

The implementation is checked against the test suite from [RFC 1321](https://www.rfc-editor.org/rfc/rfc1321):

| Input | MD5 digest |
|---|---|
| `""` (empty string) | `d41d8cd98f00b204e9800998ecf8427e` |
| `"a"` | `0cc175b9c0f1b6a831c399e269772661` |
| `"abc"` | `900150983cd24fb0d6963f7d28e17f72` |
| `"message digest"` | `f96b697d7cb7938d525a2f31aaf161d0` |
| `"abcdefghijklmnopqrstuvwxyz"` | `c3fcd3d76192e4007dfb496cca67e13b` |
| `"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"` | `d174ab98d277d9f5a5611c2c9f419d9f` |
| `"12345678901234567890123456789012345678901234567890123456789012345678901234567890"` | `57edf4a22be3c955ac49da2e2107b67a` |

Run the tests:

```bash
# [FILL IN: your real test command]
cargo test --release
```

Good extra checks:

- Compare GPU output with a trusted CPU implementation (such as `md5sum` or the Rust `md5` crate) on a large set of random inputs.
- Test lengths around the block boundaries: 55, 56, 63, 64 and 65 bytes. Padding bugs usually show up there.
- Test the empty input and very long inputs.

---

## Project layout

```text
cuda_rust/
├── src/
│   ├── gpu_code/
│   │   ├── new_word.txt     # sample input
│   │   └── vector_add.cu    # CUDA GPU code
│   ├── #main.rs#            # editor backup, not part of the build
│   ├── helper.rs            # Rust helper functions
│   ├── main.pdb             # debug symbols, not part of the build
│   ├── main.rs              # Rust front-end entry point
│   ├── new_word.txt         # sample input
│   └── wordlist.txt         # sample word list
├── .gitignore
├── build.rs                 # build script: compiles the CUDA code and links it
├── Cargo.lock
├── Cargo.toml               # Rust crate manifest
└── wordlist.txt             # sample word list
```

---

## Security note

**MD5 is not secure for cryptographic purposes.** Practical collision attacks exist, and it is very fast to compute, which is exactly what you do *not* want for protecting secrets.

- Do **not** use MD5 for password storage, digital signatures or any security decision.
- It is fine for checksums, deduplication, cache keys and other non-adversarial uses.
- For security-sensitive work, use SHA-256 or BLAKE3 for hashing, and Argon2, scrypt or bcrypt for passwords.

---

## Troubleshooting

- **"No GPU found" or a device error.** Run `nvidia-smi` to check that the driver sees the GPU, and `nvcc --version` to check the toolkit.
- **Out-of-memory on the GPU.** Lower the batch size.
- **`nvcc` not found, or link errors when building.** Make sure the CUDA Toolkit is installed and `nvcc` is on your `PATH`, then rebuild with `cargo clean && cargo build --release`.
- **Different results from the CPU.** Check padding at 55, 56, 63, 64 and 65 byte inputs and byte-order handling (MD5 is little-endian).

---

## Roadmap

- [ ] Multi-GPU support
- [ ] Streaming mode for inputs larger than memory
- [ ] Hash whole files, not only lines
- [ ] Other hash functions (SHA-1, SHA-256)
- [ ] Prebuilt binaries for common platforms

---

## Contributing

Contributions are welcome. Please open an issue to discuss larger changes first. Before submitting a pull request:

1. Run the tests and make sure they pass.
2. Format Rust code with `cargo fmt` and check it with `cargo clippy`.
3. Include before-and-after benchmark numbers for any performance change.

---

## License

**[FILL IN: choose a license, e.g. MIT or Apache-2.0, and add a LICENSE file]**

Copyright © 2026 Yasir Iqbal
