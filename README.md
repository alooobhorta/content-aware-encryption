# Medical Image Encryption System - C++ Conversion

This is a C++17 conversion of the Python medical image encryption pipeline. It implements the full encrypt/decrypt protocol, including the parts that were fragile or missing in the Python split-file version.

## What this version implements

Encryption flow:

1. Load medical image / standard image and convert pixel data to 8-bit.
2. Compute image features:
   - entropy
   - variance
   - edge density using adaptive Canny thresholds
3. Normalize features:
   - `Hn = entropy / 8`
   - `Vn = variance / 255^2`
   - `En = edge_density`
4. Generate 16-byte random nonce.
5. Compute `SHA256(master_key || nonce)` and derive `u`.
6. Compute adaptive logistic map parameters:
   - `x0 = 0.001 + (((u + Hn + En) mod 1) mod 0.998)`
   - `r = 3.9 + 0.09 * Vn`
7. Generate logistic keystream after 1000 warm-up iterations.
8. Flatten pixels to byte stream `P`.
9. Apply chaotic diffusion: `C_chaos = P XOR K`.
10. Build a binary header containing mode, image dimensions, channel count, nonce, and `Hn/Vn/En`.
11. Derive AES-256 key using HKDF-SHA256 with `master_key` and nonce.
12. Generate 16-byte AES IV.
13. AES-256-CBC encrypt `header || C_chaos` with PKCS#7 padding.
14. Output binary file: `magic || nonce || IV || AES_ciphertext`.

Decryption reverses the exact steps.

## Important protocol fix

Your written protocol says the AES key is derived from `MasterKey + nonce`, but it also says the nonce is only inside the encrypted header. That is impossible during decryption, because the program needs the nonce before it can derive the AES key and decrypt the header.

So this C++ version stores the nonce outside the AES ciphertext and also repeats it inside the encrypted header:

```text
MIE2 || nonce[16] || IV[16] || AES-256-CBC(header || C_chaos)
```

This keeps decryption possible and still keeps the header self-contained.

## Dependencies

Required:

- C++17 compiler
- CMake 3.16+
- OpenSSL
- OpenCV

Optional but recommended for DICOM:

- DCMTK

Without DCMTK, the program can still process PNG/JPG/TIFF/PGM images using OpenCV. DICOM input/output requires DCMTK unless your OpenCV build already supports DICOM in `imread`, which is not guaranteed.

## Build on Linux / Ubuntu

```bash
sudo apt update
sudo apt install -y build-essential cmake libssl-dev libopencv-dev dcmtk libdcmtk-dev

mkdir build
cd build
cmake .. -DUSE_DCMTK=ON -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
```

## Build on Windows

The easiest route is vcpkg:

```powershell
vcpkg install openssl opencv dcmtk
cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake -DUSE_DCMTK=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

## Run encryption

```bash
./medical_crypto encrypt --in image.dcm --out cipher_output.bin --key MySecretMasterKey123 --preview-dir previews
```

For PNG/JPG/TIFF:

```bash
./medical_crypto encrypt --in converted.png --out cipher_output.bin --key MySecretMasterKey123 --preview-dir previews
```

## Run decryption

Recover to PNG:

```bash
./medical_crypto decrypt --in cipher_output.bin --out recovered.png --key MySecretMasterKey123
```

Recover to DICOM using the original DICOM as metadata template:

```bash
./medical_crypto decrypt --in cipher_output.bin --out decrypted.dcm --key MySecretMasterKey123 --dicom-template image.dcm
```

## Notes

- The encrypted `.bin` file is the real ciphertext. Preview images are only for visualization.
- This new binary format is not guaranteed to decrypt older Python `cipher_output.bin` files because the old Python code used a text header and did not store all protocol fields in a robust binary format.
- Use the same master key for encryption and decryption.
- For research/report writing, say that the implementation uses AES-CBC only as a second encryption layer after chaotic diffusion. CBC mode provides confidentiality but not authentication. For stronger real-world security, add HMAC-SHA256 or switch to AES-256-GCM.
