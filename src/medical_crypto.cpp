#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>

#include <openssl/evp.h>
#include <openssl/kdf.h>
#include <openssl/rand.h>
#include <openssl/sha.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>

#ifdef USE_DCMTK
#include <dcmtk/dcmdata/dctk.h>
#include <dcmtk/dcmdata/dcdeftag.h>
#include <dcmtk/dcmdata/dcuid.h>
#include <dcmtk/dcmdata/dcistrmf.h>
#include <dcmtk/dcmdata/dcostrmf.h>
#include <dcmtk/dcmimgle/dcmimage.h>
#endif

namespace fs = std::filesystem;

namespace mie {

constexpr std::array<uint8_t, 4> FILE_MAGIC  = {'M', 'I', 'E', '3'};
constexpr std::array<uint8_t, 4> HEADER_MAGIC = {'M', 'I', 'H', '3'};
constexpr uint8_t CURRENT_VERSION = 4;
constexpr uint8_t MIN_VERSION = 3;
constexpr size_t NONCE_SIZE = 16;
constexpr size_t IV_SIZE = 12;
constexpr size_t AES_KEY_SIZE = 32;
constexpr size_t GCM_TAG_SIZE = 16;
constexpr int LOGISTIC_WARMUP = 1000;

struct Features {
    double entropy = 0.0;
    double variance = 0.0;
    double edgeDensity = 0.0;
    double Hn = 0.0;
    double Vn = 0.0;
    double En = 0.0;
};

struct Header {
    uint8_t mode = 1;             // 1 = grayscale, 3 = RGB/BGR byte stream
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t channels = 1;
    uint8_t bytesPerSample = 1;   // 1 = 8-bit samples, 2 = 16-bit samples
    uint8_t bitsStored = 8;       // actual bit depth: 8, 10, 12, 14, 16
    std::array<uint8_t, NONCE_SIZE> nonce{};
    double Hn = 0.0;
    double Vn = 0.0;
    double En = 0.0;
    uint32_t dicomMetaSize = 0;   // size of embedded DICOM metadata blob (0 = non-DICOM)
    uint32_t roiMaskSize = 0;     // size of RLE-compressed ROI mask blob (0 = full encryption)
};

struct ImageLoadResult {
    cv::Mat image;                // Native depth (CV_8U or CV_16U), row-major
    int bytesPerSample = 1;       // 1 for 8-bit, 2 for 16-bit
    int bitsStored = 8;           // actual bit depth: 8, 10, 12, 14, 16
    bool cameFromDicom = false;
    std::vector<uint8_t> dicomMetaBlob; // serialized DICOM dataset without PixelData
};

static void throwOpenSSLError(const std::string& where) {
    throw std::runtime_error("OpenSSL error at: " + where);
}

static bool hasExtension(const std::string& path, const std::vector<std::string>& exts) {
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c){ return std::tolower(c); });
    return std::find(exts.begin(), exts.end(), ext) != exts.end();
}

static bool isDicomPath(const std::string& path) {
    return hasExtension(path, {".dcm", ".dicom", ".ima"});
}

static std::vector<uint8_t> readFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open input file: " + path);
    in.seekg(0, std::ios::end);
    const std::streamsize size = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(size));
    if (size > 0 && !in.read(reinterpret_cast<char*>(buf.data()), size)) {
        throw std::runtime_error("Could not read file: " + path);
    }
    return buf;
}

static void writeFile(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open output file: " + path);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

static void appendU8(std::vector<uint8_t>& out, uint8_t v) { out.push_back(v); }

static void appendU32LE(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xff));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xff));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xff));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xff));
}

static void appendU64LE(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xff));
}

static uint8_t readU8(const std::vector<uint8_t>& in, size_t& off) {
    if (off + 1 > in.size()) throw std::runtime_error("Header parse error: uint8 out of range");
    return in[off++];
}

static uint32_t readU32LE(const std::vector<uint8_t>& in, size_t& off) {
    if (off + 4 > in.size()) throw std::runtime_error("Header parse error: uint32 out of range");
    uint32_t v = static_cast<uint32_t>(in[off]) |
                 (static_cast<uint32_t>(in[off + 1]) << 8) |
                 (static_cast<uint32_t>(in[off + 2]) << 16) |
                 (static_cast<uint32_t>(in[off + 3]) << 24);
    off += 4;
    return v;
}

static uint64_t readU64LE(const std::vector<uint8_t>& in, size_t& off) {
    if (off + 8 > in.size()) throw std::runtime_error("Header parse error: uint64 out of range");
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(in[off + i]) << (8 * i);
    off += 8;
    return v;
}

static void appendDoubleLE(std::vector<uint8_t>& out, double d) {
    static_assert(sizeof(double) == sizeof(uint64_t), "Unexpected double size");
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(double));
    appendU64LE(out, bits);
}

static double readDoubleLE(const std::vector<uint8_t>& in, size_t& off) {
    uint64_t bits = readU64LE(in, off);
    double d = 0.0;
    std::memcpy(&d, &bits, sizeof(double));
    return d;
}

static std::vector<uint8_t> parseKey(const std::map<std::string, std::string>& args) {
    auto hexIt = args.find("--key-hex");
    if (hexIt != args.end()) {
        const std::string& hx = hexIt->second;
        if (hx.size() % 2 != 0) throw std::runtime_error("--key-hex must contain an even number of hex digits");
        std::vector<uint8_t> key;
        key.reserve(hx.size() / 2);
        for (size_t i = 0; i < hx.size(); i += 2) {
            unsigned int byte = 0;
            std::stringstream ss;
            ss << std::hex << hx.substr(i, 2);
            ss >> byte;
            if (ss.fail()) throw std::runtime_error("Invalid --key-hex value");
            key.push_back(static_cast<uint8_t>(byte));
        }
        if (key.empty()) throw std::runtime_error("Key cannot be empty");
        return key;
    }

    auto it = args.find("--key");
    if (it == args.end()) {
        throw std::runtime_error("Missing --key or --key-hex. Example: --key MySecretMasterKey123");
    }
    if (it->second.empty()) throw std::runtime_error("Key cannot be empty");
    return std::vector<uint8_t>(it->second.begin(), it->second.end());
}

static std::array<uint8_t, NONCE_SIZE> randomNonce() {
    std::array<uint8_t, NONCE_SIZE> nonce{};
    if (RAND_bytes(nonce.data(), static_cast<int>(nonce.size())) != 1) throwOpenSSLError("RAND_bytes nonce");
    return nonce;
}

static std::array<uint8_t, IV_SIZE> randomIV() {
    std::array<uint8_t, IV_SIZE> iv{};
    if (RAND_bytes(iv.data(), static_cast<int>(iv.size())) != 1) throwOpenSSLError("RAND_bytes IV");
    return iv;
}

static std::array<uint8_t, AES_KEY_SIZE> hkdfSha256Key(
    const std::vector<uint8_t>& masterKey,
    const std::array<uint8_t, NONCE_SIZE>& nonce
) {
    std::array<uint8_t, AES_KEY_SIZE> out{};
    EVP_PKEY_CTX* pctx = EVP_PKEY_CTX_new_id(EVP_PKEY_HKDF, nullptr);
    if (!pctx) throwOpenSSLError("EVP_PKEY_CTX_new_id HKDF");

    if (EVP_PKEY_derive_init(pctx) <= 0) {
        EVP_PKEY_CTX_free(pctx);
        throwOpenSSLError("EVP_PKEY_derive_init HKDF");
    }
    if (EVP_PKEY_CTX_set_hkdf_md(pctx, EVP_sha256()) <= 0) {
        EVP_PKEY_CTX_free(pctx);
        throwOpenSSLError("EVP_PKEY_CTX_set_hkdf_md");
    }
    if (EVP_PKEY_CTX_set1_hkdf_salt(pctx, nonce.data(), static_cast<int>(nonce.size())) <= 0) {
        EVP_PKEY_CTX_free(pctx);
        throwOpenSSLError("EVP_PKEY_CTX_set1_hkdf_salt");
    }
    if (EVP_PKEY_CTX_set1_hkdf_key(pctx, masterKey.data(), static_cast<int>(masterKey.size())) <= 0) {
        EVP_PKEY_CTX_free(pctx);
        throwOpenSSLError("EVP_PKEY_CTX_set1_hkdf_key");
    }

    size_t outLen = out.size();
    if (EVP_PKEY_derive(pctx, out.data(), &outLen) <= 0 || outLen != out.size()) {
        EVP_PKEY_CTX_free(pctx);
        throwOpenSSLError("EVP_PKEY_derive HKDF");
    }
    EVP_PKEY_CTX_free(pctx);
    return out;
}

static std::array<uint8_t, SHA256_DIGEST_LENGTH> sha256MasterNonce(
    const std::vector<uint8_t>& masterKey,
    const std::array<uint8_t, NONCE_SIZE>& nonce
) {
    std::array<uint8_t, SHA256_DIGEST_LENGTH> digest{};
    SHA256_CTX ctx;
    SHA256_Init(&ctx);
    SHA256_Update(&ctx, masterKey.data(), masterKey.size());
    SHA256_Update(&ctx, nonce.data(), nonce.size());
    SHA256_Final(digest.data(), &ctx);
    return digest;
}

// Equivalent idea to Python: int.from_bytes(SHA256(master_key + nonce), "big") / 2**256.
// For the C++ encrypt/decrypt pair, exact IEEE rounding does not have to match Python; it only
// needs to be deterministic and identical in both directions.
static double deriveU(const std::vector<uint8_t>& masterKey, const std::array<uint8_t, NONCE_SIZE>& nonce) {
    const auto digest = sha256MasterNonce(masterKey, nonce);
    long double frac = 0.0L;
    for (int i = SHA256_DIGEST_LENGTH - 1; i >= 0; --i) {
        frac = (frac + static_cast<long double>(digest[static_cast<size_t>(i)])) / 256.0L;
    }
    return static_cast<double>(frac);
}

struct GcmResult {
    std::vector<uint8_t> ciphertext;
    std::array<uint8_t, GCM_TAG_SIZE> tag;
};

static GcmResult aes256GcmEncrypt(
    const std::vector<uint8_t>& plaintext,
    const std::array<uint8_t, AES_KEY_SIZE>& key,
    const std::array<uint8_t, IV_SIZE>& iv
) {
    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    if (!ctx) throwOpenSSLError("EVP_CIPHER_CTX_new encrypt");

    GcmResult result;
    result.ciphertext.resize(plaintext.size() + EVP_MAX_BLOCK_LENGTH);
    int outLen1 = 0, outLen2 = 0;

    if (EVP_EncryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_EncryptInit_ex GCM");
    }
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, static_cast<int>(IV_SIZE), nullptr) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_CTRL_GCM_SET_IVLEN");
    }
    if (EVP_EncryptInit_ex(ctx, nullptr, nullptr, key.data(), iv.data()) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_EncryptInit_ex key/iv");
    }
    if (EVP_EncryptUpdate(ctx, result.ciphertext.data(), &outLen1, plaintext.data(), static_cast<int>(plaintext.size())) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_EncryptUpdate");
    }
    if (EVP_EncryptFinal_ex(ctx, result.ciphertext.data() + outLen1, &outLen2) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_EncryptFinal_ex");
    }
    result.ciphertext.resize(static_cast<size_t>(outLen1 + outLen2));

    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, static_cast<int>(GCM_TAG_SIZE), result.tag.data()) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_CTRL_GCM_GET_TAG");
    }

    EVP_CIPHER_CTX_free(ctx);
    return result;
}

static std::vector<uint8_t> aes256GcmDecrypt(
    const std::vector<uint8_t>& ciphertext,
    const std::array<uint8_t, AES_KEY_SIZE>& key,
    const std::array<uint8_t, IV_SIZE>& iv,
    const std::array<uint8_t, GCM_TAG_SIZE>& tag
) {
    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    if (!ctx) throwOpenSSLError("EVP_CIPHER_CTX_new decrypt");

    std::vector<uint8_t> plaintext(ciphertext.size() + EVP_MAX_BLOCK_LENGTH);
    int outLen1 = 0, outLen2 = 0;

    if (EVP_DecryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_DecryptInit_ex GCM");
    }
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, static_cast<int>(IV_SIZE), nullptr) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_CTRL_GCM_SET_IVLEN");
    }
    if (EVP_DecryptInit_ex(ctx, nullptr, nullptr, key.data(), iv.data()) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_DecryptInit_ex key/iv");
    }
    if (EVP_DecryptUpdate(ctx, plaintext.data(), &outLen1, ciphertext.data(), static_cast<int>(ciphertext.size())) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_DecryptUpdate");
    }

    // Set expected authentication tag before calling Final
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, static_cast<int>(GCM_TAG_SIZE),
            const_cast<uint8_t*>(tag.data())) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throwOpenSSLError("EVP_CTRL_GCM_SET_TAG");
    }
    if (EVP_DecryptFinal_ex(ctx, plaintext.data() + outLen1, &outLen2) != 1) {
        EVP_CIPHER_CTX_free(ctx);
        throw std::runtime_error(
            "AES-GCM authentication failed! The ciphertext has been tampered with, "
            "corrupted, or the wrong key was used.");
    }

    EVP_CIPHER_CTX_free(ctx);
    plaintext.resize(static_cast<size_t>(outLen1 + outLen2));
    return plaintext;
}

// Validate image format without downscaling bit depth.
// Accepts CV_8U and CV_16U (1 or 3 channels). Converts other depths where possible.
static cv::Mat ensureSupported(const cv::Mat& src) {
    if (src.empty()) throw std::runtime_error("Cannot process empty image");

    cv::Mat base = src;
    if (base.channels() == 4) {
        cv::Mat tmp;
        cv::cvtColor(base, tmp, cv::COLOR_BGRA2BGR);
        base = tmp;
    }
    if (base.channels() != 1 && base.channels() != 3) {
        throw std::runtime_error("Only grayscale or RGB/BGR images are supported");
    }
    // Accept CV_8U and CV_16U directly — no rescaling
    if (base.depth() == CV_8U || base.depth() == CV_16U) return base.clone();

    // Convert signed types to unsigned without losing data
    if (base.depth() == CV_8S) {
        cv::Mat dst;
        base.convertTo(dst, CV_MAKETYPE(CV_8U, base.channels()), 1.0, 128.0);
        return dst;
    }
    if (base.depth() == CV_16S) {
        cv::Mat dst;
        base.convertTo(dst, CV_MAKETYPE(CV_16U, base.channels()), 1.0, 32768.0);
        return dst;
    }
    // For 32-bit int or float, scale to 16-bit unsigned
    if (base.depth() == CV_32S || base.depth() == CV_32F || base.depth() == CV_64F) {
        double minVal = 0.0, maxVal = 0.0;
        cv::minMaxLoc(base.reshape(1), &minVal, &maxVal);
        cv::Mat dst;
        if (std::abs(maxVal - minVal) < 1e-12) {
            dst = cv::Mat::zeros(base.size(), CV_MAKETYPE(CV_16U, base.channels()));
        } else {
            const double scale = 65535.0 / (maxVal - minVal);
            const double shift = -minVal * scale;
            base.convertTo(dst, CV_MAKETYPE(CV_16U, base.channels()), scale, shift);
        }
        return dst;
    }
    throw std::runtime_error("Unsupported image depth");
}

#ifdef USE_DCMTK
// Load DICOM at native bit depth. Reads raw PixelData for >8-bit images to preserve full precision.
static ImageLoadResult loadDicomNative(const std::string& path) {
    ImageLoadResult result;
    result.cameFromDicom = true;

    DcmFileFormat file;
    OFCondition status = file.loadFile(path.c_str());
    if (!status.good()) throw std::runtime_error("Could not open DICOM file: " + path);
    DcmDataset* ds = file.getDataset();
    if (!ds) throw std::runtime_error("DICOM file has no dataset: " + path);

    Uint16 bitsAllocated = 8, bitsStoredVal = 8;
    Uint16 dcmRows = 0, dcmCols = 0, samplesPerPixel = 1;
    ds->findAndGetUint16(DCM_BitsAllocated, bitsAllocated);
    ds->findAndGetUint16(DCM_BitsStored, bitsStoredVal);
    ds->findAndGetUint16(DCM_Rows, dcmRows);
    ds->findAndGetUint16(DCM_Columns, dcmCols);
    ds->findAndGetUint16(DCM_SamplesPerPixel, samplesPerPixel);

    if (dcmRows == 0 || dcmCols == 0) throw std::runtime_error("Invalid DICOM dimensions");

    const int rows = static_cast<int>(dcmRows);
    const int cols = static_cast<int>(dcmCols);
    const int channels = static_cast<int>(samplesPerPixel);

    if (bitsAllocated <= 8) {
        // 8-bit: use DicomImage for rendered output
        DicomImage dcm(path.c_str());
        if (dcm.getStatus() != EIS_Normal) {
            throw std::runtime_error("DCMTK could not load DICOM image: " + path);
        }
        dcm.setMinMaxWindow();
        const void* raw = dcm.getOutputData(8);
        if (!raw) throw std::runtime_error("DCMTK getOutputData(8) returned null");

        cv::Mat img(rows, cols, CV_MAKETYPE(CV_8U, channels));
        std::memcpy(img.data, raw, static_cast<size_t>(rows) * cols * channels);
        result.image = img.clone();
        result.bytesPerSample = 1;
        result.bitsStored = static_cast<int>(bitsStoredVal);
    } else if (bitsAllocated <= 16) {
        // 16-bit: read raw PixelData to preserve full bit depth (no windowing)
        const Uint16* pixelData = nullptr;
        unsigned long count = 0;
        status = ds->findAndGetUint16Array(DCM_PixelData, pixelData, &count);
        if (!status.good() || !pixelData) {
            throw std::runtime_error("Could not read 16-bit DICOM pixel data. "
                "Ensure the DICOM uses an uncompressed transfer syntax.");
        }

        const size_t expectedPixels = static_cast<size_t>(rows) * cols * channels;
        if (count < expectedPixels) {
            throw std::runtime_error("DICOM pixel data shorter than expected ("
                + std::to_string(count) + " < " + std::to_string(expectedPixels) + ")");
        }

        cv::Mat img(rows, cols, CV_MAKETYPE(CV_16U, channels));
        std::memcpy(img.data, pixelData, expectedPixels * sizeof(uint16_t));
        result.image = img.clone();
        result.bytesPerSample = 2;
        result.bitsStored = static_cast<int>(bitsStoredVal);
    } else {
        throw std::runtime_error("DICOM BitsAllocated > 16 is not supported (got "
            + std::to_string(bitsAllocated) + ")");
    }

    std::cout << "DICOM loaded: " << cols << "x" << rows << " x " << channels
              << " ch, BitsAllocated=" << bitsAllocated
              << ", BitsStored=" << bitsStoredVal << "\n";

    // Serialize DICOM metadata (everything except PixelData) for embedding in encrypted file.
    // This allows full DICOM reconstruction during decryption without needing the original file.
    {
        DcmFileFormat metaFile;
        OFCondition metaStatus = metaFile.loadFile(path.c_str());
        if (metaStatus.good()) {
            DcmDataset* metaDs = metaFile.getDataset();
            if (metaDs) {
                metaDs->findAndDeleteElement(DCM_PixelData, OFTrue, OFTrue);
                // Save stripped DICOM to a temp file, then read it as bytes
                const std::string tmpPath = path + ".meta.tmp";
                metaStatus = metaFile.saveFile(tmpPath.c_str(), EXS_LittleEndianExplicit);
                if (metaStatus.good()) {
                    result.dicomMetaBlob = readFile(tmpPath);
                    fs::remove(tmpPath);
                    std::cout << "DICOM metadata captured: " << result.dicomMetaBlob.size() << " bytes\n";
                }
            }
        }
    }

    return result;
}
#endif

static ImageLoadResult loadImage(const std::string& path) {
    ImageLoadResult result;
#ifdef USE_DCMTK
    if (isDicomPath(path)) {
        return loadDicomNative(path);
    }
#endif

    cv::Mat img = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (img.empty()) {
#ifndef USE_DCMTK
        if (isDicomPath(path)) {
            throw std::runtime_error("Could not read DICOM. Rebuild with -DUSE_DCMTK=ON, or convert DICOM to PNG/PGM first.");
        }
#endif
        throw std::runtime_error("Could not read image: " + path);
    }
    result.image = ensureSupported(img);
    result.bytesPerSample = (result.image.depth() == CV_16U) ? 2 : 1;
    result.bitsStored = result.bytesPerSample * 8;
    return result;
}

// Convert to single-channel grayscale at native bit depth.
static cv::Mat featureGray(const cv::Mat& image) {
    if (image.channels() == 1) return image;
    if (image.channels() == 3) {
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        return gray;
    }
    throw std::runtime_error("Unsupported channel count for feature extraction");
}

static double median8UFromHist(const cv::Mat& gray) {
    std::array<uint64_t, 256> hist{};
    const size_t total = gray.total();
    if (gray.isContinuous()) {
        const uint8_t* p = gray.ptr<uint8_t>(0);
        for (size_t i = 0; i < total; ++i) hist[p[i]]++;
    } else {
        for (int r = 0; r < gray.rows; ++r) {
            const uint8_t* row = gray.ptr<uint8_t>(r);
            for (int c = 0; c < gray.cols; ++c) hist[row[c]]++;
        }
    }

    const uint64_t target1 = (static_cast<uint64_t>(total) - 1) / 2;
    const uint64_t target2 = static_cast<uint64_t>(total) / 2;
    uint64_t acc = 0;
    int m1 = 0, m2 = 0;
    bool got1 = false;
    for (int i = 0; i < 256; ++i) {
        acc += hist[static_cast<size_t>(i)];
        if (!got1 && acc > target1) { m1 = i; got1 = true; }
        if (acc > target2) { m2 = i; break; }
    }
    return (m1 + m2) / 2.0;
}

// Compute image features at native bit depth. Adapts histogram bins and normalization
// based on bitsStored so that Hn, Vn, En remain in [0, 1] regardless of bit depth.
// When roiMask is provided (non-empty CV_8UC1), features are computed only over
// pixels where mask > 0, making the logistic map parameters content-aware of
// diagnostic tissue rather than diluted by empty background.
static Features computeFeatures(const cv::Mat& image, int bitsStored,
                                 const cv::Mat& roiMask = cv::Mat()) {
    cv::Mat gray = featureGray(image);

    const bool useMask = !roiMask.empty();
    const size_t total = useMask
        ? static_cast<size_t>(cv::countNonZero(roiMask))
        : gray.total();
    if (total == 0) throw std::runtime_error("Image has no pixels (or ROI is empty)");

    const int maxPossibleVal = (1 << bitsStored) - 1;
    const size_t numBins = static_cast<size_t>(maxPossibleVal) + 1;

    std::vector<uint64_t> hist(numBins, 0);
    long double sum = 0.0L;
    long double sumSq = 0.0L;

    if (gray.depth() == CV_8U) {
        for (int r = 0; r < gray.rows; ++r) {
            const uint8_t* row = gray.ptr<uint8_t>(r);
            const uint8_t* mrow = useMask ? roiMask.ptr<uint8_t>(r) : nullptr;
            for (int c = 0; c < gray.cols; ++c) {
                if (useMask && mrow[c] == 0) continue;
                const uint8_t v = row[c];
                hist[v]++;
                sum += v;
                sumSq += static_cast<long double>(v) * static_cast<long double>(v);
            }
        }
    } else if (gray.depth() == CV_16U) {
        for (int r = 0; r < gray.rows; ++r) {
            const uint16_t* row = gray.ptr<uint16_t>(r);
            const uint8_t* mrow = useMask ? roiMask.ptr<uint8_t>(r) : nullptr;
            for (int c = 0; c < gray.cols; ++c) {
                if (useMask && mrow[c] == 0) continue;
                const uint16_t v = row[c];
                const size_t bin = static_cast<size_t>(std::min(static_cast<int>(v), maxPossibleVal));
                hist[bin]++;
                sum += v;
                sumSq += static_cast<long double>(v) * static_cast<long double>(v);
            }
        }
    } else {
        throw std::runtime_error("computeFeatures: unsupported image depth");
    }

    long double entropy = 0.0L;
    for (size_t i = 0; i < numBins; ++i) {
        if (hist[i] == 0) continue;
        const long double p = static_cast<long double>(hist[i]) / static_cast<long double>(total);
        entropy -= p * (std::log(static_cast<double>(p)) / std::log(2.0));
    }

    const long double mean = sum / static_cast<long double>(total);
    const long double variance = (sumSq / static_cast<long double>(total)) - mean * mean;

    // Edge density: convert to 8-bit for Canny edge detector
    cv::Mat gray8u;
    if (gray.depth() != CV_8U) {
        double scale = 255.0 / static_cast<double>(maxPossibleVal);
        gray.convertTo(gray8u, CV_8U, scale);
    } else {
        gray8u = gray;
    }

    const double medianVal = median8UFromHist(gray8u);
    const double lowerThresh = std::max(0.0, 0.66 * medianVal);
    const double upperThresh = std::min(255.0, 1.33 * medianVal);
    cv::Mat edges;
    cv::Canny(gray8u, edges, lowerThresh, upperThresh);
    // If using ROI mask, only count edges within the ROI
    if (useMask) {
        cv::bitwise_and(edges, roiMask, edges);
    }
    const double edgeDensity = static_cast<double>(cv::countNonZero(edges)) / static_cast<double>(total);

    Features f;
    f.entropy = static_cast<double>(entropy);
    f.variance = std::max(0.0, static_cast<double>(variance));
    f.edgeDensity = edgeDensity;
    // Normalize to [0, 1] based on the actual bit depth
    f.Hn = std::clamp(f.entropy / static_cast<double>(bitsStored), 0.0, 1.0);
    f.Vn = std::clamp(f.variance / (static_cast<double>(maxPossibleVal) * static_cast<double>(maxPossibleVal)), 0.0, 1.0);
    f.En = std::clamp(f.edgeDensity, 0.0, 1.0);
    return f;
}


static std::vector<uint8_t> flattenMatBytes(const cv::Mat& image) {
    cv::Mat continuous = image.isContinuous() ? image : image.clone();
    const size_t bytes = continuous.total() * static_cast<size_t>(continuous.elemSize());
    const uint8_t* begin = continuous.ptr<uint8_t>(0);
    return std::vector<uint8_t>(begin, begin + bytes);
}

static cv::Mat makeMatFromBytes(uint32_t rows, uint32_t cols, uint32_t channels, uint8_t bytesPerSample, const std::vector<uint8_t>& bytes) {
    const size_t expected = static_cast<size_t>(rows) * cols * channels * bytesPerSample;
    if (bytes.size() < expected) throw std::runtime_error("Not enough bytes to reshape image");
    int depth = (bytesPerSample == 2) ? CV_16U : CV_8U;
    int type = CV_MAKETYPE(depth, static_cast<int>(channels));
    cv::Mat img(static_cast<int>(rows), static_cast<int>(cols), type);
    std::memcpy(img.data, bytes.data(), expected);
    return img;
}

// Derive logistic map parameters from content-aware features (for logging only).
static void logisticParams(
    double u, double Hn, double Vn, double En,
    double& outX0, double& outR
) {
    double rawX0 = std::fmod(u + Hn + En, 1.0);
    if (rawX0 < 0.0) rawX0 += 1.0;
    outX0 = 0.001 + std::fmod(rawX0, 0.998);
    outR = 3.9 + (0.09 * Vn);
}

// Fused logistic-map keystream generation + XOR, operating in-place on `data`.
// This eliminates two intermediate full-size allocations and halves memory traffic
// compared to the separate generate-then-XOR approach.
// The inner loop is also optimized: std::floor() and %256 are removed because
// x ∈ (0,1) for r ∈ [3.9,3.99] guarantees x*256 ∈ (0,256), making truncation
// via static_cast equivalent to floor, and &0xFF equivalent to %256.
static void chaosXorInPlace(
    std::vector<uint8_t>& data,
    double u,
    double Hn,
    double Vn,
    double En
) {
    double x0 = 0.0, r = 0.0;
    logisticParams(u, Hn, Vn, En, x0, r);

    double x = x0;
    for (int i = 0; i < LOGISTIC_WARMUP; ++i) x = r * x * (1.0 - x);

    const size_t n = data.size();
    for (size_t i = 0; i < n; ++i) {
        x = r * x * (1.0 - x);
        data[i] ^= static_cast<uint8_t>(static_cast<unsigned int>(x * 256.0) & 0xFFu);
    }
}

static cv::Mat computeROIMask(const cv::Mat& image, int bitsStored) {
    cv::Mat gray = featureGray(image);
    
    // Convert to 8-bit for Otsu (it requires CV_8U)
    cv::Mat gray8u;
    if (gray.depth() != CV_8U) {
        int maxVal = (1 << bitsStored) - 1;
        gray.convertTo(gray8u, CV_8U, 255.0 / maxVal);
    } else {
        gray8u = gray;
    }
    
    // Otsu's automatic thresholding
    cv::Mat mask;
    cv::threshold(gray8u, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    
    // Morphological closing: fills small holes and gaps within the anatomy
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    
    return mask;  // CV_8UC1, values 0 (RONI) or 255 (ROI)
}

static std::vector<uint8_t> rleEncodeMask(const cv::Mat& mask) {
    if (mask.empty()) return {};
    if (!mask.isContinuous()) {
        throw std::runtime_error("rleEncodeMask: mask must be continuous");
    }
    std::vector<uint8_t> encoded;
    uint32_t totalPixels = static_cast<uint32_t>(mask.total());
    appendU32LE(encoded, totalPixels);

    const uint8_t* ptr = mask.ptr<uint8_t>(0);
    if (totalPixels > 0) {
        uint8_t currentVal = ptr[0];
        uint32_t count = 1;
        for (uint32_t i = 1; i < totalPixels; ++i) {
            uint8_t val = ptr[i];
            if (val == currentVal) {
                count++;
            } else {
                appendU8(encoded, currentVal);
                appendU32LE(encoded, count);
                currentVal = val;
                count = 1;
            }
        }
        appendU8(encoded, currentVal);
        appendU32LE(encoded, count);
    }
    return encoded;
}

static cv::Mat rleDecodeMask(const std::vector<uint8_t>& encoded, int rows, int cols) {
    if (encoded.empty()) return cv::Mat();
    size_t off = 0;
    uint32_t totalPixels = readU32LE(encoded, off);
    if (totalPixels != static_cast<uint32_t>(rows) * cols) {
        throw std::runtime_error("rleDecodeMask: total pixels mismatch");
    }
    cv::Mat mask(rows, cols, CV_8UC1);
    uint8_t* ptr = mask.ptr<uint8_t>(0);
    uint32_t decodedPixels = 0;
    while (off < encoded.size()) {
        uint8_t val = readU8(encoded, off);
        uint32_t count = readU32LE(encoded, off);
        if (decodedPixels + count > totalPixels) {
            throw std::runtime_error("rleDecodeMask: decoded pixels exceed total pixels");
        }
        std::memset(ptr + decodedPixels, val, count);
        decodedPixels += count;
    }
    if (decodedPixels != totalPixels) {
        throw std::runtime_error("rleDecodeMask: incomplete decode");
    }
    return mask;
}

static void chaosXorInPlaceROI(
    std::vector<uint8_t>& data,
    const cv::Mat& roiMask,   // CV_8UC1; empty = full XOR
    int channels,
    int bytesPerSample,
    double u, double Hn, double Vn, double En
) {
    if (roiMask.empty()) {
        chaosXorInPlace(data, u, Hn, Vn, En);
        return;
    }

    double x0 = 0.0, r = 0.0;
    logisticParams(u, Hn, Vn, En, x0, r);

    double x = x0;
    for (int i = 0; i < LOGISTIC_WARMUP; ++i) x = r * x * (1.0 - x);

    const int rows = roiMask.rows;
    const int cols = roiMask.cols;
    const size_t pixelBytes = static_cast<size_t>(channels) * bytesPerSample;

    for (int r_idx = 0; r_idx < rows; ++r_idx) {
        const uint8_t* mrow = roiMask.ptr<uint8_t>(r_idx);
        for (int c_idx = 0; c_idx < cols; ++c_idx) {
            if (mrow[c_idx] > 0) {
                // This pixel is in ROI. XOR all its bytes.
                size_t base = (static_cast<size_t>(r_idx) * cols + c_idx) * pixelBytes;
                for (size_t b = 0; b < pixelBytes; ++b) {
                    x = r * x * (1.0 - x);
                    data[base + b] ^= static_cast<uint8_t>(static_cast<unsigned int>(x * 256.0) & 0xFFu);
                }
            }
        }
    }
}

static std::vector<uint8_t> buildHeader(const Header& h) {
    std::vector<uint8_t> out;
    out.reserve(88);
    out.insert(out.end(), HEADER_MAGIC.begin(), HEADER_MAGIC.end());
    appendU8(out, CURRENT_VERSION);
    appendU8(out, h.mode);
    appendU32LE(out, h.rows);
    appendU32LE(out, h.cols);
    appendU32LE(out, h.channels);
    appendU8(out, h.bytesPerSample);
    appendU8(out, h.bitsStored);
    out.insert(out.end(), h.nonce.begin(), h.nonce.end());
    appendDoubleLE(out, h.Hn);
    appendDoubleLE(out, h.Vn);
    appendDoubleLE(out, h.En);
    appendU32LE(out, h.dicomMetaSize);
    appendU32LE(out, h.roiMaskSize);
    return out;
}

static Header parseHeader(const std::vector<uint8_t>& plaintext, size_t& payloadOffset) {
    size_t off = 0;
    if (plaintext.size() < 4) throw std::runtime_error("Plaintext too short for header");
    for (size_t i = 0; i < 4; ++i) {
        if (plaintext[i] != HEADER_MAGIC[i]) throw std::runtime_error("Invalid encrypted header magic");
    }
    off = 4;
    const uint8_t version = readU8(plaintext, off);
    if (version < MIN_VERSION || version > CURRENT_VERSION) {
        throw std::runtime_error("Unsupported header version (supported "
            + std::to_string(MIN_VERSION) + "-" + std::to_string(CURRENT_VERSION)
            + ", got " + std::to_string(version)
            + "). This file may have been encrypted with an incompatible version.");
    }

    Header h;
    h.mode = readU8(plaintext, off);
    h.rows = readU32LE(plaintext, off);
    h.cols = readU32LE(plaintext, off);
    h.channels = readU32LE(plaintext, off);
    if (h.rows == 0 || h.cols == 0) throw std::runtime_error("Invalid image dimensions in header");
    if (!(h.channels == 1 || h.channels == 3)) throw std::runtime_error("Invalid channel count in header");
    if (h.mode != h.channels) throw std::runtime_error("Header mode/channel mismatch");

    h.bytesPerSample = readU8(plaintext, off);
    h.bitsStored = readU8(plaintext, off);
    if (h.bytesPerSample != 1 && h.bytesPerSample != 2) {
        throw std::runtime_error("Invalid bytesPerSample in header: " + std::to_string(h.bytesPerSample));
    }
    if (h.bitsStored == 0 || h.bitsStored > h.bytesPerSample * 8) {
        throw std::runtime_error("Invalid bitsStored in header: " + std::to_string(h.bitsStored));
    }

    if (off + NONCE_SIZE > plaintext.size()) throw std::runtime_error("Header nonce out of range");
    std::copy(plaintext.begin() + static_cast<std::ptrdiff_t>(off),
              plaintext.begin() + static_cast<std::ptrdiff_t>(off + NONCE_SIZE), h.nonce.begin());
    off += NONCE_SIZE;

    h.Hn = readDoubleLE(plaintext, off);
    h.Vn = readDoubleLE(plaintext, off);
    h.En = readDoubleLE(plaintext, off);
    h.dicomMetaSize = readU32LE(plaintext, off);
    // v4+ fields
    if (version >= 4) {
        h.roiMaskSize = readU32LE(plaintext, off);
    }
    payloadOffset = off;
    return h;
}

#ifdef USE_DCMTK
// Insert recovered pixel data into a loaded DcmFileFormat and save.
static void insertPixelsAndSave(DcmFileFormat& file, const std::string& outPath, const cv::Mat& image, int bitsStored) {
    DcmDataset* ds = file.getDataset();
    if (!ds) throw std::runtime_error("DICOM dataset is null");

    cv::Mat output = image;
    if (!output.isContinuous()) output = output.clone();

    ds->putAndInsertUint16(DCM_Rows, static_cast<Uint16>(output.rows));
    ds->putAndInsertUint16(DCM_Columns, static_cast<Uint16>(output.cols));
    ds->putAndInsertUint16(DCM_SamplesPerPixel, static_cast<Uint16>(output.channels()));

    if (output.depth() == CV_16U) {
        ds->putAndInsertUint16(DCM_BitsAllocated, 16);
        ds->putAndInsertUint16(DCM_BitsStored, static_cast<Uint16>(bitsStored));
        ds->putAndInsertUint16(DCM_HighBit, static_cast<Uint16>(bitsStored - 1));
    } else {
        ds->putAndInsertUint16(DCM_BitsAllocated, 8);
        ds->putAndInsertUint16(DCM_BitsStored, 8);
        ds->putAndInsertUint16(DCM_HighBit, 7);
    }
    ds->putAndInsertUint16(DCM_PixelRepresentation, 0);

    if (output.channels() == 1) {
        ds->putAndInsertString(DCM_PhotometricInterpretation, "MONOCHROME2");
        ds->findAndDeleteElement(DCM_PlanarConfiguration, OFTrue, OFTrue);
    } else if (output.channels() == 3) {
        ds->putAndInsertString(DCM_PhotometricInterpretation, "RGB");
        ds->putAndInsertUint16(DCM_PlanarConfiguration, 0);
    } else {
        throw std::runtime_error("DICOM output supports 1 or 3 channels only");
    }

    ds->findAndDeleteElement(DCM_PixelData, OFTrue, OFTrue);
    OFCondition status;
    if (output.depth() == CV_16U) {
        const size_t pixelCount = output.total() * static_cast<size_t>(output.channels());
        status = ds->putAndInsertUint16Array(DCM_PixelData,
            output.ptr<uint16_t>(0), static_cast<unsigned long>(pixelCount));
    } else {
        const size_t byteCount = output.total() * output.elemSize();
        status = ds->putAndInsertUint8Array(DCM_PixelData,
            output.ptr<uint8_t>(0), static_cast<unsigned long>(byteCount));
    }
    if (!status.good()) throw std::runtime_error("Failed to insert DICOM PixelData");

    char uid[128];
    dcmGenerateUniqueIdentifier(uid, SITE_INSTANCE_UID_ROOT);
    ds->putAndInsertString(DCM_SOPInstanceUID, uid);
    ds->putAndInsertString(DCM_InstanceCreationDate, "");
    ds->putAndInsertString(DCM_InstanceCreationTime, "");

    status = file.saveFile(outPath.c_str(), EXS_LittleEndianExplicit);
    if (!status.good()) throw std::runtime_error("Could not save DICOM output: " + outPath);
}

// Reconstruct DICOM from an external template file (legacy/override path).
static void saveDicomFromTemplate(const std::string& templatePath, const std::string& outPath, const cv::Mat& image, int bitsStored) {
    DcmFileFormat file;
    OFCondition status = file.loadFile(templatePath.c_str());
    if (!status.good()) {
        throw std::runtime_error("Could not open DICOM template for output: " + templatePath);
    }
    insertPixelsAndSave(file, outPath, image, bitsStored);
}

// Reconstruct DICOM from an embedded metadata blob (no original file needed).
static void saveDicomFromBlob(const std::vector<uint8_t>& metaBlob, const std::string& outPath, const cv::Mat& image, int bitsStored) {
    // Write the metadata blob to a temp file, load it with DCMTK, insert pixels, save.
    const std::string tmpPath = outPath + ".meta.tmp";
    writeFile(tmpPath, metaBlob);
    DcmFileFormat file;
    OFCondition status = file.loadFile(tmpPath.c_str());
    fs::remove(tmpPath);
    if (!status.good()) {
        throw std::runtime_error("Could not parse embedded DICOM metadata blob");
    }
    insertPixelsAndSave(file, outPath, image, bitsStored);
    std::cout << "DICOM reconstructed from embedded metadata (no template needed)\n";
}
#endif

static void saveImageOutput(const std::string& path, const cv::Mat& image, int bitsStored = 8,
                            const std::string& dicomTemplate = "",
                            const std::vector<uint8_t>& dicomMetaBlob = {}) {
    if (isDicomPath(path)) {
#ifdef USE_DCMTK
        if (!dicomTemplate.empty()) {
            // Explicit template overrides embedded metadata
            saveDicomFromTemplate(dicomTemplate, path, image, bitsStored);
        } else if (!dicomMetaBlob.empty()) {
            // Use embedded DICOM metadata from the encrypted file
            saveDicomFromBlob(dicomMetaBlob, path, image, bitsStored);
        } else {
            throw std::runtime_error("Cannot save DICOM: no embedded metadata and no --dicom-template provided. "
                                     "The input was not a DICOM file during encryption, so the output cannot be DICOM.");
        }
#else
        throw std::runtime_error("DICOM output requested, but program was not built with DCMTK support.");
#endif
    } else {
        if (!cv::imwrite(path, image)) throw std::runtime_error("Could not write image: " + path);
    }
}

static std::string hexOf(const uint8_t* data, size_t n) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (size_t i = 0; i < n; ++i) oss << std::setw(2) << static_cast<int>(data[i]);
    return oss.str();
}

static void encryptCommand(const std::map<std::string, std::string>& args) {
    const std::string input = args.at("--in");
    const std::string output = args.at("--out");
    const std::vector<uint8_t> masterKey = parseKey(args);

    const auto start = std::chrono::high_resolution_clock::now();

    ImageLoadResult loaded = loadImage(input);
    cv::Mat image = loaded.image;
    if (!(image.channels() == 1 || image.channels() == 3)) {
        throw std::runtime_error("Only grayscale or 3-channel images are supported");
    }

    bool useRoi = (args.find("--roi") != args.end());
    cv::Mat roiMask;
    double coverage = 0.0;
    if (useRoi) {
        roiMask = computeROIMask(image, loaded.bitsStored);
        coverage = static_cast<double>(cv::countNonZero(roiMask)) / static_cast<double>(image.total());
        if (coverage >= 0.95) {
            std::cout << "ROI mode: fallback to full image (coverage " << (coverage * 100.0) << "% >= 95%)\n";
            useRoi = false;
            roiMask = cv::Mat();
        } else {
            std::cout << "ROI mode: ENABLED\n";
            std::cout << "ROI coverage: " << (coverage * 100.0) << "% of image (" 
                      << cv::countNonZero(roiMask) << " / " << image.total() << " pixels)\n";
        }
    } else {
        std::cout << "ROI mode: DISABLED\n";
    }

    Features feat = computeFeatures(image, loaded.bitsStored, roiMask);
    // Flatten image to raw bytes — for 16-bit images this produces 2 bytes per sample
    std::vector<uint8_t> Cchaos = flattenMatBytes(image);
    const size_t plainByteCount = Cchaos.size();

    std::array<uint8_t, NONCE_SIZE> nonce = randomNonce();
    const double u = deriveU(masterKey, nonce);

    double x0 = 0.0, logisticR = 0.0;
    logisticParams(u, feat.Hn, feat.Vn, feat.En, x0, logisticR);
    // Fused keystream generation + XOR: generates logistic bytes and XORs in-place
    // in a single pass, using ROI mask if provided
    chaosXorInPlaceROI(Cchaos, roiMask, image.channels(), loaded.bytesPerSample, u, feat.Hn, feat.Vn, feat.En);

    std::vector<uint8_t> rleMask;
    if (useRoi) {
        rleMask = rleEncodeMask(roiMask);
        std::cout << "ROI mask compressed: " << rleMask.size() << " bytes (RLE)\n";
        std::cout << "Chaotic XOR applied to: " << cv::countNonZero(roiMask) << " pixels ("
                  << (100.0 * (1.0 - coverage)) << "% reduction)\n";
    }

    Header header;
    header.mode = static_cast<uint8_t>(image.channels());
    header.rows = static_cast<uint32_t>(image.rows);
    header.cols = static_cast<uint32_t>(image.cols);
    header.channels = static_cast<uint32_t>(image.channels());
    header.bytesPerSample = static_cast<uint8_t>(loaded.bytesPerSample);
    header.bitsStored = static_cast<uint8_t>(loaded.bitsStored);
    header.nonce = nonce;
    header.Hn = feat.Hn;
    header.Vn = feat.Vn;
    header.En = feat.En;
    header.dicomMetaSize = static_cast<uint32_t>(loaded.dicomMetaBlob.size());
    header.roiMaskSize = static_cast<uint32_t>(rleMask.size());

    std::vector<uint8_t> plaintext = buildHeader(header);
    // Insert DICOM metadata blob (if any) between header and chaotic pixel data
    if (!loaded.dicomMetaBlob.empty()) {
        plaintext.insert(plaintext.end(), loaded.dicomMetaBlob.begin(), loaded.dicomMetaBlob.end());
    }
    if (!rleMask.empty()) {
        plaintext.insert(plaintext.end(), rleMask.begin(), rleMask.end());
    }
    plaintext.insert(plaintext.end(), Cchaos.begin(), Cchaos.end());

    const auto aesKey = hkdfSha256Key(masterKey, nonce);
    const auto iv = randomIV();
    auto gcmResult = aes256GcmEncrypt(plaintext, aesKey, iv);
    const auto& aesCiphertext = gcmResult.ciphertext;
    const auto& authTag = gcmResult.tag;

    // File format: magic || external nonce || IV || GCM auth tag || AES-256-GCM(header || chaotic bytes)
    // The external nonce is necessary because AES key derivation needs nonce before decrypting the header.
    std::vector<uint8_t> fileOut;
    fileOut.reserve(FILE_MAGIC.size() + NONCE_SIZE + IV_SIZE + GCM_TAG_SIZE + aesCiphertext.size());
    fileOut.insert(fileOut.end(), FILE_MAGIC.begin(), FILE_MAGIC.end());
    fileOut.insert(fileOut.end(), nonce.begin(), nonce.end());
    fileOut.insert(fileOut.end(), iv.begin(), iv.end());
    fileOut.insert(fileOut.end(), authTag.begin(), authTag.end());
    fileOut.insert(fileOut.end(), aesCiphertext.begin(), aesCiphertext.end());
    writeFile(output, fileOut);

    auto previewDirIt = args.find("--preview-dir");
    if (previewDirIt != args.end()) {
        const fs::path previewDir(previewDirIt->second);
        fs::create_directories(previewDir);

        if (useRoi && !roiMask.empty()) {
            saveImageOutput((previewDir / "roi_mask.png").string(), roiMask);
        }

        // Chaotic XOR preview — convert 16-bit to 8-bit for PNG display
        cv::Mat chaoticImg = makeMatFromBytes(header.rows, header.cols, header.channels, header.bytesPerSample, Cchaos);
        cv::Mat chaotic8u;
        if (chaoticImg.depth() == CV_16U) {
            chaoticImg.convertTo(chaotic8u, CV_MAKETYPE(CV_8U, chaoticImg.channels()), 1.0 / 256.0);
        } else {
            chaotic8u = chaoticImg;
        }
        saveImageOutput((previewDir / "chaotic_encrypted.png").string(), chaotic8u);

        // AES ciphertext preview (always 8-bit visual)
        const size_t previewPixels = static_cast<size_t>(header.rows) * header.cols * header.channels;
        std::vector<uint8_t> aesVisual(previewPixels, 0);
        const size_t copyN = std::min(aesVisual.size(), aesCiphertext.size());
        std::copy(aesCiphertext.begin(), aesCiphertext.begin() + static_cast<std::ptrdiff_t>(copyN), aesVisual.begin());
        cv::Mat aesImg = makeMatFromBytes(header.rows, header.cols, header.channels, 1, aesVisual);
        saveImageOutput((previewDir / "aes_cipher_preview.png").string(), aesImg);
    }

    const auto end = std::chrono::high_resolution_clock::now();
    const double sec = std::chrono::duration<double>(end - start).count();

    std::cout << "Encryption completed\n";
    std::cout << "Input image: " << image.cols << " x " << image.rows << " x " << image.channels()
              << " (" << loaded.bitsStored << "-bit, " << loaded.bytesPerSample << " bytes/sample)\n";
    std::cout << "Entropy: " << feat.entropy << " | Variance: " << feat.variance << " | Edge density: " << feat.edgeDensity << "\n";
    std::cout << "Normalized Hn/Vn/En: " << feat.Hn << ", " << feat.Vn << ", " << feat.En << "\n";
    std::cout << "Nonce: " << hexOf(nonce.data(), nonce.size()) << "\n";
    std::cout << "GCM auth tag: " << hexOf(authTag.data(), authTag.size()) << "\n";
    std::cout << "Derived u: " << std::setprecision(17) << u << "\n";
    std::cout << "Logistic x0: " << x0 << " | r: " << logisticR << "\n";
    std::cout << "Plain pixel bytes: " << plainByteCount << " | AES ciphertext bytes: " << aesCiphertext.size() << "\n";
    std::cout << "Output: " << output << "\n";
    std::cout << "Encryption time: " << sec << " seconds\n";
}

static void decryptCommand(const std::map<std::string, std::string>& args) {
    const std::string input = args.at("--in");
    const std::string output = args.at("--out");
    const std::vector<uint8_t> masterKey = parseKey(args);

    const auto start = std::chrono::high_resolution_clock::now();

    std::vector<uint8_t> fileData = readFile(input);
    if (fileData.size() < FILE_MAGIC.size() + NONCE_SIZE + IV_SIZE + GCM_TAG_SIZE + 1) {
        throw std::runtime_error("Cipher file too short");
    }

    size_t off = 0;
    for (size_t i = 0; i < FILE_MAGIC.size(); ++i) {
        if (fileData[i] != FILE_MAGIC[i]) {
            throw std::runtime_error("Invalid file magic. This file may have been encrypted with an older (CBC) version.");
        }
    }
    off = FILE_MAGIC.size();

    std::array<uint8_t, NONCE_SIZE> nonce{};
    std::array<uint8_t, IV_SIZE> iv{};
    std::array<uint8_t, GCM_TAG_SIZE> authTag{};
    if (off + NONCE_SIZE + IV_SIZE + GCM_TAG_SIZE > fileData.size()) throw std::runtime_error("Cipher file missing nonce/IV/tag");
    std::copy(fileData.begin() + static_cast<std::ptrdiff_t>(off),
              fileData.begin() + static_cast<std::ptrdiff_t>(off + NONCE_SIZE), nonce.begin());
    off += NONCE_SIZE;
    std::copy(fileData.begin() + static_cast<std::ptrdiff_t>(off),
              fileData.begin() + static_cast<std::ptrdiff_t>(off + IV_SIZE), iv.begin());
    off += IV_SIZE;
    std::copy(fileData.begin() + static_cast<std::ptrdiff_t>(off),
              fileData.begin() + static_cast<std::ptrdiff_t>(off + GCM_TAG_SIZE), authTag.begin());
    off += GCM_TAG_SIZE;

    std::vector<uint8_t> aesCiphertext(fileData.begin() + static_cast<std::ptrdiff_t>(off), fileData.end());
    const auto aesKey = hkdfSha256Key(masterKey, nonce);
    std::vector<uint8_t> plaintext = aes256GcmDecrypt(aesCiphertext, aesKey, iv, authTag);

    size_t payloadOffset = 0;
    Header header = parseHeader(plaintext, payloadOffset);
    if (!std::equal(header.nonce.begin(), header.nonce.end(), nonce.begin())) {
        throw std::runtime_error("Nonce mismatch between file prefix and decrypted header");
    }

    // Extract embedded DICOM metadata blob (if any)
    std::vector<uint8_t> dicomMetaBlob;
    if (header.dicomMetaSize > 0) {
        if (payloadOffset + header.dicomMetaSize > plaintext.size()) throw std::runtime_error("Decrypted payload shorter than expected (DICOM metadata)");
        dicomMetaBlob.assign(
            plaintext.begin() + static_cast<std::ptrdiff_t>(payloadOffset),
            plaintext.begin() + static_cast<std::ptrdiff_t>(payloadOffset + header.dicomMetaSize)
        );
        payloadOffset += header.dicomMetaSize;
    }

    // Extract RLE mask blob (if any)
    cv::Mat roiMask;
    if (header.roiMaskSize > 0) {
        if (payloadOffset + header.roiMaskSize > plaintext.size()) throw std::runtime_error("Decrypted payload shorter than expected (ROI mask)");
        std::vector<uint8_t> rleMask(
            plaintext.begin() + static_cast<std::ptrdiff_t>(payloadOffset),
            plaintext.begin() + static_cast<std::ptrdiff_t>(payloadOffset + header.roiMaskSize)
        );
        payloadOffset += header.roiMaskSize;
        roiMask = rleDecodeMask(rleMask, static_cast<int>(header.rows), static_cast<int>(header.cols));
    }

    // Total raw bytes = rows * cols * channels * bytesPerSample
    const size_t n = static_cast<size_t>(header.rows) * header.cols * header.channels * header.bytesPerSample;
    if (payloadOffset + n > plaintext.size()) throw std::runtime_error("Decrypted payload shorter than expected");
    std::vector<uint8_t> Cchaos(
        plaintext.begin() + static_cast<std::ptrdiff_t>(payloadOffset),
        plaintext.begin() + static_cast<std::ptrdiff_t>(payloadOffset + n)
    );

    const double u = deriveU(masterKey, nonce);
    double x0 = 0.0, logisticR = 0.0;
    logisticParams(u, header.Hn, header.Vn, header.En, x0, logisticR);
    // Fused keystream generation + XOR in-place — Cchaos becomes plaintext
    chaosXorInPlaceROI(Cchaos, roiMask, header.channels, header.bytesPerSample, u, header.Hn, header.Vn, header.En);
    cv::Mat recovered = makeMatFromBytes(header.rows, header.cols, header.channels, header.bytesPerSample, Cchaos);

    std::string templatePath;
    auto tpl = args.find("--dicom-template");
    if (tpl != args.end()) templatePath = tpl->second;
    saveImageOutput(output, recovered, static_cast<int>(header.bitsStored), templatePath, dicomMetaBlob);

    const auto end = std::chrono::high_resolution_clock::now();
    const double sec = std::chrono::duration<double>(end - start).count();

    std::cout << "Decryption completed (GCM authentication verified)\n";
    std::cout << "Recovered image: " << header.cols << " x " << header.rows << " x " << header.channels
              << " (" << static_cast<int>(header.bitsStored) << "-bit, "
              << static_cast<int>(header.bytesPerSample) << " bytes/sample)\n";
    std::cout << "Recovered Hn/Vn/En: " << header.Hn << ", " << header.Vn << ", " << header.En << "\n";
    std::cout << "Nonce: " << hexOf(nonce.data(), nonce.size()) << "\n";
    std::cout << "Derived u: " << std::setprecision(17) << u << "\n";
    std::cout << "Logistic x0: " << x0 << " | r: " << logisticR << "\n";
    std::cout << "Output: " << output << "\n";
    std::cout << "Decryption time: " << sec << " seconds\n";
}

static void printUsage() {
    std::cout <<
R"USAGE(Medical Image Encryption - C++ version (v4, AES-256-GCM, ROI-selective)

Encrypt:
  medical_crypto encrypt --in image.dcm --out cipher_output.bin --key MySecretMasterKey123 --preview-dir previews
  medical_crypto encrypt --in converted.png --out cipher_output.bin --key MySecretMasterKey123

Decrypt:
  medical_crypto decrypt --in cipher_output.bin --out recovered.png --key MySecretMasterKey123
  medical_crypto decrypt --in cipher_output.bin --out recovered.dcm --key MySecretMasterKey123

Required:
  --in              input image for encrypt, cipher .bin for decrypt
  --out             output cipher .bin for encrypt, recovered image for decrypt
  --key             ASCII master key, same idea as Python b"MySecretMasterKey123"

Optional:
  --key-hex         use a binary key written as hex instead of --key
  --roi             encryption only: enable ROI-based selective encryption
                    (Otsu thresholding). Only foreground anatomy is chaotic-XOR'd.
  --preview-dir     encryption only: writes chaotic_encrypted.png and aes_cipher_preview.png
  --dicom-template  decryption only: override DICOM metadata (normally embedded automatically)

DICOM metadata is automatically embedded during encryption of DICOM files.
Decryption to .dcm format reconstructs the full DICOM with all patient metadata.

Supported bit depths: 8, 10, 12, 14, 16. The original bit depth is preserved through encryption/decryption.

Build notes:
  DICOM read/write needs DCMTK enabled at compile time. Standard image files need OpenCV.
)USAGE";
}

static std::map<std::string, std::string> parseArgs(int argc, char** argv) {
    std::map<std::string, std::string> args;
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) throw std::runtime_error("Unexpected argument: " + k);
        // Boolean flags (no value)
        if (k == "--roi") { args[k] = "1"; continue; }
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + k);
        std::string v = argv[++i];
        args[k] = v;
    }
    return args;
}

} // namespace mie

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            mie::printUsage();
            return 1;
        }
        const std::string command = argv[1];
        if (command == "--help" || command == "-h" || command == "help") {
            mie::printUsage();
            return 0;
        }

        auto args = mie::parseArgs(argc, argv);
        if (args.find("--in") == args.end() || args.find("--out") == args.end()) {
            throw std::runtime_error("Missing --in or --out");
        }

        if (command == "encrypt") {
            mie::encryptCommand(args);
        } else if (command == "decrypt") {
            mie::decryptCommand(args);
        } else {
            throw std::runtime_error("Unknown command: " + command);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n\n";
        mie::printUsage();
        return 2;
    }
}
