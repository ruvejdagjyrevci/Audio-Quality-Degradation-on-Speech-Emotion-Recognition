# G.711 μ-law degraded recordings are independently validated.

# 1. Required libraries and functions are imported
import wave

from audio_paths import CLEAN_AUDIO_DIR, get_output_path
from codec_config import IDENTITY_CONDITION
from generate_identity import get_pcm_hash, verify_flac_format


# 2. The test recording and codec condition are defined
TEST_FILENAME = "1001_DFA_DIS_XX.wav"
CONDITION_ID = "g711_ulaw"


# 3. The validation procedure is implemented
def validate_g711_ulaw(source_path):

    # 3.1. The required file paths are constructed
    degraded_path = get_output_path(
        source_path,
        CONDITION_ID,
    )

    identity_path = get_output_path(
        source_path,
        IDENTITY_CONDITION,
    )

    # 3.2. The recordings are verified
    assert source_path.is_file(), (
        f"Original recording not found: {source_path}"
    )

    assert degraded_path.is_file(), (
        f"Degraded recording not found: {degraded_path}"
    )

    assert identity_path.is_file(), (
        f"Identity recording not found: {identity_path}"
    )

    assert degraded_path.stat().st_size > 0, (
        "The degraded recording is empty."
    )

    # 3.3. The original sample count is retrieved
    with wave.open(str(source_path), "rb") as wav_file:
        assert wav_file.getframerate() == 16000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2

        original_samples = wav_file.getnframes()

    # 3.4. The degraded FLAC format is verified
    verify_flac_format(
        degraded_path,
        original_samples,
    )

    # 3.5. Decoded PCM SHA-256 hashes are calculated
    original_hash = get_pcm_hash(source_path)
    identity_hash = get_pcm_hash(identity_path)
    degraded_hash = get_pcm_hash(degraded_path)

    # 3.6. Identity-control integrity is verified
    assert original_hash == identity_hash, (
        "The identity recording differs from the original."
    )

    # 3.7. The expected audio degradation is detected
    assert original_hash != degraded_hash, (
        "The pilot recording is identical to the clean audio."
    )

    # 3.8. Validation results are reported
    print()
    print("G.711 μ-law output validation:")
    print(f"Original: {source_path}")
    print(f"Degraded: {degraded_path}")
    print(f"Original samples: {original_samples}")
    print("Output format: FLAC")
    print("Sample rate: 16000 Hz")
    print("Channels: 1")
    print("Bit depth: 16")
    print("Original sample count preserved: PASSED")
    print("Identity bit-exact integrity: PASSED")
    print("Pilot degradation detected: PASSED")
    print()
    print(f"Original hash: {original_hash}")
    print(f"Degraded hash: {degraded_hash}")
    print()
    print("G.711 μ-law output validation completed successfully.")


# 4. The validation procedure is executed
if __name__ == "__main__":
    source_file = CLEAN_AUDIO_DIR / TEST_FILENAME

    validate_g711_ulaw(source_file)