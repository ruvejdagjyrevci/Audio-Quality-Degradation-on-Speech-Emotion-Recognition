# Identity recordings are generated and validated as lossless FLAC.

# 1. Required libraries and configurations are imported
import json
import subprocess
import wave
from pathlib import Path
from audio_paths import CLEAN_AUDIO_DIR, get_output_path
from codec_config import IDENTITY_CONDITION


# 2. The test recording is defined
TEST_FILENAME = "1001_DFA_FEA_XX.wav"


# 3. FFmpeg and FFprobe execution is handled
def run_command(command):

    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )


# 4. Decoded PCM SHA-256 hashes are calculated
def get_pcm_hash(audio_path):

    result = run_command([
        "ffmpeg",
        "-v", "error",
        "-i", str(audio_path),
        "-map", "0:a:0",
        "-c:a", "pcm_s16le",
        "-f", "hash",
        "-hash", "SHA256",
        "-",
    ])

    return result.stdout.strip()


# 5. The FLAC format and sample count are verified
def verify_flac_format(output_path, expected_samples):

    # 5.1 Audio metadata is retrieved
    result = run_command([
        "ffprobe",
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries",
        "stream=codec_name,sample_fmt,sample_rate,"
        "channels,bits_per_raw_sample,time_base,duration_ts",
        "-of", "json",
        str(output_path),
    ])

    streams = json.loads(result.stdout)["streams"]

    # 5.2 The audio stream is verified
    assert len(streams) == 1, (
        "Expected exactly one audio stream."
    )

    stream = streams[0]

    # 5.3 The FLAC properties are validated
    assert stream["codec_name"] == "flac"
    assert stream["sample_fmt"] == "s16"
    assert int(stream["sample_rate"]) == 16000
    assert int(stream["channels"]) == 1
    assert int(stream["bits_per_raw_sample"]) == 16
    assert stream["time_base"] == "1/16000"

    # 5.4 The original sample count is verified
    assert int(stream["duration_ts"]) == expected_samples, (
        "The original sample count was not preserved."
    )


# 6. Identity recordings are generated and validated
def generate_identity(source_path):

    source_path = Path(source_path)

    # 6.1 The original recording is verified
    assert source_path.is_file(), (
        f"Original recording not found: {source_path}"
    )

    with wave.open(str(source_path), "rb") as wav_file:

        assert wav_file.getframerate() == 16000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2

        original_samples = wav_file.getnframes()

    # 6.2 The output path is prepared
    output_path = get_output_path(
        source_path,
        IDENTITY_CONDITION,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 6.3 The recording is converted to lossless FLAC
    if output_path.exists():

        print("Output already exists; verifying it.")

    else:

        run_command([
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-n",
            "-i", str(source_path),
            "-map", "0:a:0",
            "-c:a", "flac",
            "-sample_fmt", "s16",
            "-ar", "16000",
            "-ac", "1",
            str(output_path),
        ])

    assert output_path.is_file(), (
        f"Identity output was not created: {output_path}"
    )

    # 6.4 The generated FLAC format is verified
    verify_flac_format(
        output_path,
        original_samples,
    )

    # 6.5 Bit-exact audio integrity is verified
    original_hash = get_pcm_hash(source_path)
    identity_hash = get_pcm_hash(output_path)

    assert original_hash == identity_hash, (
        "Identity audio differs from the original recording."
    )

    # 6.6 Validation results are reported
    print()
    print("Identity recording verification:")
    print(f"Original: {source_path}")
    print(f"Identity: {output_path}")
    print(f"Original samples: {original_samples}")
    print("Sample rate: 16000 Hz")
    print("Channels: 1")
    print("Bit depth: 16")
    print(f"Original hash: {original_hash}")
    print(f"Identity hash: {identity_hash}")
    print("Bit-exact integrity: PASSED")

    return output_path


# 7. The single-recording test is executed
if __name__ == "__main__":

    test_source = CLEAN_AUDIO_DIR / TEST_FILENAME

    generate_identity(test_source)

    print()
    print("Identity generation and validation completed.")
