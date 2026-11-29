# G.711 μ-law audio degradation is implemented for a single recording.

# 1. Required libraries are imported
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

from audio_paths import CLEAN_AUDIO_DIR, get_output_path
from codec_config import CODEC_CONDITIONS


# 2. The codec condition and test recording are defined
CONDITION_ID = "g711_ulaw"
TEST_FILENAME = "1001_DFA_DIS_XX.wav"


# 3. FFmpeg execution is handled
def run_ffmpeg(arguments):
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-n",
            *arguments,
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    return result


# 4. The codec degradation pipeline is implemented
def generate_g711_ulaw(source_path):
    source_path = Path(source_path)

    # 4.1. The original recording is verified
    assert source_path.is_file(), (
        f"Original recording not found: {source_path}"
    )

    with wave.open(str(source_path), "rb") as wav_file:
        assert wav_file.getframerate() == 16000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2

        original_samples = wav_file.getnframes()

    # 4.2. The codec configuration is retrieved
    codec_config = CODEC_CONDITIONS[CONDITION_ID]

    assert codec_config["encoder"] == "pcm_mulaw"
    assert codec_config["sample_rate_hz"] == 8000

    # 4.3. The output path is prepared
    output_path = get_output_path(
        source_path,
        CONDITION_ID,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}"
        )

    # 4.4. A temporary directory is created
    with tempfile.TemporaryDirectory(
        prefix="g711_ulaw_"
    ) as temporary_directory:

        temporary_directory = Path(
            temporary_directory
        )

        encoded_path = (
            temporary_directory / "encoded.wav"
        )

        decoded_path = (
            temporary_directory / "decoded_8k.wav"
        )

        restored_path = (
            temporary_directory / "restored.flac"
        )

        # 4.5. The recording is encoded using G.711 μ-law
        run_ffmpeg([
            "-i", str(source_path),
            "-map", "0:a:0",
            "-ar", str(codec_config["sample_rate_hz"]),
            "-ac", "1",
            "-c:a", codec_config["encoder"],
            "-f", "wav",
            str(encoded_path),
        ])

        # 4.6. The recording is decoded to 8 kHz PCM
        run_ffmpeg([
            "-i", str(encoded_path),
            "-map", "0:a:0",
            "-c:a", "pcm_s16le",
            "-ar", "8000",
            "-ac", "1",
            str(decoded_path),
        ])

        # 4.7. The original audio properties are restored
        audio_filter = (
            "aresample=16000,"
            f"apad=whole_len={original_samples},"
            f"atrim=end_sample={original_samples}"
        )

        run_ffmpeg([
            "-i", str(decoded_path),
            "-map", "0:a:0",
            "-af", audio_filter,
            "-c:a", "flac",
            "-sample_fmt", "s16",
            "-ar", "16000",
            "-ac", "1",
            str(restored_path),
        ])

        # 4.8. The FLAC recording is moved to its final directory
        assert restored_path.is_file(), (
            "The restored FLAC recording was not created."
        )

        if output_path.exists():
            raise FileExistsError(
                f"Output already exists: {output_path}"
            )

        shutil.move(
            str(restored_path),
            str(output_path),
        )

    # 4.9. Processing results are reported
    print()
    print("G.711 μ-law degradation completed:")
    print(f"Original: {source_path}")
    print(f"Condition: {CONDITION_ID}")
    print(f"Encoder: {codec_config['encoder']}")
    print(f"Encoding sample rate: {codec_config['sample_rate_hz']} Hz")
    print(f"Original samples: {original_samples}")
    print(f"Output: {output_path}")
    print("Temporary files: removed")

    return output_path


# 5. The single-recording test is executed
if __name__ == "__main__":
    test_source = CLEAN_AUDIO_DIR / TEST_FILENAME

    generate_g711_ulaw(test_source)

    print()
    print("Single-codec generation completed successfully.")