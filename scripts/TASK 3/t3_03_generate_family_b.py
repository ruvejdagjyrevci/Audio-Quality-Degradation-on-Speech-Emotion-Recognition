# Family B codec degradation is implemented for all 25 conditions.

# 1. Required libraries and configurations are imported
import subprocess
import tempfile
import wave
import csv
from pathlib import Path
from audio_paths import CLEAN_AUDIO_DIR, MANIFEST_FILE, get_output_path
from codec_config import CODEC_CONDITIONS


# 2. Intermediate codec formats are defined
ENCODED_FORMATS = {

    # 2.1 G.711 formats are defined
    "pcm_mulaw": ("wav", ".wav"),
    "pcm_alaw": ("wav", ".wav"),

    # 2.2 G.726 format is defined
    "g726": ("wav", ".wav"),

    # 2.3 G.722 format is defined
    "g722": ("g722", ".g722"),

    # 2.4 GSM-FR format is defined
    "libgsm": ("gsm", ".gsm"),

    # 2.5 Opus format is defined
    "libopus": ("ogg", ".ogg"),

    # 2.6 Speex format is defined
    "libspeex": ("ogg", ".ogg"),

    # 2.7 Codec2 format is defined
    "libcodec2": ("codec2", ".codec2"),

    # 2.8 MP3 format is defined
    "libmp3lame": ("mp3", ".mp3"),

    # 2.9 AAC format is defined
    "aac": ("ipod", ".m4a"),
}


# 3. Intermediate codec format coverage is validated
def validate_codec_formats():

    configured_encoders = {
        config["encoder"]
        for config in CODEC_CONDITIONS.values()
    }

    supported_encoders = set(ENCODED_FORMATS)

    assert configured_encoders == supported_encoders, (
        "Codec encoder/format mapping mismatch. "
        f"Missing: {configured_encoders - supported_encoders}; "
        f"Unused: {supported_encoders - configured_encoders}"
    )

    assert len(CODEC_CONDITIONS) == 25, (
        f"Expected 25 codec conditions, "
        f"found {len(CODEC_CONDITIONS)}"
    )

    print("Unified Family B format configuration validated.")
    print(f"Codec conditions: {len(CODEC_CONDITIONS)}")
    print(f"Unique encoders: {len(configured_encoders)}")


# 4. FFmpeg encoding arguments are constructed
def build_encoding_arguments(
    source_path,
    condition_id,
    encoded_path,
):

    # 4.1 The codec condition is verified
    if condition_id not in CODEC_CONDITIONS:
        raise ValueError(
            f"Unknown codec condition: {condition_id}"
        )

    # 4.2 The codec configuration is retrieved
    config = CODEC_CONDITIONS[condition_id]

    encoder = config["encoder"]
    bitrate = config["bitrate_bps"]
    sample_rate = config["sample_rate_hz"]

    # 4.3 The intermediate format is verified
    container_format, extension = ENCODED_FORMATS[encoder]

    source_path = Path(source_path)
    encoded_path = Path(encoded_path)

    if encoded_path.suffix != extension:
        raise ValueError(
            f"{condition_id} requires the {extension} extension."
        )

    # 4.4 Common encoding arguments are defined
    arguments = [
        "-i", str(source_path),
        "-map", "0:a:0",
        "-ac", "1",
    ]

    # 4.5 The intermediate sample rate is applied
    if sample_rate is not None:
        arguments.extend([
            "-ar", str(sample_rate),
        ])

    # 4.6 The codec encoder is selected
    arguments.extend([
        "-c:a", encoder,
    ])

    # 4.7 The target bitrate is applied
    if bitrate is not None:
        arguments.extend([
            "-b:a", str(bitrate),
        ])

    # 4.8 The Opus application setting is applied
    if encoder == "libopus":
        arguments.extend([
            "-application", config["application"],
        ])

    # 4.9 The Codec2 encoding mode is applied
    if encoder == "libcodec2":
        arguments.extend([
            "-mode", str(config["mode"]),
        ])

    # 4.10 The intermediate format and path are defined
    arguments.extend([
        "-f", container_format,
        str(encoded_path),
    ])

    return arguments


# 5. FFmpeg commands are executed
def run_ffmpeg(arguments):

    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-loglevel", "warning",
        "-n",
        *arguments,
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        errors="replace",
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg execution failed "
            f"(exit code {result.returncode}).\n"
            f"Command: {command}\n"
            f"Error: {result.stderr.strip()}"
        )

    return result


# 6. Original WAV recordings are validated
def read_original_sample_count(source_path):

    source_path = Path(source_path)

    # 6.1 The source recording is verified
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Original recording not found: {source_path}"
        )

    if (
        source_path.suffix.lower() != ".wav"
        or not source_path.resolve().is_relative_to(
            CLEAN_AUDIO_DIR.resolve()
        )
    ):
        raise ValueError(
            f"Expected a clean CREMA-D WAV recording: {source_path}"
        )

    # 6.2 Original audio properties are retrieved
    with wave.open(str(source_path), "rb") as wav_file:

        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        compression = wav_file.getcomptype()
        original_samples = wav_file.getnframes()

    # 6.3 Original audio properties are verified
    if (
        sample_rate != 16000
        or channels != 1
        or sample_width != 2
        or compression != "NONE"
        or original_samples <= 0
    ):
        raise ValueError(
            f"Invalid original WAV properties: {source_path}"
        )

    return original_samples


# 7. Original recordings are encoded using selected codecs
def encode_audio(source_path, condition_id, temporary_directory):

    source_path = Path(source_path)
    temporary_directory = Path(temporary_directory)

    # 7.1 The original recording is validated
    original_samples = read_original_sample_count(source_path)

    # 7.2 The codec condition is verified
    if condition_id not in CODEC_CONDITIONS:
        raise ValueError(
            f"Unknown codec condition: {condition_id}"
        )

    # 7.3 The intermediate file extension is determined
    config = CODEC_CONDITIONS[condition_id]

    encoder = config["encoder"]

    _, extension = ENCODED_FORMATS[encoder]

    # 7.4 The temporary directory is verified
    if not temporary_directory.is_dir():
        raise NotADirectoryError(
            f"Temporary directory not found: {temporary_directory}"
        )

    # 7.5 The intermediate output path is prepared
    encoded_path = temporary_directory / f"encoded{extension}"

    if encoded_path.exists():
        raise FileExistsError(
            f"Encoded file already exists: {encoded_path}"
        )

    # 7.6 The encoding arguments are constructed
    arguments = build_encoding_arguments(
        source_path=source_path,
        condition_id=condition_id,
        encoded_path=encoded_path,
    )

    # 7.7 The encoding process is executed
    result = run_ffmpeg(arguments)

    # 7.8 The encoded recording is verified
    if not encoded_path.is_file():
        raise RuntimeError(
            f"Encoded audio was not created: {encoded_path}"
        )

    if encoded_path.stat().st_size == 0:
        raise RuntimeError(
            f"Encoded audio is empty: {encoded_path}"
        )

    # 7.9 FFmpeg warnings are reported
    if result.stderr.strip():
        print("FFmpeg warnings:")
        print(result.stderr.strip())

    return encoded_path, original_samples


# 8. Encoded recordings are decoded to PCM audio
def decode_audio(encoded_path, condition_id, temporary_directory):

    encoded_path = Path(encoded_path)
    temporary_directory = Path(temporary_directory)

    # 8.1 The codec condition is verified
    if condition_id not in CODEC_CONDITIONS:
        raise ValueError(
            f"Unknown codec condition: {condition_id}"
        )

    # 8.2 The encoded recording and directory are verified
    if not encoded_path.is_file():
        raise FileNotFoundError(
            f"Encoded recording not found: {encoded_path}"
        )

    if not temporary_directory.is_dir():
        raise NotADirectoryError(
            f"Temporary directory not found: {temporary_directory}"
        )

    # 8.3 The intermediate format is verified
    encoder = CODEC_CONDITIONS[condition_id]["encoder"]

    container_format, extension = ENCODED_FORMATS[encoder]

    if encoded_path.suffix.lower() != extension:
        raise ValueError(
            f"Unexpected encoded file extension: {encoded_path}"
        )

    # 8.4 The decoded output path is prepared
    decoded_path = temporary_directory / "decoded.wav"

    if decoded_path.exists():
        raise FileExistsError(
            f"Decoded file already exists: {decoded_path}"
        )

    # 8.5 Decoder input arguments are constructed
    input_arguments = []

    if encoder in ("g722", "libcodec2"):
        input_arguments.extend([
            "-f", container_format,
        ])

    input_arguments.extend([
        "-i", str(encoded_path),
    ])

    # 8.6 The decoding arguments are constructed
    arguments = [
        *input_arguments,
        "-map", "0:a:0",
        "-c:a", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-f", "wav",
        str(decoded_path),
    ]

    # 8.7 The decoding process is executed
    result = run_ffmpeg(arguments)

    # 8.8 The decoded recording is verified
    if not decoded_path.is_file():
        raise RuntimeError(
            f"Decoded WAV was not created: {decoded_path}"
        )

    # 8.9 Decoded audio properties are validated
    with wave.open(str(decoded_path), "rb") as wav_file:

        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_count = wav_file.getnframes()

    if (
        sample_rate != 16000
        or channels != 1
        or sample_width != 2
        or sample_count <= 0
    ):
        raise RuntimeError(
            f"Invalid decoded audio properties: {decoded_path}"
        )

    # 8.10 Decoder warnings are reported

    if result.stderr.strip():
        print("FFmpeg decoder warnings:")
        print(result.stderr.strip())

    return decoded_path, sample_count


# 9. Original recording lengths are restored
def restore_original_length(decoded_path, original_samples, temporary_directory):

    decoded_path = Path(decoded_path)
    temporary_directory = Path(temporary_directory)

    # 9.1 Input parameters are validated
    if not decoded_path.is_file():
        raise FileNotFoundError(
            f"Decoded recording not found: {decoded_path}"
        )

    if original_samples <= 0:
        raise ValueError("Original sample count must be positive.")

    if not temporary_directory.is_dir():
        raise NotADirectoryError(
            f"Temporary directory not found: {temporary_directory}"
        )

    # 9.2 The restored output path is prepared
    restored_path = temporary_directory / "restored.wav"

    if restored_path.exists():
        raise FileExistsError(
            f"Restored file already exists: {restored_path}"
        )

    # 9.3 The original length is restored by padding and trimming
    arguments = [
        "-i", str(decoded_path),
        "-map", "0:a:0",
        "-af", (
            f"apad=whole_len={original_samples},"
            f"atrim=end_sample={original_samples}"
        ),
        "-c:a", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-f", "wav",
        str(restored_path),
    ]

    run_ffmpeg(arguments)

    # 9.4 The restored audio properties are verified
    with wave.open(str(restored_path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        restored_samples = wav_file.getnframes()

    if (
        sample_rate != 16000
        or channels != 1
        or sample_width != 2
        or restored_samples != original_samples
    ):
        raise RuntimeError(
            f"Restored audio validation failed: {restored_path}"
        )

    return restored_path


# 10. Restored recordings are saved as lossless FLAC
def save_final_flac(
    restored_path,
    source_path,
    condition_id,
    temporary_directory,
):

    restored_path = Path(restored_path)
    temporary_directory = Path(temporary_directory)

    # 10.1 Input recordings and parameters are validated
    if condition_id not in CODEC_CONDITIONS:
        raise ValueError(
            f"Unknown codec condition: {condition_id}"
        )

    if not restored_path.is_file():
        raise FileNotFoundError(
            f"Restored recording not found: {restored_path}"
        )

    if not temporary_directory.is_dir():
        raise NotADirectoryError(
            f"Temporary directory not found: {temporary_directory}"
        )

    original_samples = read_original_sample_count(source_path)

    with wave.open(str(restored_path), "rb") as wav_file:
        if (
            wav_file.getframerate() != 16000
            or wav_file.getnchannels() != 1
            or wav_file.getsampwidth() != 2
            or wav_file.getnframes() != original_samples
        ):
            raise RuntimeError(
                f"Invalid restored WAV: {restored_path}"
            )

    # 10.2 The final output path is prepared
    final_path = get_output_path(source_path, condition_id)

    if final_path.suffix.lower() != ".flac":
        raise ValueError(
            f"Expected a FLAC output path: {final_path}"
        )

    if final_path.exists():
        raise FileExistsError(
            f"Final recording already exists: {final_path}"
        )

    final_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 10.3 A temporary lossless FLAC is generated
    temporary_flac = temporary_directory / "final.flac"

    if temporary_flac.exists():
        raise FileExistsError(
            f"Temporary FLAC already exists: {temporary_flac}"
        )

    arguments = [
        "-i", str(restored_path),
        "-map", "0:a:0",
        "-c:a", "flac",
        "-sample_fmt", "s16",
        "-ar", "16000",
        "-ac", "1",
        "-f", "flac",
        str(temporary_flac),
    ]

    run_ffmpeg(arguments)

    # 10.4 The temporary FLAC is verified
    if (
        not temporary_flac.is_file()
        or temporary_flac.stat().st_size == 0
    ):
        raise RuntimeError(
            f"FLAC creation failed: {temporary_flac}"
        )

    # 10.5 The final recording is saved
    if final_path.exists():
        raise FileExistsError(
            f"Final recording already exists: {final_path}"
        )

    temporary_flac.rename(final_path)

    return final_path


# 11. Individual Family B recordings are processed
def process_family_b_recording(source_path, condition_id):

    source_path = Path(source_path)

    # 11.1 The selected codec is validated
    if condition_id not in CODEC_CONDITIONS:
        raise ValueError(
            f"Unknown codec condition: {condition_id}"
        )

    # 11.2 Existing output recordings are protected
    final_path = get_output_path(source_path, condition_id)

    if final_path.exists():
        raise FileExistsError(
            f"Final recording already exists: {final_path}"
        )

    # 11.3 A temporary processing directory is created
    with tempfile.TemporaryDirectory() as directory:

        temporary_directory = Path(directory)

        # 11.4 The original recording is encoded
        encoded_path, original_samples = encode_audio(
            source_path,
            condition_id,
            temporary_directory,
        )

        # 11.5 The encoded recording is decoded
        decoded_path, _ = decode_audio(
            encoded_path,
            condition_id,
            temporary_directory,
        )

        # 11.6 The original sample count is restored
        restored_path = restore_original_length(
            decoded_path,
            original_samples,
            temporary_directory,
        )

        # 11.7 The final FLAC recording is generated
        final_path = save_final_flac(
            restored_path,
            source_path,
            condition_id,
            temporary_directory,
        )

    return final_path


# 12. The complete Family B dataset is generated
def generate_family_b_batch():

    # 12.1 Original recording paths are loaded from the manifest
    with MANIFEST_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        reader = csv.DictReader(file)

        source_paths = [
            Path(row["path"])
            for row in reader
        ]

    if len(source_paths) != 7442:
        raise RuntimeError(
            f"Expected 7442 recordings, found {len(source_paths)}."
        )

    generated = 0
    skipped = 0

    print("TASK 3.6 - Family B Dataset Generation")
    print("=" * 45)
    print(f"Source recordings: {len(source_paths)}")
    print(f"Codec conditions:  {len(CODEC_CONDITIONS)}")
    print()

    # 12.2 All source recordings and codecs are processed
    for source_path in source_paths:

        for condition_id in CODEC_CONDITIONS:

            final_path = get_output_path(
                source_path,
                condition_id,
            )

            # 12.3 Existing recordings are preserved
            if final_path.is_file():

                if final_path.stat().st_size == 0:
                    raise RuntimeError(
                        f"Existing output is empty: {final_path}"
                    )

                skipped += 1
                continue

            if final_path.exists():
                raise FileExistsError(
                    f"Unexpected output path: {final_path}"
                )

            # 12.4 Processing errors are handled
            try:
                process_family_b_recording(
                    source_path,
                    condition_id,
                )

            except Exception as error:

                print()
                print("PROCESSING FAILED")
                print(f"Source: {source_path}")
                print(f"Condition: {condition_id}")
                print(f"Error: {error}")
                print(f"Generated this run: {generated}")
                print(f"Skipped: {skipped}")

                raise

            generated += 1

            # 12.5 Processing progress is reported
            if generated % 100 == 0:
                print(
                    f"Generated: {generated} | "
                    f"Skipped: {skipped}",
                    flush=True,
                )

    # 12.6 Final generation results are reported
    print()
    print("=" * 45)
    print(f"Generated this run: {generated}")
    print(f"Existing files skipped: {skipped}")
    print(f"Total accounted for: {generated + skipped}")
    print("PASS - Family B batch generation completed.")


# 13. Encoding arguments are independently validated
def validate_encoding_arguments():

    test_source = (
        CLEAN_AUDIO_DIR / "1001_DFA_ANG_XX.wav"
    )

    for condition_id, config in CODEC_CONDITIONS.items():

        encoder = config["encoder"]

        container_format, extension = ENCODED_FORMATS[encoder]

        test_output = (
            Path("test") / f"encoded{extension}"
        )

        arguments = build_encoding_arguments(
            source_path=test_source,
            condition_id=condition_id,
            encoded_path=test_output,
        )

        # 13.1 Common FFmpeg arguments are verified
        assert "-i" in arguments
        assert "-map" in arguments
        assert "0:a:0" in arguments
        assert "-ac" in arguments
        assert "1" in arguments

        # 13.2 The selected encoder is verified
        encoder_index = arguments.index("-c:a")
        assert arguments[encoder_index + 1] == encoder

        # 13.3 The intermediate format is verified
        format_index = arguments.index("-f")

        assert (
            arguments[format_index + 1]
            == container_format
        )

        assert arguments[-1] == str(test_output)

        # 13.4 The target bitrate is verified
        bitrate = config["bitrate_bps"]

        if bitrate is not None:
            bitrate_index = arguments.index("-b:a")

            assert (
                arguments[bitrate_index + 1]
                == str(bitrate)
            )

        else:
            assert "-b:a" not in arguments

        # 13.5 The intermediate sample rate is verified
        sample_rate = config["sample_rate_hz"]

        if sample_rate is not None:
            rate_index = arguments.index("-ar")

            assert (
                arguments[rate_index + 1]
                == str(sample_rate)
            )

        else:
            assert "-ar" not in arguments

        # 13.6 The Opus application setting is verified
        if encoder == "libopus":

            application_index = arguments.index(
                "-application"
            )

            assert (
                arguments[application_index + 1]
                == "voip"
            )

        else:
            assert "-application" not in arguments

        # 13.7 The Codec2 encoding mode is verified
        if encoder == "libcodec2":

            mode_index = arguments.index("-mode")

            assert (
                arguments[mode_index + 1]
                == str(config["mode"])
            )

        else:
            assert "-mode" not in arguments

        # 13.8 The validated condition is reported
        print(f"{condition_id}: PASSED")

    print()
    print(
        "Encoding commands validated: "
        f"{len(CODEC_CONDITIONS)}"
    )


# 14. Configuration and encoding commands are verified
if __name__ == "__main__":

    print()
    print("TASK 3.5 — Unified Family B Pipeline")
    print("=" * 45)

    print()
    print("1. Validating codec formats")
    validate_codec_formats()

    print()
    print("2. Validating encoding commands")
    validate_encoding_arguments()

    print()
    print("All configuration checks PASSED.")
    print("No audio files were generated.")
