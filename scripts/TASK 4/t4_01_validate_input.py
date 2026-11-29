# The Task 4 audio inputs and recording mappings are validated.

# 1. Required libraries are imported
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import wave
from collections import Counter
from pathlib import Path


# 2. Project paths are defined
ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = ROOT / "outputs" / "TASK 1" / "manifest.csv"
ORIGINAL_DIR = ROOT / "data" / "CREMA-D" / "AudioWAV"
IDENTITY_DIR = ROOT / "data" / "degraded_audio" / "identity"
FAMILY_B_DIR = ROOT / "data" / "degraded_audio" / "family_b"

REPORT_PATH = (
    ROOT / "outputs" / "TASK 4" / "validate_input_result.txt"
)

EXPECTED_RECORDINGS = 7442
EXPECTED_SPEAKERS = 91

REQUIRED_COLUMNS = {
    "path",
    "speaker_id",
    "emotion",
    "intensity",
    "sentence",
    "duration_s",
    "sample_rate",
}

EXPECTED_CLASSES = {
    "ANG": 1271,
    "DIS": 1271,
    "FEA": 1271,
    "HAP": 1271,
    "NEU": 1087,
    "SAD": 1271,
}

EMOTION_CODES = {
    "ANG": "ANG",
    "ANGER": "ANG",
    "ANGRY": "ANG",
    "DIS": "DIS",
    "DISGUST": "DIS",
    "FEA": "FEA",
    "FEAR": "FEA",
    "HAP": "HAP",
    "HAPPY": "HAP",
    "HAPPINESS": "HAP",
    "NEU": "NEU",
    "NEUTRAL": "NEU",
    "SAD": "SAD",
    "SADNESS": "SAD",
}

EXPECTED_CONDITIONS = (
    "g711_ulaw",
    "g711_alaw",
    "g726_16k",
    "g726_24k",
    "g726_32k",
    "g726_40k",
    "g722_64k",
    "gsm_fr",
    "opus_6k",
    "opus_8k",
    "opus_12k",
    "opus_16k",
    "opus_24k",
    "opus_32k",
    "opus_64k",
    "speex_nb",
    "codec2_3200",
    "codec2_2400",
    "codec2_1600",
    "mp3_32k",
    "mp3_64k",
    "mp3_128k",
    "aac_32k",
    "aac_64k",
    "aac_128k",
)


# 3. Validation results are collected
results = []
checks = {}


def record(item, passed, details):
    status = "PASS" if passed else "FAIL"
    line = f"{item}: {status} | {details}"
    results.append(line)
    checks[item] = passed
    print(line)


def index_files(directory, extension):
    indexed = {}
    duplicates = []

    if not directory.is_dir():
        return indexed, duplicates

    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() == extension:
            if path.stem in indexed:
                duplicates.append(path.name)
            indexed[path.stem] = path

    return indexed, duplicates


def resolve_original(value):
    relative_path = Path(value.replace("\\", "/"))

    candidates = (
        [relative_path]
        if relative_path.is_absolute()
        else [
            ROOT / relative_path,
            ROOT / "data" / "CREMA-D" / relative_path,
            ORIGINAL_DIR / relative_path.name,
        ]
    )

    return next((p for p in candidates if p.is_file()), None)


def check_flac_headers(indexed):
    invalid = []

    for stem, path in indexed.items():
        try:
            with path.open("rb") as audio:
                if audio.read(4) != b"fLaC":
                    invalid.append(stem)
        except OSError:
            invalid.append(stem)

    return invalid


def probe_flac(path):
    if path is None or shutil.which("ffprobe") is None:
        return False

    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,bits_per_raw_sample",
        "-of", "json",
        str(path),
    ]

    try:
        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )

        streams = json.loads(process.stdout).get("streams", [])

        if len(streams) != 1:
            return False

        stream = streams[0]

        return (
            stream.get("codec_name") == "flac"
            and int(stream.get("sample_rate", 0)) == 16000
            and int(stream.get("channels", 0)) == 1
            and int(stream.get("bits_per_raw_sample", 0)) == 16
        )

    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
    ):
        return False


# 4. The manifest is loaded and validated
if not MANIFEST_PATH.is_file():
    print(f"FAIL: Manifest not found: {MANIFEST_PATH}")
    sys.exit(1)

with MANIFEST_PATH.open(
    "r", encoding="utf-8-sig", newline=""
) as file:
    reader = csv.DictReader(file)
    columns = set(reader.fieldnames or [])
    rows = list(reader)

missing_columns = REQUIRED_COLUMNS - columns

if missing_columns:
    print(f"FAIL: Missing manifest columns: {sorted(missing_columns)}")
    sys.exit(1)

stems = [
    Path(row["path"].replace("\\", "/")).stem
    for row in rows
]

expected_stems = set(stems)
speakers = {row["speaker_id"].strip() for row in rows}

class_counts = Counter(
    EMOTION_CODES.get(row["emotion"].strip().upper(), "UNKNOWN")
    for row in rows
)

metadata_valid = True

for row in rows:
    try:
        metadata_valid = metadata_valid and (
            all(str(row[column]).strip() for column in REQUIRED_COLUMNS)
            and int(float(row["sample_rate"])) == 16000
            and float(row["duration_s"]) > 0
        )
    except (ValueError, TypeError):
        metadata_valid = False

manifest_valid = (
    len(rows) == EXPECTED_RECORDINGS
    and len(expected_stems) == EXPECTED_RECORDINGS
    and len(speakers) == EXPECTED_SPEAKERS
    and class_counts == Counter(EXPECTED_CLASSES)
    and metadata_valid
)

record(
    "4.1.2",
    manifest_valid,
    (
        f"Rows={len(rows)}, speakers={len(speakers)}, "
        f"classes={dict(class_counts)}, metadata_valid={metadata_valid}"
    ),
)


# 5. Original recordings are verified
original_files, original_duplicates = index_files(
    ORIGINAL_DIR, ".wav"
)

original_matches = (
    set(original_files) == expected_stems
    and not original_duplicates
)

manifest_paths_valid = all(
    resolve_original(row["path"]) is not None
    for row in rows
)

invalid_wavs = []

for stem, path in original_files.items():
    try:
        with wave.open(str(path), "rb") as audio:
            valid = (
                audio.getnchannels() == 1
                and audio.getframerate() == 16000
                and audio.getsampwidth() == 2
                and audio.getnframes() > 0
                and len(audio.readframes(1)) == 2
            )

        if not valid:
            invalid_wavs.append(stem)

    except (OSError, EOFError, wave.Error):
        invalid_wavs.append(stem)

record(
    "4.1.3",
    (
        original_matches
        and manifest_paths_valid
        and not invalid_wavs
    ),
    (
        f"WAV files={len(original_files)}, "
        f"paths_valid={manifest_paths_valid}, "
        f"invalid_wavs={len(invalid_wavs)}"
    ),
)


# 6. Identity controls are verified
identity_files, identity_duplicates = index_files(
    IDENTITY_DIR, ".flac"
)

identity_headers_invalid = check_flac_headers(identity_files)

identity_sample = (
    identity_files.get(stems[0]) if stems else None
)

identity_valid = (
    set(identity_files) == expected_stems
    and not identity_duplicates
    and not identity_headers_invalid
    and probe_flac(identity_sample)
)

record(
    "4.1.4",
    identity_valid,
    (
        f"Identity files={len(identity_files)}, "
        f"invalid_headers={len(identity_headers_invalid)}, "
        f"sample_metadata_valid={probe_flac(identity_sample)}"
    ),
)


# 7. Family B conditions are verified
existing_conditions = {
    path.name
    for path in FAMILY_B_DIR.iterdir()
    if path.is_dir()
} if FAMILY_B_DIR.is_dir() else set()

family_valid = existing_conditions == set(EXPECTED_CONDITIONS)
family_total = 0
condition_results = []

for condition in EXPECTED_CONDITIONS:
    directory = FAMILY_B_DIR / condition

    files, duplicates = index_files(directory, ".flac")
    invalid_headers = check_flac_headers(files)

    sample = files.get(stems[0]) if stems else None

    condition_valid = (
        set(files) == expected_stems
        and not duplicates
        and not invalid_headers
        and probe_flac(sample)
    )

    family_total += len(files)
    family_valid = family_valid and condition_valid

    condition_results.append(
        f"  {condition}: "
        f"{len(files)}/{EXPECTED_RECORDINGS} files, "
        f"{'PASS' if condition_valid else 'FAIL'}"
    )

record(
    "4.1.5",
    family_valid and family_total == 186050,
    (
        f"Conditions={len(existing_conditions)}, "
        f"FLAC files={family_total}, "
        f"expected=186050"
    ),
)

results.extend(condition_results)


# 8. Recording correspondence is verified
mapping_valid = (
    manifest_valid
    and original_matches
    and set(identity_files) == expected_stems
    and family_valid
)

manifest_order_hash = hashlib.sha256(
    "\n".join(stems).encode("utf-8")
).hexdigest()

record(
    "4.1.6",
    mapping_valid,
    (
        f"Manifest rows={len(stems)}, "
        f"unique recording identifiers={len(expected_stems)}"
    ),
)

results.append(f"Manifest order SHA256: {manifest_order_hash}")


# 9. The validation report is saved
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

overall_passed = all(checks.values())

results.append("")
results.append(
    f"Overall result: {'PASSED' if overall_passed else 'FAILED'}"
)

REPORT_PATH.write_text(
    "\n".join(results) + "\n",
    encoding="utf-8",
)

print()
print(f"Overall result: {'PASSED' if overall_passed else 'FAILED'}")
print(f"Report: {REPORT_PATH}")

sys.exit(0 if overall_passed else 1)