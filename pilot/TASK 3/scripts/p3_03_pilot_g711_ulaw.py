# G.711 μ-law pilot testing is performed on multiple recordings.

# 1. Required functions are imported
from audio_paths import CLEAN_AUDIO_DIR
from p3_01_generate_g711_ulaw import generate_g711_ulaw
from p3_02_validate_g711_ulaw import validate_g711_ulaw


# 2. The pilot recordings are defined
PILOT_FILENAMES = [
    "1001_DFA_FEA_XX.wav",
    "1001_DFA_HAP_XX.wav",
    "1001_DFA_NEU_XX.wav",
]


# 3. The pilot testing procedure is implemented
def main():
    total_recordings = len(PILOT_FILENAMES)
    validated_recordings = 0

    print("Task 3.4 — G.711 μ-law pilot testing")
    print(f"Selected recordings: {total_recordings}")

    # 3.1. Each selected recording is processed
    for index, filename in enumerate(
        PILOT_FILENAMES,
        start=1,
    ):
        source_path = CLEAN_AUDIO_DIR / filename

        print()
        print(
            f"Processing {index}/{total_recordings}: "
            f"{filename}"
        )

        # 3.2. The original recording is verified
        assert source_path.is_file(), (
            f"Original recording not found: {source_path}"
        )

        # 3.3. The codec-degraded recording is generated
        generate_g711_ulaw(source_path)

        # 3.4. The generated recording is validated
        validate_g711_ulaw(source_path)

        validated_recordings += 1

    # 3.5. The pilot results are reported
    assert validated_recordings == total_recordings

    print()
    print("G.711 μ-law pilot testing completed successfully.")
    print(f"Recordings processed: {total_recordings}")
    print(f"Recordings validated: {validated_recordings}")
    print("Failed validations: 0")


# 4. The pilot test is executed
if __name__ == "__main__":
    main()