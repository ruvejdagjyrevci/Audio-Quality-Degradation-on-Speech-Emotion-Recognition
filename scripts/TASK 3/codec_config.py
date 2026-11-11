# Family B codec configurations and the identity control are defined.

# 1. The identity control is defined
IDENTITY_CONDITION = "identity"


# 2. Family B codec configurations are defined
CODEC_CONDITIONS = {

    # 2.1 G.711 telephone codecs are configured
    "g711_ulaw": {
        "encoder": "pcm_mulaw",
        "bitrate_bps": None,
        "sample_rate_hz": 8000,
    },
    "g711_alaw": {
        "encoder": "pcm_alaw",
        "bitrate_bps": None,
        "sample_rate_hz": 8000,
    },

    # 2.2 G.726 ADPCM codecs are configured
    "g726_16k": {
        "encoder": "g726",
        "bitrate_bps": 16000,
        "sample_rate_hz": 8000,
    },
    "g726_24k": {
        "encoder": "g726",
        "bitrate_bps": 24000,
        "sample_rate_hz": 8000,
    },
    "g726_32k": {
        "encoder": "g726",
        "bitrate_bps": 32000,
        "sample_rate_hz": 8000,
    },
    "g726_40k": {
        "encoder": "g726",
        "bitrate_bps": 40000,
        "sample_rate_hz": 8000,
    },

    # 2.3 G.722 wideband codec is configured
    "g722_64k": {
        "encoder": "g722",
        "bitrate_bps": 64000,
        "sample_rate_hz": 16000,
    },

    # 2.4 GSM-FR codec is configured
    "gsm_fr": {
        "encoder": "libgsm",
        "bitrate_bps": None,
        "sample_rate_hz": 8000,
    },

    # 2.5 Opus VoIP codecs are configured
    "opus_6k": {
        "encoder": "libopus",
        "bitrate_bps": 6000,
        "sample_rate_hz": None,
        "application": "voip",
    },
    "opus_8k": {
        "encoder": "libopus",
        "bitrate_bps": 8000,
        "sample_rate_hz": None,
        "application": "voip",
    },
    "opus_12k": {
        "encoder": "libopus",
        "bitrate_bps": 12000,
        "sample_rate_hz": None,
        "application": "voip",
    },
    "opus_16k": {
        "encoder": "libopus",
        "bitrate_bps": 16000,
        "sample_rate_hz": None,
        "application": "voip",
    },
    "opus_24k": {
        "encoder": "libopus",
        "bitrate_bps": 24000,
        "sample_rate_hz": None,
        "application": "voip",
    },
    "opus_32k": {
        "encoder": "libopus",
        "bitrate_bps": 32000,
        "sample_rate_hz": None,
        "application": "voip",
    },
    "opus_64k": {
        "encoder": "libopus",
        "bitrate_bps": 64000,
        "sample_rate_hz": None,
        "application": "voip",
    },

    # 2.6 Speex narrowband codec is configured
    "speex_nb": {
        "encoder": "libspeex",
        "bitrate_bps": None,
        "sample_rate_hz": 8000,
    },

    # 2.7 Codec2 low-bitrate codecs are configured
    "codec2_3200": {
        "encoder": "libcodec2",
        "bitrate_bps": 3200,
        "sample_rate_hz": 8000,
        "mode": 0,
    },
    "codec2_2400": {
        "encoder": "libcodec2",
        "bitrate_bps": 2400,
        "sample_rate_hz": 8000,
        "mode": 1,
    },
    "codec2_1600": {
        "encoder": "libcodec2",
        "bitrate_bps": 1600,
        "sample_rate_hz": 8000,
        "mode": 2,
    },

    # 2.8 MP3 codecs are configured
    "mp3_32k": {
        "encoder": "libmp3lame",
        "bitrate_bps": 32000,
        "sample_rate_hz": None,
    },
    "mp3_64k": {
        "encoder": "libmp3lame",
        "bitrate_bps": 64000,
        "sample_rate_hz": None,
    },
    "mp3_128k": {
        "encoder": "libmp3lame",
        "bitrate_bps": 128000,
        "sample_rate_hz": None,
    },

    # 2.9 AAC codecs are configured
    "aac_32k": {
        "encoder": "aac",
        "bitrate_bps": 32000,
        "sample_rate_hz": 48000,
    },
    "aac_64k": {
        "encoder": "aac",
        "bitrate_bps": 64000,
        "sample_rate_hz": 48000,
    },
    "aac_128k": {
        "encoder": "aac",
        "bitrate_bps": 128000,
        "sample_rate_hz": 48000,
    },
}


# 3. Expected codec identifiers are defined
EXPECTED_CONDITION_IDS = {
    "g711_ulaw",
    "g711_alaw",
    *(f"g726_{rate}k" for rate in (16, 24, 32, 40)),
    "g722_64k",
    "gsm_fr",
    *(f"opus_{rate}k" for rate in (6, 8, 12, 16, 24, 32, 64)),
    "speex_nb",
    *(f"codec2_{rate}" for rate in (3200, 2400, 1600)),
    *(f"mp3_{rate}k" for rate in (32, 64, 128)),
    *(f"aac_{rate}k" for rate in (32, 64, 128)),
}


# 4. Codec configurations are validated
# 4.1 The expected codec count is verified
assert len(CODEC_CONDITIONS) == 25, (
    f"Expected 25 codec conditions, found {len(CODEC_CONDITIONS)}"
)

# 4.2 Codec identifiers are verified
assert set(CODEC_CONDITIONS) == EXPECTED_CONDITION_IDS, (
    "Codec identifiers do not match the supervisor's specification."
)

# 4.3 The identity control is verified as separate
assert IDENTITY_CONDITION not in CODEC_CONDITIONS, (
    "The identity control must be separate from the 25 codecs."
)

# 4.4 Encoding parameters are validated
for condition_id, config in CODEC_CONDITIONS.items():
    assert config["encoder"], (
        f"Missing encoder for {condition_id}"
    )

    assert config["bitrate_bps"] is None or config["bitrate_bps"] > 0

    assert (
        config["sample_rate_hz"] is None
        or config["sample_rate_hz"] > 0
    )


# 5. Validation results are reported
if __name__ == "__main__":

    print("Task 3 codec configuration validated successfully.")

    print()
    print(f"Codec degradation conditions: {len(CODEC_CONDITIONS)}")
    print(f"Identity control: {IDENTITY_CONDITION}")
    print(f"Total conditions: {len(CODEC_CONDITIONS) + 1}")

    print()
    print("Codec condition identifiers:")

    for condition_id in CODEC_CONDITIONS:
        print(f"  {condition_id}")