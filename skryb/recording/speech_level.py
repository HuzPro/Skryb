import logging

from skryb.recording.audio_segment import AudioSegment

_logger = logging.getLogger(__name__)

# Raise quiet speech until its loudest sample reaches half of full scale.
# Scaling by the true peak is what makes clipping impossible: no sample
# can land above the target.
_TARGET_PEAK = 0.5
# 20 dB. Past this the room noise comes up faster than the voice helps.
_MAX_GAIN = 10.0
# A recording whose loudest moment is this quiet holds no speech worth
# lifting, only the noise floor.
_SILENCE_PEAK = 0.01
_SMALLEST_USEFUL_GAIN = 1.05
_MIN_SPEECH_DURATION_SECONDS = 0.25
_SHORT_SILENCE_MAX_SECONDS = 2.0


def is_silent_or_accidental_tap(audio: AudioSegment) -> bool:
    """Whether *audio* is a brief tap, all-zero buffer, or short silent clip.

    Clips of 2 s or longer with low amplitude are left alone because real
    quiet speech still transcribes once boosted or decoded.
    """
    if audio.duration_seconds < _MIN_SPEECH_DURATION_SECONDS:
        return True
    import numpy as np

    if audio.data.size == 0:
        return True
    peak = float(np.max(np.abs(audio.data)))
    if peak == 0.0:
        return True
    return audio.duration_seconds < _SHORT_SILENCE_MAX_SECONDS and peak < _SILENCE_PEAK


def boost_quiet_speech(audio: AudioSegment) -> AudioSegment:
    """Bring speech recorded far from the microphone up to a normal level."""
    import numpy as np

    peak = float(np.max(np.abs(audio.data)))
    if peak < _SILENCE_PEAK:
        return audio
    gain = min(_TARGET_PEAK / peak, _MAX_GAIN)
    if gain < _SMALLEST_USEFUL_GAIN:
        return audio
    _logger.info("Boosting quiet speech x%.1f (peak %.3f).", gain, peak)
    return AudioSegment(
        data=(audio.data * np.float32(gain)).astype(np.float32),
        sample_rate=audio.sample_rate,
    )
